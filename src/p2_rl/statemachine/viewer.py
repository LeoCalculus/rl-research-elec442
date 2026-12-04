"""Interactive MuJoCo GLFW viewer for the P2 500 Hz PD plant and A0 state machine.

Uses a dedicated GLFW + MuJoCo MjvScene/MjrContext window instead of mujoco.viewer's
built-in Simulate UI so that ALL default MuJoCo render hotkeys (W wireframe, S shadows,
A align, D depth, P profiler, H help, etc.) are completely blocked and bound cleanly
to robot control.

Usage (loads all 4 default checkpoints by default):
  python -m p2_rl.statemachine.viewer

Usage (pure 500 Hz PD hold without loading any .pt):
  python -m p2_rl.statemachine.viewer --pd-only
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import glfw
import mujoco

from p2_rl.distillation.student_controller import (
  StudentController,
  find_default_student_checkpoint,
)
from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT

from .a0_fsm import A0StateMachine, E1_HEIGHT_RANGE, E2_VEL_RANGE, E2_YAW_RANGE, PostureMode, UserCommand
from .a1_fsm import A1StateMachine, KNEEL_DRIVE_MAX_SPEED
from .experts import DEFAULT_CHECKPOINTS, ExpertBank, ExpertId
from .p2_plant import P2Plant, POLICY_DT


##
# Continuous hold rates polled at 50 Hz (bypasses OS 500 ms key-repeat delay!)
##

HEIGHT_RATE = 0.15    # m/s while holding Up / Down (matches E1_HEIGHT_RAMP exactly)
DRIVE_SPEED = 0.80    # m/s ONLY while holding W (+fwd) or S (-back); 0 on release
TURN_YAW_RATE = 1.20  # rad/s ONLY while holding A (+left) or D (-right); 0 on release
E2_MIN_LIFT_H = 0.28  # m: min clearance height when pressing WASD from prone (E2 >= 0.25 m)


def _clamp(val: float, low: float, high: float) -> float:
  return max(low, min(high, val))


def _print_controls(mode: str, experts: ExpertBank, student_ckpt: Path | None) -> None:
  tag = mode.upper()
  if mode == "b":
    mode_str = f"B (SINGLE STUDENT MLP: {student_ckpt.name if student_ckpt else 'N/A'})"
  else:
    mode_str = f"{tag} + 4 EXPERTS" if experts.any_loaded else f"{tag} PD-ONLY (no .pt loaded)"
  loaded = [eid.name for eid in ExpertId if experts.has_policy(eid)]
  print("=" * 74)
  print(f"P2 Control Comparison GLFW Viewer | Mode: {mode_str}")
  print(f"Loaded FSM experts: {loaded if loaded else 'None'}")
  print(f"Student B ckpt    : {student_ckpt if student_ckpt and student_ckpt.exists() else 'Not found'}")
  print("-" * 74)
  print("Keyboard controls (all default MuJoCo render hotkeys are blocked):")
  print("  Up / Down  : smooth continuous height +-0.15 m/s           -> Expert 1")
  print("  W / S      : drive fwd / back ONLY while held (0 on rel)   -> Expert 2 / Kneel")
  print("  A / D      : turn left / right ONLY while held (0 on rel)  -> Expert 2")
  print("  P          : stop (v=0, w=0, symmetric hold)               -> Expert 2")
  print("  V          : transform four-feet -> kneeling stand         -> Expert 3")
  print("  H          : transform kneeling stand -> four-feet         -> Expert 4")
  print("  M          : live cycle controller A1 -> B (Student) -> A0")
  print("  R          : reset robot to initial lay (prone) pose")
  print("  Esc        : quit viewer")
  print("Mouse: Left-drag = orbit | Right-drag = pan | Scroll = zoom")
  print("=" * 74)


##
# Native GLFW + MuJoCo renderer: zero built-in MuJoCo key interference + live HUD
##

class _P2GlfwViewer:
  """Minimal MuJoCo OpenGL window with mouse camera controls and full key ownership."""

  def __init__(self, model: mujoco.MjModel, title: str = "P2 A0 State Machine"):
    if not glfw.init():
      raise RuntimeError("Failed to initialize GLFW.")

    self.model = model
    self.window = glfw.create_window(1280, 800, title, None, None)
    if not self.window:
      glfw.terminate()
      raise RuntimeError("Failed to create GLFW window.")

    glfw.make_context_current(self.window)
    glfw.swap_interval(1)

    self.cam = mujoco.MjvCamera()
    self.opt = mujoco.MjvOption()
    self.scn = mujoco.MjvScene(model, maxgeom=10000)
    self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

    mujoco.mjv_defaultCamera(self.cam)
    mujoco.mjv_defaultOption(self.opt)
    self.cam.distance = 2.2
    self.cam.azimuth = 135.0
    self.cam.elevation = -20.0
    self.cam.lookat[:] = [0.0, 0.0, 0.35]

    # Mouse interaction state for orbit / pan / zoom and delta robot tracking.
    self._btn_left = False
    self._btn_mid = False
    self._btn_right = False
    self._last_x = 0.0
    self._last_y = 0.0
    self._prev_track_xy: tuple[float, float] | None = None

    glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
    glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
    glfw.set_scroll_callback(self.window, self._on_scroll)

  def _on_mouse_button(self, window, button: int, action: int, mods: int) -> None:
    del mods
    pressed = action == glfw.PRESS
    if button == glfw.MOUSE_BUTTON_LEFT:
      self._btn_left = pressed
    elif button == glfw.MOUSE_BUTTON_MIDDLE:
      self._btn_mid = pressed
    elif button == glfw.MOUSE_BUTTON_RIGHT:
      self._btn_right = pressed
    self._last_x, self._last_y = glfw.get_cursor_pos(window)

  def _on_cursor_pos(self, window, xpos: float, ypos: float) -> None:
    dx = xpos - self._last_x
    dy = ypos - self._last_y
    self._last_x, self._last_y = xpos, ypos
    if not (self._btn_left or self._btn_mid or self._btn_right):
      return

    _, height = glfw.get_window_size(window)
    scale = 1.0 / max(height, 1)
    if self._btn_right:
      action = mujoco.mjtMouse.mjMOUSE_MOVE_V
    elif self._btn_left:
      action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
    else:
      action = mujoco.mjtMouse.mjMOUSE_ZOOM
    # MuJoCo 3.x mjv_moveCamera signature: (m, action, reldx, reldy, cam).
    mujoco.mjv_moveCamera(self.model, action, dx * scale, dy * scale, self.cam)

  def _on_scroll(self, window, xoffset: float, yoffset: float) -> None:
    del window, xoffset
    mujoco.mjv_moveCamera(
      self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoffset, self.cam
    )

  def set_key_callback(self, callback) -> None:
    glfw.set_key_callback(self.window, callback)

  def is_key_down(self, key: int) -> bool:
    return glfw.get_key(self.window, key) == glfw.PRESS

  def reset_camera_track(self, track_xyz: tuple[float, float, float]) -> None:
    self.cam.lookat[:] = [track_xyz[0], track_xyz[1], max(0.35, track_xyz[2])]
    self._prev_track_xy = (track_xyz[0], track_xyz[1])

  def is_running(self) -> bool:
    return not glfw.window_should_close(self.window)

  def render(
    self,
    data: mujoco.MjData,
    track_xyz: tuple[float, float, float],
    hud_left: str,
    hud_right: str,
    legend: str,
  ) -> None:
    # Follow robot XY displacement without overriding manual right-drag panning.
    if self._prev_track_xy is not None:
      self.cam.lookat[0] += track_xyz[0] - self._prev_track_xy[0]
      self.cam.lookat[1] += track_xyz[1] - self._prev_track_xy[1]
    self._prev_track_xy = (track_xyz[0], track_xyz[1])

    fb_w, fb_h = glfw.get_framebuffer_size(self.window)
    viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
    mujoco.mjv_updateScene(
      self.model, data, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn
    )
    mujoco.mjr_render(viewport, self.scn, self.con)

    # Draw live telemetry & key legend directly in the OpenGL viewport.
    mujoco.mjr_overlay(
      mujoco.mjtFont.mjFONT_NORMAL,
      mujoco.mjtGridPos.mjGRID_TOPLEFT,
      viewport,
      hud_left,
      hud_right,
      self.con,
    )
    mujoco.mjr_overlay(
      mujoco.mjtFont.mjFONT_NORMAL,
      mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
      viewport,
      legend,
      "",
      self.con,
    )

    glfw.swap_buffers(self.window)
    glfw.poll_events()

  def close(self) -> None:
    self.con.free()
    glfw.destroy_window(self.window)
    glfw.terminate()


##
# Main loop: 50 Hz A0 state machine wrapping the 500 Hz explicit PD physics loop
##

def _sync_fsm_state(src: A0StateMachine, dst: A0StateMachine) -> None:
  """Copy live state when hot-toggling between A0 and A1 without resetting the robot."""
  dst.posture = src.posture
  dst.active_expert = src.active_expert
  dst.standby_ctrl = src.standby_ctrl
  dst.e1_h_target = src.e1_h_target
  dst.e1_h_ref = src.e1_h_ref
  dst.e2_h_target = src.e2_h_target
  dst.e2_h_ref = src.e2_h_ref
  dst.e2_v_target = src.e2_v_target
  dst.e2_v_ref = src.e2_v_ref
  dst.e2_w_target = src.e2_w_target
  dst.e2_w_ref = src.e2_w_ref
  dst.phase = src.phase
  dst.transform_braked = src.transform_braked
  dst.transform_timer = src.transform_timer
  for eid in ExpertId:
    dst.buffers.last_action[eid][:] = src.buffers.last_action[eid]
    dst.buffers.obs[eid][:] = src.buffers.obs[eid]


def run_viewer(
  mode: str = "a1",
  pose: str = "prone",
  checkpoints: dict[ExpertId, Path | str | None] | None = None,
  student_ckpt: Path | None = None,
  device: str = "cpu",
) -> None:
  plant = P2Plant(visuals=True)
  experts = ExpertBank(checkpoints=checkpoints, device=device)

  # Load Method B StudentController if requested or if a default checkpoint exists.
  resolved_student = student_ckpt if student_ckpt is not None else find_default_student_checkpoint()
  student: StudentController | None = None
  if resolved_student.exists():
    student = StudentController(plant=plant, ckpt_path=resolved_student, device=device)
  elif mode == "b":
    raise FileNotFoundError(
      f"Mode B requested, but no student checkpoint found at {resolved_student}."
    )

  fsm_a0 = A0StateMachine(plant=plant, experts=experts)
  fsm_a1 = A1StateMachine(plant=plant, experts=experts)

  def _active_ctrl() -> A0StateMachine | StudentController:
    if mode == "b":
      assert student is not None
      return student
    return fsm_a1 if mode == "a1" else fsm_a0

  def _window_title() -> str:
    if mode == "b":
      assert student is not None
      return f"P2 Method B: Single Student MLP ({student.ckpt_path.name})"
    return f"P2 {mode.upper()} State Machine ({'4 Experts' if experts.any_loaded else 'PD-Only'})"

  active_ctrl = _active_ctrl()
  ctrl = active_ctrl.reset(pose=pose)

  init_h = PRONE_HEIGHT if pose == "prone" else STAND_HEIGHT
  cmd = UserCommand(target_height=init_h)
  reset_requested = False
  toggle_mode_requested = False

  viewer = _P2GlfwViewer(plant.model, title=_window_title())
  viewer.reset_camera_track((0.0, 0.0, init_h))

  def on_key(window, key: int, scancode: int, action: int, mods: int) -> None:
    """Handle one-shot trigger keys only (continuous hold keys are polled at 50 Hz)."""
    nonlocal reset_requested, toggle_mode_requested
    del scancode, mods
    if action != glfw.PRESS:
      return

    if key == glfw.KEY_ESCAPE:
      glfw.set_window_should_close(window, True)
    elif key == glfw.KEY_P:
      cmd.forward_vel = 0.0
      cmd.yaw_rate = 0.0
      cmd.stop_input = True
    elif key == glfw.KEY_V:
      # Clear latched drive targets and set standing reference for kneel handoff.
      cmd.forward_vel = 0.0
      cmd.yaw_rate = 0.0
      cmd.target_height = STAND_HEIGHT
      cmd.request_kneel = True
    elif key == glfw.KEY_H:
      cmd.forward_vel = 0.0
      cmd.yaw_rate = 0.0
      cmd.target_height = STAND_HEIGHT
      cmd.request_four_feet = True
    elif key == glfw.KEY_M:
      toggle_mode_requested = True
    elif key == glfw.KEY_R:
      reset_requested = True

  viewer.set_key_callback(on_key)
  _print_controls(mode, experts, resolved_student if student is not None else None)

  legend = (
    "Up/Down: Height | WASD: Drive, P: Stop | V: Kneel | H: Four-Feet | "
    "M: A1/B/A0 | R: Reset | Esc: Quit"
  )
  last_expert = active_ctrl.active_expert if isinstance(active_ctrl, A0StateMachine) else None
  tick = 0

  try:
    while viewer.is_running():
      t0 = time.perf_counter()

      if toggle_mode_requested:
        toggle_mode_requested = False
        prev_ctrl = active_ctrl
        cycle = ("a1", "b", "a0") if student is not None else ("a1", "a0")
        mode = cycle[(cycle.index(mode) + 1) % len(cycle)]
        active_ctrl = _active_ctrl()

        if isinstance(active_ctrl, StudentController):
          posture_val = 1.0 if prev_ctrl.posture == PostureMode.KNEEL_STAND else 0.0
          active_ctrl.sync_from_plant(target_posture=posture_val)
          last_expert = None
        elif isinstance(prev_ctrl, A0StateMachine):
          _sync_fsm_state(prev_ctrl, active_ctrl)
          last_expert = active_ctrl.active_expert
        else:
          # Returning from Student B to A0/A1: anchor buffers to current plant pose cleanly.
          active_ctrl.buffers.reset(plant)
          active_ctrl.posture = prev_ctrl.posture
          active_ctrl.active_expert = (
            ExpertId.E3_FOUR_TO_STAND
            if prev_ctrl.posture == PostureMode.KNEEL_STAND
            else ExpertId.E1_PRONE_STAND
          )
          active_ctrl.phase = active_ctrl.kneel_ref.duration if prev_ctrl.posture == PostureMode.KNEEL_STAND else 0.0
          active_ctrl.transform_braked = plant.braked
          last_expert = active_ctrl.active_expert

        glfw.set_window_title(viewer.window, _window_title())
        print(f"\n[MODE] Switched live to {mode.upper()} ({_window_title()})")

      if reset_requested:
        reset_requested = False
        ctrl = active_ctrl.reset(pose=pose)
        cmd = UserCommand(target_height=init_h)
        last_expert = active_ctrl.active_expert if isinstance(active_ctrl, A0StateMachine) else None
        viewer.reset_camera_track((0.0, 0.0, init_h))
        print(f"\n[RESET] Robot restored to {pose} pose (mode={mode.upper()})")

      # Poll continuous keys every 50 Hz tick (zero OS key-repeat delay or stutter).
      is_a1 = isinstance(active_ctrl, A1StateMachine)
      is_b = isinstance(active_ctrl, StudentController)
      in_a1_kneel = is_a1 and active_ctrl.active_expert == ExpertId.E3_FOUR_TO_STAND
      in_b_kneel = is_b and active_ctrl.target_posture >= 0.5
      e3_ready_to_roll = (
        in_a1_kneel
        and active_ctrl.phase >= active_ctrl.kneel_ref.duration - 1e-4
        and plant.braked
      )
      e4_descending = (
        is_a1
        and active_ctrl.active_expert == ExpertId.E4_STAND_TO_FOUR
        and (active_ctrl.phase > 1e-4 or not plant.braked)
      )

      if viewer.is_key_down(glfw.KEY_UP):
        if not (in_a1_kneel or e4_descending):
          cmd.target_height = _clamp(cmd.target_height + HEIGHT_RATE * POLICY_DT, *E1_HEIGHT_RANGE)
        cmd.height_input = True
      if viewer.is_key_down(glfw.KEY_DOWN):
        if not (in_a1_kneel or e4_descending):
          cmd.target_height = _clamp(cmd.target_height - HEIGHT_RATE * POLICY_DT, *E1_HEIGHT_RANGE)
        cmd.height_input = True

      # Momentary throttle: forward_vel is active ONLY while holding W or S (0 on release).
      w_down = viewer.is_key_down(glfw.KEY_W)
      s_down = viewer.is_key_down(glfw.KEY_S)
      drive_spd = KNEEL_DRIVE_MAX_SPEED if (in_a1_kneel or in_b_kneel) else DRIVE_SPEED
      can_throttle = (not in_a1_kneel and not e4_descending) or e3_ready_to_roll
      if w_down and not s_down and can_throttle:
        cmd.forward_vel = _clamp(drive_spd, *E2_VEL_RANGE)
        if not (in_a1_kneel or in_b_kneel) and cmd.target_height < E2_MIN_LIFT_H:
          cmd.target_height = E2_MIN_LIFT_H
      elif s_down and not w_down and can_throttle:
        cmd.forward_vel = _clamp(-drive_spd, *E2_VEL_RANGE)
        if not (in_a1_kneel or in_b_kneel) and cmd.target_height < E2_MIN_LIFT_H:
          cmd.target_height = E2_MIN_LIFT_H
      else:
        cmd.forward_vel = 0.0

      # Momentary steering: yaw_rate is active ONLY while holding A or D (0 on release).
      a_down = viewer.is_key_down(glfw.KEY_A)
      d_down = viewer.is_key_down(glfw.KEY_D)
      if a_down and not d_down:
        cmd.yaw_rate = _clamp(TURN_YAW_RATE, *E2_YAW_RANGE)
        if not (in_a1_kneel or in_b_kneel) and cmd.target_height < E2_MIN_LIFT_H:
          cmd.target_height = E2_MIN_LIFT_H
      elif d_down and not a_down:
        cmd.yaw_rate = _clamp(-TURN_YAW_RATE, *E2_YAW_RANGE)
        if not (in_a1_kneel or in_b_kneel) and cmd.target_height < E2_MIN_LIFT_H:
          cmd.target_height = E2_MIN_LIFT_H
      else:
        cmd.yaw_rate = 0.0

      # Snapshot and clear one-shot command edge flags for this 50 Hz tick.
      step_cmd = UserCommand(
        target_height=cmd.target_height,
        forward_vel=cmd.forward_vel,
        yaw_rate=cmd.yaw_rate,
        height_input=cmd.height_input,
        stop_input=cmd.stop_input,
        request_kneel=cmd.request_kneel,
        request_four_feet=cmd.request_four_feet,
      )
      cmd.height_input = False
      cmd.stop_input = False
      cmd.request_kneel = False
      cmd.request_four_feet = False

      # 1. Run 50 Hz controller (A0 / A1 FSM or single Student B MLP) -> JointControl.
      ctrl = active_ctrl.step(step_cmd, dt=POLICY_DT)

      # 2. Run 10 x 500 Hz explicit PD physics steps (20 ms total).
      plant.step_50hz(ctrl)

      # 3. Render 3D scene + live HUD overlay (completely free of MuJoCo key conflicts).
      pos = plant.data.qpos[0:3]
      if isinstance(active_ctrl, StudentController):
        ctrl_label = f"B (Single Student MLP) | {active_ctrl.ckpt_path.name}"
        active_name = "SINGLE_POLICY (no FSM)"
        guard_line = f"LEARNED (p_brk={active_ctrl.last_brake_prob:.2f})"
        phase_line = "N/A (phase-free)"
      else:
        ctrl_label = f"{mode.upper()} ({'Guarded' if mode == 'a1' else 'Cmd-Only'}) | {'4 Experts' if experts.any_loaded else 'PD-Only'}"
        active_name = active_ctrl.active_expert.name
        guard_line = (
          active_ctrl.guard_status
          if isinstance(active_ctrl, A1StateMachine)
          else "NONE (command-only)"
        )
        phase_line = f"{active_ctrl.phase:5.2f} / {active_ctrl.kneel_ref.duration:.2f} s"

      hud_left = (
        "Controller\nActive Policy\nGuard Status\nPosture\nHeight / Speed\n"
        "Tilt / Roll / Hip\nRH-17 Brakes\nTransform Phase\nCmd (h*, v*, w*)"
      )
      hud_right = (
        f"{ctrl_label}\n"
        f"{active_name}\n"
        f"{guard_line}\n"
        f"{active_ctrl.posture.value}\n"
        f"{plant.base_height:.3f} m / {plant.forward_speed:+.2f} m/s\n"
        f"{plant.tilt_deg:5.1f} / {plant.roll_deg:+5.2f} / {plant.max_hip_deg:4.1f} deg\n"
        f"{'LOCKED' if plant.braked else 'OPEN'}\n"
        f"{phase_line}\n"
        f"{step_cmd.target_height:.2f} m, {step_cmd.forward_vel:+.2f}, {step_cmd.yaw_rate:+.2f}"
      )
      viewer.render(plant.data, (float(pos[0]), float(pos[1]), float(pos[2])), hud_left, hud_right, legend)

      # 4. Log FSM switches immediately and compact telemetry at 2 Hz in terminal.
      if isinstance(active_ctrl, A0StateMachine) and active_ctrl.active_expert != last_expert:
        prev_name = last_expert.name if last_expert is not None else "NONE"
        print(
          f"\n[{mode.upper()} SWITCH] {prev_name} -> {active_ctrl.active_expert.name} "
          f"| posture={active_ctrl.posture.value} | guard={guard_line}"
        )
        last_expert = active_ctrl.active_expert

      tick += 1
      if tick % 25 == 0:
        print(
          f"\r[t={plant.data.time:6.2f}s] {mode.upper()} {active_name:<22s} "
          f"| z={plant.base_height:.3f}m | v={plant.forward_speed:+.2f}m/s "
          f"| hip={plant.max_hip_deg:4.1f}deg | brk={int(plant.braked)} "
          f"| {guard_line:<28s}",
          end="",
          flush=True,
        )

      # Align loop to real-time 50 Hz clock.
      elapsed = time.perf_counter() - t0
      if elapsed < POLICY_DT:
        time.sleep(POLICY_DT - elapsed)
  finally:
    viewer.close()
    print()


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="P2 500 Hz PD + A0 / A1 / B (Student) interactive GLFW MuJoCo viewer."
  )
  parser.add_argument(
    "--mode",
    choices=("a0", "a1", "b"),
    default="a1",
    help="Controller mode: a0 (cmd-only), a1 (guarded, default), or b (Student MLP).",
  )
  parser.add_argument(
    "--pose",
    choices=("prone", "stand"),
    default="prone",
    help="Initial robot spawn pose (default: prone / lay mode).",
  )
  parser.add_argument(
    "--pd-only",
    action="store_true",
    help="Disable .pt loading for A0/A1 and run pure 500 Hz PD standby hold.",
  )
  parser.add_argument("--student", type=Path, default=None, help="Override Student B .pt path.")
  parser.add_argument("--e1", type=Path, default=None, help="Override Expert 1 .pt path.")
  parser.add_argument("--e2", type=Path, default=None, help="Override Expert 2 .pt path.")
  parser.add_argument("--e3", type=Path, default=None, help="Override Expert 3 .pt path.")
  parser.add_argument("--e4", type=Path, default=None, help="Override Expert 4 .pt path.")
  parser.add_argument("--device", type=str, default="cpu", help="Torch inference device.")
  return parser.parse_args()


if __name__ == "__main__":
  args = _parse_args()
  ckpts: dict[ExpertId, Path | str | None] = {eid: None for eid in ExpertId}
  if not args.pd_only:
    for eid, path in DEFAULT_CHECKPOINTS.items():
      if not path.exists():
        raise FileNotFoundError(f"Default checkpoint missing for {eid.name}: {path}")
      ckpts[eid] = path
  for eid, override in (
    (ExpertId.E1_PRONE_STAND, args.e1),
    (ExpertId.E2_LOCOMOTION, args.e2),
    (ExpertId.E3_FOUR_TO_STAND, args.e3),
    (ExpertId.E4_STAND_TO_FOUR, args.e4),
  ):
    if override is not None:
      ckpts[eid] = override

  run_viewer(
    mode=args.mode,
    pose=args.pose,
    checkpoints=ckpts,
    student_ckpt=args.student,
    device=args.device,
  )
