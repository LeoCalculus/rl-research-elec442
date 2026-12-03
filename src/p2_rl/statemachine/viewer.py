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

from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT

from .a0_fsm import A0StateMachine, E1_HEIGHT_RANGE, E2_VEL_RANGE, E2_YAW_RANGE, UserCommand
from .a1_fsm import A1StateMachine, KNEEL_DRIVE_MAX_SPEED
from .experts import DEFAULT_CHECKPOINTS, ExpertBank, ExpertId
from .p2_plant import P2Plant, POLICY_DT


##
# Continuous hold rates polled at 50 Hz (bypasses OS 500 ms key-repeat delay!)
##

HEIGHT_RATE = 0.15  # m/s while holding Up / Down (matches E1_HEIGHT_RAMP exactly)
VEL_RATE = 1.0      # m/s^2 while holding W / S (cruise speed latched; P stops)
TURN_YAW_RATE = 1.2 # rad/s ONLY while holding A (+left) or D (-right); 0 on release


def _clamp(val: float, low: float, high: float) -> float:
  return max(low, min(high, val))


def _print_controls(mode: str, experts: ExpertBank) -> None:
  tag = mode.upper()
  mode_str = f"{tag} + 4 EXPERTS" if experts.any_loaded else f"{tag} PD-ONLY (no .pt loaded)"
  loaded = [eid.name for eid in ExpertId if experts.has_policy(eid)]
  print("=" * 74)
  print(f"P2 State Machine GLFW Viewer | Mode: {mode_str}")
  print(f"Loaded policies: {loaded if loaded else 'None (500 Hz PD standby hold)'}")
  print("-" * 74)
  print("Keyboard controls (all default MuJoCo render hotkeys are blocked):")
  print("  Up / Down  : smooth continuous height +-0.15 m/s           -> Expert 1")
  print("  W / S      : forward / backward speed (latched, P stops)   -> Expert 2")
  print("  A / D      : turn left / right ONLY while held (0 on rel)  -> Expert 2")
  print("  P          : stop (v=0, w=0, symmetric hold)               -> Expert 2")
  print("  V          : transform four-feet -> kneeling stand         -> Expert 3")
  print("  H          : transform kneeling stand -> four-feet         -> Expert 4")
  print("  M          : live toggle A0 (command-only) <-> A1 (guarded)")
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
  device: str = "cpu",
) -> None:
  plant = P2Plant(visuals=True)
  experts = ExpertBank(checkpoints=checkpoints, device=device)
  fsm_cls = A1StateMachine if mode == "a1" else A0StateMachine
  fsm: A0StateMachine = fsm_cls(plant=plant, experts=experts)
  ctrl = fsm.reset(pose=pose)

  init_h = PRONE_HEIGHT if pose == "prone" else STAND_HEIGHT
  cmd = UserCommand(target_height=init_h)
  reset_requested = False
  toggle_mode_requested = False

  title = f"P2 {mode.upper()} State Machine ({'4 Experts' if experts.any_loaded else 'PD-Only'})"
  viewer = _P2GlfwViewer(plant.model, title=title)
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
  _print_controls(mode, experts)

  legend = (
    "Up/Down: Height (E1) | WASD: Drive, P: Stop (E2) | "
    "V: Kneel (E3) | H: Four-Feet (E4) | M: A0/A1 | R: Reset | Esc: Quit"
  )
  last_expert = fsm.active_expert
  tick = 0

  try:
    while viewer.is_running():
      t0 = time.perf_counter()

      if toggle_mode_requested:
        toggle_mode_requested = False
        mode = "a0" if mode == "a1" else "a1"
        new_fsm: A0StateMachine = (
          A1StateMachine(plant=plant, experts=experts)
          if mode == "a1"
          else A0StateMachine(plant=plant, experts=experts)
        )
        _sync_fsm_state(fsm, new_fsm)
        fsm = new_fsm
        glfw.set_window_title(
          viewer.window,
          f"P2 {mode.upper()} State Machine ({'4 Experts' if experts.any_loaded else 'PD-Only'})",
        )
        print(f"\n[MODE] Switched live to {mode.upper()} ({'Guarded' if mode == 'a1' else 'Command-Only'})")

      if reset_requested:
        reset_requested = False
        ctrl = fsm.reset(pose=pose)
        cmd = UserCommand(target_height=init_h)
        last_expert = fsm.active_expert
        viewer.reset_camera_track((0.0, 0.0, init_h))
        print(f"\n[RESET] Robot restored to {pose} pose (mode={mode.upper()}, active={fsm.active_expert.name})")

      # Poll continuous keys every 50 Hz tick (zero OS key-repeat delay or stutter).
      is_a1 = isinstance(fsm, A1StateMachine)
      in_a1_kneel = is_a1 and fsm.active_expert == ExpertId.E3_FOUR_TO_STAND
      e3_ready_to_roll = (
        in_a1_kneel
        and fsm.phase >= fsm.kneel_ref.duration - 1e-4
        and plant.braked
      )
      e4_descending = (
        is_a1
        and fsm.active_expert == ExpertId.E4_STAND_TO_FOUR
        and (fsm.phase > 1e-4 or not plant.braked)
      )
      vel_bounds = (-KNEEL_DRIVE_MAX_SPEED, KNEEL_DRIVE_MAX_SPEED) if in_a1_kneel else E2_VEL_RANGE
      vel_rate = 0.5 if in_a1_kneel else VEL_RATE

      if viewer.is_key_down(glfw.KEY_UP):
        if not (in_a1_kneel or e4_descending):
          cmd.target_height = _clamp(cmd.target_height + HEIGHT_RATE * POLICY_DT, *E1_HEIGHT_RANGE)
        cmd.height_input = True
      if viewer.is_key_down(glfw.KEY_DOWN):
        if not (in_a1_kneel or e4_descending):
          cmd.target_height = _clamp(cmd.target_height - HEIGHT_RATE * POLICY_DT, *E1_HEIGHT_RANGE)
        cmd.height_input = True
      if viewer.is_key_down(glfw.KEY_W):
        if (not in_a1_kneel and not e4_descending) or e3_ready_to_roll:
          cmd.forward_vel = _clamp(cmd.forward_vel + vel_rate * POLICY_DT, *vel_bounds)
          if cmd.target_height < 0.25:
            cmd.target_height = STAND_HEIGHT
      if viewer.is_key_down(glfw.KEY_S):
        if (not in_a1_kneel and not e4_descending) or e3_ready_to_roll:
          cmd.forward_vel = _clamp(cmd.forward_vel - vel_rate * POLICY_DT, *vel_bounds)
          if cmd.target_height < 0.25:
            cmd.target_height = STAND_HEIGHT

      # Momentary steering: yaw_rate is active ONLY while holding A or D (0 on release).
      a_down = viewer.is_key_down(glfw.KEY_A)
      d_down = viewer.is_key_down(glfw.KEY_D)
      if a_down and not d_down:
        cmd.yaw_rate = _clamp(TURN_YAW_RATE, *E2_YAW_RANGE)
        if cmd.target_height < 0.25:
          cmd.target_height = STAND_HEIGHT
      elif d_down and not a_down:
        cmd.yaw_rate = _clamp(-TURN_YAW_RATE, *E2_YAW_RANGE)
        if cmd.target_height < 0.25:
          cmd.target_height = STAND_HEIGHT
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

      # 1. Run 50 Hz state machine -> update 4 actor buffers -> infer active expert.
      ctrl = fsm.step(step_cmd, dt=POLICY_DT)

      # 2. Run 10 x 500 Hz explicit PD physics steps (20 ms total).
      plant.step_50hz(ctrl)

      # 3. Render 3D scene + live HUD overlay (completely free of MuJoCo key conflicts).
      pos = plant.data.qpos[0:3]
      guard_line = (
        fsm.guard_status
        if isinstance(fsm, A1StateMachine)
        else "NONE (command-only)"
      )
      ctrl_label = f"{mode.upper()} ({'Guarded' if mode == 'a1' else 'Cmd-Only'})"
      hud_left = (
        "Controller\nActive Expert\nGuard Status\nPosture\nHeight / Speed\n"
        "Tilt / Roll / Hip\nRH-17 Brakes\nTransform Phase\nCmd (h*, v*, w*)"
      )
      hud_right = (
        f"{ctrl_label} | {'4 Experts' if experts.any_loaded else 'PD-Only'}\n"
        f"{fsm.active_expert.name}\n"
        f"{guard_line}\n"
        f"{fsm.posture.value}\n"
        f"{plant.base_height:.3f} m / {plant.forward_speed:+.2f} m/s\n"
        f"{plant.tilt_deg:5.1f} / {plant.roll_deg:+5.2f} / {plant.max_hip_deg:4.1f} deg\n"
        f"{'LOCKED' if plant.braked else 'OPEN'}\n"
        f"{fsm.phase:5.2f} / {fsm.kneel_ref.duration:.2f} s\n"
        f"{step_cmd.target_height:.2f} m, {step_cmd.forward_vel:+.2f}, {step_cmd.yaw_rate:+.2f}"
      )
      viewer.render(plant.data, (float(pos[0]), float(pos[1]), float(pos[2])), hud_left, hud_right, legend)

      # 4. Log switches immediately and compact telemetry at 2 Hz in terminal.
      if fsm.active_expert != last_expert:
        print(
          f"\n[{mode.upper()} SWITCH] {last_expert.name} -> {fsm.active_expert.name} "
          f"| posture={fsm.posture.value} | guard={guard_line}"
        )
        last_expert = fsm.active_expert

      tick += 1
      if tick % 25 == 0:
        print(
          f"\r[t={plant.data.time:6.2f}s] {mode.upper()} active={fsm.active_expert.name:<16s} "
          f"| z={plant.base_height:.3f}m | v={plant.forward_speed:+.2f}m/s "
          f"| hip={plant.max_hip_deg:4.1f}deg | brk={int(plant.braked)} "
          f"| guard={guard_line:<28s}",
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
    description="P2 500 Hz PD + A0 / A1 State Machine interactive GLFW MuJoCo viewer."
  )
  parser.add_argument(
    "--mode",
    choices=("a0", "a1"),
    default="a1",
    help="State machine mode: a0 (command-only) or a1 (guarded, default).",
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
    help="Disable .pt loading and run pure 500 Hz PD standby hold.",
  )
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

  run_viewer(mode=args.mode, pose=args.pose, checkpoints=ckpts, device=args.device)
