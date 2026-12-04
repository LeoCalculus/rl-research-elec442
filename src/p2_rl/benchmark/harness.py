"""Paired-seed headless evaluation harness shared identically by A0, A1, and Method B.

Enforces ELEC 442 Slide 10 fairness guarantees:
  - Identical frozen XML / 500 Hz explicit PD P2Plant(visuals=False)
  - Identical per-episode physics DR (tyre & joint friction) from p2/noise_cfg.py
  - Identical per-tick sensor noise & biases fed to A0, A1, AND Student B
  - Identical starting poses (with clean mj_resetData + settled upright kneel)
  - Identical UserCommand sequences and OOD external push pulses (xfrc_applied)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import mujoco
import numpy as np

from p2_rl.distillation.student_controller import StudentController, find_default_student_checkpoint
from p2_rl.p2.noise_cfg import (
  BODY_JOINT_FRICTION_RANGE,
  LEG_JOINT_FRICTION_RANGE,
  TYRE_FRICTION_RANGE,
  WHEEL_JOINT_FRICTION_RANGE,
)
from p2_rl.p2.p2_constants import (
  BODY_JOINTS,
  LEG_JOINTS,
  LEGS,
  PRONE_HEIGHT,
  STAND_HEIGHT,
  WHEEL_JOINTS,
)
from p2_rl.statemachine.a0_fsm import A0StateMachine, PostureMode, UserCommand
from p2_rl.statemachine.a1_fsm import A1StateMachine, GoalRequest
from p2_rl.statemachine.experts import (
  DEFAULT_CHECKPOINTS,
  DEFAULT_KNEEL_REFERENCE,
  ExpertBank,
  ExpertId,
)
from p2_rl.statemachine.headless import SensorNoiseState
from p2_rl.statemachine.p2_plant import DECIMATION, JointControl, P2Plant, POLICY_DT


##
# External push specification and per-segment / switch telemetry containers
##

@dataclass
class PushPulse:
  """Finite-duration horizontal external shove applied to base_link (strictly OOD)."""

  start_s: float      # onset time within the segment (s)
  duration_s: float   # pulse duration (s), e.g. 0.15 s
  force_n: float      # horizontal force magnitude (N)
  angle_deg: float    # world/body azimuth in [0, 360) deg (0=+X fwd, 90=+Y left)


@dataclass
class SwitchJolt:
  """Quantitative switch smoothness metrics measured across a handoff window."""

  peak_leg_step_deg: float = 0.0   # max single-tick (20 ms) commanded leg target jump (deg)
  peak_torque_step_nm: float = 0.0 # max single-tick leg PD torque jump (N*m)
  peak_ang_acc_rads2: float = 0.0  # peak base angular acceleration spike ||dw/dt|| (rad/s^2)
  height_dip_cm: float = 0.0       # transient downward base height dip below pre-switch z (cm)
  max_roll_deg: float = 0.0        # peak roll angle during the handoff window (deg)


@dataclass
class SegmentStats:
  """Aggregated physical telemetry recorded over one benchmark segment."""

  steps: int = 0
  survived: bool = True
  max_roll_deg: float = 0.0
  max_tilt_deg: float = 0.0
  min_height_m: float = 10.0
  max_height_m: float = 0.0
  final_height_m: float = 0.0
  final_tilt_deg: float = 0.0
  final_roll_deg: float = 0.0
  final_speed_ms: float = 0.0
  final_yaw_rads: float = 0.0
  final_braked: bool = True
  travel_fwd_m: float = 0.0
  height_mae_m: float = 0.0
  speed_mae_ms: float = 0.0
  yaw_mae_rads: float = 0.0
  brake_switches: int = 0
  completion_time_s: float | None = None
  jolt: SwitchJolt = field(default_factory=SwitchJolt)


##
# BenchPlant: P2Plant with paired DR, shared per-tick sensor noise, and push pulses
##

class BenchPlant(P2Plant):
  """Headless P2Plant feeding identical noisy proprioception to A0, A1, and B."""

  def __init__(self, visuals: bool = False) -> None:
    super().__init__(visuals=visuals)
    m = self.model
    self._tyre_geom_ids = np.array(
      [m.geom(f"{leg}_wheel_collision").id for leg in LEGS], dtype=int
    )
    self._leg_dofs = np.array([m.joint(n).dofadr[0] for n in LEG_JOINTS], dtype=int)
    self._body_dofs = np.array([m.joint(n).dofadr[0] for n in BODY_JOINTS], dtype=int)
    self._wheel_dofs = np.array([m.joint(n).dofadr[0] for n in WHEEL_JOINTS], dtype=int)
    self._nom_tyre_friction = m.geom_friction[self._tyre_geom_ids, 0].copy()
    self._nom_dof_friction = m.dof_frictionloss.copy()

    self._noise = SensorNoiseState.zero()
    self._noise_enabled = False
    self._tick_proprio: np.ndarray | None = None

    # Last applied torque & target snapshots for exact switch-jolt computation.
    self.first_substep_leg_tau = np.zeros(len(LEG_JOINTS), dtype=np.float32)

  def apply_dr(self, rng: np.random.Generator, enable_dr: bool) -> None:
    """Apply (or clear) shared p2/noise_cfg.py episode physics DR and sensor biases."""
    m = self.model
    self._noise_enabled = bool(enable_dr)
    self._tick_proprio = None
    if not enable_dr:
      m.geom_friction[self._tyre_geom_ids, 0] = self._nom_tyre_friction
      m.dof_frictionloss[:] = self._nom_dof_friction
      self._noise = SensorNoiseState.zero()
      return

    m.geom_friction[self._tyre_geom_ids, 0] = float(rng.uniform(*TYRE_FRICTION_RANGE))
    m.dof_frictionloss[self._leg_dofs] = rng.uniform(
      *LEG_JOINT_FRICTION_RANGE, size=len(self._leg_dofs)
    )
    m.dof_frictionloss[self._body_dofs] = rng.uniform(
      *BODY_JOINT_FRICTION_RANGE, size=len(self._body_dofs)
    )
    m.dof_frictionloss[self._wheel_dofs] = rng.uniform(
      *WHEEL_JOINT_FRICTION_RANGE, size=len(self._wheel_dofs)
    )
    self._noise = SensorNoiseState.sample(rng)

  def refresh_tick_proprio(self, obs_rng: np.random.Generator) -> np.ndarray:
    """Sample one noisy 50D proprioception vector shared by whichever controller steps next."""
    clean = super().read_proprio()
    if not self._noise_enabled:
      self._tick_proprio = clean
      return clean

    out = clean.copy()
    out[0:9] += self._noise.gyro_bias + obs_rng.normal(0.0, 0.05, size=9).astype(np.float32)
    out[9:18] += self._noise.grav_bias + obs_rng.normal(0.0, 0.02, size=9).astype(np.float32)
    out[18:30] += self._noise.leg_enc_bias + obs_rng.uniform(-0.01, 0.01, size=12).astype(np.float32)
    out[30:42] += obs_rng.uniform(-1.5, 1.5, size=12).astype(np.float32)
    out[42:46] += obs_rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
    out[46:48] += self._noise.fold_enc_bias + obs_rng.uniform(-0.01, 0.01, size=2).astype(np.float32)
    out[48:50] += obs_rng.uniform(-0.5, 0.5, size=2).astype(np.float32)
    self._tick_proprio = out
    return out

  def read_proprio(self) -> np.ndarray:
    """Return cached per-tick noisy proprioception (identical across A0, A1, and B)."""
    if self._tick_proprio is not None:
      return self._tick_proprio
    return super().read_proprio()

  def set_push_force(self, fx: float, fy: float) -> None:
    """Apply world-frame horizontal external force (N) on base_link."""
    self.data.xfrc_applied[self._base_body_id, 0] = fx
    self.data.xfrc_applied[self._base_body_id, 1] = fy

  def clear_push_force(self) -> None:
    self.data.xfrc_applied[self._base_body_id, :] = 0.0

  def step_50hz_logged(self, ctrl: JointControl) -> None:
    """Step 10 x 500 Hz substeps while logging the first-substep leg PD torque."""
    for sub in range(DECIMATION):
      self.apply_pd(ctrl)
      if sub == 0:
        self.first_substep_leg_tau = self.data.ctrl[self._leg_act].astype(np.float32, copy=True)
      mujoco.mj_step(self.model, self.data)


##
# Unified BenchRunner: executes paired trials for A0, A1, and Method B
##

class BenchRunner:
  """Single-process paired runner holding one BenchPlant + A0 + A1 + Student B."""

  def __init__(
    self,
    student_ckpt: Path | str | None = None,
    device: str = "cpu",
    visuals: bool = False,
  ):
    self.plant = BenchPlant(visuals=visuals)
    self.experts = ExpertBank(checkpoints=DEFAULT_CHECKPOINTS, device=device)
    self.a0 = A0StateMachine(plant=self.plant, experts=self.experts)
    self.a1 = A1StateMachine(plant=self.plant, experts=self.experts)
    ckpt = Path(student_ckpt) if student_ckpt is not None else find_default_student_checkpoint()
    self.student = StudentController(plant=self.plant, ckpt_path=ckpt, device=device)
    self.student_ckpt = ckpt

    # Load kneel reference pose table for exact settled upright spawns.
    ref = np.load(DEFAULT_KNEEL_REFERENCE)
    self._ref_step = float(ref["step"])
    self._ref_height = ref["root_height"].astype(np.float64)
    self._ref_quat = ref["root_quat"].astype(np.float64)
    self._ref_qpos = ref["state_joint_pos"].astype(np.float64)
    self._ref_q_adr = np.array(
      [self.plant.model.joint(str(n)).qposadr[0] for n in ref["state_joint_names"]], dtype=int
    )

    self._active_method: str = "a1"
    self._obs_rng = np.random.default_rng(0)
    self._prev_leg_target = self.plant.leg_pos.copy()
    self._prev_leg_tau = np.zeros(len(LEG_JOINTS), dtype=np.float32)
    self._prev_ang_vel = np.zeros(3, dtype=np.float64)
    self._prev_braked = True

  def _controller(self, method: str):
    if method == "a0":
      return self.a0
    if method == "a1":
      return self.a1
    if method == "b":
      return self.student
    raise ValueError(f"Unknown method '{method}'; expected 'a0', 'a1', or 'b'.")

  def reset_trial(
    self,
    method: str,
    scenario: str,
    seed: int,
    enable_dr: bool = True,
    yaw: float = 0.0,
  ) -> None:
    """Reset plant and selected controller with paired DR seed to exact starting pose."""
    self._active_method = method
    dr_rng = np.random.default_rng(seed * 1009 + 17)
    self._obs_rng = np.random.default_rng(seed * 1009 + 53)

    self.plant.apply_dr(dr_rng, enable_dr=enable_dr)
    self.plant.clear_push_force()

    if scenario in ("prone", "stand", "drive"):
      pose = "prone" if scenario == "prone" else "stand"
      self.plant._tick_proprio = None
      if method in ("a0", "a1"):
        fsm = self._controller(method)
        fsm.reset(pose=pose)
        self.plant.refresh_tick_proprio(self._obs_rng)
        if scenario == "drive":
          fsm._switch_to(ExpertId.E2_LOCOMOTION)
        fsm.buffers.pack_all(self.plant.read_proprio(), fsm.all_commands())
      else:
        self.plant.reset(pose=pose)
        self.plant.refresh_tick_proprio(self._obs_rng)
        self.student.sync_from_plant(target_posture=0.0)

    elif scenario == "kneel":
      row = len(self._ref_height) - 1
      cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
      qz = np.array([cy, 0.0, 0.0, sy], dtype=np.float64)
      quat = np.zeros(4, dtype=np.float64)
      mujoco.mju_mulQuat(quat, qz, self._ref_quat[row])

      d = self.plant.data
      mujoco.mj_resetData(self.plant.model, d)
      d.qpos[self._ref_q_adr] = self._ref_qpos[row]
      d.qpos[0:3] = [0.0, 0.0, self._ref_height[row] + 0.003]
      d.qpos[3:7] = quat
      mujoco.mj_forward(self.plant.model, d)
      self.plant.set_brakes(True)
      mujoco.mj_forward(self.plant.model, d)

      # Settle upright contact identically for all 3 methods using clean A1 hold (10 ticks).
      self._sync_fsm_kneel(self.a1, row)
      saved_noise = self.plant._noise_enabled
      self.plant._noise_enabled = False
      self.plant._tick_proprio = None
      for _ in range(10):
        c_settle = self.a1.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
        self.plant.step_50hz(c_settle)
      self.plant._noise_enabled = saved_noise
      self.plant.refresh_tick_proprio(self._obs_rng)

      if method == "a0":
        self._sync_fsm_kneel(self.a0, row)
      elif method == "a1":
        self._sync_fsm_kneel(self.a1, row)
      else:
        self.student.sync_from_plant(target_posture=1.0)
    else:
      raise ValueError(f"Unsupported benchmark reset scenario '{scenario}'.")

    # Initialize inter-segment jolt continuity trackers from current resting state.
    self._prev_leg_target = self.plant.leg_pos.copy()
    self._prev_leg_tau = self.plant.data.ctrl[self.plant._leg_act].astype(np.float32, copy=True)
    self._prev_ang_vel = self.plant.data.qvel[3:6].copy()
    self._prev_braked = bool(self.plant.braked)

  def _sync_fsm_kneel(self, fsm: A0StateMachine, row: int) -> None:
    fsm.standby_ctrl = self.plant.hold_current_control()
    fsm.buffers.reset(self.plant)
    fsm.posture = PostureMode.KNEEL_STAND
    fsm.active_expert = ExpertId.E3_FOUR_TO_STAND
    fsm.phase = float(row * self._ref_step)
    fsm.transform_braked = True
    fsm.transform_timer = 0.0
    fsm.e1_h_target = STAND_HEIGHT
    fsm.e1_h_ref = STAND_HEIGHT
    fsm.e2_h_target = STAND_HEIGHT
    fsm.e2_h_ref = STAND_HEIGHT
    fsm.e2_v_target = 0.0
    fsm.e2_v_ref = 0.0
    fsm.e2_w_target = 0.0
    fsm.e2_w_ref = 0.0
    if isinstance(fsm, A1StateMachine):
      fsm.pending_goal = GoalRequest.NONE
      fsm.guard_dwell = 0.0
      fsm.guard_status = "READY"
      fsm.kneel_v_ref = 0.0
    fsm.buffers.pack_all(self.plant.read_proprio(), fsm.all_commands())

  def _heading_xy(self) -> tuple[float, float]:
    """Gimbal-free horizontal forward unit vector (works flat and at 100 deg kneel)."""
    rot = self.plant.data.xmat[self.plant._base_body_id].reshape(3, 3)
    y_axis = rot[:2, 1]
    norm = math.hypot(float(y_axis[0]), float(y_axis[1]))
    return float(y_axis[1]) / max(norm, 1e-6), -float(y_axis[0]) / max(norm, 1e-6)

  def run_segment(
    self,
    dur_s: float,
    cmd: UserCommand,
    allow_kneel_tilt: bool = False,
    push: PushPulse | None = None,
    jolt_window_s: float = 0.50,
    track_height_after_s: float = 0.80,
    track_vel_after_s: float = 0.60,
    done_predicate=None,
    trace_out: list[dict[str, float]] | None = None,
  ) -> SegmentStats:
    """Step active controller for dur_s with optional OOD push & switch-jolt logging."""
    ctrl_obj = self._controller(self._active_method)
    steps = int(round(dur_s / POLICY_DT))
    jolt_steps = int(round(jolt_window_s / POLICY_DT))
    h_start = int(round(track_height_after_s / POLICY_DT))
    v_start = int(round(track_vel_after_s / POLICY_DT))

    pre_z = self.plant.base_height
    stats = SegmentStats()
    jolt = SwitchJolt()

    h_err_sum, h_err_n = 0.0, 0
    v_err_sum, w_err_sum, v_err_n = 0.0, 0.0, 0

    # Pre-resolve push vector in robot's current horizontal heading frame at pulse onset.
    push_start_tick = int(round(push.start_s / POLICY_DT)) if push is not None else -1
    push_end_tick = (
      push_start_tick + max(1, int(round(push.duration_s / POLICY_DT)))
      if push is not None
      else -1
    )
    push_fx, push_fy = 0.0, 0.0

    for i in range(steps):
      step_cmd = (
        cmd
        if i == 0
        else UserCommand(
          target_height=cmd.target_height,
          forward_vel=cmd.forward_vel,
          yaw_rate=cmd.yaw_rate,
        )
      )

      # Apply external push pulse in the robot's heading frame at onset.
      if push is not None:
        if i == push_start_tick:
          cos_h, sin_h = self._heading_xy()
          ang = math.radians(push.angle_deg)
          # Rotate body-heading vector (cos_h, sin_h) by angle_deg CCW.
          ca, sa = math.cos(ang), math.sin(ang)
          dx = cos_h * ca - sin_h * sa
          dy = sin_h * ca + cos_h * sa
          push_fx, push_fy = push.force_n * dx, push.force_n * dy
          self.plant.set_push_force(push_fx, push_fy)
        elif i == push_end_tick:
          self.plant.clear_push_force()

      # Refresh noisy proprioception identically for A0 / A1 / B, then compute control.
      self.plant.refresh_tick_proprio(self._obs_rng)
      ctrl = ctrl_obj.step(step_cmd, dt=POLICY_DT)
      self.plant.step_50hz_logged(ctrl)

      # Compute single-tick control & body jolt quantities.
      leg_step_deg = float(math.degrees(float(np.max(np.abs(ctrl.leg_pos - self._prev_leg_target)))))
      tau_step_nm = float(np.max(np.abs(self.plant.first_substep_leg_tau - self._prev_leg_tau)))
      ang_vel = self.plant.data.qvel[3:6].copy()
      ang_acc = float(np.linalg.norm(ang_vel - self._prev_ang_vel) / POLICY_DT)

      if bool(self.plant.braked) != self._prev_braked:
        stats.brake_switches += 1

      z = self.plant.base_height
      tilt = self.plant.tilt_deg
      roll = abs(self.plant.roll_deg)
      spd = self.plant.forward_speed
      yaw_r = self.plant.yaw_rate_meas

      if i < jolt_steps:
        jolt.peak_leg_step_deg = max(jolt.peak_leg_step_deg, leg_step_deg)
        jolt.peak_torque_step_nm = max(jolt.peak_torque_step_nm, tau_step_nm)
        jolt.peak_ang_acc_rads2 = max(jolt.peak_ang_acc_rads2, ang_acc)
        jolt.height_dip_cm = max(jolt.height_dip_cm, max(0.0, (pre_z - z) * 100.0))
        jolt.max_roll_deg = max(jolt.max_roll_deg, roll)

      stats.steps += 1
      stats.max_roll_deg = max(stats.max_roll_deg, roll)
      stats.max_tilt_deg = max(stats.max_tilt_deg, tilt)
      stats.min_height_m = min(stats.min_height_m, z)
      stats.max_height_m = max(stats.max_height_m, z)
      stats.travel_fwd_m += spd * POLICY_DT

      if i >= h_start:
        h_err_sum += abs(z - cmd.target_height)
        h_err_n += 1
      if i >= v_start:
        v_err_sum += abs(spd - cmd.forward_vel)
        w_err_sum += abs(yaw_r - cmd.yaw_rate)
        v_err_n += 1

      if stats.completion_time_s is None and done_predicate is not None and done_predicate(self.plant):
        stats.completion_time_s = (i + 1) * POLICY_DT

      if trace_out is not None:
        trace_out.append({
          "t": float(self.plant.data.time),
          "z": z,
          "v": spd,
          "tilt": tilt,
          "roll": self.plant.roll_deg,
          "braked": 1.0 if self.plant.braked else 0.0,
          "leg_step_deg": leg_step_deg,
          "tau_step_nm": tau_step_nm,
          "ang_acc": ang_acc,
        })

      self._prev_leg_target = ctrl.leg_pos.copy()
      self._prev_leg_tau = self.plant.first_substep_leg_tau.copy()
      self._prev_ang_vel = ang_vel
      self._prev_braked = bool(self.plant.braked)

      # Check catastrophic crash / instability.
      if (
        np.isnan(self.plant.data.qpos).any()
        or np.isnan(self.plant.data.qvel).any()
        or roll > 30.0
        or z < 0.10
        or (not allow_kneel_tilt and tilt > 35.0)
        or (allow_kneel_tilt and tilt > 135.0)
      ):
        stats.survived = False
        break

    self.plant.clear_push_force()
    stats.final_height_m = self.plant.base_height
    stats.final_tilt_deg = self.plant.tilt_deg
    stats.final_roll_deg = abs(self.plant.roll_deg)
    stats.final_speed_ms = self.plant.forward_speed
    stats.final_yaw_rads = self.plant.yaw_rate_meas
    stats.final_braked = bool(self.plant.braked)
    stats.height_mae_m = h_err_sum / max(h_err_n, 1)
    stats.speed_mae_ms = v_err_sum / max(v_err_n, 1)
    stats.yaw_mae_rads = w_err_sum / max(v_err_n, 1)
    stats.jolt = jolt
    return stats
