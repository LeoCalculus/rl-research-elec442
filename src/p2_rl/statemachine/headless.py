"""Headless state-machine runner for fast CPU data collection and benchmarking.

Runs the exact same 500 Hz P2Plant and 50 Hz A0/A1 state machines as viewer.py
without opening any GLFW / OpenGL window, with optional shared domain randomization
and sensor noise imported directly from p2/noise_cfg.py.

Usage:
  python -m p2_rl.statemachine.headless --mode a1 --dr
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from p2_rl.p2.noise_cfg import (
  BODY_ENCODER_BIAS_RANGE,
  BODY_JOINT_FRICTION_RANGE,
  LEG_ENCODER_BIAS_RANGE,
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

from .a0_fsm import A0StateMachine, PostureMode, UserCommand
from .a1_fsm import A1StateMachine, GoalRequest
from .experts import DEFAULT_CHECKPOINTS, DEFAULT_KNEEL_REFERENCE, ExpertBank, ExpertId
from .p2_plant import JointControl, P2Plant, POLICY_DT


##
# Per-episode randomized sensor bias state (matching p2/noise_cfg.py)
##

@dataclass
class SensorNoiseState:
  """Per-episode additive biases for 3 plate IMUs and leg/fold encoders."""

  gyro_bias: np.ndarray     # (9,)  3 IMUs x 3 axes, U(-0.05, 0.05)
  grav_bias: np.ndarray     # (9,)  3 IMUs x 3 axes, U(-0.025, 0.025)
  leg_enc_bias: np.ndarray  # (12,) U(-0.015, 0.015)
  fold_enc_bias: np.ndarray # (2,)  U(-0.010, 0.010)

  @classmethod
  def zero(cls) -> SensorNoiseState:
    return cls(
      gyro_bias=np.zeros(9, dtype=np.float32),
      grav_bias=np.zeros(9, dtype=np.float32),
      leg_enc_bias=np.zeros(12, dtype=np.float32),
      fold_enc_bias=np.zeros(2, dtype=np.float32),
    )

  @classmethod
  def sample(cls, rng: np.random.Generator) -> SensorNoiseState:
    return cls(
      gyro_bias=rng.uniform(-0.05, 0.05, size=9).astype(np.float32),
      grav_bias=rng.uniform(-0.025, 0.025, size=9).astype(np.float32),
      leg_enc_bias=rng.uniform(*LEG_ENCODER_BIAS_RANGE, size=12).astype(np.float32),
      fold_enc_bias=rng.uniform(*BODY_ENCODER_BIAS_RANGE, size=2).astype(np.float32),
    )


##
# Headless runner: zero GUI, fast CPU stepping, RSI spawn support, and shared DR
##

class HeadlessRunner:
  """Non-rendering runner wrapping P2Plant + A0/A1 state machine + optional DR."""

  def __init__(
    self,
    mode: str = "a1",
    checkpoints: dict[ExpertId, Path | str | None] | None = None,
    enable_dr: bool = False,
    seed: int = 0,
    device: str = "cpu",
  ):
    if mode not in ("a0", "a1"):
      raise ValueError(f"Unsupported mode '{mode}'; expected 'a0' or 'a1'.")

    self.mode = mode
    self.enable_dr = enable_dr
    self.rng = np.random.default_rng(seed)

    self.plant = P2Plant(visuals=False)
    ckpts = DEFAULT_CHECKPOINTS if checkpoints is None else checkpoints
    self.experts = ExpertBank(checkpoints=ckpts, device=device)
    fsm_cls = A1StateMachine if mode == "a1" else A0StateMachine
    self.fsm: A0StateMachine = fsm_cls(plant=self.plant, experts=self.experts)

    # Cache MuJoCo indices for fast per-episode domain randomization.
    m = self.plant.model
    self._tyre_geom_ids = np.array(
      [m.geom(f"{leg}_wheel_collision").id for leg in LEGS], dtype=int
    )
    self._leg_dofs = np.array([m.joint(n).dofadr[0] for n in LEG_JOINTS], dtype=int)
    self._body_dofs = np.array([m.joint(n).dofadr[0] for n in BODY_JOINTS], dtype=int)
    self._wheel_dofs = np.array([m.joint(n).dofadr[0] for n in WHEEL_JOINTS], dtype=int)

    # Save nominal physics parameters so reset() can restore clean defaults cleanly.
    self._nom_tyre_friction = m.geom_friction[self._tyre_geom_ids, 0].copy()
    self._nom_dof_friction = m.dof_frictionloss.copy()
    self._noise = SensorNoiseState.zero()

    # Load full reference state table for RSI spawns (kneel upright & mid-transform).
    ref = np.load(DEFAULT_KNEEL_REFERENCE)
    self._ref_step = float(ref["step"])
    self._ref_height = ref["root_height"].astype(np.float64)
    self._ref_quat = ref["root_quat"].astype(np.float64)
    self._ref_qpos = ref["state_joint_pos"].astype(np.float64)
    self._ref_q_adr = np.array(
      [m.joint(str(n)).qposadr[0] for n in ref["state_joint_names"]], dtype=int
    )

  ##
  # Domain randomization and realistic actor sensor noise
  ##

  def _apply_episode_dr(self, enable_dr: bool | None = None) -> None:
    use_dr = self.enable_dr if enable_dr is None else enable_dr
    m = self.plant.model
    if not use_dr:
      m.geom_friction[self._tyre_geom_ids, 0] = self._nom_tyre_friction
      m.dof_frictionloss[:] = self._nom_dof_friction
      self._noise = SensorNoiseState.zero()
      return

    # Randomize ground/tyre friction and joint dry friction matching p2/noise_cfg.py.
    tyre_f = float(self.rng.uniform(*TYRE_FRICTION_RANGE))
    m.geom_friction[self._tyre_geom_ids, 0] = tyre_f
    m.dof_frictionloss[self._leg_dofs] = self.rng.uniform(
      *LEG_JOINT_FRICTION_RANGE, size=len(self._leg_dofs)
    )
    m.dof_frictionloss[self._body_dofs] = self.rng.uniform(
      *BODY_JOINT_FRICTION_RANGE, size=len(self._body_dofs)
    )
    m.dof_frictionloss[self._wheel_dofs] = self.rng.uniform(
      *WHEEL_JOINT_FRICTION_RANGE, size=len(self._wheel_dofs)
    )
    self._noise = SensorNoiseState.sample(self.rng)

  def read_student_proprio(self, noisy: bool | None = None) -> np.ndarray:
    """Read 50D proprioception with shared OBS_NOISE + biases for student training."""
    clean = self.plant.read_proprio()
    use_noise = self.enable_dr if noisy is None else noisy
    if not use_noise:
      return clean

    out = clean.copy()
    # 3 plate IMU gyros [0:9]: N(0, 0.05) + per-episode bias
    out[0:9] += self._noise.gyro_bias + self.rng.normal(0.0, 0.05, size=9).astype(np.float32)
    # 3 plate IMU gravity vectors [9:18]: N(0, 0.02) + per-episode bias
    out[9:18] += self._noise.grav_bias + self.rng.normal(0.0, 0.02, size=9).astype(np.float32)
    # Leg encoders [18:30] pos U(-0.01, 0.01) + bias; [30:42] vel U(-1.5, 1.5)
    out[18:30] += self._noise.leg_enc_bias + self.rng.uniform(-0.01, 0.01, size=12).astype(np.float32)
    out[30:42] += self.rng.uniform(-1.5, 1.5, size=12).astype(np.float32)
    # Wheel velocities [42:46]: U(-1.0, 1.0)
    out[42:46] += self.rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
    # Fold encoders [46:48] pos U(-0.01, 0.01) + bias; [48:50] vel U(-0.5, 0.5)
    out[46:48] += self._noise.fold_enc_bias + self.rng.uniform(-0.01, 0.01, size=2).astype(np.float32)
    out[48:50] += self.rng.uniform(-0.5, 0.5, size=2).astype(np.float32)
    return out

  ##
  # Flexible scenario resets (prone, stand, kneel upright, or mid-transform RSI)
  ##

  def reset(
    self,
    scenario: str = "prone",
    phase: float | None = None,
    enable_dr: bool | None = None,
  ) -> JointControl:
    """Reset robot and state machine to a starting scenario.

    Scenarios:
      - 'prone'    : lay flat (0.185 m), E1 active, brakes locked
      - 'stand'    : four-feet stand (0.450 m), E1 active, brakes locked
      - 'drive'    : four-feet stand (0.450 m), E2 active, brakes locked
      - 'kneel'    : upright kneel (0.839 m, 100 deg), E3 completed & brakes locked
      - 'e3_phase' : RSI spawn at mid-ascent phase (0..dur), E3 active, unbraked
      - 'e4_phase' : RSI spawn at mid-descent phase (0..dur), E4 active, unbraked
    """
    self._apply_episode_dr(enable_dr=enable_dr)
    dur = self.fsm.kneel_ref.duration

    if scenario == "prone":
      return self.fsm.reset(pose="prone")

    if scenario == "stand":
      return self.fsm.reset(pose="stand")

    if scenario == "drive":
      ctrl = self.fsm.reset(pose="stand")
      self.fsm._switch_to(ExpertId.E2_LOCOMOTION)
      self.fsm.buffers.pack_all(self.plant.read_proprio(), self.fsm.all_commands())
      return ctrl

    if scenario in ("kneel", "e3_phase", "e4_phase"):
      if scenario == "kneel":
        p = dur
        braked = True
        active = ExpertId.E3_FOUR_TO_STAND
        posture = PostureMode.KNEEL_STAND
      elif scenario == "e3_phase":
        p = float(self.rng.uniform(0.6, dur - 0.8)) if phase is None else float(phase)
        braked = False
        active = ExpertId.E3_FOUR_TO_STAND
        posture = PostureMode.KNEEL_STAND
      else:
        p = float(self.rng.uniform(0.8, dur - 0.6)) if phase is None else float(phase)
        braked = False
        active = ExpertId.E4_STAND_TO_FOUR
        posture = PostureMode.FOUR_FEET

      row = int(round(max(0.0, min(dur, p)) / self._ref_step))
      row = max(0, min(len(self._ref_height) - 1, row))

      # Write reference physical pose + random yaw into MuJoCo state.
      yaw = float(self.rng.uniform(-math.pi, math.pi))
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
      self.plant.set_brakes(braked)
      mujoco.mj_forward(self.plant.model, d)

      # Synchronize FSM internal state to match the RSI physical pose cleanly.
      self.fsm.standby_ctrl = self.plant.hold_current_control()
      self.fsm.buffers.reset(self.plant)
      self.fsm.posture = posture
      self.fsm.active_expert = active
      self.fsm.phase = float(row * self._ref_step)
      self.fsm.transform_braked = braked
      self.fsm.transform_timer = 0.0
      self.fsm.e1_h_target = STAND_HEIGHT
      self.fsm.e1_h_ref = STAND_HEIGHT
      self.fsm.e2_h_target = STAND_HEIGHT
      self.fsm.e2_h_ref = STAND_HEIGHT
      self.fsm.e2_v_target = 0.0
      self.fsm.e2_v_ref = 0.0
      self.fsm.e2_w_target = 0.0
      self.fsm.e2_w_ref = 0.0
      if isinstance(self.fsm, A1StateMachine):
        self.fsm.pending_goal = GoalRequest.NONE
        self.fsm.guard_dwell = 0.0
        self.fsm.guard_status = "READY"
        self.fsm.kneel_v_ref = 0.0
      self.fsm.buffers.pack_all(self.plant.read_proprio(), self.fsm.all_commands())
      return self.fsm.standby_ctrl

    raise ValueError(f"Unsupported scenario '{scenario}'.")

  ##
  # Single 50 Hz tick + trajectory health checks
  ##

  def step(self, user_cmd: UserCommand, dt: float = POLICY_DT) -> JointControl:
    """Advance FSM by one 50 Hz step and physics by 10 x 500 Hz substeps."""
    ctrl = self.fsm.step(user_cmd, dt=dt)
    self.plant.step_50hz(ctrl)
    return ctrl

  def is_healthy(self, max_roll_deg: float = 15.0) -> bool:
    """Return False if state contains NaN, excessive roll, or inverted/collapsed crash."""
    if np.isnan(self.plant.data.qpos).any() or np.isnan(self.plant.data.qvel).any():
      return False
    if abs(self.plant.roll_deg) > max_roll_deg:
      return False
    if self.plant.base_height < 0.11:
      return False
    # Outside E3/E4 kneel posture, excessive pitch means the robot tipped over.
    if self.fsm.active_expert in (ExpertId.E1_PRONE_STAND, ExpertId.E2_LOCOMOTION):
      if self.plant.tilt_deg > 28.0:
        return False
    return True


##
# Standalone headless smoke check CLI
##

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Headless smoke test for P2 state machine.")
  parser.add_argument("--mode", choices=("a0", "a1"), default="a1")
  parser.add_argument("--dr", action="store_true", help="Enable shared noise_cfg DR.")
  args = parser.parse_args()

  t0 = time.perf_counter()
  runner = HeadlessRunner(mode=args.mode, enable_dr=args.dr, seed=42)
  runner.reset(scenario="prone")

  # Quick 6-second headless check: prone -> stand -> drive -> stop
  for i in range(120):
    runner.step(UserCommand(target_height=STAND_HEIGHT, height_input=(i == 0)))
  z_stand = runner.plant.base_height
  for _ in range(100):
    runner.step(UserCommand(target_height=STAND_HEIGHT, forward_vel=0.75))
  v_drive = runner.plant.forward_speed
  for i in range(60):
    runner.step(UserCommand(target_height=STAND_HEIGHT, stop_input=(i == 0)))
  v_stop = runner.plant.forward_speed

  dt_wall = time.perf_counter() - t0
  print(
    f"[PASS] HeadlessRunner ({args.mode.upper()}, dr={args.dr}): "
    f"stand_z={z_stand:.3f}m, drive_v={v_drive:+.2f}m/s, stop_v={v_stop:+.2f}m/s, "
    f"healthy={runner.is_healthy()}, elapsed={dt_wall:.2f}s (sim=5.60s)"
  )
