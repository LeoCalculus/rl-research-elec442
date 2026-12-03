"""A0 state machine: pure command-driven switching across the 4 P2 experts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from p2_rl.expert4_stand_to_four.env_cfg import REVERSE_PLAYBACK_SPEED
from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT

from .experts import ActorBuffers, ExpertBank, ExpertId, KneelReferenceTable
from .p2_plant import JointControl, POLICY_DT

if TYPE_CHECKING:
  from .p2_plant import P2Plant


##
# Command ramp rates matching Expert 1 (HeightCommand) and Expert 2 (LocomotionCommand)
##

E1_HEIGHT_RANGE = (PRONE_HEIGHT, STAND_HEIGHT)
E1_HEIGHT_RAMP = 0.15 # m/s (~1.8 s prone -> stand)

E2_HEIGHT_RANGE = (0.25, STAND_HEIGHT)
E2_HEIGHT_RAMP = 0.15 # m/s
E2_VEL_RANGE = (-1.0, 1.0)
E2_LIN_ACCEL = 1.0    # m/s^2 accelerating away from 0
E2_LIN_DECEL = 2.5    # m/s^2 braking / reversing
E2_YAW_RANGE = (-1.5, 1.5)
E2_ANG_ACCEL = 1.5    # rad/s^2 starting a turn
E2_ANG_DECEL = 3.0    # rad/s^2 stopping a turn

# Transform trajectory playback & brake timing matching TransformCommandCfg
E3_PLAYBACK_SPEED = 1.0
E4_PLAYBACK_SPEED = REVERSE_PLAYBACK_SPEED
READY_TIME = 0.3
SETTLE_TIME = 0.5
BRAKE_TOLERANCE = 0.025
BRAKE_TIMEOUT = 2.0
PHASE_EPS = 1e-4


##
# Posture mode and user input command structure
##

class PostureMode(Enum):
  """Coarse robot posture retained when no new user input arrives."""

  FOUR_FEET = "four_feet"
  KNEEL_STAND = "kneel_stand"


@dataclass
class UserCommand:
  """High-level operator command sent to the A0 state machine every 50 Hz tick.

  Key mapping (matching statemachine/README.md):
    - Up / Down    : target_height + height_input -> Expert 1 (when stationary)
    - W / A / S / D: forward_vel / yaw_rate       -> Expert 2
    - P            : stop_input (v=0, w=0)        -> Expert 2 (symmetric stop)
    - V            : request_kneel                -> Expert 3 (four-feet -> kneel)
    - H            : request_four_feet            -> Expert 4 (kneel -> four-feet)
  """

  target_height: float = PRONE_HEIGHT # desired base height in [0.185, 0.450] m
  forward_vel: float = 0.0            # desired forward speed in [-1.0, 1.0] m/s
  yaw_rate: float = 0.0               # desired yaw rate in [-1.5, 1.5] rad/s
  height_input: bool = False          # one-shot flag: Up / Down pressed
  stop_input: bool = False            # one-shot flag: P (stop) pressed
  request_kneel: bool = False         # one-shot flag: V pressed -> Expert 3
  request_four_feet: bool = False     # one-shot flag: H pressed -> Expert 4


##
# 1D rate-limited ramp helper (mirrors _RampChannel in expert2_locomotion/commands.py)
##

def _clamp(val: float, low: float, high: float) -> float:
  return max(low, min(high, val))


def _step_ramp(
  ref: float,
  goal: float,
  dt: float,
  rate_up: float,
  rate_down: float,
  fast_braking: bool = False,
) -> float:
  if fast_braking:
    braking = abs(goal) < abs(ref) or (goal * ref < 0.0)
    max_step = (rate_down if braking else rate_up) * dt
    delta = _clamp(goal - ref, -max_step, max_step)
  else:
    delta = _clamp(goal - ref, -rate_down * dt, rate_up * dt)
  return ref + delta


##
# A0 state machine: switches immediately on user command (zero observation guards)
##

class A0StateMachine:
  """Command-only (A0) expert switcher for P2 (matching statemachine/README.md).

  Switching rules (intentionally no observation guards; A1 adds guards later):
    - V pressed                                      -> E3_FOUR_TO_STAND
    - H pressed                                      -> E4_STAND_TO_FOUR
    - W/A/S/D active (v != 0 or w != 0) or P pressed -> E2_LOCOMOTION
    - Up/Down pressed alone (v == 0 and w == 0)      -> E1_PRONE_STAND
    - No new input                                   -> stay on current expert
  """

  def __init__(
    self,
    plant: P2Plant,
    experts: ExpertBank | None = None,
    kneel_ref: KneelReferenceTable | None = None,
  ):
    self.plant = plant
    self.kneel_ref = kneel_ref or (experts.kneel_ref if experts else KneelReferenceTable())
    self.experts = experts or ExpertBank(checkpoints=None, kneel_ref=self.kneel_ref)
    self.buffers = ActorBuffers()

    # Active FSM state and standby PD target used when an expert slot has no .pt loaded.
    self.posture: PostureMode = PostureMode.FOUR_FEET
    self.active_expert: ExpertId = ExpertId.E1_PRONE_STAND
    self.standby_ctrl: JointControl = plant.hold_current_control()

    # Expert 1 command state: [h_ref, h*]
    self.e1_h_target: float = PRONE_HEIGHT
    self.e1_h_ref: float = PRONE_HEIGHT

    # Expert 2 command state: [h_ref, h*, v_ref, v*, w_ref, w*]
    self.e2_h_target: float = STAND_HEIGHT
    self.e2_h_ref: float = STAND_HEIGHT
    self.e2_v_target: float = 0.0
    self.e2_v_ref: float = 0.0
    self.e2_w_target: float = 0.0
    self.e2_w_ref: float = 0.0

    # Expert 3 / Expert 4 command state: [phase / duration, target_form, braked]
    self.phase: float = 0.0
    self.transform_braked: bool = True
    self.transform_timer: float = 0.0

    self.reset(pose="prone")

  ##
  # Reset and command packing
  ##

  def reset(self, pose: str = "prone") -> JointControl:
    """Reset plant, all 4 actor buffers, and A0 command channels."""
    self.standby_ctrl = self.plant.reset(pose=pose)
    self.buffers.reset(self.plant)

    init_h = PRONE_HEIGHT if pose == "prone" else STAND_HEIGHT
    self.posture = PostureMode.FOUR_FEET
    self.active_expert = ExpertId.E1_PRONE_STAND

    self.e1_h_target = init_h
    self.e1_h_ref = init_h

    e2_h = _clamp(init_h, *E2_HEIGHT_RANGE)
    self.e2_h_target = e2_h
    self.e2_h_ref = e2_h
    self.e2_v_target = 0.0
    self.e2_v_ref = 0.0
    self.e2_w_target = 0.0
    self.e2_w_ref = 0.0

    self.phase = 0.0
    self.transform_braked = True
    self.transform_timer = 0.0

    # Populate all 4 actor buffers immediately so obs are valid before the first step.
    self.buffers.pack_all(self.plant.read_proprio(), self.all_commands())
    return self.standby_ctrl

  def all_commands(self) -> dict[ExpertId, np.ndarray]:
    """Return the exact command vectors expected by each of the 4 experts."""
    dur = self.kneel_ref.duration
    phase_norm = _clamp(self.phase / dur, 0.0, 1.0)
    brk = 1.0 if self.transform_braked else 0.0
    return {
      ExpertId.E1_PRONE_STAND: np.array(
        [self.e1_h_ref, self.e1_h_target], dtype=np.float32
      ),
      ExpertId.E2_LOCOMOTION: np.array(
        [
          self.e2_h_ref,
          self.e2_h_target,
          self.e2_v_ref,
          self.e2_v_target,
          self.e2_w_ref,
          self.e2_w_target,
        ],
        dtype=np.float32,
      ),
      ExpertId.E3_FOUR_TO_STAND: np.array([phase_norm, 1.0, brk], dtype=np.float32),
      ExpertId.E4_STAND_TO_FOUR: np.array([phase_norm, 0.0, brk], dtype=np.float32),
    }

  ##
  # Pure command-driven expert switching (A0)
  ##

  def _switch_to(self, new_id: ExpertId) -> None:
    old_id = self.active_expert
    if new_id == old_id:
      return

    self.buffers.sync_on_switch(old_id, new_id, self.plant)
    self.active_expert = new_id

    # Anchor newly activated ramp/phase channels to avoid artificial command discontinuities.
    if new_id == ExpertId.E1_PRONE_STAND:
      self.e1_h_ref = _clamp(self.plant.base_height, *E1_HEIGHT_RANGE)
    elif new_id == ExpertId.E2_LOCOMOTION:
      self.e2_h_ref = _clamp(self.plant.base_height, *E2_HEIGHT_RANGE)
      self.e2_v_ref = 0.0
      self.e2_w_ref = 0.0
    elif new_id == ExpertId.E3_FOUR_TO_STAND:
      self.phase = 0.0
      self.transform_braked = True
      self.transform_timer = 0.0
    elif new_id == ExpertId.E4_STAND_TO_FOUR:
      self.phase = self.kneel_ref.duration
      self.transform_braked = True
      self.transform_timer = 0.0

  def _decide_expert_a0(self, user_cmd: UserCommand) -> None:
    """Apply A0 command-only transition rules without inspecting robot observations."""
    if user_cmd.request_kneel:
      self.posture = PostureMode.KNEEL_STAND
      self._switch_to(ExpertId.E3_FOUR_TO_STAND)
      return

    if user_cmd.request_four_feet:
      self.posture = PostureMode.FOUR_FEET
      self._switch_to(ExpertId.E4_STAND_TO_FOUR)
      return

    has_drive = (
      abs(user_cmd.forward_vel) > 1e-4
      or abs(user_cmd.yaw_rate) > 1e-4
      or user_cmd.stop_input
    )
    if has_drive:
      self.posture = PostureMode.FOUR_FEET
      self._switch_to(ExpertId.E2_LOCOMOTION)
    elif user_cmd.height_input:
      self.posture = PostureMode.FOUR_FEET
      self._switch_to(ExpertId.E1_PRONE_STAND)

  def _update_command_channels(self, user_cmd: UserCommand, dt: float) -> None:
    """Advance E1/E2 ramps and E3/E4 phase clock by one 50 Hz tick."""
    # Expert 1 height ramp (0.15 m/s across [0.185, 0.450] m).
    self.e1_h_target = _clamp(user_cmd.target_height, *E1_HEIGHT_RANGE)
    self.e1_h_ref = _step_ramp(
      self.e1_h_ref, self.e1_h_target, dt, E1_HEIGHT_RAMP, E1_HEIGHT_RAMP
    )

    # Expert 2 height, linear velocity, and yaw-rate ramps.
    self.e2_h_target = _clamp(user_cmd.target_height, *E2_HEIGHT_RANGE)
    self.e2_v_target = _clamp(user_cmd.forward_vel, *E2_VEL_RANGE)
    self.e2_w_target = _clamp(user_cmd.yaw_rate, *E2_YAW_RANGE)
    self.e2_h_ref = _step_ramp(
      self.e2_h_ref, self.e2_h_target, dt, E2_HEIGHT_RAMP, E2_HEIGHT_RAMP
    )
    self.e2_v_ref = _step_ramp(
      self.e2_v_ref, self.e2_v_target, dt, E2_LIN_ACCEL, E2_LIN_DECEL, fast_braking=True
    )
    self.e2_w_ref = _step_ramp(
      self.e2_w_ref, self.e2_w_target, dt, E2_ANG_ACCEL, E2_ANG_DECEL, fast_braking=True
    )

    # Expert 3 (forward) / Expert 4 (reverse) phase & brake state machine.
    if self.active_expert in (ExpertId.E3_FOUR_TO_STAND, ExpertId.E4_STAND_TO_FOUR):
      is_forward = self.active_expert == ExpertId.E3_FOUR_TO_STAND
      dur = self.kneel_ref.duration
      at_start = (self.phase <= PHASE_EPS) if is_forward else (self.phase >= dur - PHASE_EPS)
      at_goal = (self.phase >= dur - PHASE_EPS) if is_forward else (self.phase <= PHASE_EPS)

      if self.transform_braked and at_start:
        # Dwell braked for ready_time, then release RH-17 mechanical brakes to move.
        self.transform_timer += dt
        if self.transform_timer >= READY_TIME:
          self.transform_braked = False
          self.transform_timer = 0.0
      elif not self.transform_braked:
        # Advance phase toward goal end.
        speed = E3_PLAYBACK_SPEED if is_forward else -E4_PLAYBACK_SPEED
        self.phase = _clamp(self.phase + speed * dt, 0.0, dur)
        at_goal = (self.phase >= dur - PHASE_EPS) if is_forward else (self.phase <= PHASE_EPS)
        if at_goal:
          self.transform_timer += dt
          fold_err = np.abs(self.plant.fold_pos - self.kneel_ref.actual_fold_at(self.phase))
          in_shape = bool(np.all(fold_err < BRAKE_TOLERANCE))
          settled = self.transform_timer >= SETTLE_TIME
          timed_out = self.transform_timer >= SETTLE_TIME + BRAKE_TIMEOUT
          if (settled and in_shape) or timed_out:
            self.transform_braked = True
            self.transform_timer = 0.0

  ##
  # Main 50 Hz tick: update FSM -> pack all 4 actor buffers -> infer active expert
  ##

  def step(self, user_cmd: UserCommand, dt: float = POLICY_DT) -> JointControl:
    """Run one 50 Hz state-machine decision and return 500 Hz PD JointControl targets."""
    self._decide_expert_a0(user_cmd)
    self._update_command_channels(user_cmd, dt)

    # Read 50D sensors once and populate all 4 expert actor input buffers.
    proprio = self.plant.read_proprio()
    self.buffers.pack_all(proprio, self.all_commands())

    # Query active expert (or PD-only standby if no .pt checkpoint is loaded).
    return self.experts.compute_control(
      active=self.active_expert,
      buffers=self.buffers,
      plant=self.plant,
      standby_ctrl=self.standby_ctrl,
      phase=self.phase,
      braked=self.transform_braked,
    )
