"""A1 state machine: guarded expert switcher using onboard sensor feedback."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from p2_rl.p2.p2_constants import STAND_HEIGHT, WHEEL_RADIUS

from .a0_fsm import A0StateMachine, PHASE_EPS, PostureMode, UserCommand, _clamp, _step_ramp
from .experts import ExpertBank, ExpertId, KneelReferenceTable
from .p2_plant import JointControl, M3508_MAX_RAD_S, POLICY_DT

if TYPE_CHECKING:
  from .p2_plant import P2Plant


##
# Upright kneel-stand rolling limits (front M3508 wheels only, low accel to avoid pitch tip)
##

KNEEL_DRIVE_MAX_SPEED = 0.35 # m/s: safe upright rolling speed on front main + aux wheels
KNEEL_DRIVE_ACCEL = 0.35     # m/s^2: smooth pitch-safe ramp for tall 0.84 m upright COM


##
# Queued user goal and fixed readiness guard thresholds (A1 baseline)
##

class GoalRequest(Enum):
  """Pending target mode held by A1 until the robot satisfies safety guards."""

  NONE = "none"
  HEIGHT_E1 = "height_e1"
  DRIVE = "drive"
  KNEEL = "kneel"
  FOUR_FEET = "four_feet"


@dataclass(frozen=True)
class GuardThresholds:
  """Readiness thresholds checked by A1 before handing off between experts."""

  # Standing height floors: E2 is trained across [0.25, 0.45] m; E3 starts at 0.45 m
  drive_height_min: float = 0.26    # m: min height before E1 -> E2 (matches E2's 0.25 m band)
  drive_lift_target: float = 0.28   # m: minimum lift target when pressing W/S/A/D from prone
  kneel_height_min: float = 0.42    # m: min height before E1/E2 -> E3
  landed_height_min: float = 0.38   # m: min height confirming E4 landed on 4 wheels

  # Stability and symmetry margins
  drive_tilt_max_deg: float = 8.0   # deg: max base tilt for four-feet handoffs
  drive_roll_max_deg: float = 5.0   # deg: max base roll for four-feet handoffs
  kneel_tilt_max_deg: float = 6.0   # deg: tighter level check before starting E3
  kneel_roll_max_deg: float = 4.0   # deg: tighter roll check before starting E3
  upright_roll_max_deg: float = 6.0 # deg: max roll before leaving upright E3
  hip_center_max_deg: float = 6.0   # deg: max |q_hip| before E1/E2 -> E3 or E2 -> E1

  # Rest velocity limits before stopping-required handoffs
  stop_speed_max: float = 0.08      # m/s: linear speed threshold for E2 -> E1
  kneel_speed_max: float = 0.06     # m/s: tighter stop speed before E2 -> E3
  wheel_speed_max: float = 0.12     # m/s: max tyre rim speed at rest
  yaw_rate_max: float = 0.15        # rad/s: max base yaw rate at rest

  # Dwell timers: guard must stay continuously true before switching
  dwell_drive_s: float = 0.10       # s: snappy settle for E1 -> E2 at current height
  dwell_four_feet_s: float = 0.25   # s: settle time for E2 -> E1 and post-E4
  dwell_kneel_s: float = 0.30       # s: settle time before entering E3
  dwell_brake_s: float = 0.20       # s: settle time after E3/E4 locks brakes


##
# A1 state machine: identical plant, buffers, and 4 experts as A0 — adds state guards
##

class A1StateMachine(A0StateMachine):
  """Guarded (A1) state machine comparing directly against command-only A0.

  Unlike A0 (which switches the instant a command arrives), A1 inspects robot
  observations (height, tilt, roll, speed, hip symmetry, transform phase, and
  RH-17 brake state) and commands the current expert to reach a safe handover
  pose before switching:
    - Prone + W/V: E1 rises smoothly to 0.45 m first, then hands off to E2 / E3.
    - Driving + V/Down: E2 brakes to rest at 0.45 m and centers hips before E3 / E1.
    - Kneel-stand (E3): only W/S/P (gentle front-wheel forward/back) and H (recover
      to four-feet via E4) are accepted; A/D/Up/Down/V are explicitly blocked.
    - Mid-transform (E3 / E4): waits until phase completes and RH-17 brakes lock.
  """

  def __init__(
    self,
    plant: P2Plant,
    experts: ExpertBank | None = None,
    kneel_ref: KneelReferenceTable | None = None,
    guards: GuardThresholds | None = None,
  ):
    self.guards = guards or GuardThresholds()
    self.pending_goal: GoalRequest = GoalRequest.NONE
    self.guard_dwell: float = 0.0
    self.guard_status: str = "READY"
    self.kneel_v_ref: float = 0.0
    super().__init__(plant=plant, experts=experts, kneel_ref=kneel_ref)

  def reset(self, pose: str = "prone") -> JointControl:
    self.pending_goal = GoalRequest.NONE
    self.guard_dwell = 0.0
    self.guard_status = "READY"
    self.kneel_v_ref = 0.0
    return super().reset(pose=pose)

  def _switch_to(self, new_id: ExpertId) -> None:
    if new_id != self.active_expert:
      self.kneel_v_ref = 0.0
    super()._switch_to(new_id)

  ##
  # Sensor-based readiness checks (onboard IMU + encoders + phase/brake state)
  ##

  def _is_standing_for_drive(self) -> tuple[bool, str]:
    g = self.guards
    z = self.plant.base_height
    tilt = self.plant.tilt_deg
    roll = abs(self.plant.roll_deg)
    hip = self.plant.max_hip_deg
    ok = (
      z >= g.drive_height_min
      and tilt <= g.drive_tilt_max_deg
      and roll <= g.drive_roll_max_deg
      and hip <= g.hip_center_max_deg
    )
    reason = f"z={z:.2f}/{g.drive_height_min:.2f}m tilt={tilt:.1f}deg hip={hip:.1f}deg"
    return ok, reason

  def _is_stopped_for_e1(self) -> tuple[bool, str]:
    g = self.guards
    spd = abs(self.plant.forward_speed)
    wh = self.plant.max_wheel_speed
    yaw = abs(self.plant.yaw_rate_meas)
    hip = self.plant.max_hip_deg
    tilt = self.plant.tilt_deg
    roll = abs(self.plant.roll_deg)
    ok = (
      spd <= g.stop_speed_max
      and wh <= g.wheel_speed_max
      and yaw <= g.yaw_rate_max
      and hip <= g.hip_center_max_deg
      and tilt <= g.drive_tilt_max_deg
      and roll <= g.drive_roll_max_deg
    )
    reason = f"v={spd:.2f} wh={wh:.2f} w={yaw:.2f} hip={hip:.1f}deg"
    return ok, reason

  def _is_ready_for_kneel(self) -> tuple[bool, str]:
    g = self.guards
    z = self.plant.base_height
    spd = abs(self.plant.forward_speed)
    wh = self.plant.max_wheel_speed
    yaw = abs(self.plant.yaw_rate_meas)
    hip = self.plant.max_hip_deg
    tilt = self.plant.tilt_deg
    roll = abs(self.plant.roll_deg)
    ok = (
      z >= g.kneel_height_min
      and spd <= g.kneel_speed_max
      and wh <= g.wheel_speed_max
      and yaw <= g.yaw_rate_max
      and hip <= g.hip_center_max_deg
      and tilt <= g.kneel_tilt_max_deg
      and roll <= g.kneel_roll_max_deg
    )
    reason = f"z={z:.2f}/{g.kneel_height_min:.2f}m v={spd:.2f} hip={hip:.1f}deg"
    return ok, reason

  def _is_e3_done_and_locked(self) -> tuple[bool, str]:
    dur = self.kneel_ref.duration
    roll = abs(self.plant.roll_deg)
    spd = abs(self.plant.forward_speed)
    at_end = self.phase >= dur - PHASE_EPS
    # Check base speed and kneel ramp (rear wheels hang in the air during upright kneel).
    stopped = abs(self.kneel_v_ref) <= 0.02 and spd <= self.guards.stop_speed_max
    ok = (
      at_end
      and self.transform_braked
      and self.plant.braked
      and stopped
      and roll <= self.guards.upright_roll_max_deg
    )
    reason = f"phase={self.phase:.1f}/{dur:.1f}s v={spd:.2f} brk={int(self.plant.braked)}"
    return ok, reason

  def _is_e4_done_and_locked(self) -> tuple[bool, str]:
    g = self.guards
    z = self.plant.base_height
    tilt = self.plant.tilt_deg
    roll = abs(self.plant.roll_deg)
    at_end = self.phase <= PHASE_EPS
    ok = (
      at_end
      and self.transform_braked
      and self.plant.braked
      and z >= g.landed_height_min
      and tilt <= g.drive_tilt_max_deg
      and roll <= g.drive_roll_max_deg
    )
    reason = f"phase={self.phase:.1f}/0.0s brk={int(self.plant.braked)} z={z:.2f}m"
    return ok, reason

  ##
  # Guarded transition resolver: capture goal -> prepare current expert -> switch on dwell
  ##

  def _capture_goal(self, user_cmd: UserCommand) -> None:
    """Translate incoming user commands into a pending goal (blocking invalid keys)."""
    prev_goal = self.pending_goal
    act = self.active_expert

    # Upright kneel-stand (E3): ONLY W/S/P (front-wheel forward/back) and H (recover) work.
    # A/D, Up/Down, and V are explicitly blocked — never auto-revert on drive/height keys!
    if act == ExpertId.E3_FOUR_TO_STAND:
      if user_cmd.request_four_feet:
        self.pending_goal = GoalRequest.FOUR_FEET
      elif user_cmd.height_input or abs(user_cmd.yaw_rate) > 1e-4 or user_cmd.request_kneel:
        if self.pending_goal == GoalRequest.NONE:
          self.guard_status = "BLOCKED (kneel: only W/S/P/H)"
      elif self.pending_goal == GoalRequest.NONE and self.guard_status.startswith("BLOCKED"):
        self.guard_status = "READY"
      if self.pending_goal != prev_goal:
        self.guard_dwell = 0.0
      return

    # While E4 is still descending (not landed & braked yet), block stray keys cleanly.
    if act == ExpertId.E4_STAND_TO_FOUR:
      e4_done, _ = self._is_e4_done_and_locked()
      if not e4_done:
        if (
          user_cmd.request_kneel
          or user_cmd.height_input
          or abs(user_cmd.forward_vel) > 1e-4
          or abs(user_cmd.yaw_rate) > 1e-4
        ):
          self.guard_status = "BLOCKED (returning to 4-feet)"
        elif self.guard_status.startswith("BLOCKED"):
          self.guard_status = "READY"
        return
      elif self.guard_status.startswith("BLOCKED"):
        self.guard_status = "READY"

    if user_cmd.request_kneel:
      self.pending_goal = GoalRequest.KNEEL
    elif user_cmd.request_four_feet:
      if act in (ExpertId.E1_PRONE_STAND, ExpertId.E2_LOCOMOTION, ExpertId.E4_STAND_TO_FOUR):
        # Already on four feet: ignore stray H key (unlike A0!).
        self.pending_goal = GoalRequest.NONE
        self.guard_status = "IGNORED H (already four-feet)"
      else:
        self.pending_goal = GoalRequest.FOUR_FEET
    else:
      has_drive = (
        abs(user_cmd.forward_vel) > 1e-4
        or abs(user_cmd.yaw_rate) > 1e-4
        or user_cmd.stop_input
      )
      if has_drive:
        if act == ExpertId.E2_LOCOMOTION:
          # Driving cancels any unstarted E2 -> E3 or E2 -> E1 preparation.
          self.pending_goal = GoalRequest.NONE
        else:
          self.pending_goal = GoalRequest.DRIVE
      elif user_cmd.height_input:
        if act == ExpertId.E1_PRONE_STAND:
          # Direct height adjustment while in E1 cancels any unstarted kneel/drive prep.
          self.pending_goal = GoalRequest.NONE
        else:
          self.pending_goal = GoalRequest.HEIGHT_E1

    if self.pending_goal != prev_goal:
      self.guard_dwell = 0.0

  def _advance_guard(self, ok: bool, dwell_needed: float, dt: float) -> bool:
    if ok:
      self.guard_dwell += dt
      return self.guard_dwell >= dwell_needed
    self.guard_dwell = 0.0
    return False

  def _prepare_and_switch(self, user_cmd: UserCommand, dt: float) -> UserCommand:
    """Apply A1 guards, returning the (possibly overridden) command for the active expert."""
    goal = self.pending_goal
    if goal == GoalRequest.NONE:
      self.guard_dwell = 0.0
      if not self.guard_status.startswith(("IGNORED", "BLOCKED")):
        self.guard_status = "READY"
      return user_cmd

    act = self.active_expert
    g = self.guards

    # 1. Currently in Expert 1 (prone <-> stand):
    #    - For E2 (drive): hand off directly at current height once z >= 0.26 m!
    #      Only lift to 0.28 m if still down in prone (< 0.26 m).
    #    - For E3 (kneel): always rise to 0.45 m standing pose first.
    if act == ExpertId.E1_PRONE_STAND:
      if goal == GoalRequest.DRIVE:
        ok, info = self._is_standing_for_drive()
        if self._advance_guard(ok, g.dwell_drive_s, dt):
          self.posture = PostureMode.FOUR_FEET
          self._switch_to(ExpertId.E2_LOCOMOTION)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E1 -> E2"
          return user_cmd
        self.guard_status = f"PREP E1->E2 ({info})"
        prep_h = max(user_cmd.target_height, g.drive_lift_target)
        return UserCommand(target_height=prep_h)

      if goal == GoalRequest.KNEEL:
        ok, info = self._is_ready_for_kneel()
        if self._advance_guard(ok, g.dwell_kneel_s, dt):
          self.posture = PostureMode.KNEEL_STAND
          self._switch_to(ExpertId.E3_FOUR_TO_STAND)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E1 -> E3"
          return UserCommand(target_height=STAND_HEIGHT)
        self.guard_status = f"PREP E1->E3 ({info})"
        return UserCommand(target_height=STAND_HEIGHT)

      self.pending_goal = GoalRequest.NONE
      return user_cmd

    # 2. Currently in Expert 2 (locomotion): brake and center hips before E1 or E3.
    if act == ExpertId.E2_LOCOMOTION:
      if goal == GoalRequest.HEIGHT_E1:
        ok, info = self._is_stopped_for_e1()
        if self._advance_guard(ok, g.dwell_four_feet_s, dt):
          self.posture = PostureMode.FOUR_FEET
          self._switch_to(ExpertId.E1_PRONE_STAND)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E2 -> E1"
          return user_cmd
        self.guard_status = f"PREP E2->E1 ({info})"
        return UserCommand(target_height=self.e2_h_target, forward_vel=0.0, yaw_rate=0.0)

      if goal == GoalRequest.KNEEL:
        ok, info = self._is_ready_for_kneel()
        if self._advance_guard(ok, g.dwell_kneel_s, dt):
          self.posture = PostureMode.KNEEL_STAND
          self._switch_to(ExpertId.E3_FOUR_TO_STAND)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E2 -> E3"
          return UserCommand(target_height=STAND_HEIGHT)
        self.guard_status = f"PREP E2->E3 ({info})"
        return UserCommand(target_height=STAND_HEIGHT, forward_vel=0.0, yaw_rate=0.0)

      self.pending_goal = GoalRequest.NONE
      return user_cmd

    # 3. Currently in Expert 3 (four -> kneel): ONLY H can exit; brake & finish first.
    if act == ExpertId.E3_FOUR_TO_STAND:
      if goal == GoalRequest.FOUR_FEET:
        ok, info = self._is_e3_done_and_locked()
        if self._advance_guard(ok, g.dwell_brake_s, dt):
          self.posture = PostureMode.FOUR_FEET
          self._switch_to(ExpertId.E4_STAND_TO_FOUR)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E3 -> E4"
          return UserCommand(target_height=STAND_HEIGHT)
        self.guard_status = f"WAIT E3->E4 ({info})"
        return UserCommand(target_height=STAND_HEIGHT)

      self.pending_goal = GoalRequest.NONE
      return user_cmd

    # 4. Currently in Expert 4 (kneel -> four): finish landing & lock brakes before E1/E2/E3.
    if act == ExpertId.E4_STAND_TO_FOUR:
      ok, info = self._is_e4_done_and_locked()
      if goal == GoalRequest.DRIVE:
        if self._advance_guard(ok, g.dwell_brake_s, dt):
          self.posture = PostureMode.FOUR_FEET
          self._switch_to(ExpertId.E2_LOCOMOTION)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E4 -> E2"
          return user_cmd
        self.guard_status = f"WAIT E4->E2 ({info})"
        return UserCommand(target_height=STAND_HEIGHT)

      if goal == GoalRequest.HEIGHT_E1:
        if self._advance_guard(ok, g.dwell_brake_s, dt):
          self.posture = PostureMode.FOUR_FEET
          self._switch_to(ExpertId.E1_PRONE_STAND)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E4 -> E1"
          return user_cmd
        self.guard_status = f"WAIT E4->E1 ({info})"
        return UserCommand(target_height=STAND_HEIGHT)

      if goal == GoalRequest.KNEEL:
        if self._advance_guard(ok, g.dwell_kneel_s, dt):
          self.posture = PostureMode.KNEEL_STAND
          self._switch_to(ExpertId.E3_FOUR_TO_STAND)
          self.pending_goal = GoalRequest.NONE
          self.guard_dwell = 0.0
          self.guard_status = "SWITCHED E4 -> E3"
          return UserCommand(target_height=STAND_HEIGHT)
        self.guard_status = f"WAIT E4->E3 ({info})"
        return UserCommand(target_height=STAND_HEIGHT)

    self.pending_goal = GoalRequest.NONE
    return user_cmd

  ##
  # Main 50 Hz tick: guarded decision -> update ramps -> pack 4 buffers -> infer active expert
  ##

  def step(self, user_cmd: UserCommand, dt: float = POLICY_DT) -> JointControl:
    """Run one 50 Hz guarded A1 state-machine tick and return 500 Hz JointControl."""
    self._capture_goal(user_cmd)
    effective_cmd = self._prepare_and_switch(user_cmd, dt)
    self._update_command_channels(effective_cmd, dt)

    # Read 50D sensors once and populate all 4 expert actor input buffers.
    proprio = self.plant.read_proprio()
    self.buffers.pack_all(proprio, self.all_commands())

    ctrl = self.experts.compute_control(
      active=self.active_expert,
      buffers=self.buffers,
      plant=self.plant,
      standby_ctrl=self.standby_ctrl,
      phase=self.phase,
      braked=self.transform_braked,
    )

    # In completed upright kneel-stand (E3 locked), W/S roll ONLY the two front main wheels
    # gently forward/backward (ramped at KNEEL_DRIVE_ACCEL so the tall torso never tips).
    if self.active_expert == ExpertId.E3_FOUR_TO_STAND and self.experts.has_policy(
      ExpertId.E3_FOUR_TO_STAND
    ):
      e3_locked = (
        self.phase >= self.kneel_ref.duration - PHASE_EPS
        and self.transform_braked
        and self.plant.braked
      )
      if e3_locked and self.pending_goal == GoalRequest.NONE:
        v_goal = _clamp(user_cmd.forward_vel, -KNEEL_DRIVE_MAX_SPEED, KNEEL_DRIVE_MAX_SPEED)
      else:
        # While ascending or braking for H recovery, ramp upright wheel speed cleanly to 0.
        v_goal = 0.0
      self.kneel_v_ref = _step_ramp(
        self.kneel_v_ref, v_goal, dt, KNEEL_DRIVE_ACCEL, KNEEL_DRIVE_ACCEL
      )
      if e3_locked:
        w_cmd = _clamp(self.kneel_v_ref / WHEEL_RADIUS, -M3508_MAX_RAD_S, M3508_MAX_RAD_S)
        # Right/left front wheels have mirrored local spin axes (+X vs -X); holds 0 when idle.
        ctrl.wheel_vel[0] = +w_cmd
        ctrl.wheel_vel[1] = -w_cmd
        ctrl.wheel_vel[2] = 0.0
        ctrl.wheel_vel[3] = 0.0
        if self.pending_goal == GoalRequest.NONE and (
          abs(self.kneel_v_ref) > 1e-4 or abs(v_goal) > 1e-4
        ):
          self.guard_status = f"KNEEL W/S DRIVE (v={self.kneel_v_ref:+.2f}m/s)"

    return ctrl
