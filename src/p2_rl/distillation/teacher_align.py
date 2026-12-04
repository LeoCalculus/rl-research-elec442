"""State-aligned A1 Teacher oracle for Stage 2 On-Policy DAgger rollouts.

During On-Policy DAgger, the Student executes its own actions in MuJoCo, so its timing
along the 14.6 s kneel ascent (E3) and 24.4 s descent (E4) can lag behind or run ahead
of a fixed wall clock. This oracle projects the robot's ACTUAL physical pose (fold angles,
leg angles, base gravity, height) onto the nearest local row of kneel_reference.npz and
keeps the label phase inside a bounded band around that physical phase:

  - Robot follows the labels : phase advances at the experts' trained playback speed
                               (E3 1.0x, E4 0.60x), same as A1 and the Stage 1 dataset.
  - Robot lags or stalls     : phase waits a bounded lead ahead of the robot (E3/E4_LEAD_MAX_S,
                               stretched on slow stretches of the path until the label is
                               MIN_LEAD_RAD of joint motion ahead), so the label is always a
                               small but real step ahead of the current pose and never a
                               jump to a far part of the motion.
  - Robot runs ahead         : phase is pulled along E3/E4_BACK_MAX_S behind the robot.
"""

from __future__ import annotations

import numpy as np

from p2_rl.p2.p2_constants import BODY_JOINTS, LEG_JOINTS, STAND_HEIGHT, WHEEL_RADIUS
from p2_rl.statemachine.a0_fsm import (
  BRAKE_TIMEOUT,
  BRAKE_TOLERANCE,
  E3_PLAYBACK_SPEED,
  E4_PLAYBACK_SPEED,
  PHASE_EPS,
  PostureMode,
  UserCommand,
  _clamp,
  _step_ramp,
)
from p2_rl.statemachine.a1_fsm import (
  A1StateMachine,
  GoalRequest,
  GuardThresholds,
  KNEEL_DRIVE_ACCEL,
  KNEEL_DRIVE_MAX_SPEED,
)
from p2_rl.statemachine.experts import (
  DEFAULT_CHECKPOINTS,
  DEFAULT_KNEEL_REFERENCE,
  ExpertBank,
  ExpertId,
)
from p2_rl.statemachine.p2_plant import JointControl, M3508_MAX_RAD_S, P2Plant, POLICY_DT


##
# Short-dwell guard thresholds for DAgger labeling (no 0.6 s motionless deadzone!)
##

DAGGER_GUARDS = GuardThresholds(
  drive_height_min=0.26,
  drive_lift_target=0.28,
  kneel_height_min=0.42,
  landed_height_min=0.38,
  dwell_drive_s=0.04,
  dwell_four_feet_s=0.04,
  dwell_kneel_s=0.04,
  dwell_brake_s=0.04,
)

# Band (seconds of reference phase) the label phase may sit in around the robot's physical
# phase. The pose matcher reads -0.02..+0.06 s (E3) and -0.24..+0.14 s (E4) off the true
# phase while the robot tracks normally, so the bands are wider than that on both sides.
E3_LEAD_MAX_S = 0.20 # label at most this far ahead of the robot going up (stall -> waits)
E3_BACK_MAX_S = 0.10 # label at most this far behind a robot that runs ahead going up
E4_LEAD_MAX_S = 0.25 # same going down (lower phase = further along the descent)
E4_BACK_MAX_S = 0.30
# The path has slow stretches (e.g. the bottom of the crouch near 3.2 s, where 0.25 s of phase
# is under 3 deg of joint motion). A label that close to the robot's pose is smaller than the
# Student's own error, so a Student that stops there is never told to move. The lead is
# therefore stretched, where needed, until the label is MIN_LEAD_RAD of joint motion ahead.
# Do not raise these much: with 12 deg / 2.0 s the Student tipped over at the start of the
# return (upright, balance-critical) in half of the randomised trials.
MIN_LEAD_RAD = float(np.radians(8.0)) # label at least this far (largest leg / fold joint) ahead
LEAD_CAP_S = 1.0                      # never stretch the lead past this
LEAD_SMOOTH_S = 0.1                   # running-max window (each side) over the lead table
GOAL_MATCH_S = 0.08  # robot counts as at the goal pose within this much phase of the end
STATIC_TARGET_RAD = 1e-4 # rows whose commanded target moves less than this are padding

# Pose matcher: search near the previous match first, and re-find the robot anywhere on the
# path when that is clearly better (it left the path and came back somewhere else).
LOCAL_WINDOW_S = 0.8    # half-width of the local search around the previous match
RELOCALIZE_RATIO = 0.5  # take the global best when its cost is below this share of the local best

# Joining the kneel from a four-feet pose. The first ~3.3 s of the kneel path is the body
# lowering on four wheels, the same family of poses as ordinary E1 / E2 stances (match cost
# 0.005 at 0.45 m, 0.02 at 0.30 m, 0.045 prone; 0.3 s along the path is 0.05). A1 rises to
# 0.45 m first and then lowers again, so one low stance means "rise" or "keep lowering"
# depending on a mode the Student cannot see. The labelling Teacher instead joins the path at
# the nearest phase once the robot is at rest, which gives every pose one direction.
KNEEL_JOIN_COST = 0.08  # largest pose-match cost that still counts as "on the kneel path"
KNEEL_JOIN_MAX_S = 3.3  # latest phase a four-feet pose may join at (end of four-wheel lowering)


##
# Physical-pose matcher along kneel_reference.npz
##

class _PhaseAligner:
  """Nearest-phase lookup on the kneel reference, matching (fold, leg, gravity, height)."""

  def __init__(self) -> None:
    ref = np.load(DEFAULT_KNEEL_REFERENCE)
    self.step = float(ref["step"])
    self.num_rows = len(ref["root_height"])
    self.duration = (self.num_rows - 1) * self.step

    names = [str(n) for n in ref["joint_names"]]
    act = ref["joint_pos_actual"].astype(np.float32)

    self.fold_ref = np.stack(
      [act[:, names.index(j)] for j in BODY_JOINTS], axis=-1
    ) # (R, 2)
    self.leg_ref = np.stack(
      [act[:, names.index(j)] for j in LEG_JOINTS], axis=-1
    ) # (R, 12)
    self.grav_ref = ref["gravity"].astype(np.float32)       # (R, 3)
    self.height_ref = ref["root_height"].astype(np.float32) # (R,)

    # The commanded target is static at both ends of the table (brake-release padding at
    # the start, final settle at the end). Every row of such a stretch is the same pose, so
    # the pose cannot tell them apart: the motion runs between motion_start and motion_end.
    moving = np.abs(np.diff(ref["joint_pos"], axis=0)).max(axis=1) > STATIC_TARGET_RAD
    self.motion_start = float(np.argmax(moving)) * self.step
    self.motion_end = float(len(moving) - int(np.argmax(moving[::-1]))) * self.step

    cmd = ref["joint_pos"].astype(np.float32)
    self._target_ref = np.stack(
      [cmd[:, names.index(j)] for j in (*LEG_JOINTS, *BODY_JOINTS)], axis=-1
    ) # (R, 14) commanded leg + fold targets
    self._lead_fwd = self._lead_table(+1, E3_LEAD_MAX_S)
    self._lead_rev = self._lead_table(-1, E4_LEAD_MAX_S)

  def _lead_table(self, direction: int, base_lead_s: float) -> np.ndarray:
    """Per row: the lead (s) at which the commanded target is MIN_LEAD_RAD away from this row."""
    n_base = int(round(base_lead_s / self.step))
    n_cap = int(round(LEAD_CAP_S / self.step))
    last = self.num_rows - 1
    rows = np.empty(self.num_rows, dtype=np.int64)
    for r in range(self.num_rows):
      n = n_base
      while n < n_cap:
        r_ahead = min(last, max(0, r + direction * n))
        if np.abs(self._target_ref[r_ahead] - self._target_ref[r]).max() >= MIN_LEAD_RAD:
          break
        n += 1
      rows[r] = n
    k = int(round(LEAD_SMOOTH_S / self.step))
    smooth = np.array([rows[max(0, r - k) : r + k + 1].max() for r in range(self.num_rows)])
    return smooth.astype(np.float32) * self.step

  def lead_s(self, phase: float, is_forward: bool) -> float:
    """How far (s of phase) the label may run ahead of a robot matched at this phase."""
    r = int(round(max(0.0, min(self.duration, phase)) / self.step))
    return float((self._lead_fwd if is_forward else self._lead_rev)[r])

  def skip_static(self, phase: float, is_forward: bool) -> float:
    """Move a phase inside a static end stretch to the end of that stretch it is heading for."""
    if phase <= self.motion_start:
      return self.motion_start if is_forward else 0.0
    if phase >= self.motion_end:
      return self.duration if is_forward else self.motion_end
    return phase

  def match_phase(self, plant: P2Plant, prev_phase: float | None = None) -> tuple[float, float]:
    """Return (phase, cost) of the reference row closest to the robot's physical pose.

    With prev_phase (the previous physical match, not the label phase) the row near it wins
    unless a row elsewhere on the path fits clearly better, so a robot that stops keeps its
    match and a robot that left the path is found again wherever it rejoined. No two distant
    parts of the path look alike (checked on the table), so the global search is unambiguous.
    """
    q_fold = plant.fold_pos
    q_leg = plant.leg_pos
    grav = plant.base_gravity
    z = plant.base_height

    df = np.sum((self.fold_ref - q_fold[None, :]) ** 2, axis=-1)
    dl = np.mean((self.leg_ref - q_leg[None, :]) ** 2, axis=-1)
    dg = np.sum((self.grav_ref - grav[None, :]) ** 2, axis=-1)
    dz = (self.height_ref - z) ** 2

    cost = 3.0 * df + 2.0 * dl + 2.0 * dg + 4.0 * dz
    r_best = int(np.argmin(cost))
    if prev_phase is not None:
      r_prev = int(round(max(0.0, min(self.duration, prev_phase)) / self.step))
      half = int(round(LOCAL_WINDOW_S / self.step))
      lo = max(0, r_prev - half)
      r_local = lo + int(np.argmin(cost[lo : r_prev + half + 1]))
      if cost[r_best] >= RELOCALIZE_RATIO * cost[r_local]:
        r_best = r_local
    return float(r_best * self.step), float(cost[r_best])


##
# A1 whose guards still make sense when the Student, not A1, is driving the robot
##

class _ShadowA1(A1StateMachine):
  """A1 for labelling: its guards must not deadlock when the Student runs ahead of it.

  A1's guards assume the robot does what A1 says. In DAgger the Student drives, and two of
  them then lock the Teacher in the wrong expert for the rest of the episode, labelling with
  an expert far outside its training range:

    - Finished transform: A1 also checks plant.braked. If the Student opens the brake a tick
      early on "return to four feet", A1 waits in E3 forever and keeps labelling "hold the
      upright pose" for a robot that is already on its way down. Here the Teacher's own
      brake decision counts.
    - Ready to kneel: A1 wants a level stand at 0.45 m. If the Student starts lowering before
      the switch, that can never become true again. Here any four-feet pose at rest joins
      the kneel path at its nearest phase (see KNEEL_JOIN_COST).
  """

  def __init__(self, aligner: _PhaseAligner, **kwargs):
    self.aligner = aligner
    super().__init__(**kwargs)

  def _is_ready_for_kneel(self) -> tuple[bool, str]:
    g = self.guards
    p = self.plant
    spd = abs(p.forward_speed)
    hip = p.max_hip_deg
    at_rest = (
      spd <= g.kneel_speed_max
      and p.max_wheel_speed <= g.wheel_speed_max
      and abs(p.yaw_rate_meas) <= g.yaw_rate_max
    )
    centered = hip <= g.hip_center_max_deg and abs(p.roll_deg) <= g.kneel_roll_max_deg
    phase, cost = self.aligner.match_phase(p)
    on_path = cost <= KNEEL_JOIN_COST and phase <= KNEEL_JOIN_MAX_S
    reason = f"v={spd:.2f} hip={hip:.1f}deg path={phase:.1f}s cost={cost:.3f}"
    return at_rest and centered and on_path, reason

  def _is_e3_done_and_locked(self) -> tuple[bool, str]:
    dur = self.kneel_ref.duration
    spd = abs(self.plant.forward_speed)
    stopped = abs(self.kneel_v_ref) <= 0.02 and spd <= self.guards.stop_speed_max
    ok = (
      self.phase >= dur - PHASE_EPS
      and self.transform_braked
      and stopped
      and abs(self.plant.roll_deg) <= self.guards.upright_roll_max_deg
    )
    return ok, f"phase={self.phase:.1f}/{dur:.1f}s v={spd:.2f}"

  def _is_e4_done_and_locked(self) -> tuple[bool, str]:
    g = self.guards
    z = self.plant.base_height
    ok = (
      self.phase <= PHASE_EPS
      and self.transform_braked
      and z >= g.landed_height_min
      and self.plant.tilt_deg <= g.drive_tilt_max_deg
      and abs(self.plant.roll_deg) <= g.drive_roll_max_deg
    )
    return ok, f"phase={self.phase:.1f}/0.0s z={z:.2f}m"


##
# State-Aligned A1 Oracle: labels optimal 21D action from any live Student state
##

class AlignedA1Teacher:
  """Shadow A1 oracle synchronized to the robot's physical state during DAgger."""

  def __init__(
    self,
    plant: P2Plant,
    checkpoints: dict | None = None,
    experts: ExpertBank | None = None,
    device: str = "cpu",
  ):
    self.plant = plant
    if experts is not None:
      self.experts = experts
    else:
      ckpts = DEFAULT_CHECKPOINTS if checkpoints is None else checkpoints
      self.experts = ExpertBank(checkpoints=ckpts, device=device)
    self.aligner = _PhaseAligner()
    self.fsm = _ShadowA1(
      aligner=self.aligner, plant=plant, experts=self.experts, guards=DAGGER_GUARDS
    )
    self.phys_phase: float = 0.0 # last pose-matched phase of the robot during E3 / E4

  @property
  def kneel_locked(self) -> bool:
    """True once the Teacher regards the upright kneel as reached and locked (E3 finished)."""
    fsm = self.fsm
    return (
      fsm.active_expert == ExpertId.E3_FOUR_TO_STAND
      and fsm.transform_braked
      and fsm.phase >= fsm.kneel_ref.duration - PHASE_EPS
    )

  def sync_to_scenario(
    self,
    active: ExpertId,
    posture: PostureMode,
    phase: float,
    braked: bool,
  ) -> None:
    """Align shadow oracle internal state right after an episode reset."""
    self.fsm.standby_ctrl = self.plant.hold_current_control()
    self.fsm.buffers.reset(self.plant)
    self.fsm.posture = posture
    self.fsm.active_expert = active
    self.fsm.phase = float(phase)
    self.phys_phase = float(phase)
    self.fsm.transform_braked = bool(braked)
    self.fsm.transform_timer = 0.0
    self.fsm.pending_goal = GoalRequest.NONE
    self.fsm.guard_dwell = 0.0
    self.fsm.guard_status = "READY"
    self.fsm.kneel_v_ref = 0.0

    h = float(max(0.185, min(STAND_HEIGHT, self.plant.base_height)))
    self.fsm.e1_h_target = h
    self.fsm.e1_h_ref = h
    self.fsm.e2_h_target = max(0.25, h)
    self.fsm.e2_h_ref = max(0.25, h)
    self.fsm.e2_v_target = 0.0
    self.fsm.e2_v_ref = 0.0
    self.fsm.e2_w_target = 0.0
    self.fsm.e2_w_ref = 0.0

  def label(self, user_cmd: UserCommand, dt: float = POLICY_DT) -> tuple[JointControl, ExpertId]:
    """Query optimal Teacher JointControl at the robot's ACTUAL current state."""
    fsm = self.fsm
    dur = fsm.kneel_ref.duration
    prev_expert = fsm.active_expert

    # 1. Capture goal & check A1 guards (short 0.04 s dwell so no dead-air stall).
    fsm._capture_goal(user_cmd)
    effective_cmd = fsm._prepare_and_switch(user_cmd, dt)

    # 2. If just switched into E3 or E4, immediately release brakes past empty padding!
    al = self.aligner
    if fsm.active_expert != prev_expert:
      if fsm.active_expert == ExpertId.E3_FOUR_TO_STAND:
        # Start where the robot is on the path (motion_start for a level stand at 0.45 m).
        p_join, cost = al.match_phase(self.plant)
        on_path = cost <= KNEEL_JOIN_COST and p_join <= KNEEL_JOIN_MAX_S
        fsm.phase = max(al.motion_start, p_join) if on_path else al.motion_start
        self.phys_phase = fsm.phase
        fsm.transform_braked = False
        fsm.transform_timer = 0.0
      elif fsm.active_expert == ExpertId.E4_STAND_TO_FOUR:
        fsm.phase = al.motion_end
        self.phys_phase = fsm.phase
        fsm.transform_braked = False
        fsm.transform_timer = 0.0

    # 3. For E1/E2: update standard rate-limited command channels.
    if fsm.active_expert in (ExpertId.E1_PRONE_STAND, ExpertId.E2_LOCOMOTION):
      fsm._update_command_channels(effective_cmd, dt)
    else:
      # 4. For E3/E4: keep the label phase in a bounded band around the robot's physical phase.
      is_forward = fsm.active_expert == ExpertId.E3_FOUR_TO_STAND
      goal = dur if is_forward else 0.0
      latched = fsm.transform_braked and abs(fsm.phase - goal) <= PHASE_EPS
      if not latched:
        # Match around the previous physical match so a stalled robot keeps its match.
        self.phys_phase, _ = al.match_phase(self.plant, self.phys_phase)
        p_phys = al.skip_static(self.phys_phase, is_forward)
        if abs(p_phys - goal) <= GOAL_MATCH_S:
          # Robot is physically at the goal pose: lock the brakes once the folds are in
          # shape (same tolerance as A0 / A1), or after the brake timeout, then stay latched.
          fsm.phase = goal
          fsm.transform_timer += dt
          fold_err = np.abs(self.plant.fold_pos - fsm.kneel_ref.actual_fold_at(goal))
          in_shape = bool(np.all(fold_err < BRAKE_TOLERANCE))
          fsm.transform_braked = in_shape or fsm.transform_timer >= BRAKE_TIMEOUT
        elif is_forward:
          # Advance at 1.0x, never more than the lead bound ahead of the robot.
          fsm.transform_braked = False
          fsm.transform_timer = 0.0
          p_next = _clamp(
            fsm.phase + E3_PLAYBACK_SPEED * dt, p_phys - E3_BACK_MAX_S, p_phys + al.lead_s(p_phys, True)
          )
          fsm.phase = float(_clamp(p_next, al.motion_start, dur))
        else:
          # Advance at 0.60x (phase decreasing), never more than the lead bound ahead.
          fsm.transform_braked = False
          fsm.transform_timer = 0.0
          p_next = _clamp(
            fsm.phase - E4_PLAYBACK_SPEED * dt, p_phys - al.lead_s(p_phys, False), p_phys + E4_BACK_MAX_S
          )
          fsm.phase = float(_clamp(p_next, 0.0, al.motion_end))

    # 5. Pack shadow actor buffers using clean ground-truth sensors (asymmetric oracle!).
    proprio = self.plant.read_proprio()
    fsm.buffers.pack_all(proprio, fsm.all_commands())
    ctrl = fsm.experts.compute_control(
      active=fsm.active_expert,
      buffers=fsm.buffers,
      plant=self.plant,
      standby_ctrl=fsm.standby_ctrl,
      phase=fsm.phase,
      braked=fsm.transform_braked,
    )

    # 6. Apply upright W/S rolling when E3 is locked upright (identical to A1!).
    if fsm.active_expert == ExpertId.E3_FOUR_TO_STAND and fsm.transform_braked and fsm.phase >= dur - PHASE_EPS:
      v_goal = (
        _clamp(user_cmd.forward_vel, -KNEEL_DRIVE_MAX_SPEED, KNEEL_DRIVE_MAX_SPEED)
        if fsm.pending_goal == GoalRequest.NONE
        else 0.0
      )
      fsm.kneel_v_ref = _step_ramp(fsm.kneel_v_ref, v_goal, dt, KNEEL_DRIVE_ACCEL, KNEEL_DRIVE_ACCEL)
      w_cmd = _clamp(fsm.kneel_v_ref / WHEEL_RADIUS, -M3508_MAX_RAD_S, M3508_MAX_RAD_S)
      ctrl.wheel_vel[0] = +w_cmd
      ctrl.wheel_vel[1] = -w_cmd
      ctrl.wheel_vel[2] = 0.0
      ctrl.wheel_vel[3] = 0.0

    return ctrl, fsm.active_expert
