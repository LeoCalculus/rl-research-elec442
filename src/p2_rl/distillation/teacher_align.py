"""State-aligned A1 Teacher oracle for Stage 2 On-Policy DAgger rollouts.

During On-Policy DAgger, the Student executes its own actions in MuJoCo, so its timing
along the 14.6 s kneel ascent (E3) and 24.4 s descent (E4) can lag behind or run ahead
of a fixed wall clock. This oracle projects the robot's ACTUAL physical pose (fold angles,
leg angles, base gravity, height) onto the nearest local row of kneel_reference.npz and
advances by a bounded physical lead (+0.04 s for E3, -0.025 s for E4), eliminating both
motionless start deadlocks and 4x overspeed jumps while providing exact closed-loop
recovery actions from any tilted or drifted student state.
"""

from __future__ import annotations

import numpy as np

from p2_rl.p2.p2_constants import BODY_JOINTS, LEG_JOINTS, STAND_HEIGHT, WHEEL_RADIUS
from p2_rl.statemachine.a0_fsm import PHASE_EPS, PostureMode, UserCommand, _clamp, _step_ramp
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

# Jump past the initial 0.40 s empty brake-release padding in kneel_reference.npz
E3_MOTION_START_S = 0.44
E3_PHASE_LEAD_S = 0.04   # gentle +2-tick forward lead (safe 1.0x speed, clears pauses)
E4_PHASE_LEAD_S = 0.025  # gentle -1.25-tick reverse lead (respects 0.60x gravity cap!)


##
# Physical-pose matcher along kneel_reference.npz
##

class _PhaseAligner:
  """Local-window nearest-phase lookup matching (fold, leg, gravity, height)."""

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

  def match_phase(
    self,
    plant: P2Plant,
    prev_phase: float,
    is_forward: bool,
  ) -> float:
    """Find nearest physical phase within a causal local window around prev_phase."""
    r_prev = int(round(max(0.0, min(self.duration, prev_phase)) / self.step))
    if is_forward:
      lo = max(0, r_prev - 15)
      hi = min(self.num_rows, r_prev + 45)
    else:
      lo = max(0, r_prev - 45)
      hi = min(self.num_rows, r_prev + 15)

    q_fold = plant.fold_pos
    q_leg = plant.leg_pos
    grav = plant.base_gravity
    z = plant.base_height

    df = np.sum((self.fold_ref[lo:hi] - q_fold[None, :]) ** 2, axis=-1)
    dl = np.mean((self.leg_ref[lo:hi] - q_leg[None, :]) ** 2, axis=-1)
    dg = np.sum((self.grav_ref[lo:hi] - grav[None, :]) ** 2, axis=-1)
    dz = (self.height_ref[lo:hi] - z) ** 2

    cost = 3.0 * df + 2.0 * dl + 2.0 * dg + 4.0 * dz
    r_best = lo + int(np.argmin(cost))
    return float(r_best * self.step)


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
    self.fsm = A1StateMachine(plant=plant, experts=self.experts, guards=DAGGER_GUARDS)
    self.aligner = _PhaseAligner()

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
    if fsm.active_expert != prev_expert:
      if fsm.active_expert == ExpertId.E3_FOUR_TO_STAND:
        fsm.phase = E3_MOTION_START_S
        fsm.transform_braked = False
        fsm.transform_timer = 0.0
      elif fsm.active_expert == ExpertId.E4_STAND_TO_FOUR:
        fsm.phase = dur - 0.04
        fsm.transform_braked = False
        fsm.transform_timer = 0.0

    # 3. For E1/E2: update standard rate-limited command channels.
    if fsm.active_expert in (ExpertId.E1_PRONE_STAND, ExpertId.E2_LOCOMOTION):
      fsm._update_command_channels(effective_cmd, dt)
    else:
      # 4. For E3/E4: state-align phase to robot's actual physical pose + bounded lead!
      is_forward = fsm.active_expert == ExpertId.E3_FOUR_TO_STAND
      p_phys = self.aligner.match_phase(self.plant, fsm.phase, is_forward=is_forward)

      if is_forward:
        if (fsm.transform_braked and fsm.phase >= dur - PHASE_EPS) or p_phys >= dur - 0.08:
          # Once upright kneel is reached & locked, stay latched until E4 is requested.
          fsm.phase = dur
          fsm.transform_braked = True
        else:
          # Track at 1.0x (+0.020 s/tick) within [p_phys + 0.04, p_phys + 0.35] s of
          # physical pose: accommodates natural PD lag while never running away if stalled!
          fsm.transform_braked = False
          p_lo = max(E3_MOTION_START_S, p_phys + E3_PHASE_LEAD_S)
          p_hi = max(E3_MOTION_START_S, p_phys + 0.35)
          p_target = max(p_lo, min(p_hi, fsm.phase + 0.020))
          fsm.phase = float(min(dur, p_target))
      else:
        if (fsm.transform_braked and fsm.phase <= PHASE_EPS) or p_phys <= 0.08:
          # Physically landed on 4 wheels -> stay latched with brakes locked cleanly.
          fsm.phase = 0.0
          fsm.transform_braked = True
        else:
          # Track at 0.60x (-0.012 s/tick) within [p_phys - 0.35, p_phys - 0.04] s of
          # physical pose: respects 0.60x gravity cap and never stalls on reverse PD lag!
          fsm.transform_braked = False
          p_hi = max(0.0, p_phys - 0.04)
          p_lo = max(0.0, p_phys - 0.35)
          p_target = min(p_hi, max(p_lo, fsm.phase - 0.012))
          fsm.phase = float(max(0.0, p_target))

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
