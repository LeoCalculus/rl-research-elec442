"""Unified 21D hardware action and 5D user-command codec for Method B distillation.

All four experts have heterogeneous raw action semantics (E1: 12D abs legs; E2: 16D;
E3/E4: 18D trajectory residuals + arm tracking + fold brakes). This module maps every
Teacher JointControl into one unified, normalized 21D vector so a single Student MLP
can drive P2 end-to-end without any phase clock, kneel_reference.npz, or FSM rules:

  action_21 = [
    leg_pos_norm    (12D)  # indices 0..12
    wheel_vel_norm  ( 4D)  # indices 12..16
    fold_pos_norm   ( 2D)  # indices 16..18
    arm_deploy_norm ( 2D)  # indices 18..20  (arm_deploy, left_arm_deploy)
    brake_flag      ( 1D)  # index 20        (1.0 = locked, 0.0 = open; logit in MLP)
  ]

  user_cmd_5 = [
    target_height,   # [0.185, 0.450] m
    forward_vel,     # [-1.0, +1.0] m/s (clamped +-0.35 in kneel)
    yaw_rate,        # [-1.5, +1.5] rad/s
    target_posture,  # 0.0 = FOUR_FEET, 1.0 = KNEEL_STAND
    stop_flag,       # 1.0 = stopped / P, 0.0 = moving
  ]
"""

from __future__ import annotations

import numpy as np

from p2_rl.p2.p2_constants import (
  ARM_JOINTS,
  BODY_JOINTS,
  LEG_JOINTS,
  PRONE_JOINT_POS,
  STAND_JOINT_POS,
)
from p2_rl.statemachine.experts import DEFAULT_KNEEL_REFERENCE, ExpertId
from p2_rl.statemachine.p2_plant import JointControl, M3508_MAX_RAD_S, PROPRIO_DIM


##
# Shared dimensions and expert integer labels
##

CMD_DIM = 5
CONT_ACTION_DIM = 20 # 12 leg_pos + 4 wheel_vel + 2 fold_pos + 2 arm_deploy
ACTION_DIM = 21      # 20 continuous + 1 binary RH-17 brake flag
# Pure proprioception per history frame (excluding prev_action prevents copy-shortcut stalls).
FRAME_DIM = PROPRIO_DIM # 50 per history frame

WHEEL_VEL_SCALE = 20.0 # rad/s (matches Expert 2 E2_WHEEL_SCALE)

# Indices of arm_deploy and left_arm_deploy inside ARM_JOINTS (6D)
ARM_DEPLOY_NAMES = ("arm_deploy", "left_arm_deploy")
ARM_DEPLOY_INDICES = tuple(ARM_JOINTS.index(n) for n in ARM_DEPLOY_NAMES)

EXPERT_TO_INT: dict[ExpertId, int] = {
  ExpertId.E1_PRONE_STAND: 0,
  ExpertId.E2_LOCOMOTION: 1,
  ExpertId.E3_FOUR_TO_STAND: 2,
  ExpertId.E4_STAND_TO_FOUR: 3,
}
INT_TO_EXPERT: dict[int, ExpertId] = {v: k for k, v in EXPERT_TO_INT.items()}


##
# Normalization bounds derived directly from prone, stand, and kneel_reference.npz
##

def _compute_bounds(
  joint_names: tuple[str, ...],
  min_half_span: float = 0.35,
  margin: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
  """Compute symmetric (center, half_span) covering prone, stand, and kneel ranges."""
  ref = np.load(DEFAULT_KNEEL_REFERENCE)
  ref_names = [str(n) for n in ref["joint_names"]]
  ref_tbl = ref["joint_pos"]

  centers = np.zeros(len(joint_names), dtype=np.float32)
  scales = np.zeros(len(joint_names), dtype=np.float32)
  for idx, name in enumerate(joint_names):
    vals = [PRONE_JOINT_POS.get(name, 0.0), STAND_JOINT_POS.get(name, 0.0)]
    if name in ref_names:
      col = ref_tbl[:, ref_names.index(name)]
      vals.extend([float(col.min()), float(col.max())])
    lo, hi = min(vals), max(vals)
    centers[idx] = 0.5 * (lo + hi)
    scales[idx] = max(min_half_span, 0.5 * (hi - lo) + margin)
  return centers, scales


LEG_CENTER, LEG_SCALE = _compute_bounds(LEG_JOINTS, min_half_span=0.35, margin=0.10)
FOLD_CENTER, FOLD_SCALE = _compute_bounds(BODY_JOINTS, min_half_span=0.35, margin=0.10)
ARM_CENTER, ARM_SCALE = _compute_bounds(ARM_DEPLOY_NAMES, min_half_span=0.35, margin=0.10)


##
# Fold target that holds a braked end pose (label used while the RH-17 brakes are locked)
##

def _load_fold_hold_table() -> tuple[np.ndarray, np.ndarray]:
  """Return (measured, commanded) fold angles at the four-feet and upright-kneel ends, each (2, 2)."""
  ref = np.load(DEFAULT_KNEEL_REFERENCE)
  names = [str(n) for n in ref["joint_names"]]
  cols = [names.index(n) for n in BODY_JOINTS]
  measured = ref["joint_pos_actual"][[0, -1]][:, cols].astype(np.float32)
  commanded = ref["joint_pos"][[0, -1]][:, cols].astype(np.float32)
  return measured, commanded


FOLD_HOLD_MEASURED, FOLD_HOLD_TARGET = _load_fold_hold_table()


def hold_fold_target(fold_pos: np.ndarray) -> np.ndarray:
  """Commanded fold angles that hold the nearer end pose (four-feet or upright kneel).

  While the brakes are locked the Teacher's fold target is just the measured angle (the motor
  is off). A Student trained on that learns "target = wherever the fold is now", so if it ever
  opens the brake by mistake nothing pulls the fold back and the body sags. The label used
  instead is the fixed target that holds that end pose with the motors alone.

  Accepts absolute fold angles of shape (2,) or (N, 2).
  """
  fold_pos = np.asarray(fold_pos, dtype=np.float32)
  dist = np.sum((fold_pos[..., None, :] - FOLD_HOLD_MEASURED) ** 2, axis=-1)
  return FOLD_HOLD_TARGET[np.argmin(dist, axis=-1)]


##
# Encode / decode helpers for 5D user command and 21D unified hardware action
##

def encode_user_cmd(
  target_height: float,
  forward_vel: float,
  yaw_rate: float,
  target_posture: float,
  stop_flag: float | None = None,
) -> np.ndarray:
  """Pack high-level operator intent into the 5D float32 command seen by Student."""
  if stop_flag is None:
    stop_flag = 1.0 if (abs(forward_vel) < 1e-4 and abs(yaw_rate) < 1e-4) else 0.0
  return np.array(
    [target_height, forward_vel, yaw_rate, target_posture, stop_flag],
    dtype=np.float32,
  )


def encode_control(ctrl: JointControl) -> np.ndarray:
  """Encode a physical JointControl bundle into the normalized 21D student target."""
  out = np.zeros(ACTION_DIM, dtype=np.float32)
  out[0:12] = (ctrl.leg_pos - LEG_CENTER) / LEG_SCALE
  out[12:16] = ctrl.wheel_vel / WHEEL_VEL_SCALE
  fold_pos = hold_fold_target(ctrl.fold_pos) if ctrl.braked else ctrl.fold_pos
  out[16:18] = (fold_pos - FOLD_CENTER) / FOLD_SCALE
  arm_dep = np.array([ctrl.arm_pos[i] for i in ARM_DEPLOY_INDICES], dtype=np.float32)
  out[18:20] = (arm_dep - ARM_CENTER) / ARM_SCALE
  out[20] = 1.0 if ctrl.braked else 0.0
  return out


def decode_control(
  action_21: np.ndarray,
  current_fold_pos: np.ndarray,
  brake_is_logit: bool = False,
) -> JointControl:
  """Decode a 21D normalized student output back into physical 500 Hz JointControl."""
  leg_pos = (LEG_CENTER + LEG_SCALE * action_21[0:12]).astype(np.float32)
  wheel_vel = np.clip(
    WHEEL_VEL_SCALE * action_21[12:16], -M3508_MAX_RAD_S, M3508_MAX_RAD_S
  ).astype(np.float32)

  braked = bool(action_21[20] >= 0.0) if brake_is_logit else bool(action_21[20] >= 0.5)
  fold_pos = (
    current_fold_pos.astype(np.float32, copy=True)
    if braked
    else (FOLD_CENTER + FOLD_SCALE * action_21[16:18]).astype(np.float32)
  )

  # Populate arm_deploy and left_arm_deploy; keep pitch/roll wrists at 0.0 rad.
  arm_pos = np.zeros(len(ARM_JOINTS), dtype=np.float32)
  arm_dep = (ARM_CENTER + ARM_SCALE * action_21[18:20]).astype(np.float32)
  for k, arm_idx in enumerate(ARM_DEPLOY_INDICES):
    arm_pos[arm_idx] = arm_dep[k]

  return JointControl(
    leg_pos=leg_pos,
    wheel_vel=wheel_vel,
    fold_pos=fold_pos,
    arm_pos=arm_pos,
    braked=braked,
  )


def build_student_obs(
  proprio_hist: np.ndarray,
  user_cmd_5: np.ndarray,
) -> np.ndarray:
  """Flatten H history frames of 50D proprioception + current 5D user command.

  Omitting prev_action eliminates causal-confusion fixed points at trajectory pauses.

  Args:
    proprio_hist : (H, 50) oldest -> newest proprioception frames
    user_cmd_5   : (5,)    current user command
  Returns:
    1D float32 vector of length H * 50 + 5 (e.g. 255 for H=5, 55 for H=1).
  """
  return np.concatenate([proprio_hist.reshape(-1), user_cmd_5], axis=0).astype(
    np.float32, copy=False
  )
