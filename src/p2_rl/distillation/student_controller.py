"""Standalone Method B (Student MLP) controller for interactive viewer and benchmarks.

Implements the exact same reset() / step(user_cmd) -> JointControl interface as
A0StateMachine and A1StateMachine, using ONLY ONE StudentMlpPolicy checkpoint —
zero expert policies, zero kneel_reference.npz, zero phase clock, and zero FSM guards.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from p2_rl.statemachine.a0_fsm import PostureMode, UserCommand
from p2_rl.statemachine.p2_plant import JointControl, POLICY_DT, PROPRIO_DIM

from .codec import build_student_obs, decode_control, encode_user_cmd
from .mlp.model import StudentMlpPolicy

if TYPE_CHECKING:
  from p2_rl.statemachine.p2_plant import P2Plant


DEFAULT_STUDENT_DIR = Path(__file__).resolve().parent / "mlp" / "checkpoint"

# Brake hysteresis. The Student cannot observe the brake state, so near a transform's start
# or end its brake output hovers around 0.5 and a single 0.5 threshold makes the RH-17 brakes
# chatter. The brake only closes above BRAKE_ON_PROB and only opens below BRAKE_OFF_PROB.
BRAKE_ON_PROB = 0.7
BRAKE_OFF_PROB = 0.3


def find_default_student_checkpoint() -> Path:
  """Prefer Stage 3 PPO -> Stage 2 DAgger -> Stage 1 BC checkpoint if present."""
  candidates = (
    DEFAULT_STUDENT_DIR / "student_ppo_best.pt",
    DEFAULT_STUDENT_DIR / "student_dagger_best.pt",
    DEFAULT_STUDENT_DIR / "student_bc_best.pt",
    DEFAULT_STUDENT_DIR / "student_bc_last.pt",
  )
  for path in candidates:
    if path.exists():
      return path
  return DEFAULT_STUDENT_DIR / "student_bc_best.pt"


class StudentController:
  """Closed-loop single-policy controller wrapping StudentMlpPolicy (Method B)."""

  def __init__(
    self,
    plant: P2Plant,
    ckpt_path: Path | str | None = None,
    device: str = "cpu",
  ):
    self.plant = plant
    self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else find_default_student_checkpoint()
    if not self.ckpt_path.exists():
      raise FileNotFoundError(
        f"Student checkpoint not found at {self.ckpt_path}. "
        "Run python -m p2_rl.distillation.mlp.train_bc first."
      )
    self.policy, self.meta = StudentMlpPolicy.load_checkpoint(self.ckpt_path, device=device)
    self.history_len: int = self.policy.cfg.history_len

    # Rolling pure-proprioception buffer of length H: oldest -> newest (no prev_action!)
    self._prop_hist = np.zeros((self.history_len, PROPRIO_DIM), dtype=np.float32)

    # Latched target posture (0.0 = FOUR_FEET, 1.0 = KNEEL_STAND) toggled by V / H keys.
    self.target_posture: float = 0.0
    self.posture: PostureMode = PostureMode.FOUR_FEET
    self.last_brake_prob: float = 1.0

    self.reset(pose="prone")

  def sync_from_plant(self, target_posture: float | None = None) -> None:
    """Seed rolling proprioception history from current live plant state."""
    prop0 = self.plant.read_proprio()
    self._prop_hist[:] = prop0[None, :]
    if target_posture is not None:
      self.target_posture = float(target_posture)
    self.posture = PostureMode.KNEEL_STAND if self.target_posture >= 0.5 else PostureMode.FOUR_FEET
    self.last_brake_prob = 1.0 if self.plant.braked else 0.0

  def reset(self, pose: str = "prone") -> JointControl:
    """Reset plant to prone or stand pose and seed all H proprioception frames."""
    ctrl0 = self.plant.reset(pose=pose)
    self.target_posture = 0.0
    self.sync_from_plant(target_posture=0.0)
    return ctrl0

  def step(self, user_cmd: UserCommand, dt: float = POLICY_DT) -> JointControl:
    """Run one 50 Hz forward pass of the single Student MLP and decode JointControl."""
    del dt
    if user_cmd.request_kneel:
      self.target_posture = 1.0
    elif user_cmd.request_four_feet:
      self.target_posture = 0.0
    self.posture = PostureMode.KNEEL_STAND if self.target_posture >= 0.5 else PostureMode.FOUR_FEET

    # Shift H-frame rolling proprioception history and append latest sensor frame.
    prop = self.plant.read_proprio()
    if self.history_len > 1:
      self._prop_hist[:-1] = self._prop_hist[1:]
    self._prop_hist[-1] = prop

    # Pack 5D user command matching collect_data.py exactly.
    u_cmd_5 = encode_user_cmd(
      target_height=user_cmd.target_height,
      forward_vel=user_cmd.forward_vel,
      yaw_rate=user_cmd.yaw_rate,
      target_posture=self.target_posture,
    )
    obs = build_student_obs(self._prop_hist, u_cmd_5)

    # Single neural network forward pass (no experts, no phase clock, no FSM!).
    act_21 = self.policy.act_deterministic(obs)
    self.last_brake_prob = float(act_21[20])
    threshold = BRAKE_OFF_PROB if self.plant.braked else BRAKE_ON_PROB
    act_21[20] = 1.0 if self.last_brake_prob >= threshold else 0.0
    return decode_control(act_21, current_fold_pos=self.plant.fold_pos, brake_is_logit=False)
