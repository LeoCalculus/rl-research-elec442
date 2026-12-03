"""Expert identifiers, 4 actor-input buffers, .pt loader, and action decoders."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import math

from p2_rl.p2.p2_constants import (
  ARM_JOINTS,
  BODY_JOINTS,
  LEG_JOINTS,
  PRONE_JOINT_POS,
  STAND_JOINT_POS,
  WHEEL_JOINTS,
)

from .p2_plant import JointControl, M3508_MAX_RAD_S, PROPRIO_DIM

if TYPE_CHECKING:
  from .p2_plant import P2Plant


##
# Expert registry and default checkpoint paths
##

class ExpertId(Enum):
  """The four specialist experts coordinated by the state machine."""

  E1_PRONE_STAND = "expert1_prone_stand"
  E2_LOCOMOTION = "expert2_locomotion"
  E3_FOUR_TO_STAND = "expert3_four_to_stand"
  E4_STAND_TO_FOUR = "expert4_stand_to_four"


_PKG_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINTS: dict[ExpertId, Path] = {
  ExpertId.E1_PRONE_STAND: (
    _PKG_ROOT / "expert1_prone_stand" / "checkpoint" / "hstd08_iter4999_level_stand.pt"
  ),
  ExpertId.E2_LOCOMOTION: (
    _PKG_ROOT / "expert2_locomotion" / "checkpoint" / "hipfix2_iter4999.pt"
  ),
  ExpertId.E3_FOUR_TO_STAND: (
    _PKG_ROOT / "expert3_four_to_stand" / "checkpoint" / "expert3_iter4999.pt"
  ),
  ExpertId.E4_STAND_TO_FOUR: (
    _PKG_ROOT / "expert4_stand_to_four" / "checkpoint" / "expert4_iter4999.pt"
  ),
}

DEFAULT_KNEEL_REFERENCE = _PKG_ROOT / "p2" / "data" / "kneel_reference.npz"


##
# Actor specifications: exact input / output dimensions and action scales per expert
##

@dataclass(frozen=True)
class ExpertSpec:
  """Static I/O layout for one expert policy (matching its env_cfg.py)."""

  action_dim: int
  command_dim: int

  @property
  def obs_dim(self) -> int:
    return PROPRIO_DIM + self.action_dim + self.command_dim


EXPERT_SPECS: dict[ExpertId, ExpertSpec] = {
  ExpertId.E1_PRONE_STAND:   ExpertSpec(action_dim=12, command_dim=2), # 50 + 12 + 2 = 64
  ExpertId.E2_LOCOMOTION:    ExpertSpec(action_dim=16, command_dim=6), # 50 + 16 + 6 = 72
  ExpertId.E3_FOUR_TO_STAND: ExpertSpec(action_dim=18, command_dim=3), # 50 + 18 + 3 = 71
  ExpertId.E4_STAND_TO_FOUR: ExpertSpec(action_dim=18, command_dim=3), # 50 + 18 + 3 = 71
}

# Shared midpoint and scale for pure-RL leg actions in Expert 1 and Expert 2.
MID_LEG_POS = np.array(
  [0.5 * (PRONE_JOINT_POS.get(n, 0.0) + STAND_JOINT_POS.get(n, 0.0)) for n in LEG_JOINTS],
  dtype=np.float32,
)
E12_LEG_SCALE = np.array(
  [0.25 if n.endswith("_hip_swing") else 0.8 for n in LEG_JOINTS],
  dtype=np.float32,
)
E2_WHEEL_SCALE = 20.0

# Tight residual scales for trajectory-tracking Expert 3 and Expert 4.
E34_LEG_SCALE = np.array(
  [0.08 if n.endswith("_hip_swing") else 0.15 for n in LEG_JOINTS],
  dtype=np.float32,
)
E34_WHEEL_SCALE = 3.0
E34_FOLD_SCALE = 0.10


##
# Four actor observation buffers: dedicated storage prepared for each expert
##

class ActorBuffers:
  """Stores each expert's assembled actor input vector and previous normalized action."""

  def __init__(self) -> None:
    # Previous normalized action per expert (fed back as 'actions' term in actor obs).
    self.last_action: dict[ExpertId, np.ndarray] = {
      eid: np.zeros(spec.action_dim, dtype=np.float32)
      for eid, spec in EXPERT_SPECS.items()
    }
    # Assembled actor input vectors ready to feed directly into each .pt network.
    self.obs: dict[ExpertId, np.ndarray] = {
      eid: np.zeros(spec.obs_dim, dtype=np.float32)
      for eid, spec in EXPERT_SPECS.items()
    }

  def reset(self, plant: P2Plant) -> None:
    """Zero residual buffers and seed E1/E2 leg action memory from current physical pose."""
    leg_act = ((plant.leg_pos - MID_LEG_POS) / E12_LEG_SCALE).astype(np.float32)
    self.last_action[ExpertId.E1_PRONE_STAND][:] = leg_act
    self.last_action[ExpertId.E2_LOCOMOTION][:12] = leg_act
    self.last_action[ExpertId.E2_LOCOMOTION][12:] = 0.0
    self.last_action[ExpertId.E3_FOUR_TO_STAND][:] = 0.0
    self.last_action[ExpertId.E4_STAND_TO_FOUR][:] = 0.0
    for buf in self.obs.values():
      buf.fill(0.0)

  def sync_on_switch(self, old_id: ExpertId, new_id: ExpertId, plant: P2Plant) -> None:
    """Prevent action-history step jumps when handing off between experts."""
    if old_id == new_id:
      return
    if new_id in (ExpertId.E1_PRONE_STAND, ExpertId.E2_LOCOMOTION):
      # E1 and E2 share identical MID_LEG_POS and E12_LEG_SCALE for the 12 leg joints.
      if old_id in (ExpertId.E1_PRONE_STAND, ExpertId.E2_LOCOMOTION):
        leg_act = self.last_action[old_id][:12].copy()
      else:
        leg_act = ((plant.leg_pos - MID_LEG_POS) / E12_LEG_SCALE).astype(np.float32)
      self.last_action[new_id][:12] = leg_act
      if new_id == ExpertId.E2_LOCOMOTION:
        self.last_action[new_id][12:] = 0.0
    else:
      # E3 / E4 are residual policies around kneel_reference: neutral start is 0.
      self.last_action[new_id][:] = 0.0

  def pack_all(
    self,
    proprio: np.ndarray,
    commands: dict[ExpertId, np.ndarray],
  ) -> dict[ExpertId, np.ndarray]:
    """Assemble all four actor input vectors: [proprio(50), last_action, command]."""
    assert proprio.shape == (PROPRIO_DIM,), f"Expected 50D proprio, got {proprio.shape}"
    for eid, spec in EXPERT_SPECS.items():
      cmd = commands[eid]
      assert cmd.shape == (spec.command_dim,), f"{eid.name} cmd shape mismatch: {cmd.shape}"
      buf = self.obs[eid]
      buf[:PROPRIO_DIM] = proprio
      act_end = PROPRIO_DIM + spec.action_dim
      buf[PROPRIO_DIM:act_end] = self.last_action[eid]
      buf[act_end:] = cmd
    return self.obs


##
# Kneel reference trajectory lookup (shared feedforward table for E3 forward & E4 reverse)
##

class KneelReferenceTable:
  """Interpolates smoothed PD motor targets from kneel_reference.npz for E3 / E4."""

  def __init__(self, path: Path = DEFAULT_KNEEL_REFERENCE):
    if not path.exists():
      raise FileNotFoundError(
        f"Kneel reference not found at {path}. Run scripts/build_kneel_reference.py first."
      )
    data = np.load(path)
    self.row_time = float(data["step"])
    names = [str(n) for n in data["joint_names"]]
    target_table = data["joint_pos"].astype(np.float32)
    actual_table = data["joint_pos_actual"].astype(np.float32)
    self.num_rows = len(target_table)
    self.duration = (self.num_rows - 1) * self.row_time

    def _select(table: np.ndarray, wanted: tuple[str, ...], defaults: dict[str, float]) -> np.ndarray:
      out = np.zeros((self.num_rows, len(wanted)), dtype=np.float32)
      for col, jname in enumerate(wanted):
        if jname in names:
          out[:, col] = table[:, names.index(jname)]
        else:
          out[:, col] = defaults.get(jname, 0.0)
      return out

    self.leg_targets = _select(target_table, LEG_JOINTS, PRONE_JOINT_POS)
    self.fold_targets = _select(target_table, BODY_JOINTS, PRONE_JOINT_POS)
    self.arm_targets = _select(target_table, ARM_JOINTS, PRONE_JOINT_POS)
    self.fold_actual = _select(actual_table, BODY_JOINTS, PRONE_JOINT_POS)

  def _interp(self, table: np.ndarray, phase: float) -> np.ndarray:
    p = max(0.0, min(self.duration, phase)) / self.row_time
    i0 = min(int(math.floor(p)), self.num_rows - 2)
    alpha = p - i0
    return (table[i0] + alpha * (table[i0 + 1] - table[i0])).astype(np.float32)

  def targets_at(self, phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (leg_pos[12], fold_pos[2], arm_pos[6]) feedforward targets at phase (s)."""
    return (
      self._interp(self.leg_targets, phase),
      self._interp(self.fold_targets, phase),
      self._interp(self.arm_targets, phase),
    )

  def actual_fold_at(self, phase: float) -> np.ndarray:
    """Return expected physical fold angles (2,) at phase for brake-engagement checks."""
    return self._interp(self.fold_actual, phase)


##
# Standalone PyTorch .pt actor loader (no rsl_rl runner dependency needed)
##

class LoadedExpert(nn.Module):
  """Deterministic MLP inference wrapper matching rsl_rl actor_state_dict layout."""

  def __init__(self, ckpt_path: Path | str, expected_obs: int, expected_act: int, device: str = "cpu"):
    super().__init__()
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd = ckpt["actor_state_dict"]

    obs_dim = int(sd["obs_normalizer._mean"].shape[-1])
    act_dim = int(sd["mlp.6.weight"].shape[0])
    if obs_dim != expected_obs or act_dim != expected_act:
      raise ValueError(
        f"Checkpoint {ckpt_path} has shape ({obs_dim} -> {act_dim}), "
        f"expected ({expected_obs} -> {expected_act})."
      )

    # Input observation normalizer learned during PPO training (frozen in eval mode).
    self.register_buffer("obs_mean", sd["obs_normalizer._mean"].squeeze(0).float())
    self.register_buffer("obs_std", sd["obs_normalizer._std"].squeeze(0).float())

    # Hidden layer sizes read directly from checkpoint weights (default 512 -> 256 -> 128).
    h0 = int(sd["mlp.0.weight"].shape[0])
    h1 = int(sd["mlp.2.weight"].shape[0])
    h2 = int(sd["mlp.4.weight"].shape[0])
    self.mlp = nn.Sequential(
      nn.Linear(obs_dim, h0),
      nn.ELU(),
      nn.Linear(h0, h1),
      nn.ELU(),
      nn.Linear(h1, h2),
      nn.ELU(),
      nn.Linear(h2, act_dim),
    )
    mlp_sd = {k.removeprefix("mlp."): v for k, v in sd.items() if k.startswith("mlp.")}
    self.mlp.load_state_dict(mlp_sd)
    self.device = torch.device(device)
    self.to(self.device).eval()

  @torch.no_grad()
  def infer(self, obs_np: np.ndarray) -> np.ndarray:
    """Run one deterministic forward pass on a 1D float32 actor observation vector."""
    x = torch.from_numpy(obs_np).to(self.device, dtype=torch.float32)
    x = (x - self.obs_mean) / (self.obs_std + 1e-8)
    return self.mlp(x).cpu().numpy().astype(np.float32, copy=False)


##
# Expert bank: manages loaded .pt slots (or PD-only standby) and decodes to JointControl
##

class ExpertBank:
  """Holds the 4 expert policy slots and converts normalized outputs to JointControl.

  When a slot is None (e.g. PD-only bring-up before all checkpoints are ready),
  compute_control() holds the standby PD target cleanly without touching any .pt file.
  """

  def __init__(
    self,
    checkpoints: dict[ExpertId, Path | str | None] | None = None,
    kneel_ref: KneelReferenceTable | None = None,
    device: str = "cpu",
  ):
    self.kneel_ref = kneel_ref or KneelReferenceTable()
    self.policies: dict[ExpertId, LoadedExpert | None] = {eid: None for eid in ExpertId}
    if checkpoints:
      for eid, path in checkpoints.items():
        if path is not None:
          spec = EXPERT_SPECS[eid]
          self.policies[eid] = LoadedExpert(
            path, expected_obs=spec.obs_dim, expected_act=spec.action_dim, device=device
          )

  def has_policy(self, eid: ExpertId) -> bool:
    return self.policies[eid] is not None

  @property
  def any_loaded(self) -> bool:
    return any(p is not None for p in self.policies.values())

  def compute_control(
    self,
    active: ExpertId,
    buffers: ActorBuffers,
    plant: P2Plant,
    standby_ctrl: JointControl,
    phase: float,
    braked: bool,
  ) -> JointControl:
    """Infer active expert (if loaded) and decode into a 50 Hz JointControl bundle."""
    policy = self.policies[active]
    if policy is None:
      # PD-only interface mode: hold initial/standby pose cleanly with brakes locked.
      return JointControl(
        leg_pos=standby_ctrl.leg_pos.copy(),
        wheel_vel=np.zeros(len(WHEEL_JOINTS), dtype=np.float32),
        fold_pos=standby_ctrl.fold_pos.copy(),
        arm_pos=standby_ctrl.arm_pos.copy(),
        braked=True,
      )

    # Run deterministic .pt forward pass and update that expert's action history.
    raw = policy.infer(buffers.obs[active])
    buffers.last_action[active][:] = raw
    return self.decode_action(active, raw, plant, phase=phase, braked=braked)

  def decode_action(
    self,
    active: ExpertId,
    action: np.ndarray,
    plant: P2Plant,
    phase: float,
    braked: bool,
  ) -> JointControl:
    """Convert an expert's normalized output vector into low-level JointControl."""
    if active == ExpertId.E1_PRONE_STAND:
      return JointControl(
        leg_pos=(MID_LEG_POS + E12_LEG_SCALE * action[:12]).astype(np.float32),
        wheel_vel=np.zeros(len(WHEEL_JOINTS), dtype=np.float32),
        fold_pos=plant.fold_pos,
        arm_pos=plant.default_arm_pos.copy(),
        braked=True,
      )

    if active == ExpertId.E2_LOCOMOTION:
      wheel_v = np.clip(E2_WHEEL_SCALE * action[12:16], -M3508_MAX_RAD_S, M3508_MAX_RAD_S)
      return JointControl(
        leg_pos=(MID_LEG_POS + E12_LEG_SCALE * action[:12]).astype(np.float32),
        wheel_vel=wheel_v.astype(np.float32),
        fold_pos=plant.fold_pos,
        arm_pos=plant.default_arm_pos.copy(),
        braked=True,
      )

    # Expert 3 (forward) and Expert 4 (reverse): residual targets around kneel_reference.
    leg_ref, fold_ref, arm_ref = self.kneel_ref.targets_at(phase)
    leg_pos = (leg_ref + E34_LEG_SCALE * action[:12]).astype(np.float32)
    wheel_v = np.clip(E34_WHEEL_SCALE * action[12:16], -M3508_MAX_RAD_S, M3508_MAX_RAD_S)
    fold_pos = (
      plant.fold_pos if braked else (fold_ref + E34_FOLD_SCALE * action[16:18]).astype(np.float32)
    )
    return JointControl(
      leg_pos=leg_pos,
      wheel_vel=wheel_v.astype(np.float32),
      fold_pos=fold_pos,
      arm_pos=arm_ref,
      braked=braked,
    )
