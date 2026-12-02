"""shared action terms for p2_rl"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


##
# Fixed arm joint location to avoid arm random rotate on reset 
##

@dataclass(kw_only=True)
class FixedJointHoldActionCfg(ActionTermCfg):
  actuator_names: tuple[str, ...]
  """Actuator names to hold at their initial default_joint_pos."""

  def build(self, env: ManagerBasedRlEnv) -> FixedJointHoldAction:
    return FixedJointHoldAction(self, env)


class FixedJointHoldAction(ActionTerm):
  cfg: FixedJointHoldActionCfg
  _entity: Entity

  def __init__(self, cfg: FixedJointHoldActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    target_ids, target_names = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
    self._target_ids = torch.tensor(target_ids, device=self.device, dtype=torch.long)
    self._target_names = target_names
    # Freeze target to the robot's nominal default_joint_pos (e.g., stowed arms +-100 deg).
    self._hold_pos = self._entity.data.default_joint_pos[:, self._target_ids].clone()
    self._raw_actions = torch.zeros((self.num_envs, 0), device=self.device)

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  def process_actions(self, actions: torch.Tensor) -> None:
    # Zero-dim action: nothing from the policy to process.
    pass

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(self._hold_pos, joint_ids=self._target_ids)


##
# RH17 for Expert 1 and 2 should keep holding it brake - PD error 0 and torque output is 0
##

@dataclass(kw_only=True)
class BrakedFoldHoldActionCfg(ActionTermCfg):
  actuator_names: tuple[str, ...]
  """Body fold actuator names (BODY_JOINTS)."""

  def build(self, env: ManagerBasedRlEnv) -> BrakedFoldHoldAction:
    return BrakedFoldHoldAction(self, env)


class BrakedFoldHoldAction(ActionTerm):
  cfg: BrakedFoldHoldActionCfg
  _entity: Entity

  def __init__(self, cfg: BrakedFoldHoldActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    target_ids, target_names = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
    self._target_ids = torch.tensor(target_ids, device=self.device, dtype=torch.long)
    self._target_names = target_names
    self._raw_actions = torch.zeros((self.num_envs, 0), device=self.device)

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  def process_actions(self, actions: torch.Tensor) -> None:
    pass

  def apply_actions(self) -> None:
    # Target == current position -> PD torque stays ~0 N*m while brakes hold the load.
    held_pos = self._entity.data.joint_pos[:, self._target_ids]
    self._entity.set_joint_position_target(held_pos, joint_ids=self._target_ids)
  
  # reset use the default angles directly not all 0s 
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    held_pos = self._entity.data.joint_pos[ids][:, self._target_ids]
    self._entity.set_joint_position_target(
      held_pos, joint_ids=self._target_ids, env_ids=ids
    )

