"""Residual reference-tracking action terms for Expert 3 (and Expert 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

  from .commands import TransformCommand


@dataclass(kw_only=True)
class ReferenceResidualJointPositionActionCfg(JointPositionActionCfg):
  """Target = q_ref(phase) + scale * action - encoder_bias."""

  command_name: str
  use_default_offset: bool = False

  def build(self, env: ManagerBasedRlEnv) -> ReferenceResidualJointPositionAction:
    return ReferenceResidualJointPositionAction(self, env)


class ReferenceResidualJointPositionAction(JointPositionAction):
  cfg: ReferenceResidualJointPositionActionCfg

  def apply_actions(self) -> None:
    command: TransformCommand = self._env.command_manager.get_term(self.cfg.command_name)  # type: ignore[assignment]
    reference = command.target_joint_pos[:, self._target_ids]
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    target = reference + self._processed_actions - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    # Seed target with post-reset joint position so delayed actuators do not kick on step 0.
    held = self._entity.data.joint_pos[ids][:, self._target_ids]
    self._entity.set_joint_position_target(held, joint_ids=self._target_ids, env_ids=ids)


@dataclass(kw_only=True)
class FoldResidualPositionActionCfg(ReferenceResidualJointPositionActionCfg):
  """Body fold target: q_ref + scale * action when unbraked; current angle when braked."""

  def build(self, env: ManagerBasedRlEnv) -> FoldResidualPositionAction:
    return FoldResidualPositionAction(self, env)


class FoldResidualPositionAction(ReferenceResidualJointPositionAction):
  cfg: FoldResidualPositionActionCfg

  def apply_actions(self) -> None:
    command: TransformCommand = self._env.command_manager.get_term(self.cfg.command_name)  # type: ignore[assignment]
    reference = command.target_joint_pos[:, self._target_ids]
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    driven = reference + self._processed_actions - encoder_bias
    # While mechanical brakes are engaged, hold PD error at 0 so motor torque stays ~0 N*m.
    held = self._entity.data.joint_pos[:, self._target_ids]
    target = torch.where(command.braked[:, None], held, driven)
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


@dataclass(kw_only=True)
class ReferenceArmTrackActionCfg(ActionTermCfg):
  """Zero-dim action that deterministically tracks arm_deploy along the kneel reference."""

  actuator_names: tuple[str, ...]
  command_name: str

  def build(self, env: ManagerBasedRlEnv) -> ReferenceArmTrackAction:
    return ReferenceArmTrackAction(self, env)


class ReferenceArmTrackAction(ActionTerm):
  cfg: ReferenceArmTrackActionCfg
  _entity: Entity

  def __init__(self, cfg: ReferenceArmTrackActionCfg, env: ManagerBasedRlEnv):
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
    command: TransformCommand = self._env.command_manager.get_term(self.cfg.command_name)  # type: ignore[assignment]
    target = command.target_joint_pos[:, self._target_ids]
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    held = self._entity.data.joint_pos[ids][:, self._target_ids]
    self._entity.set_joint_position_target(held, joint_ids=self._target_ids, env_ids=ids)
