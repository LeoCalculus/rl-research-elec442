"""Commands for target base height."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True) # enforce keyword & gen init
class HeightCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  min_height: float = PRONE_HEIGHT
  max_height: float = STAND_HEIGHT
  ramp_speed: float = 0.15 # approaching target with moderate speed
  # need to ensure at both ends it can transit to expert 2
  prone_prob: float = 0.2 # prob of sample prone
  stand_prob: float = 0.4 # prob of sample full stand

  def build(self, env: ManagerBasedRlEnv) -> HeightCommand:
    return HeightCommand(self, env)


class HeightCommand(CommandTerm):
  # handle command
  cfg: HeightCommandCfg

  # inherit from previous cfg
  def __init__(self, cfg: HeightCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if cfg.min_height >= cfg.max_height:
      raise ValueError("min_height must be strictly smaller than max_height.")
    if cfg.prone_prob + cfg.stand_prob > 1.0:
      raise ValueError("prone_prob + stand_prob must not exceed 1.0.")

    self.robot: Entity = env.scene[cfg.entity_name]
    self.target = torch.full((self.num_envs,), cfg.min_height, device=self.device)
    self.reference = self.target.clone()
    self.reference_rate = torch.zeros(self.num_envs, device=self.device)
    self._just_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) # at step 0, href at initial h 
    self.metrics["height_error"] = torch.zeros(self.num_envs, device=self.device)

  @property # use commands as variable every time read the latest
  def command(self) -> torch.Tensor:
    return torch.stack([self.reference, self.target], dim=-1)

  @property
  def base_height(self) -> torch.Tensor:
    # base height from robot to env ground
    return self.robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]

  @property
  def height_rate(self) -> torch.Tensor:
    # rate of updating the height
    return self.robot.data.root_link_lin_vel_w[:, 2]

  def set_target(
    self, height: torch.Tensor, env_ids: torch.Tensor | slice = slice(None)
  ) -> None:
    # set target height with clamp
    self.target[env_ids] = height.clamp(self.cfg.min_height, self.cfg.max_height)

  def start_at(self, env_ids: torch.Tensor, height: torch.Tensor) -> None:
    # reference height at reset pose height
    self.reference[env_ids] = height.clamp(self.cfg.min_height, self.cfg.max_height)
    self.reference_rate[env_ids] = 0.0
    self._just_reset[env_ids] = True

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    pick = torch.rand(n, device=self.device)
    # sample height with given probability for training
    height = torch.empty(n, device=self.device).uniform_(
      self.cfg.min_height, self.cfg.max_height
    )
    height[pick < self.cfg.prone_prob] = self.cfg.min_height
    height[pick >= 1.0 - self.cfg.stand_prob] = self.cfg.max_height
    self.set_target(height, env_ids)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      # Explicit reset(): start_at() already placed reference at the reset height.
      self._just_reset[env_ids] = False
      return
    dt = self._env.step_dt
    max_step = self.cfg.ramp_speed * dt
    delta = (self.target - self.reference).clamp(-max_step, max_step)
    # update correspondingly -> fail(with reset sig): 0; else keep update
    delta = torch.where(self._just_reset, torch.zeros_like(delta), delta)
    self.reference += delta
    self.reference_rate = delta / dt
    # clear flag
    self._just_reset.zero_()

  def _update_metrics(self) -> None:
    error = (self.base_height - self.reference).abs()
    self.metrics["height_error"] += error / self._env.max_episode_length