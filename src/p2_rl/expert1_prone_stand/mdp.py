"""Reward, observation, and reset terms for Expert 1."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, sample_uniform

from p2_rl.p2.p2_constants import (
  PRONE_HEIGHT,
  PRONE_JOINT_POS,
  STAND_HEIGHT,
  STAND_JOINT_POS,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.sensor import ContactSensor

  from .commands import HeightCommand

_ROBOT = SceneEntityCfg("robot")

def _command(env: ManagerBasedRlEnv, command_name: str) -> HeightCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]

def _pose_vector(asset: Entity, pose: dict[str, float], device: torch.device) -> torch.Tensor:
  """Build a full joint-position vector ordered by asset.joint_names."""
  return torch.tensor(
    [pose.get(name, 0.0) for name in asset.joint_names],
    device=device,
    dtype=torch.float32,
  )
  
##
# Reset event.
##

def reset_to_start_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  prone_prob: float,
  xy_range: float,
  drop: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Reset envs to prone (with probability prone_prob) or standing pose."""
  asset: Entity = env.scene[asset_cfg.name]
  command = _command(env, command_name)
  n = len(env_ids)

  # beginning position can be prone or standing
  start_stand = torch.rand(n, device=env.device) >= prone_prob
  prone_q = _pose_vector(asset, PRONE_JOINT_POS, env.device)
  stand_q = _pose_vector(asset, STAND_JOINT_POS, env.device)
  joint_pos = torch.where(start_stand[:, None], stand_q[None, :], prone_q[None, :])
  asset.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)

  start_height = torch.where(
    start_stand,
    torch.full((n,), STAND_HEIGHT, device=env.device),
    torch.full((n,), PRONE_HEIGHT, device=env.device),
  )

  # put the reset robot back to original place and reset the speed
  pos = env.scene.env_origins[env_ids].clone()
  pos[:, :2] += sample_uniform(-xy_range, xy_range, (n, 2), env.device)
  pos[:, 2] += start_height + drop # avoid stuck in plane
  yaw = sample_uniform(-math.pi, math.pi, (n,), env.device)
  quat = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
  # write pose in terms of (x,y,z,qw,qx,qy,qz)
  asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)

  # Sync the height ramp reference to the chosen reset height.
  command.start_at(env_ids, start_height)

##
# Critic observation 
##

# simulator perspective obtain the data used for reward calculation
def base_height(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  # get height from simulator
  return _command(env, command_name).base_height[:, None]

# get center of mass height 
def com_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  com_z = asset.data.data.subtree_com[:, asset.indexing.root_body_id, 2]
  ground_z = env.scene.env_origins[:, 2]
  return (com_z - ground_z)[:, None]

# 
def com_offset_from_wheels(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Horizontal COM offset from the 4-wheel center in the base heading frame, shape (B, 2)."""
  asset: Entity = env.scene[asset_cfg.name]
  com_xy = asset.data.data.subtree_com[:, asset.indexing.root_body_id, :2]
  wheel_center = asset.data.site_pos_w[:, asset_cfg.site_ids, :2].mean(dim=1)
  dx, dy = (com_xy - wheel_center).unbind(dim=-1)
  heading = asset.data.heading_w # where the head facing 
  cos_h, sin_h = torch.cos(heading), torch.sin(heading)
  # need rotate back to its own coordinate system
  return torch.stack([cos_h * dx + sin_h * dy, -sin_h * dx + cos_h * dy], dim=-1)


##
# Task & posture rewards calculations
##

# do not use limbs to stand, only wheels
def wheels_on_ground(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1.0 while all four main tyres contact the ground, else 0.0."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).all(dim=-1).float()

# following the height will get reward
def height_tracking(
  env: ManagerBasedRlEnv, command_name: str, std: float, sensor_name: str
) -> torch.Tensor:
  """exp(-(h - h_ref)^2 / std^2), paid only when all four tyres touch the ground."""
  command = _command(env, command_name)
  error = command.base_height - command.reference
  return torch.exp(-torch.square(error) / std**2) * wheels_on_ground(env, sensor_name)


def foot_x_tracking(
  env: ManagerBasedRlEnv,
  std: float,
  front_x: float,
  rear_x: float,
  front_cfg: SceneEntityCfg,
  rear_cfg: SceneEntityCfg,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  # locate where the foot should be, reward with correct foot place
  asset: Entity = env.scene[asset_cfg.name]
  base_xy = asset.data.root_link_pos_w[:, :2]
  heading = asset.data.heading_w
  cos_h, sin_h = torch.cos(heading)[:, None], torch.sin(heading)[:, None]

  front_rel = asset.data.site_pos_w[:, front_cfg.site_ids, :2] - base_xy[:, None, :]
  rear_rel = asset.data.site_pos_w[:, rear_cfg.site_ids, :2] - base_xy[:, None, :]
  front_local_x = cos_h * front_rel[..., 0] + sin_h * front_rel[..., 1]
  rear_local_x = cos_h * rear_rel[..., 0] + sin_h * rear_rel[..., 1]

  err_sq = torch.cat(
    [torch.square(front_local_x - front_x), torch.square(rear_local_x - rear_x)],
    dim=1,
  )
  return torch.exp(-torch.mean(err_sq, dim=1) / std**2)

# reward for following ramp
def rise_with_ramp(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(v_z - dh_ref/dt)^2: rise and crouch smoothly with the ramp, no hopping."""
  command = _command(env, command_name)
  return torch.square(command.height_rate - command.reference_rate)

# all hip expected not to deviate from original position
def hip_deviation(
  env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """mean((q_hip / std)^2): keep all four hip swings vertical (nominal 0 rad)."""
  asset: Entity = env.scene[asset_cfg.name]
  q_hip = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return torch.mean(torch.square(q_hip) / std**2, dim=1)

# keep symmetry both side (balance) will get reward
def mirror_asymmetry(
  env: ManagerBasedRlEnv,
  right_cfg: SceneEntityCfg,
  left_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """sum((q_right + q_left)^2): left leg axes mirror right leg axes."""
  asset: Entity = env.scene[right_cfg.name]
  q_right = asset.data.joint_pos[:, right_cfg.joint_ids]
  q_left = asset.data.joint_pos[:, left_cfg.joint_ids]
  return torch.sum(torch.square(q_right + q_left), dim=1)

##
# Balance and stillness rewards: reward for existence
##

def com_over_wheels(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Squared horizontal distance of the COM from the 4-wheel center."""
  return torch.sum(torch.square(com_offset_from_wheels(env, asset_cfg)), dim=1)

# penalty if shiftig on plane
def planar_speed_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Squared horizontal base speed (commanded speed is 0 in Expert 1)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_lin_vel_w[:, :2]), dim=1)

# penalty if shiftig on plane
class planar_acc_l2:
  """Squared horizontal base acceleration from finite-differenced base velocity."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.previous = torch.zeros(env.num_envs, 2, device=env.device)

  def __call__(
    self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    velocity = asset.data.root_link_lin_vel_w[:, :2]
    acc = (velocity - self.previous) / env.step_dt
    self.previous = velocity.clone()
    return torch.sum(torch.square(acc), dim=1)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.previous[env_ids] = 0.0