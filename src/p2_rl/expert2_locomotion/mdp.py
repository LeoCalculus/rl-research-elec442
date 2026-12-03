"""Reward, observation, and reset terms for Expert 2 (P2 locomotion)."""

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

  from .commands import LocomotionCommand

_ROBOT = SceneEntityCfg("robot")


def _command(env: ManagerBasedRlEnv, command_name: str) -> LocomotionCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]


def _pose_vector(
  asset: Entity, pose: dict[str, float], device: torch.device
) -> torch.Tensor:
  """Build a full joint-position vector ordered by asset.joint_names."""
  return torch.tensor(
    [pose.get(name, 0.0) for name in asset.joint_names],
    device=device,
    dtype=torch.float32,
  )


##
# Reset event: spawn upright on all four wheels ready to roll
##

def reset_to_start_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  stand_prob: float = 1.0,
  xy_range: float = 0.1,
  drop: float = 0.005,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Reset envs to standing (with probability stand_prob) or prone pose."""
  asset: Entity = env.scene[asset_cfg.name]
  command = _command(env, command_name)
  n = len(env_ids)

  # Expert 2 defaults to starting upright so rollouts immediately practice locomotion
  start_stand = torch.rand(n, device=env.device) < stand_prob
  prone_q = _pose_vector(asset, PRONE_JOINT_POS, env.device)
  stand_q = _pose_vector(asset, STAND_JOINT_POS, env.device)
  joint_pos = torch.where(start_stand[:, None], stand_q[None, :], prone_q[None, :])
  asset.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)

  start_height = torch.where(
    start_stand,
    torch.full((n,), STAND_HEIGHT, device=env.device),
    torch.full((n,), PRONE_HEIGHT, device=env.device),
  )

  # place robot at env origin with small random xy jitter, clearance drop, and random yaw
  pos = env.scene.env_origins[env_ids].clone()
  pos[:, :2] += sample_uniform(-xy_range, xy_range, (n, 2), env.device)
  pos[:, 2] += start_height + drop # avoid initial tyre penetration into ground
  yaw = sample_uniform(-math.pi, math.pi, (n,), env.device)
  quat = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
  # write root pose as (x, y, z, qw, qx, qy, qz) and zero 6D velocity
  asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(
    torch.zeros(n, 6, device=env.device), env_ids=env_ids
  )

  # sync command references to the reset height and zero initial speed/yaw rate
  command.start_at(env_ids, start_height)


##
# Critic observations: simulator ground truth used only during training
##

def base_height(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  # exact chassis height above env ground plane, shape (B, 1)
  return _command(env, command_name).base_height[:, None]


def com_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  # whole-robot center of mass height above env ground plane, shape (B, 1)
  asset: Entity = env.scene[asset_cfg.name]
  com_z = asset.data.data.subtree_com[:, asset.indexing.root_body_id, 2]
  ground_z = env.scene.env_origins[:, 2]
  return (com_z - ground_z)[:, None]


def com_offset_from_wheels(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Horizontal COM offset from the 4-wheel center in the base heading frame, shape (B, 2)."""
  asset: Entity = env.scene[asset_cfg.name]
  com_xy = asset.data.data.subtree_com[:, asset.indexing.root_body_id, :2]
  wheel_center = asset.data.site_pos_w[:, asset_cfg.site_ids, :2].mean(dim=1)
  dx, dy = (com_xy - wheel_center).unbind(dim=-1)
  heading = asset.data.heading_w
  cos_h, sin_h = torch.cos(heading), torch.sin(heading)
  # rotate world xy offset into base heading frame (forward, left)
  return torch.stack([cos_h * dx + sin_h * dy, -sin_h * dx + cos_h * dy], dim=-1)


##
# Locomotion task rewards: forward speed, lateral drift, and yaw rate tracking
##

def lin_vel_tracking(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """exp(-(v_x - v_ref)^2 / std^2): primary positive reward for forward/backward speed."""
  command = _command(env, command_name)
  error = command.forward_speed - command.speed.reference
  return torch.exp(-torch.square(error) / std**2)


def lin_vel_error_l2(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(v_x - v_ref)^2: guides large speed errors and stops creep when v_ref == 0."""
  command = _command(env, command_name)
  error = command.forward_speed - command.speed.reference
  return torch.square(error)


def lateral_vel_l2(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """v_y^2: penalize unintended sideways drift in base heading frame."""
  return torch.square(_command(env, command_name).lateral_speed)


def yaw_rate_tracking(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """exp(-(w_z - w_ref)^2 / std^2): positive reward for turning and in-place spin."""
  command = _command(env, command_name)
  error = command.yaw_rate - command.yaw.reference
  return torch.exp(-torch.square(error) / std**2)


def yaw_rate_error_l2(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(w_z - w_ref)^2: guides turning and holds straight heading when w_ref == 0."""
  command = _command(env, command_name)
  error = command.yaw_rate - command.yaw.reference
  return torch.square(error)


def turn_shortfall(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """max(0, |w_ref| - sign(w_ref) * w_z): linear push when refusing to turn."""
  command = _command(env, command_name)
  ref = command.yaw.reference
  return (ref.abs() - torch.sign(ref) * command.yaw_rate).clamp(min=0.0)


##
# Height, posture, and leg geometry rewards: keep wheels planted and legs well-formed
##

def wheels_on_ground(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1.0 while all four main tyres contact the ground, else 0.0."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).all(dim=-1).float()


def height_tracking(
  env: ManagerBasedRlEnv, command_name: str, std: float, sensor_name: str
) -> torch.Tensor:
  """exp(-(h - h_ref)^2 / std^2), scaled by the fraction of tyres touching the ground.

  Not gated on all four tyres: they chatter while scrubbing in a skid-steer turn (even with
  rigid legs), so an all-or-nothing gate paid no height reward there and the policy squatted
  ~12 cm in every turn.
  """
  command = _command(env, command_name)
  error = command.base_height - command.height.reference
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  touching = (sensor.data.found > 0).float().mean(dim=-1)
  return torch.exp(-torch.square(error) / std**2) * touching


def foot_x_tracking(
  env: ManagerBasedRlEnv,
  std: float,
  front_x: float,
  rear_x: float,
  front_cfg: SceneEntityCfg,
  rear_cfg: SceneEntityCfg,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Keep front and rear wheels near nominal x positions in base heading frame."""
  asset: Entity = env.scene[asset_cfg.name]
  base_xy = asset.data.root_link_pos_w[:, :2]
  heading = asset.data.heading_w
  cos_h, sin_h = torch.cos(heading)[:, None], torch.sin(heading)[:, None]

  # project wheel-center offsets onto base forward axis
  front_rel = asset.data.site_pos_w[:, front_cfg.site_ids, :2] - base_xy[:, None, :]
  rear_rel = asset.data.site_pos_w[:, rear_cfg.site_ids, :2] - base_xy[:, None, :]
  front_local_x = cos_h * front_rel[..., 0] + sin_h * front_rel[..., 1]
  rear_local_x = cos_h * rear_rel[..., 0] + sin_h * rear_rel[..., 1]

  err_sq = torch.cat(
    [torch.square(front_local_x - front_x), torch.square(rear_local_x - rear_x)],
    dim=1,
  )
  return torch.exp(-torch.mean(err_sq, dim=1) / std**2)


def rise_with_ramp(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(v_z - dh_ref/dt)^2: match vertical speed to height ramp and damp vertical bounce."""
  command = _command(env, command_name)
  return torch.square(command.height_rate - command.height.reference_rate)


def hip_deviation(
  env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """mean((q_hip / std)^2): unbounded penalty keeping all four hip swings vertical near 0 rad."""
  asset: Entity = env.scene[asset_cfg.name]
  q_hip = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return torch.mean(torch.square(q_hip) / std**2, dim=1)


def mirror_asymmetry(
  env: ManagerBasedRlEnv,
  right_cfg: SceneEntityCfg,
  left_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """sum((q_right + q_left)^2): enforce left-right leg symmetry (left_axis == -right_axis)."""
  asset: Entity = env.scene[right_cfg.name]
  q_right = asset.data.joint_pos[:, right_cfg.joint_ids]
  q_left = asset.data.joint_pos[:, left_cfg.joint_ids]
  return torch.sum(torch.square(q_right + q_left), dim=1)


def stopped_symmetry(
  env: ManagerBasedRlEnv,
  command_name: str,
  right_cfg: SceneEntityCfg,
  left_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Extra sum((q_right + q_left)^2) while stopped so parked stance snaps cleanly symmetric."""
  return (
    mirror_asymmetry(env, right_cfg, left_cfg)
    * _command(env, command_name).stopped.float()
  )


##
# Balance, stability, and wheel physics rewards: roll cleanly without sliding or rocking
##

def com_over_wheels(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Squared horizontal distance of the whole-robot COM from the 4-wheel center."""
  return torch.sum(torch.square(com_offset_from_wheels(env, asset_cfg)), dim=1)


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Squared body-frame roll and pitch angular velocity (never penalizes yaw turning)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


class straight_wheel_slip:
  """Squared horizontal slip speed at each grounded tyre contact patch when not turning.

  v_slip = v_wheel_center_xy - radius * (omega_wheel x z_hat): zero for pure rolling.
  Gated off during turns because a four-wheel skid-steer turn must slide laterally.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    asset: Entity = env.scene[cfg.params.get("asset_name", "robot")]
    # align site and body indices with the contact sensor's tyre order
    legs = [
      name.split("/")[-1].removesuffix("_wheel_collision")
      for name in sensor.primary_names
    ]
    self.site_ids, _ = asset.find_sites(
      [f"{leg}_foot" for leg in legs], preserve_order=True
    )
    self.body_ids, _ = asset.find_bodies(
      [f"{leg}_wheel" for leg in legs], preserve_order=True
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    radius: float,
    command_name: str,
    asset_name: str = "robot",
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_name]
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    data = asset.data
    omega = data.body_link_ang_vel_w[:, self.body_ids]
    lever = data.site_pos_w[:, self.site_ids] - data.body_link_pos_w[:, self.body_ids]
    center_vel = data.body_link_lin_vel_w[:, self.body_ids] + torch.cross(
      omega, lever, dim=-1
    )
    # contact point velocity: v_center + omega x (-radius * z_hat)
    rolling = radius * torch.stack([omega[..., 1], -omega[..., 0]], dim=-1)
    slip = center_vel[..., :2] - rolling
    touching = (sensor.data.found > 0).float()
    total_slip = torch.sum(touching * torch.sum(torch.square(slip), dim=-1), dim=1)
    cmd = _command(env, command_name)
    # active only during straight driving: turning must scrub, and stopping may recenter legs
    return total_slip * (~cmd.turning & ~cmd.stopped).float()


def stopped_wheel_vel(
  env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Squared wheel joint velocities, penalized only while commanded to stay stopped."""
  asset: Entity = env.scene[asset_cfg.name]
  wheel_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return (
    torch.sum(torch.square(wheel_vel), dim=1)
    * _command(env, command_name).stopped.float()
  )


def wheel_torque_over_limit(
  env: ManagerBasedRlEnv, limit: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """sum(max(0, |tau| - limit)^2): protect M3508 wheels above continuous torque rating.

  Pass asset_cfg with actuator_names=WHEEL_JOINTS so actuator_ids are resolved.
  """
  asset: Entity = env.scene[asset_cfg.name]
  torque = asset.data.actuator_force[:, asset_cfg.actuator_ids]
  return torch.sum(torch.square((torque.abs() - limit).clamp(min=0.0)), dim=1)


def undesired_ground_contact(
  env: ManagerBasedRlEnv, sensor_name: str
) -> torch.Tensor:
  """Count of low-clearance non-wheel bodies (lower legs, stowed arms, aux wheels) scraping ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).float().sum(dim=-1)


def _action_term_slice(env: ManagerBasedRlEnv, action_name: str) -> slice:
  """Locate the flat raw-action slice belonging to a named action term."""
  offset = 0
  for name, dim in zip(
    env.action_manager.active_terms, env.action_manager.action_term_dim, strict=True
  ):
    if name == action_name:
      return slice(offset, offset + dim)
    offset += dim
  raise KeyError(f"Action term '{action_name}' not found in ActionManager.")


class term_action_rate_l2:
  """Squared first difference |a_t - a_{t-1}|^2 scoped to one action term."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._slice = _action_term_slice(env, cfg.params["action_name"])

  def __call__(self, env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
    del action_name
    am = env.action_manager
    diff = am.action[:, self._slice] - am.prev_action[:, self._slice]
    return torch.sum(torch.square(diff), dim=1)


class term_action_acc_l2:
  """Squared second difference |a_t - 2*a_{t-1} + a_{t-2}|^2 to kill high-freq motor jitter."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._slice = _action_term_slice(env, cfg.params["action_name"])

  def __call__(self, env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
    del action_name
    am = env.action_manager
    acc = (
      am.action[:, self._slice]
      - 2.0 * am.prev_action[:, self._slice]
      + am.prev_prev_action[:, self._slice]
    )
    return torch.sum(torch.square(acc), dim=1)


##
# Terminations: end episode if chassis or upper limbs hit the ground
##

def illegal_ground_contact(
  env: ManagerBasedRlEnv, sensor_name: str
) -> torch.Tensor:
  """True when any monitored non-wheel robot body contacts the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=-1)
