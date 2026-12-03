"""Reset, privileged observations, rewards, and terminations for Expert 3 (and Expert 4)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.sensor import ContactSensor

  from .commands import TransformCommand

_ROBOT = SceneEntityCfg("robot")


def _command(env: ManagerBasedRlEnv, command_name: str) -> TransformCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]


##
# Reset event: Reference State Initialization (RSI) along the kneel trajectory
##


def reset_to_transform_state(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  start_end_prob: float = 0.35,
  goal_end_prob: float = 0.10,
  xy_range: float = 0.1,
  drop: float = 0.004,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Reset envs to the start stance, a random mid-trajectory phase (RSI), or the goal stance.

  In play mode, set start_end_prob=1.0 and goal_end_prob=0.0 to watch the full motion.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = _command(env, command_name)
  n = len(env_ids)

  start_p = 0.0 if command.is_forward else command.duration
  goal_p = command.duration if command.is_forward else 0.0

  draw = torch.rand(n, device=env.device)
  at_start = draw < start_end_prob
  at_goal = ~at_start & (draw < start_end_prob + goal_end_prob)
  mid_phase = torch.rand(n, device=env.device) * command.duration

  phase = torch.where(
    at_start,
    torch.full((n,), start_p, device=env.device),
    torch.where(at_goal, torch.full((n,), goal_p, device=env.device), mid_phase),
  )
  braked = at_start | at_goal

  joint_pos, height, tilt = command.state_at(phase)
  asset.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)

  pos = env.scene.env_origins[env_ids].clone()
  pos[:, :2] += sample_uniform(-xy_range, xy_range, (n, 2), env.device)
  pos[:, 2] += height + drop
  yaw = sample_uniform(-math.pi, math.pi, (n,), env.device)
  quat = quat_mul(quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), tilt)
  asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)

  command.start_at_phase(env_ids, phase, braked, yaw)


##
# Critic privileged observations
##


def base_height(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _command(env, command_name).base_height[:, None]


def height_error_obs(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  cmd = _command(env, command_name)
  return (cmd.base_height - cmd.height_reference)[:, None]


def com_offset(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _command(env, command_name).com_offset


def wheel_contact(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _command(env, command_name).wheel_contact.float()


def joint_pos_err_reference(
  env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Signed joint tracking error (q - q_ref) for critic value estimation."""
  asset: Entity = env.scene[asset_cfg.name]
  ref = _command(env, command_name).actual_joint_pos
  return (asset.data.joint_pos - ref)[:, asset_cfg.joint_ids]


##
# Hard trajectory-tracking rewards
##


def posture_tracking(
  env: ManagerBasedRlEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """exp(-mean((q - q_ref)^2) / std^2): strict joint tracking along the kneel path."""
  asset: Entity = env.scene[asset_cfg.name]
  err = (asset.data.joint_pos - _command(env, command_name).actual_joint_pos)[
    :, asset_cfg.joint_ids
  ]
  return torch.exp(-torch.mean(torch.square(err), dim=1) / std**2)


def posture_error_l2(
  env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """mean((q - q_ref)^2): unbounded quadratic pull if joints stray far from reference."""
  asset: Entity = env.scene[asset_cfg.name]
  err = (asset.data.joint_pos - _command(env, command_name).actual_joint_pos)[
    :, asset_cfg.joint_ids
  ]
  return torch.mean(torch.square(err), dim=1)


def height_tracking(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
  """exp(-(h - h_ref)^2 / std^2), paid only while all reference support wheels touch ground."""
  cmd = _command(env, command_name)
  err = cmd.base_height - cmd.height_reference
  return torch.exp(-torch.square(err) / std**2) * cmd.supported.float()


def supported(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """1.0 while every wheel expected to carry the robot at this phase touches the ground."""
  return _command(env, command_name).supported.float()


def hip_deviation(
  env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """mean((q_hip / std)^2): lock all four hip swings strictly in the sagittal plane (~0 rad)."""
  asset: Entity = env.scene[asset_cfg.name]
  q_hip = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return torch.mean(torch.square(q_hip) / std**2, dim=1)


def mirror_asymmetry(
  env: ManagerBasedRlEnv,
  right_cfg: SceneEntityCfg,
  left_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """sum((q_right + q_left)^2): enforce exact left-right symmetry throughout the kneel."""
  asset: Entity = env.scene[right_cfg.name]
  q_right = asset.data.joint_pos[:, right_cfg.joint_ids]
  q_left = asset.data.joint_pos[:, left_cfg.joint_ids]
  return torch.sum(torch.square(q_right + q_left), dim=1)


##
# Pitch-only orientation rewards (strictly kill roll and yaw without gimbal lock!)
##


def gravity_tracking(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """exp(-||g_b - g_ref(phase)||^2 / std^2): tracks pitch smoothly past 90 deg and kills roll."""
  asset: Entity = env.scene[asset_cfg.name]
  err = asset.data.projected_gravity_b - _command(env, command_name).gravity_reference
  return torch.exp(-torch.sum(torch.square(err), dim=1) / std**2)


def roll_gravity_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """g_y^2 = sin^2(roll): exact lateral roll penalty valid at ANY pitch angle (even 101 deg)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.projected_gravity_b[:, 1])


def roll_ang_vel_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Body-frame roll angular velocity squared (allows pitch rate, kills roll rate)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_ang_vel_b[:, 0])


def yaw_ang_vel_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """World-frame yaw angular velocity squared (allows sagittal pitch, kills yaw twist)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_ang_vel_w[:, 2])


def yaw_drift_l2(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared heading angle drift from episode start (computed from base Y-axis, no gimbal lock)."""
  cmd = _command(env, command_name)
  c0, s0 = cmd.init_heading.unbind(dim=-1)
  c1, s1 = cmd.heading.unbind(dim=-1)
  sin_d = c0 * s1 - s0 * c1
  cos_d = c0 * c1 + s0 * s1
  dyaw = torch.atan2(sin_d, cos_d)
  return torch.square(dyaw)


##
# Balance, stillness, smoothness & hardware protection rewards
##


def com_tracking(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """||com_offset - com_offset_ref||^2: keep whole-robot COM on the planned balance curve."""
  cmd = _command(env, command_name)
  return torch.sum(torch.square(cmd.com_offset - cmd.com_offset_reference), dim=1)


def front_wheel_speed_l2(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared horizontal velocity of front main wheels: stay parked on the spot while kneeling."""
  vel = _command(env, command_name).front_wheel_vel_xy
  return torch.sum(torch.square(vel), dim=1)


def torque_over_limit(
  env: ManagerBasedRlEnv, limit: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """sum(max(0, |tau| - limit)^2): keep RH-17 folds (<35 Nm) and M3508 wheels (<3 Nm) in rating."""
  asset: Entity = env.scene[asset_cfg.name]
  torque = asset.data.actuator_force[:, asset_cfg.actuator_ids]
  return torch.sum(torch.square((torque.abs() - limit).clamp(min=0.0)), dim=1)


def _action_term_slice(env: ManagerBasedRlEnv, action_name: str) -> slice:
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
    return torch.sum(
      torch.square(am.action[:, self._slice] - am.prev_action[:, self._slice]), dim=1
    )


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
# Terminations
##


def off_reference_tilt(
  env: ManagerBasedRlEnv,
  command_name: str,
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """True when base gravity deviates from reference gravity by more than limit_angle."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  g_ref = _command(env, command_name).gravity_reference
  cos_ang = torch.sum(g * g_ref, dim=1).clamp(-1.0, 1.0)
  return torch.acos(cos_ang) > limit_angle


def excessive_roll(
  env: ManagerBasedRlEnv,
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """True when lateral roll exceeds limit_angle at any pitch (|g_y| > sin(limit_angle))."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.projected_gravity_b[:, 1].abs() > math.sin(limit_angle)


def body_ground_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """True when any chassis plate contacts the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=-1)
