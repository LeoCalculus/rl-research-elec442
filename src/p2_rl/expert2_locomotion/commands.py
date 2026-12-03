"""Commands for Expert 2 (P2 locomotion): base height, forward speed, and yaw rate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from p2_rl.p2.p2_constants import STAND_HEIGHT

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


##
# Ramp helper: shared 1D rate-limited target-to-reference tracker
##

class _RampChannel:
  """Track a target scalar with a rate-limited reference trajectory."""

  def __init__(
    self,
    num_envs: int,
    device: torch.device,
    value_range: tuple[float, float],
    rate_up: float,
    rate_down: float | None = None,
    init_value: float = 0.0,
  ):
    self.low, self.high = value_range
    self.rate_up = rate_up
    self.rate_down = rate_up if rate_down is None else rate_down
    # clamp initial value inside valid channel bounds
    clamped_init = max(self.low, min(self.high, init_value))
    self.target = torch.full((num_envs,), clamped_init, device=device)
    self.reference = self.target.clone()
    self.reference_rate = torch.zeros(num_envs, device=device)

  def set_target(
    self, value: torch.Tensor, env_ids: torch.Tensor | slice = slice(None)
  ) -> None:
    # set target with clamp to trained channel limits
    self.target[env_ids] = value.clamp(self.low, self.high)

  def reset_reference(
    self, value: torch.Tensor | float, env_ids: torch.Tensor
  ) -> None:
    # place reference directly at reset state with zero initial ramp rate
    if isinstance(value, torch.Tensor):
      self.reference[env_ids] = value.clamp(self.low, self.high)
    else:
      self.reference[env_ids] = max(self.low, min(self.high, value))
    self.reference_rate[env_ids] = 0.0

  def step(
    self,
    dt: float,
    just_reset: torch.Tensor,
    goal: torch.Tensor | None = None,
    fast_braking: bool = False,
  ) -> None:
    # advance reference toward goal without exceeding allowed ramp rate
    effective_goal = self.target if goal is None else goal
    if fast_braking:
      # use faster deceleration when slowing toward zero or reversing direction
      braking = (effective_goal.abs() < self.reference.abs()) | (
        effective_goal * self.reference < 0.0
      )
      max_step = torch.where(braking, self.rate_down, self.rate_up) * dt
      delta = (effective_goal - self.reference).clamp(-max_step, max_step)
    else:
      delta = (effective_goal - self.reference).clamp(
        -self.rate_down * dt, self.rate_up * dt
      )

    # hold reference fixed on step 0 right after reset
    delta = torch.where(just_reset, torch.zeros_like(delta), delta)
    self.reference += delta
    self.reference_rate = delta / dt

# velocity should within range and avoid sample too small velocities: -1 -> 0.1 and 0.1 -> 1
def _sample_velocity(
  n: int,
  device: torch.device,
  vel_range: tuple[float, float],
  deadzone: float,
  still_prob: float,
) -> torch.Tensor:
  """Sample signed velocity with explicit zero probability and small-speed deadzone."""
  val = torch.empty(n, device=device).uniform_(*vel_range)
  # snap both explicitly stopped draws and sub-deadzone speeds to exact 0
  is_still = (torch.rand(n, device=device) < still_prob) | (val.abs() < deadzone)
  return torch.where(is_still, torch.zeros_like(val), val)


##
# Command config: unified height, linear speed, and yaw rate parameters
##

# there are four conditions: v = 0, w = 0; v != 0, w = 0; v = 0, w != 0 and v != 0 and w != 0
@dataclass(kw_only=True) # enforce keyword arguments and generate __init__
class LocomotionCommandCfg(CommandTermCfg):
  entity_name: str = "robot"

  # height channel (unit: m, m/s): four-leg operating band above prone
  height_range: tuple[float, float] = (0.25, STAND_HEIGHT)
  height_ramp_speed: float = 0.15 # ~1.3 s across [0.25, 0.45] m
  low_height_prob: float = 0.15   # prob of sampling lowest operating height
  stand_height_prob: float = 0.45 # prob of sampling full stand (transition to Expert 3)
  min_move_height: float = 0.22   # below this h_ref, velocity targets are gated to 0

  # linear speed channel in base heading frame (unit: m/s, m/s^2): + forward, - backward
  lin_vel_range: tuple[float, float] = (-1.0, 1.0)
  lin_vel_deadzone: float = 0.10  # |v| < deadzone snaps to 0 to avoid creeping speeds
  lin_accel: float = 1.0          # ramp rate when accelerating away from 0
  lin_decel: float = 2.5          # faster ramp rate for braking and sudden stops
  lin_still_prob: float = 0.25    # extra prob of sampling v* = 0 (enables in-place turns)

  # yaw rate channel around world z (unit: rad/s, rad/s^2): + left turn, - right turn
  ang_vel_range: tuple[float, float] = (-1.5, 1.5)
  ang_vel_deadzone: float = 0.20  # |w| < deadzone snaps to 0 for clean straight driving
  ang_accel: float = 1.5          # angular acceleration when starting a turn
  ang_decel: float = 3.0          # faster angular braking when stopping a turn
  ang_still_prob: float = 0.25    # extra prob of sampling w* = 0 (enables straight motion)

  # joint stop probabilities: practice sudden stops and symmetric handover holds
  full_stop_prob: float = 0.15      # stop prob at episode start or when already stopped
  post_move_stop_prob: float = 0.55 # after any motion, high prob of full stop before next move

  def build(self, env: ManagerBasedRlEnv) -> LocomotionCommand:
    return LocomotionCommand(self, env)


##
# Command term: outputs 6D command (h_ref, h*, v_ref, v*, w_ref, w*)
##

class LocomotionCommand(CommandTerm):
  """Unified locomotion command combining height, forward speed, and yaw rate."""

  cfg: LocomotionCommandCfg

  def __init__(self, cfg: LocomotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    # validate ranges, ramp rates, and sampling probabilities
    if cfg.height_range[0] >= cfg.height_range[1]:
      raise ValueError("height_range[0] must be strictly smaller than height_range[1].")
    if cfg.low_height_prob < 0.0 or cfg.stand_height_prob < 0.0:
      raise ValueError("height boundary probabilities must be non-negative.")
    if cfg.low_height_prob + cfg.stand_height_prob > 1.0:
      raise ValueError("low_height_prob + stand_height_prob must not exceed 1.0.")
    if cfg.height_ramp_speed <= 0.0:
      raise ValueError("height_ramp_speed must be positive.")

    if cfg.lin_vel_range[0] >= cfg.lin_vel_range[1]:
      raise ValueError("lin_vel_range[0] must be strictly smaller than lin_vel_range[1].")
    if not (cfg.lin_vel_range[0] <= 0.0 <= cfg.lin_vel_range[1]):
      raise ValueError("lin_vel_range must include 0.0 so the robot can stop.")
    if cfg.lin_vel_deadzone < 0.0 or not (0.0 <= cfg.lin_still_prob <= 1.0):
      raise ValueError("Invalid lin_vel_deadzone or lin_still_prob.")
    if cfg.lin_accel <= 0.0 or cfg.lin_decel <= 0.0:
      raise ValueError("lin_accel and lin_decel must be positive.")

    if cfg.ang_vel_range[0] >= cfg.ang_vel_range[1]:
      raise ValueError("ang_vel_range[0] must be strictly smaller than ang_vel_range[1].")
    if not (cfg.ang_vel_range[0] <= 0.0 <= cfg.ang_vel_range[1]):
      raise ValueError("ang_vel_range must include 0.0 so the robot can drive straight.")
    if cfg.ang_vel_deadzone < 0.0 or not (0.0 <= cfg.ang_still_prob <= 1.0):
      raise ValueError("Invalid ang_vel_deadzone or ang_still_prob.")
    if cfg.ang_accel <= 0.0 or cfg.ang_decel <= 0.0:
      raise ValueError("ang_accel and ang_decel must be positive.")
    if not (0.0 <= cfg.full_stop_prob <= 1.0):
      raise ValueError("full_stop_prob must lie in [0.0, 1.0].")
    if not (0.0 <= cfg.post_move_stop_prob <= 1.0):
      raise ValueError("post_move_stop_prob must lie in [0.0, 1.0].")

    self.robot: Entity = env.scene[cfg.entity_name]

    # build the three rate-limited command channels
    self.height = _RampChannel(
      num_envs=self.num_envs,
      device=self.device,
      value_range=cfg.height_range,
      rate_up=cfg.height_ramp_speed,
      init_value=cfg.height_range[1],
    )
    # speed and rotation have initial rotation is 0
    self.speed = _RampChannel(
      num_envs=self.num_envs,
      device=self.device,
      value_range=cfg.lin_vel_range,
      rate_up=cfg.lin_accel,
      rate_down=cfg.lin_decel,
      init_value=0.0,
    )
    self.yaw = _RampChannel(
      num_envs=self.num_envs,
      device=self.device,
      value_range=cfg.ang_vel_range,
      rate_up=cfg.ang_accel,
      rate_down=cfg.ang_decel,
      init_value=0.0,
    )

    # at step 0 right after reset, keep references anchored at the reset pose
    self._just_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    # episode-averaged tracking error metrics logged by command manager
    self.metrics["height_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["speed_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["yaw_rate_error"] = torch.zeros(self.num_envs, device=self.device)

  ##
  # Command observation and measured robot state
  ##

  @property
  def command(self) -> torch.Tensor:
    # 6D policy input: [h_ref, h*, v_ref, v*, w_ref, w*] (prefix matches Expert 1)
    return torch.stack(
      [
        self.height.reference,
        self.height.target,
        self.speed.reference,
        self.speed.target,
        self.yaw.reference,
        self.yaw.target,
      ],
      dim=-1,
    )

  @property
  def base_height(self) -> torch.Tensor:
    # base height above env ground plane (m)
    return self.robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]

  @property
  def height_rate(self) -> torch.Tensor:
    # measured vertical base velocity (m/s)
    return self.robot.data.root_link_lin_vel_w[:, 2]

  @property
  def heading_velocity(self) -> torch.Tensor:
    # horizontal base velocity rotated into base heading frame: (forward, left), shape (B, 2)
    vx, vy = self.robot.data.root_link_lin_vel_w[:, :2].unbind(dim=-1)
    heading = self.robot.data.heading_w
    cos_h, sin_h = torch.cos(heading), torch.sin(heading)
    return torch.stack([cos_h * vx + sin_h * vy, -sin_h * vx + cos_h * vy], dim=-1)

  @property
  def forward_speed(self) -> torch.Tensor:
    # measured forward speed along base heading (m/s)
    return self.heading_velocity[:, 0]

  @property
  def lateral_speed(self) -> torch.Tensor:
    # measured sideways slip velocity in base heading frame (m/s)
    return self.heading_velocity[:, 1]

  @property
  def yaw_rate(self) -> torch.Tensor:
    # measured yaw angular velocity around world z (rad/s)
    return self.robot.data.root_link_ang_vel_w[:, 2]

  ##
  # Coupled command goals and derived motion flags
  ##

  @property
  def speed_goal(self) -> torch.Tensor:
    # gate forward speed to 0 while chassis height is too low to roll safely
    too_low = self.height.reference < self.cfg.min_move_height
    return torch.where(too_low, torch.zeros_like(self.speed.target), self.speed.target)

  @property
  def yaw_goal(self) -> torch.Tensor:
    # gate yaw rate to 0 while chassis height is too low to turn safely
    too_low = self.height.reference < self.cfg.min_move_height
    return torch.where(too_low, torch.zeros_like(self.yaw.target), self.yaw.target)

  @property
  def turning(self) -> torch.Tensor:
    # true whenever yaw reference is nonzero or ramping toward a nonzero target
    return (self.yaw.reference != 0.0) | (self.yaw_goal != 0.0)

  @property
  def stopped(self) -> torch.Tensor:
    # true when both linear speed and yaw rate are 0 and staying 0 (used by stillness rewards)
    return (self.speed.reference == 0.0) & (self.speed_goal == 0.0) & ~self.turning

  ##
  # External target setters and reset synchronization
  ##

  def set_height_target(
    self, height: torch.Tensor, env_ids: torch.Tensor | slice = slice(None)
  ) -> None:
    self.height.set_target(height, env_ids)

  def set_speed_target(
    self, speed: torch.Tensor, env_ids: torch.Tensor | slice = slice(None)
  ) -> None:
    self.speed.set_target(speed, env_ids)

  def set_yaw_target(
    self, yaw_rate: torch.Tensor, env_ids: torch.Tensor | slice = slice(None)
  ) -> None:
    self.yaw.set_target(yaw_rate, env_ids)

  def set_targets(
    self,
    height: torch.Tensor,
    speed: torch.Tensor,
    yaw_rate: torch.Tensor,
    env_ids: torch.Tensor | slice = slice(None),
  ) -> None:
    # convenience setter for play scripts, teleop, or high-level state machine
    self.height.set_target(height, env_ids)
    self.speed.set_target(speed, env_ids)
    self.yaw.set_target(yaw_rate, env_ids)

  def start_at(self, env_ids: torch.Tensor, height: torch.Tensor) -> None:
    # sync references to reset pose height and zero initial velocity
    self.height.reset_reference(height, env_ids)
    self.speed.reset_reference(0.0, env_ids)
    self.yaw.reset_reference(0.0, env_ids)
    self._just_reset[env_ids] = True

  ##
  # CommandManager lifecycle hooks: resample, step update, and error metrics
  ##

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)

    # sample target height with concentrated mass at min and full stand boundaries
    pick = torch.rand(n, device=self.device)
    height = torch.empty(n, device=self.device).uniform_(*self.cfg.height_range)
    height[pick < self.cfg.low_height_prob] = self.cfg.height_range[0]
    height[pick >= 1.0 - self.cfg.stand_height_prob] = self.cfg.height_range[1]
    self.height.set_target(height, env_ids)

    # sample linear speed and yaw rate independently to cover still, straight, spin, and arc
    speed = _sample_velocity(
      n,
      self.device,
      self.cfg.lin_vel_range,
      self.cfg.lin_vel_deadzone,
      self.cfg.lin_still_prob,
    )
    yaw_rate = _sample_velocity(
      n,
      self.device,
      self.cfg.ang_vel_range,
      self.cfg.ang_vel_deadzone,
      self.cfg.ang_still_prob,
    )

    # after a motion command (not fresh episode reset), bias toward an explicit full stop
    # so the policy repeatedly practices sudden stops and settling into symmetric four-leg stance
    was_moving = (self.command_counter[env_ids] > 0) & (
      (self.speed.target[env_ids] != 0.0) | (self.yaw.target[env_ids] != 0.0)
    )
    stop_prob = torch.where(
      was_moving,
      torch.full((n,), self.cfg.post_move_stop_prob, device=self.device),
      torch.full((n,), self.cfg.full_stop_prob, device=self.device),
    )
    full_stop = torch.rand(n, device=self.device) < stop_prob
    speed[full_stop] = 0.0
    yaw_rate[full_stop] = 0.0

    self.speed.set_target(speed, env_ids)
    self.yaw.set_target(yaw_rate, env_ids)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      # explicit reset(): start_at() already anchored references to the reset state
      self._just_reset[env_ids] = False
      return
    dt = self._env.step_dt
    self.height.step(dt, self._just_reset)
    self.speed.step(dt, self._just_reset, goal=self.speed_goal, fast_braking=True)
    self.yaw.step(dt, self._just_reset, goal=self.yaw_goal, fast_braking=True)
    self._just_reset.zero_()

  def _update_metrics(self) -> None:
    denom = self._env.max_episode_length
    self.metrics["height_error"] += (self.base_height - self.height.reference).abs() / denom
    self.metrics["speed_error"] += (self.forward_speed - self.speed.reference).abs() / denom
    self.metrics["yaw_rate_error"] += (self.yaw_rate - self.yaw.reference).abs() / denom
