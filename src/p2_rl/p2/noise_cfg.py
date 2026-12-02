"""shared noise configuration for p2_rl"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import warnings

from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import NoiseCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

# from p2 constants get the motor 
from p2_rl.p2.p2_constants import (
  BODY_JOINTS,
  LEG_JOINTS,
  LEGS,
  P2_ARM_ACTUATOR,
  WHEEL_JOINTS,
)

# for imu zero drift simulation
from copy import deepcopy
from mjlab.utils.noise import (
  GaussianNoiseCfg as Gnoise,
  NoiseCfg,
  NoiseModelCfg,
  NoiseModelWithAdditiveBiasCfg,
  UniformNoiseCfg as Unoise,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

# the main noise as @rl_configuration.drawio display, we have:
# joint friction, ground friction, IMU noise / zero drifting, and joint delay due to CAN bus
# note for policy configuration: 50Hz (20ms each step)

##
# Tunable noise & domain randomization parameters.
##

# joint delay to due CAN bus + additional factors, CAN use 1MHz 
# min_lag=2 (4 ms physical floor: 1 Mbps CAN + inference + driver response)
# max_lag=5 (10 ms upper bound including bus/OS jitter), refreshed every 20 ms policy tick.
JOINT_DELAY_LAG_STEPS: tuple[int, int] = (2, 5)
JOINT_DELAY_UPDATE_PERIOD: int = 10 # 10 * 2 ms = 20 ms (1 policy step)
JOINT_DELAY_HOLD_PROB: float = 0.0 # independent jitter per policy packet (or 0.2 for correlation)

# joint friction: estimate based on DM6248p which is leg motor
LEG_JOINT_FRICTION_RANGE: tuple[float, float] = (0.10, 0.35)
BODY_JOINT_FRICTION_RANGE: tuple[float, float] = (0.80, 2.00) # harder, larger motor compared to leg 
WHEEL_JOINT_FRICTION_RANGE: tuple[float, float] = (0.02, 0.08) # lighter compared to leg

# ground and tyre contact friction shared with four wheels
# wheel -> rubber wheels, ground -> slightly better than concrete floor
TYRE_FRICTION_RANGE: tuple[float, float] = (0.4, 1.1)

# encoder for larger motor, slower motor is expected to be more accurate
# this noise might be biased and very inaccurate, there can be encoder 
# completely useless, expected to be changed when real motor being tested.
LEG_ENCODER_BIAS_RANGE: tuple[float, float] = (-0.015, 0.015)   
BODY_ENCODER_BIAS_RANGE: tuple[float, float] = (-0.010, 0.010)  


##
# observation sensor noise table: apply to actor observation; critic stays noise-free.
##

def _imu_gyro_noise() -> NoiseModelWithAdditiveBiasCfg:
  # gyro noise per imu
  return NoiseModelWithAdditiveBiasCfg(
    noise_cfg=Gnoise(mean=0.0, std=0.05),
    bias_noise_cfg=Unoise(n_min=-0.05, n_max=0.05, operation="abs"),
  )


def _imu_gravity_noise() -> NoiseModelWithAdditiveBiasCfg:
  # gravity noise per imu
  return NoiseModelWithAdditiveBiasCfg(
    noise_cfg=Gnoise(mean=0.0, std=0.02),
    bias_noise_cfg=Unoise(n_min=-0.025, n_max=0.025, operation="abs"),
  )

OBS_NOISE: dict[str, NoiseCfg | NoiseModelCfg] = {
  # Rear (main), middle, and front plate IMUs.
  "base_ang_vel": _imu_gyro_noise(),
  "mid_ang_vel": _imu_gyro_noise(),
  "front_ang_vel": _imu_gyro_noise(),
  "projected_gravity": _imu_gravity_noise(),
  "mid_gravity": _imu_gravity_noise(),
  "front_gravity": _imu_gravity_noise(),
  # Leg, wheel, and fold joint encoders.
  "joint_pos": Unoise(n_min=-0.01, n_max=0.01),
  "joint_vel": Unoise(n_min=-1.5, n_max=1.5),
  "wheel_vel": Unoise(n_min=-1.0, n_max=1.0),
  "fold_pos": Unoise(n_min=-0.01, n_max=0.01),
  "fold_vel": Unoise(n_min=-0.5, n_max=0.5),
}


##
# Inject noise: these functions are not included in mjlab API.
##

def _inject_actuator_delay(
  cfg: ManagerBasedRlEnvCfg,
  lag_range: tuple[int, int],
  hold_prob: float = JOINT_DELAY_HOLD_PROB,
) -> None:
  """Inject command latency into controlled actuators without mutating p2_constants."""
  min_lag, max_lag = lag_range
  if max_lag <= 0:
    return
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  # arm unchanged
  robot.articulation = replace(
    robot.articulation,
    actuators=tuple(
      act
      if act == P2_ARM_ACTUATOR
      else replace(
        act,
        delay_min_lag=min_lag,
        delay_max_lag=max_lag,
        delay_hold_prob=hold_prob,
        delay_update_period=JOINT_DELAY_UPDATE_PERIOD,
      )
      for act in robot.articulation.actuators
    ),
  )

##
# Shared domain randomization event dictionary.
##

TYRE_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEGS)

def sync_joint_targets_on_reset(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  # seed from reset state (prone state) instead of all 0s config
  asset: Entity = env.scene[asset_cfg.name]
  ids = slice(None) if env_ids is None else env_ids
  asset.set_joint_position_target(asset.data.joint_pos[ids], env_ids=ids)

# include above noise configuration in the event manager
def shared_dr_events() -> dict[str, EventTermCfg]:
  """Build the shared startup and interval DR event terms."""
  events: dict[str, EventTermCfg] = {
    "leg_joint_friction": EventTermCfg(
      mode="startup",
      func=dr.joint_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS),
        "operation": "abs",
        "ranges": LEG_JOINT_FRICTION_RANGE,
      },
    ),
    "body_joint_friction": EventTermCfg(
      mode="startup",
      func=dr.joint_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=BODY_JOINTS),
        "operation": "abs",
        "ranges": BODY_JOINT_FRICTION_RANGE,
      },
    ),
    "wheel_joint_friction": EventTermCfg(
      mode="startup",
      func=dr.joint_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS),
        "operation": "abs",
        "ranges": WHEEL_JOINT_FRICTION_RANGE,
      },
    ),
    "tyre_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=TYRE_GEOMS),
        "operation": "abs",
        "ranges": TYRE_FRICTION_RANGE,
        "shared_random": True,
      },
    ),
    "leg_encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS),
        "bias_range": LEG_ENCODER_BIAS_RANGE,
      },
    ),
    "body_encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=BODY_JOINTS),
        "bias_range": BODY_ENCODER_BIAS_RANGE,
      },
    ),
    "sync_joint_targets": EventTermCfg(
      mode="reset",
      func=sync_joint_targets_on_reset,
    ),
  }
  return events


##
# Unified entry point called at the end of every task's env_cfg.py.
##

# should let actor get noise while critic separate and immune to noise
def apply_shared_noise(
  cfg: ManagerBasedRlEnvCfg,
  play: bool = False,
  enable_dr: bool | None = None,
) -> ManagerBasedRlEnvCfg:
  # attach delay, noise, and events
  active = (not play) if enable_dr is None else enable_dr

  _NOISE_FREE_ACTOR_TERMS = ("actions", "command")
  if "actor" in cfg.observations:
    actor = cfg.observations["actor"]
    for name, term in actor.terms.items():
      if name in OBS_NOISE and term.noise is None:
        term.noise = deepcopy(OBS_NOISE[name])
      elif name not in OBS_NOISE and name not in _NOISE_FREE_ACTOR_TERMS and term.noise is None:
        # report for missing noise
        warnings.warn(f"Actor observation '{name}' has no entry in OBS_NOISE.", stacklevel=2)
    actor.enable_corruption = active
  if "critic" in cfg.observations:
    cfg.observations["critic"].enable_corruption = False

  # a switch for noise
  if active:
    _inject_actuator_delay(cfg, JOINT_DELAY_LAG_STEPS)
    cfg.events.update(shared_dr_events())

  return cfg
