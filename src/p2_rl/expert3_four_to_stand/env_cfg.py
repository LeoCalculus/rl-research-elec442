"""Environment configuration for Expert 3 (P2-four-to-stand, residual trajectory RL)."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from p2_rl.p2.noise_cfg import apply_shared_noise
from p2_rl.p2.p2_constants import (
  ARM_JOINTS,
  BODY_JOINTS,
  LEG_JOINTS,
  LEGS,
  M3508_CONTINUOUS_TORQUE,
  M3508_RATED_RPM,
  RH17_RATED_TORQUE,
  WHEEL_JOINTS,
  get_p2_robot_cfg,
  get_p2_sim_cfg,
)

from . import mdp
from .actions import (
  FoldResidualPositionActionCfg,
  ReferenceArmTrackActionCfg,
  ReferenceResidualJointPositionActionCfg,
)
from .commands import TransformCommandCfg

##
# Static references: wheel/chassis bodies, symmetry pairs, and motor speed limits
##

COMMAND_NAME = "transform"

# All 8 wheels that carry the robot at different phases (4 main + 4 knee auxiliary).
WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in LEGS) + tuple(
  f"{leg}_aux_wheel" for leg in LEGS
)
CHASSIS_BODIES = ("base_link", "body_middle", "body_front")

# Matched left/right joint lists for mirror symmetry penalty (left_axis == -right_axis).
RIGHT_LEG_JOINTS = tuple(name for name in LEG_JOINTS if name.startswith("right_"))
LEFT_LEG_JOINTS = tuple(
  "left_" + name.removeprefix("right_") for name in RIGHT_LEG_JOINTS
)

M3508_MAX_RAD_S = M3508_RATED_RPM * 2.0 * math.pi / 60.0


##
# Environment assembly: residual RL along the approved kneel sequence (pitch-only)
##


def p2_four_to_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  robot = get_p2_robot_cfg(visuals=play)

  legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
  hips = SceneEntityCfg("robot", joint_names=tuple(f"{leg}_hip_swing" for leg in LEGS))
  wheels = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS)
  wheel_motors = SceneEntityCfg("robot", actuator_names=WHEEL_JOINTS)
  body_folds = SceneEntityCfg("robot", joint_names=BODY_JOINTS, preserve_order=True)
  fold_motors = SceneEntityCfg("robot", actuator_names=BODY_JOINTS)
  moving_joints = SceneEntityCfg("robot", joint_names=LEG_JOINTS + BODY_JOINTS)

  ##
  # Sensors: 8-wheel support sensor (4 main + 4 aux) and chassis crash detector
  ##

  wheel_contact = ContactSensorCfg(
    name="wheel_ground_contact",
    primary=ContactMatch(mode="body", entity="robot", pattern=WHEEL_BODIES),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="netforce",
    num_slots=1,
  )
  chassis_contact = ContactSensorCfg(
    name="chassis_ground_contact",
    primary=ContactMatch(mode="body", entity="robot", pattern=CHASSIS_BODIES),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  ##
  # Command: forward kneel trajectory playback + automatic RH-17 brake switching
  ##

  commands = {
    COMMAND_NAME: TransformCommandCfg(
      entity_name="robot",
      direction="forward",
      resampling_time_range=(100.0, 100.0), # single-direction expert: no mid-episode flip
      wheel_sensor_name=wheel_contact.name,
      playback_speed=1.0,
      ready_time=0.3,
      settle_time=0.5,
      brake_tolerance=0.025,
      brake_timeout=2.0,
    )
  }

  ##
  # Observations: exact same 50D proprioceptive layout as Experts 1 & 2 (for distillation)
  ##

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
    ),
    "mid_ang_vel": ObservationTermCfg(
      func=envs_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_mid_ang_vel"},
    ),
    "front_ang_vel": ObservationTermCfg(
      func=envs_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_front_ang_vel"},
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity_from_sensor,
      params={"sensor_name": "robot/imu_up"},
    ),
    "mid_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity_from_sensor,
      params={"sensor_name": "robot/imu_mid_up"},
    ),
    "front_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity_from_sensor,
      params={"sensor_name": "robot/imu_front_up"},
    ),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": True, "asset_cfg": legs},
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": legs},
    ),
    "wheel_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": wheels},
    ),
    "fold_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": True, "asset_cfg": body_folds},
    ),
    "fold_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": body_folds},
    ),
    # 18D previous action (12 legs + 4 wheels + 2 folds) and 3D transform command.
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
    "command": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": COMMAND_NAME},
    ),
  }

  critic_terms = {
    **{
      name: ObservationTermCfg(func=term.func, params=dict(term.params))
      for name, term in actor_terms.items()
    },
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": False, "asset_cfg": legs},
    ),
    "fold_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": False, "asset_cfg": body_folds},
    ),
    "base_height": ObservationTermCfg(
      func=mdp.base_height,
      params={"command_name": COMMAND_NAME},
    ),
    "height_error": ObservationTermCfg(
      func=mdp.height_error_obs,
      params={"command_name": COMMAND_NAME},
    ),
    "leg_ref_error": ObservationTermCfg(
      func=mdp.joint_pos_err_reference,
      params={"command_name": COMMAND_NAME, "asset_cfg": legs},
    ),
    "fold_ref_error": ObservationTermCfg(
      func=mdp.joint_pos_err_reference,
      params={"command_name": COMMAND_NAME, "asset_cfg": body_folds},
    ),
    "com_offset": ObservationTermCfg(
      func=mdp.com_offset,
      params={"command_name": COMMAND_NAME},
    ),
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "wheel_contact": ObservationTermCfg(
      func=mdp.wheel_contact,
      params={"command_name": COMMAND_NAME},
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True),
    "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True),
  }

  ##
  # Actions: 18D residual control around kneel_reference + 0D deterministic arm tracking
  ##

  actions = {
    # Tight residual offsets on top of the approved kneel trajectory (zero action = follow path).
    "leg_pos": ReferenceResidualJointPositionActionCfg(
      entity_name="robot",
      actuator_names=LEG_JOINTS,
      command_name=COMMAND_NAME,
      scale={
        r".*_hip_swing": 0.08,  # very tight: keep hips locked in sagittal plane
        r".*_thigh_pitch": 0.15, # small balance/compliance trim around kneel trajectory
        r".*_knee_motor": 0.15,
      },
    ),
    # Small wheel braking/balance trim around 0 rad/s to keep front wheels planted.
    "wheel_vel": envs_mdp.JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=WHEEL_JOINTS,
      scale=3.0,
      use_default_offset=False,
      clip={".*": (-M3508_MAX_RAD_S, M3508_MAX_RAD_S)},
    ),
    # Body fold residuals (automatically switches to ~0 torque while brakes are locked).
    "fold_pos": FoldResidualPositionActionCfg(
      entity_name="robot",
      actuator_names=BODY_JOINTS,
      preserve_order=True,
      command_name=COMMAND_NAME,
      scale=0.10,
    ),
    # Deterministically tracks arm_deploy (+100 -> +1.8 deg) for clearance and counterbalance.
    "arm_track": ReferenceArmTrackActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      command_name=COMMAND_NAME,
    ),
  }

  ##
  # Events: RSI in training (35% start, 55% mid-phase, 10% end); full motion from start in play
  ##

  events = {
    "reset_pose": EventTermCfg(
      func=mdp.reset_to_transform_state,
      mode="reset",
      params={
        "command_name": COMMAND_NAME,
        "start_end_prob": 1.0 if play else 0.35,
        "goal_end_prob": 0.0 if play else 0.10,
        "xy_range": 0.1,
        "drop": 0.004,
      },
    ),
  }

  ##
  # Rewards: hard joint tracking + pitch-only orientation (kill roll and yaw!)
  ##

  rewards = {
    # --- Hard trajectory tracking (positive) ---
    "leg_tracking": RewardTermCfg(
      func=mdp.posture_tracking,
      weight=3.0, # hard tracking of 12 leg joints along kneel reference
      params={"command_name": COMMAND_NAME, "std": 0.08, "asset_cfg": legs},
    ),
    "fold_tracking": RewardTermCfg(
      func=mdp.posture_tracking,
      weight=2.5, # hard tracking of the 2 RH-17 fold joints (critical for brake lock)
      params={"command_name": COMMAND_NAME, "std": 0.04, "asset_cfg": body_folds},
    ),
    "height_tracking": RewardTermCfg(
      func=mdp.height_tracking,
      weight=2.5, # follow reference base height while required support wheels touch ground
      params={"command_name": COMMAND_NAME, "std": 0.03},
    ),
    "gravity_tracking": RewardTermCfg(
      func=mdp.gravity_tracking,
      weight=2.5, # tracks planned pitch past 90 deg and keeps roll near 0
      params={"command_name": COMMAND_NAME, "std": 0.12},
    ),
    "supported": RewardTermCfg(
      func=mdp.supported,
      weight=1.0, # all expected main/auxiliary support wheels stay grounded
      params={"command_name": COMMAND_NAME},
    ),
    "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=0.5),

    # --- Unbounded hard joint guidance (negative) ---
    "leg_error_l2": RewardTermCfg(
      func=mdp.posture_error_l2,
      weight=-4.0, # pulls legs straight back onto reference if disturbed
      params={"command_name": COMMAND_NAME, "asset_cfg": legs},
    ),
    "fold_error_l2": RewardTermCfg(
      func=mdp.posture_error_l2,
      weight=-6.0, # keeps body folds dead-on reference for clean brake engagement
      params={"command_name": COMMAND_NAME, "asset_cfg": body_folds},
    ),
    "hip_deviation": RewardTermCfg(
      func=mdp.hip_deviation,
      weight=-1.5, # lock hips strictly in sagittal plane (no splaying)
      params={"std": 0.05, "asset_cfg": hips},
    ),
    "symmetry": RewardTermCfg(
      func=mdp.mirror_asymmetry,
      weight=-2.0, # strict left-right leg symmetry throughout the kneel
      params={
        "right_cfg": SceneEntityCfg(
          "robot", joint_names=RIGHT_LEG_JOINTS, preserve_order=True
        ),
        "left_cfg": SceneEntityCfg(
          "robot", joint_names=LEFT_LEG_JOINTS, preserve_order=True
        ),
      },
    ),

    # --- Pitch-only discipline: aggressively kill roll and yaw (zero gimbal lock) ---
    "roll_penalty": RewardTermCfg(
      func=mdp.roll_gravity_l2,
      weight=-12.0, # exact sin^2(roll) penalty valid even past 90 deg pitch
    ),
    "roll_ang_vel": RewardTermCfg(
      func=mdp.roll_ang_vel_l2,
      weight=-0.5, # kill lateral roll velocity
    ),
    "yaw_ang_vel": RewardTermCfg(
      func=mdp.yaw_ang_vel_l2,
      weight=-1.0, # kill world yaw rate
    ),
    "yaw_drift": RewardTermCfg(
      func=mdp.yaw_drift_l2,
      weight=-3.0, # kill cumulative heading twist (via base Y-axis, no gimbal lock)
      params={"command_name": COMMAND_NAME},
    ),

    # --- Balance, parking, smoothness & motor ratings (negative) ---
    "com_tracking": RewardTermCfg(
      func=mdp.com_tracking,
      weight=-2.0, # keep whole-robot COM on the balanced kneel curve
      params={"command_name": COMMAND_NAME},
    ),
    "front_wheel_speed": RewardTermCfg(
      func=mdp.front_wheel_speed_l2,
      weight=-1.5, # stay parked on the spot while transforming
      params={"command_name": COMMAND_NAME},
    ),
    "leg_action_rate": RewardTermCfg(
      func=mdp.term_action_rate_l2,
      weight=-0.25,
      params={"action_name": "leg_pos"},
    ),
    "leg_action_acc": RewardTermCfg(
      func=mdp.term_action_acc_l2,
      weight=-0.05,
      params={"action_name": "leg_pos"},
    ),
    "fold_action_rate": RewardTermCfg(
      func=mdp.term_action_rate_l2,
      weight=-0.25,
      params={"action_name": "fold_pos"},
    ),
    "wheel_action_rate": RewardTermCfg(
      func=mdp.term_action_rate_l2,
      weight=-0.05,
      params={"action_name": "wheel_vel"},
    ),
    "joint_vel": RewardTermCfg(
      func=envs_mdp.joint_vel_l2,
      weight=-1e-3,
      params={"asset_cfg": moving_joints},
    ),
    "joint_acc": RewardTermCfg(
      func=envs_mdp.joint_acc_l2,
      weight=-2.5e-7,
      params={"asset_cfg": moving_joints},
    ),
    "torque": RewardTermCfg(func=envs_mdp.joint_torques_l2, weight=-1e-5),
    "fold_torque_limit": RewardTermCfg(
      func=mdp.torque_over_limit,
      weight=-0.02, # keep RH-17 within continuous 35 N*m rating
      params={"limit": RH17_RATED_TORQUE, "asset_cfg": fold_motors},
    ),
    "wheel_torque_limit": RewardTermCfg(
      func=mdp.torque_over_limit,
      weight=-0.1, # keep M3508 within continuous 3.0 N*m rating
      params={"limit": M3508_CONTINUOUS_TORQUE, "asset_cfg": wheel_motors},
    ),
    "joint_limits": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-1.0,
      params={"asset_cfg": legs},
    ),
    "terminated": RewardTermCfg(
      func=envs_mdp.is_terminated,
      weight=-200.0, # -4.0 one-time penalty so tipping/rolling is never an escape
    ),
  }

  ##
  # Terminations: off-reference tilt, excessive roll, chassis ground crash, or NaN
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "off_reference_tilt": TerminationTermCfg(
      func=mdp.off_reference_tilt,
      params={"command_name": COMMAND_NAME, "limit_angle": math.radians(40.0)},
    ),
    "excessive_roll": TerminationTermCfg(
      func=mdp.excessive_roll,
      params={"limit_angle": math.radians(20.0)},
    ),
    "chassis_ground": TerminationTermCfg(
      func=mdp.body_ground_contact,
      params={"sensor_name": chassis_contact.name},
    ),
    "diverged": TerminationTermCfg(func=envs_mdp.nan_detection),
  }

  # Extra constraint headroom for kneel contact geometry (all 8 wheels + fold equalities).
  sim_cfg = get_p2_sim_cfg()
  sim_cfg.nconmax = 200
  sim_cfg.njmax = 1200

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot},
      sensors=(wheel_contact, chassis_contact),
      num_envs=1,
      env_spacing=2.5,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=2.2,
      elevation=-15.0,
      azimuth=135.0,
    ),
    sim=sim_cfg,
    decimation=10, # 50 Hz policy (10 * 2 ms physics step)
    episode_length_s=int(1e9) if play else 18.0, # covers full ~14.6 s kneel + settle + brake
  )

  # Sanitize any transient NaN before termination fires.
  for group in cfg.observations.values():
    group.nan_policy = "sanitize"

  # Must be called last so sync_joint_targets runs after reset_pose.
  return apply_shared_noise(cfg, play=play)
