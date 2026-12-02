"""Environment configuration for Expert 1 (P2-lay-stand)."""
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
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from p2_rl.p2.actions import BrakedFoldHoldActionCfg, FixedJointHoldActionCfg
from p2_rl.p2.noise_cfg import apply_shared_noise
from p2_rl.p2.p2_constants import (
  ARM_JOINTS,
  BODY_JOINTS,
  LEG_JOINTS,
  LEGS,
  PRONE_JOINT_POS,
  STAND_JOINT_POS,
  WHEEL_JOINTS,
  get_p2_robot_cfg,
  get_p2_sim_cfg,
)

from . import mdp
from .commands import HeightCommandCfg

##
# Static references: geom names, symmetry pairs, and nominal pose geometry
##

TYRE_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEGS)
# Matched left/right joint lists for mirror symmetry penalty (left_axis == -right_axis).
RIGHT_LEG_JOINTS = tuple(name for name in LEG_JOINTS if name.startswith("right_"))
LEFT_LEG_JOINTS = tuple(
  "left_" + name.removeprefix("right_") for name in RIGHT_LEG_JOINTS
)

# Action=0 sits midway between prone and standing so [-1, 1] covers both ends evenly.
MID_LEG_POS = {
  name: 0.5 * (PRONE_JOINT_POS.get(name, 0.0) + STAND_JOINT_POS.get(name, 0.0))
  for name in LEG_JOINTS
}

# Collision-free wheel x positions in base frame (+5 cm forward clears rear arm motors).
NOMINAL_FRONT_FOOT_X = 0.3092
NOMINAL_REAR_FOOT_X = -0.2500


##
# Environment assembly: pack robot, sensors, obs, actions, events, rewards, terminations
##

def p2_prone_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  # Training drops visual meshes to speed up GPU rollout; play keeps them for rendering.
  robot = get_p2_robot_cfg(visuals=play)

  # Reusable handles for robot joint/site/body groups referenced by obs and rewards.
  legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
  hips = SceneEntityCfg("robot", joint_names=tuple(f"{leg}_hip_swing" for leg in LEGS))
  wheels = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS)
  body_folds = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
  feet = SceneEntityCfg("robot", site_names=tuple(f"{leg}_foot" for leg in LEGS))
  front_feet = SceneEntityCfg(
    "robot", site_names=("right_front_foot", "left_front_foot")
  )
  rear_feet = SceneEntityCfg(
    "robot", site_names=("right_rear_foot", "left_rear_foot")
  )
  base = SceneEntityCfg("robot", body_names=("base_link",))

  ##
  # Sensors: detect when each of the 4 tyres touches the ground and its contact force
  ##

  tyres = ContactSensorCfg(
    name="tyre_ground_contact",
    primary=ContactMatch(mode="geom", entity="robot", pattern=TYRE_GEOMS),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"), # found > 0 means touching; force goes to critic obs
    reduce="netforce",
    num_slots=1,
  )

  ##
  # Commands: sample target height h* and ramp h_ref smoothly toward it
  ##

  commands = {
    "height": HeightCommandCfg(
      entity_name="robot",
      resampling_time_range=(3.0, 6.0), # change target height every 3-6 s
      ramp_speed=0.15, # max 0.15 m/s vertical ramp (~1.8 s prone -> stand)
      prone_prob=0.2,  # 20% exact prone, 40% exact stand, 40% random mid-height
      stand_prob=0.4,
    )
  }

  ##
  # Observations: actor sees real onboard sensors; critic adds simulator ground truth
  # Note: sensor noise is NOT set here; apply_shared_noise() matches keys in OBS_NOISE.
  ##

  actor_terms = {
    # 3 plate IMU gyros (rad/s) for rear, middle, and front body plates.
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
    # 3 plate IMU gravity unit vectors (tilt sensing; robust to RH-17 encoder drift).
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
    # Leg encoders relative to default pose; biased=True injects DR encoder zero offset.
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": True, "asset_cfg": legs},
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": legs},
    ),
    # Wheel speeds so the policy can sense and stop unintended rolling.
    "wheel_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": wheels},
    ),
    # Body fold joint encoders (shared proprioception layout for future student distillation).
    "fold_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": True, "asset_cfg": body_folds},
    ),
    "fold_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": body_folds},
    ),
    # Previous policy output and (h_ref, h*) height command (both kept noise-free).
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
    "command": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "height"},
    ),
  }

  # Critic starts from actor terms, removes encoder bias, and adds privileged state.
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
      params={"command_name": "height"}, # exact chassis z above ground
    ),
    "com_height": ObservationTermCfg(func=mdp.com_height), # whole-robot COM z
    "com_offset": ObservationTermCfg(
      func=mdp.com_offset_from_wheels,
      params={"asset_cfg": feet}, # horizontal COM drift from wheel center
    ),
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel), # body-frame vx, vy, vz
    "tyre_contact": ObservationTermCfg(
      func=velocity_mdp.foot_contact,
      params={"sensor_name": tyres.name}, # 4-bit ground contact mask
    ),
    "tyre_forces": ObservationTermCfg(
      func=velocity_mdp.foot_contact_forces,
      params={"sensor_name": tyres.name}, # log-scaled contact force vectors
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True),
    "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True),
  }

  ##
  # Actions: 12-dim leg PD targets + two 0-dim passive holds (wheels stay at 0 rad/s)
  ##

  actions = {
    # Target = action * scale + MID_LEG_POS - encoder_bias (pure RL, no IK feedforward).
    "leg_pos": envs_mdp.JointPositionActionCfg(
      entity_name="robot",
      actuator_names=LEG_JOINTS,
      scale={
        r".*_hip_swing": 0.25,  # tight range around 0 rad for lateral balance only
        r".*_thigh_pitch": 0.8, # full prone-to-stand stroke within [-1, 1]
        r".*_knee_motor": 0.8,
      },
      offset=MID_LEG_POS,
      use_default_offset=False, # must be False so MID_LEG_POS is not overwritten
    ),
    # Hold stowed arms at default_joint_pos (0 policy dims).
    "arm_hold": FixedJointHoldActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
    ),
    # Match fold PD target to current angle so mechanical brakes carry load at ~0 torque.
    "fold_hold": BrakedFoldHoldActionCfg(
      entity_name="robot",
      actuator_names=BODY_JOINTS,
    ),
  }

  ##
  # Events: reset pose (shared DR and sync_joint_targets are appended at the bottom)
  ##

  events = {
    "reset_pose": EventTermCfg(
      func=mdp.reset_to_start_pose,
      mode="reset",
      params={
        "command_name": "height",
        "prone_prob": 1.0 if play else 0.8, # play always starts prone; train mixes 80/20
        "xy_range": 0.1, # small random spawn offset (m)
        "drop": 0.005,   # 5 mm clearance so tyres do not spawn penetrating the ground
      },
    ),
  }

  ##
  # Rewards: positive terms drive standing; negative terms enforce stillness and safety
  ##

  rewards = {
    # --- Task & geometry (positive) ---
    "height_tracking": RewardTermCfg(
      func=mdp.height_tracking,
      weight=3.0, # primary goal: track h_ref within ~3 cm while all 4 wheels touch ground
      params={"command_name": "height", "std": 0.08, "sensor_name": tyres.name},
    ),
    "foot_x_tracking": RewardTermCfg(
      func=mdp.foot_x_tracking,
      weight=1.5, # keep wheels at nominal x (+0.309 / -0.250 m) to prevent leg splits
      params={
        "std": 0.05,
        "front_x": NOMINAL_FRONT_FOOT_X,
        "rear_x": NOMINAL_REAR_FOOT_X,
        "front_cfg": front_feet,
        "rear_cfg": rear_feet,
      },
    ),
    "wheels_on_ground": RewardTermCfg(
      func=mdp.wheels_on_ground,
      weight=0.5, # bonus for keeping all 4 main wheels planted
      params={"sensor_name": tyres.name},
    ),
    "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=0.5), # stay upright without falling
    "upright": RewardTermCfg(
      func=velocity_mdp.upright,
      weight=2.0, # keep base_link level (zero roll and pitch)
      params={"std": 0.1, "asset_cfg": base},
    ),
    
    # penalize non flat orientation
    "flat_orientation": RewardTermCfg(
      func=envs_mdp.flat_orientation_l2,
      weight=-5.0, 
    ),

    # --- Balance & stillness (negative: stop drifting, rolling, and hopping) ---
    "com_over_wheels": RewardTermCfg(
      func=mdp.com_over_wheels,
      weight=-1.0, # pull whole-robot COM toward the center of the 4 wheels
      params={"asset_cfg": feet},
    ),
    "rise_with_ramp": RewardTermCfg(
      func=mdp.rise_with_ramp,
      weight=-1.0, # match vertical speed to ramp rate; prevents jumping or dropping
      params={"command_name": "height"},
    ),
    "hip_deviation": RewardTermCfg(
      func=mdp.hip_deviation,
      weight=-1.0, # keep all 4 hip swings straight near 0 rad
      params={"std": 0.05, "asset_cfg": hips},
    ),
    "symmetry": RewardTermCfg(
      func=mdp.mirror_asymmetry,
      weight=-3.0, # enforce left-right leg symmetry (preserve_order keeps pairs aligned)
      params={
        "right_cfg": SceneEntityCfg(
          "robot", joint_names=RIGHT_LEG_JOINTS, preserve_order=True
        ),
        "left_cfg": SceneEntityCfg(
          "robot", joint_names=LEFT_LEG_JOINTS, preserve_order=True
        ),
      },
    ),
    "planar_speed": RewardTermCfg(
      func=mdp.planar_speed_l2,
      weight=-1.5, # penalize horizontal drift in both x and y
    ),
    "planar_acc": RewardTermCfg(
      func=mdp.planar_acc_l2,
      weight=-0.01, # damp horizontal jerks and twitching
    ),
    "wheel_vel": RewardTermCfg(
      func=envs_mdp.joint_vel_l2,
      weight=-0.05, # stop wheels from slowly creeping forward or backward
      params={"asset_cfg": wheels},
    ),

    # --- Smoothness & hardware safety (negative) ---
    "base_ang_vel": RewardTermCfg(
      func=velocity_mdp.body_angular_velocity_penalty,
      weight=-0.05, # damp chassis rocking (roll/pitch/yaw velocity)
      params={"asset_cfg": base},
    ),
    "action_rate": RewardTermCfg(
      func=envs_mdp.action_rate_l2,
      weight=-0.05, # penalize frame-to-frame policy jitter
    ),
    "joint_vel": RewardTermCfg(
      func=envs_mdp.joint_vel_l2,
      weight=-1e-3, # penalize unnecessary leg velocity once settled
      params={"asset_cfg": legs},
    ),
    "joint_acc": RewardTermCfg(
      func=envs_mdp.joint_acc_l2,
      weight=-2.5e-7, # penalize sharp leg accelerations
      params={"asset_cfg": legs},
    ),
    "torque": RewardTermCfg(
      func=envs_mdp.joint_torques_l2,
      weight=-1e-5, # mild energy efficiency penalty across actuators
    ),
    "joint_limits": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-1.0, # penalize entering the outer 10% soft joint-limit margin
      params={"asset_cfg": legs},
    ),
    "terminated": RewardTermCfg(
      func=envs_mdp.is_terminated,
      weight=-10.0, # one-time penalty on fell_over (does not trigger on time_out)
    ),
  }

  ##
  # Terminations: end episode after timeout or if chassis tilts past 60 deg
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
  }
  # fell_over only ends the episode in play. In training it was an escape: an exploring
  # policy earns a negative reward rate (-72/s at init_std=1.0) while the one-time
  # terminated penalty is only -10 * dt = -0.2, so PPO learned to tip over within 0.4 s.
  # Without it a fall just forfeits the positive terms for the rest of the 10 s episode.
  if play:
    terminations["fell_over"] = TerminationTermCfg(
      func=envs_mdp.bad_orientation,
      params={"limit_angle": math.radians(60.0)},
    )

  ##
  # Pack everything into ManagerBasedRlEnvCfg and attach shared noise/DR last
  ##

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot},
      sensors=(tyres,),
      num_envs=1, # overridden by CLI --env.scene.num-envs during training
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
      elevation=-20.0,
      azimuth=135.0,
    ),
    sim=get_p2_sim_cfg(),
    decimation=10,  # 50 Hz policy (10 * 2 ms physics step).
    episode_length_s=int(1e9) if play else 10.0, # play runs indefinitely; train resets at 10 s
  )

  # Must be called last so sync_joint_targets runs after reset_pose.
  return apply_shared_noise(cfg, play=play)