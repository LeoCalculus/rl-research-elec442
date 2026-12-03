"""Environment configuration for Expert 2 (P2-locomotion)."""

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
  M3508_CONTINUOUS_TORQUE,
  M3508_RATED_RPM,
  PRONE_JOINT_POS,
  STAND_HEIGHT,
  STAND_JOINT_POS,
  WHEEL_JOINTS,
  WHEEL_RADIUS,
  get_p2_robot_cfg,
  get_p2_sim_cfg,
)

from . import mdp
from .commands import LocomotionCommandCfg

##
# Static references: geom/body names, symmetry pairs, motor limits, and nominal geometry
##

COMMAND_NAME = "locomotion"

TYRE_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEGS)
WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in LEGS)
# low-clearance parts near the tyres: penalize scraping, do not instant-kill exploration
LOW_CLEARANCE_BODIES = (
  tuple(f"{leg}_lower_leg" for leg in LEGS)
  + tuple(f"{leg}_aux_wheel" for leg in LEGS)
  + ("arm_link", "left_arm_link")
)

# matched left/right joint lists for parked symmetry penalty (left_axis == -right_axis)
RIGHT_LEG_JOINTS = tuple(name for name in LEG_JOINTS if name.startswith("right_"))
LEFT_LEG_JOINTS = tuple(
  "left_" + name.removeprefix("right_") for name in RIGHT_LEG_JOINTS
)

# keep identical leg action zero-point as Expert 1 for unified future student distillation
MID_LEG_POS = {
  name: 0.5 * (PRONE_JOINT_POS.get(name, 0.0) + STAND_JOINT_POS.get(name, 0.0))
  for name in LEG_JOINTS
}

# M3508 rated speed limit in rad/s (~49.11 rad/s -> ~2.95 m/s tyre speed)
M3508_MAX_RAD_S = M3508_RATED_RPM * 2.0 * math.pi / 60.0

# collision-free wheel x positions in base heading frame (+5 cm forward clears rear arms)
NOMINAL_FRONT_FOOT_X = 0.3092
NOMINAL_REAR_FOOT_X = -0.2500


##
# Environment assembly: pack robot, sensors, obs, actions, events, rewards, terminations
##

def p2_locomotion_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  # keep shared default_joint_pos (PRONE) so joint_pos_rel matches Expert 1 for distillation;
  # standing spawn is handled by reset_pose below, not by mutating INIT_STATE
  robot = get_p2_robot_cfg(visuals=play)

  # reusable handles for robot joint/actuator/site/body groups
  legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
  hips = SceneEntityCfg("robot", joint_names=tuple(f"{leg}_hip_swing" for leg in LEGS))
  wheels = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS)
  wheel_motors = SceneEntityCfg("robot", actuator_names=WHEEL_JOINTS)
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
  # Sensors: tyre ground contact + illegal non-wheel ground contact for termination
  ##

  tyres = ContactSensorCfg(
    name="tyre_ground_contact",
    primary=ContactMatch(mode="geom", entity="robot", pattern=TYRE_GEOMS),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"), # found > 0 means touching; force goes to critic obs
    reduce="netforce",
    num_slots=1,
  )
  non_tyre_ground = ContactSensorCfg(
    name="non_tyre_ground_contact",
    primary=ContactMatch(
      mode="body",
      entity="robot",
      pattern=".*",
      exclude=WHEEL_BODIES + LOW_CLEARANCE_BODIES, # chassis, hips, thighs, wrists, hands
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  low_clearance_ground = ContactSensorCfg(
    name="low_clearance_ground_contact",
    primary=ContactMatch(
      mode="body",
      entity="robot",
      pattern=LOW_CLEARANCE_BODIES, # lower legs, aux wheels, and stowed arm motors
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  ##
  # Commands: unified (h_ref, h*, v_ref, v*, w_ref, w*) for four-wheel locomotion
  ##

  commands = {
    COMMAND_NAME: LocomotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(2.5, 4.5), # 2-3 transitions per 10 s episode (move -> stop -> move)
      height_range=(0.25, STAND_HEIGHT), # four-leg driving band (never lays prone)
      height_ramp_speed=0.15,
      low_height_prob=0.15,
      stand_height_prob=0.45, # concentrate on full stand for Expert 3 handover
      min_move_height=0.22,
      lin_vel_range=(-1.0, 1.0), # m/s, + forward / - backward
      lin_vel_deadzone=0.10,
      lin_accel=1.0,
      lin_decel=2.5, # faster deceleration for sudden stops
      lin_still_prob=0.25,
      ang_vel_range=(-1.5, 1.5), # rad/s, + left / - right
      ang_vel_deadzone=0.20,
      ang_accel=1.5,
      ang_decel=3.0,
      ang_still_prob=0.25,
      full_stop_prob=0.15,      # stop prob on episode start or when already stopped
      post_move_stop_prob=0.55, # after motion, 55% chance to practice sudden stop & settle
    )
  }

  ##
  # Observations: identical proprioception layout to Expert 1 (shared for distillation)
  # Note: sensor noise is attached by apply_shared_noise() via OBS_NOISE keys.
  ##

  actor_terms = {
    # 3 plate IMU gyros (rad/s) for rear, middle, and front body plates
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
    # 3 plate IMU gravity unit vectors (tilt sensing; robust to RH-17 encoder drift)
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
    # leg encoders relative to default pose; biased=True injects DR zero offset
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": True, "asset_cfg": legs},
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": legs},
    ),
    # wheel encoder velocities (rad/s)
    "wheel_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": wheels},
    ),
    # body fold encoders (kept identical across experts for student distillation)
    "fold_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"biased": True, "asset_cfg": body_folds},
    ),
    "fold_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": body_folds},
    ),
    # previous 16D action (12 legs + 4 wheels) and 6D locomotion command (noise-free)
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
    "command": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": COMMAND_NAME},
    ),
  }

  # critic starts from actor terms, removes encoder bias, and adds privileged ground truth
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
      params={"command_name": COMMAND_NAME}, # exact chassis z above ground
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
  # Actions: 12D leg PD targets + 4D wheel velocity targets + 0D arm/fold holds
  ##

  actions = {
    # pure RL leg position targets (identical offset & scale to Expert 1)
    "leg_pos": envs_mdp.JointPositionActionCfg(
      entity_name="robot",
      actuator_names=LEG_JOINTS,
      scale={
        r".*_hip_swing": 0.25,  # lateral balance / turn lean margin around 0 rad
        r".*_thigh_pitch": 0.8, # full height adjustment stroke within [-1, 1]
        r".*_knee_motor": 0.8,
      },
      offset=MID_LEG_POS,
      use_default_offset=False, # must be False so MID_LEG_POS is not overwritten
    ),
    # pure RL M3508 wheel velocity targets, clipped to motor rated RPM
    "wheel_vel": envs_mdp.JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=WHEEL_JOINTS,
      scale=20.0, # action +-1.0 -> +-20 rad/s (~+-1.2 m/s tyre speed)
      use_default_offset=False,
      clip={".*": (-M3508_MAX_RAD_S, M3508_MAX_RAD_S)},
    ),
    # hold stowed arms upward at default_joint_pos (0 policy dims)
    "arm_hold": FixedJointHoldActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
    ),
    # match fold PD target to current angle so mechanical brakes carry load at ~0 torque
    "fold_hold": BrakedFoldHoldActionCfg(
      entity_name="robot",
      actuator_names=BODY_JOINTS,
    ),
  }

  ##
  # Events: always reset upright in standing pose (shared DR appended at bottom)
  ##

  events = {
    "reset_pose": EventTermCfg(
      func=mdp.reset_to_start_pose,
      mode="reset",
      params={
        "command_name": COMMAND_NAME,
        "stand_prob": 1.0, # always start standing so Expert 2 does not retrain Expert 1
        "xy_range": 0.1,   # small random spawn offset (m)
        "drop": 0.005,     # 5 mm clearance so tyres do not spawn penetrating ground
      },
    ),
  }

  ##
  # Rewards: track (v_ref, w_ref, h_ref) cleanly while keeping wheels planted and body level
  ##

  rewards = {
    # --- Primary locomotion tracking (positive) ---
    "lin_vel_tracking": RewardTermCfg(
      func=mdp.lin_vel_tracking,
      weight=3.5, # primary drive: forward, backward, and sudden stop
      params={"command_name": COMMAND_NAME, "std": 0.25},
    ),
    "yaw_rate_tracking": RewardTermCfg(
      func=mdp.yaw_rate_tracking,
      weight=2.5, # turning arcs and in-place self-rotation
      params={"command_name": COMMAND_NAME, "std": 0.35},
    ),

    # --- Height, posture, and leg geometry (positive) ---
    "height_tracking": RewardTermCfg(
      func=mdp.height_tracking,
      weight=2.0, # track h_ref tightly across [0.25, 0.45] m, scaled by share of wheels on ground
      params={"command_name": COMMAND_NAME, "std": 0.05, "sensor_name": tyres.name},
    ),
    "upright": RewardTermCfg(
      func=velocity_mdp.upright,
      weight=1.5, # keep base_link level (zero roll and pitch)
      params={"std": 0.12, "asset_cfg": base},
    ),
    "foot_x_tracking": RewardTermCfg(
      func=mdp.foot_x_tracking,
      weight=1.0, # keep wheels at nominal x (+0.309 / -0.250 m); std relaxed for braking
      params={
        "std": 0.07,
        "front_x": NOMINAL_FRONT_FOOT_X,
        "rear_x": NOMINAL_REAR_FOOT_X,
        "front_cfg": front_feet,
        "rear_cfg": rear_feet,
      },
    ),
    "wheels_on_ground": RewardTermCfg(
      func=mdp.wheels_on_ground,
      weight=0.5, # bonus for keeping all 4 main tyres planted
      params={"sensor_name": tyres.name},
    ),
    "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=0.5),

    # --- Velocity error guidance & heading/lateral discipline (negative) ---
    "lin_vel_error": RewardTermCfg(
      func=mdp.lin_vel_error_l2,
      weight=-0.5, # smooth gradient at large errors and stops creep when v_ref == 0
      params={"command_name": COMMAND_NAME},
    ),
    "yaw_rate_error": RewardTermCfg(
      func=mdp.yaw_rate_error_l2,
      weight=-0.4, # guides turns and holds straight heading when w_ref == 0
      params={"command_name": COMMAND_NAME},
    ),
    "lateral_vel": RewardTermCfg(
      func=mdp.lateral_vel_l2,
      weight=-0.5, # damp unintended sideways drift
      params={"command_name": COMMAND_NAME},
    ),

    # --- Wheel physics & parked discipline (negative) ---
    "straight_wheel_slip": RewardTermCfg(
      func=mdp.straight_wheel_slip,
      weight=-1.5, # enforce pure rolling when not turning (prevents leg-dragging)
      params={
        "sensor_name": tyres.name,
        "radius": WHEEL_RADIUS,
        "command_name": COMMAND_NAME,
      },
    ),
    "stopped_wheel_vel": RewardTermCfg(
      func=mdp.stopped_wheel_vel,
      weight=-0.01, # hold wheels still only while commanded to stay stopped
      params={"command_name": COMMAND_NAME, "asset_cfg": wheels},
    ),
    "low_clearance_scrape": RewardTermCfg(
      func=mdp.undesired_ground_contact,
      weight=-1.5, # discourage lower legs, stowed arms, and aux wheels from scraping floor
      params={"sensor_name": low_clearance_ground.name},
    ),
    "wheel_torque_limit": RewardTermCfg(
      func=mdp.wheel_torque_over_limit,
      weight=-0.1, # protect M3508 motors above continuous 3.0 N*m rating
      params={"limit": M3508_CONTINUOUS_TORQUE, "asset_cfg": wheel_motors},
    ),
    "hip_deviation": RewardTermCfg(
      func=mdp.hip_deviation,
      weight=-1.0, # unbounded penalty keeps hips vertical (~0 rad) so legs never splay open
      params={"std": 0.06, "asset_cfg": hips},
    ),
    "symmetry": RewardTermCfg(
      func=mdp.mirror_asymmetry,
      weight=-1.5, # keep left/right legs matched during straight driving and turns
      params={
        "right_cfg": SceneEntityCfg(
          "robot", joint_names=RIGHT_LEG_JOINTS, preserve_order=True
        ),
        "left_cfg": SceneEntityCfg(
          "robot", joint_names=LEFT_LEG_JOINTS, preserve_order=True
        ),
      },
    ),
    "stopped_symmetry": RewardTermCfg(
      func=mdp.stopped_symmetry,
      weight=-2.5, # extra symmetry weight when parked (total -4.0) for clean Expert 3 handover
      params={
        "command_name": COMMAND_NAME,
        "right_cfg": SceneEntityCfg(
          "robot", joint_names=RIGHT_LEG_JOINTS, preserve_order=True
        ),
        "left_cfg": SceneEntityCfg(
          "robot", joint_names=LEFT_LEG_JOINTS, preserve_order=True
        ),
      },
    ),

    # --- Balance, smoothness & hardware safety (negative) ---
    "flat_orientation": RewardTermCfg(
      func=envs_mdp.flat_orientation_l2,
      weight=-3.0, # mild enough to allow slight pitch compensation during sudden stops
    ),
    "com_over_wheels": RewardTermCfg(
      func=mdp.com_over_wheels,
      weight=-0.5, # gentle pull toward wheel center without blocking braking weight shift
      params={"asset_cfg": feet},
    ),
    "rise_with_ramp": RewardTermCfg(
      func=mdp.rise_with_ramp,
      weight=-1.0, # track dh_ref/dt and suppress vertical bouncing while driving
      params={"command_name": COMMAND_NAME},
    ),
    "ang_vel_xy": RewardTermCfg(
      func=mdp.ang_vel_xy_l2,
      weight=-0.05, # damp roll/pitch rocking only; never fights yaw turning
    ),
    "leg_action_rate": RewardTermCfg(
      func=mdp.term_action_rate_l2,
      weight=-0.25, # firm leg/hip damping (like old hinge_rate) prevents turn oscillation
      params={"action_name": "leg_pos"},
    ),
    "leg_action_acc": RewardTermCfg(
      func=mdp.term_action_acc_l2,
      weight=-0.05, # 2nd-order smoothness kills high-frequency hip/leg motor jitter
      params={"action_name": "leg_pos"},
    ),
    "wheel_action_rate": RewardTermCfg(
      func=mdp.term_action_rate_l2,
      weight=-0.05, # mild smoothing on wheel speed targets so braking stays responsive
      params={"action_name": "wheel_vel"},
    ),
    "joint_vel": RewardTermCfg(
      func=envs_mdp.joint_vel_l2,
      weight=-2e-3, # damp unnecessary leg/hip speed and buzz
      params={"asset_cfg": legs},
    ),
    "joint_acc": RewardTermCfg(
      func=envs_mdp.joint_acc_l2,
      weight=-2.5e-7, # damp sharp leg accelerations
      params={"asset_cfg": legs},
    ),
    "torque": RewardTermCfg(
      func=envs_mdp.joint_torques_l2,
      weight=-1e-5, # mild overall energy efficiency penalty
    ),
    "joint_limits": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-1.0, # penalize entering outer 10% soft leg joint-limit margin
      params={"asset_cfg": legs},
    ),
    "terminated": RewardTermCfg(
      func=envs_mdp.is_terminated,
      weight=-200.0, # -200 * 0.02 = -4.0 one-time penalty so falling is never an escape
    ),
  }

  ##
  # Terminations: timeout, excessive roll/pitch tilt, or non-wheel ground contact
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=envs_mdp.bad_orientation,
      params={"limit_angle": math.radians(45.0)}, # roll/pitch tilt exceeding 45 deg
    ),
    "non_tyre_ground": TerminationTermCfg(
      func=mdp.illegal_ground_contact,
      params={"sensor_name": non_tyre_ground.name}, # chassis, arms, or legs hit ground
    ),
  }

  ##
  # Pack everything into ManagerBasedRlEnvCfg and attach shared noise/DR last
  ##

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot},
      sensors=(tyres, non_tyre_ground, low_clearance_ground),
      num_envs=1, # overridden by CLI --env.scene.num-envs during training
      env_spacing=3.5, # wider spacing so driving robots stay well separated visually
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
    decimation=10, # 50 Hz policy (10 * 2 ms physics step)
    episode_length_s=int(1e9) if play else 10.0,
  )

  # must be called last so sync_joint_targets runs after reset_pose
  return apply_shared_noise(cfg, play=play)
