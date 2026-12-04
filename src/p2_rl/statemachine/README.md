# State Machine

Here using the state machine to control the experts, things we need:

* experts
* experts corresponding actors (inputs to the experts)

## Experts are at:

* src/p2_rl/expert1_prone_stand/hstd08_iter4999_level_stand.pt
* src/p2_rl/expert2_locomotion/hipfix2_iter4999.pt
* src/p2_rl/expert3_four_to_stand/expert3_iter4999.pt
* src/p2_rl/expert4_stand_to_four/expert4_iter4999.pt

## Actor terms:

Expert 1:

```python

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
```


Expert 2:


```python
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
```


Expert3:


```python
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
```


Expert 4: Same as expert 3

## Framework for statemachine

A0 statemachine - only depends on user input:

* user input up/down key → expert 1
* user input not only up/down key also wasd and p(stop) which control the linear / revolute motion → expert 2
* user press key v request transform to kneeling stand → expert 3
* user press key h request transform back to four feet → expert 4


Updated statemachine diagram: pic/key_control.png

Before the experts come in, we first build the model with initial states in p2_constants.py, also implement the joint control since RL is the host for it and only output the desired joint variables at 50Hz (the physics at 500Hz). The experts need the actors values filled in, as we define and write in the actors as above said.

Complete state machine control see: statemachine_breif.drawio


# Known issue

One of the known issue is that when comes from expert 1 to expert 2, also we have the same command for height using A1, but we still can see that there is a sudden height change, one of the reason is that the two trained with different methods, as a result when switching from expert 1 to expert 2 the height was handled differently (two experts have different height error after training) and leads to that sudden drop.





