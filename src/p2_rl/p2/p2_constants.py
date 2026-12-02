"""constants for p2 robot"""

# imports
from __future__ import annotations
from pathlib import Path
import math

import mujoco
import numpy as np
from mjlab.actuator import (
  BuiltinPositionActuatorCfg,
  BuiltinVelocityActuatorCfg,
  IdealPdActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg 
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.spec_config import GeomCfg


##
# Joint groups: define joint in groups.
##

LEGS = ("right_front", "left_front", "right_rear", "left_rear")
LEG_JOINTS = tuple(
  f"{leg}_{joint}" for leg in LEGS for joint in ("hip_swing", "thigh_pitch", "knee_motor")
)
ARM_JOINTS = tuple(
  f"{side}{joint}" for side in ("", "left_") for joint in ("arm_deploy", "arm_pitch", "hand_roll")
)
WHEEL_JOINTS = tuple(f"{leg}_wheel_spin" for leg in LEGS)
BODY_JOINTS = ("body_rear_fold", "body_front_fold")

# some constants which has unit meters
WHEEL_RADIUS = 0.06
HALF_WHEELBASE = 0.279


##
# MJCF and assets: things outside the xml model and refine
##

P2_XML = Path(__file__).resolve().parents[3] / "xml_model" / "p2_rl.xml" # location
assert P2_XML.exists()

# offset and joint limits

# RH17 middle two motors offset to make robot four feet body shape
BODY_FOLD_DEG = {"body_rear_fold": 137.4869, "body_front_fold": -99.6377}

# hip range: assume 0 pos is when holding thigh motor perpendicular to ground:
_HIP_OPEN_AT_ZERO_DEG = 90.0
_HIP_OPEN_RANGE_DEG = (45.0, 135.0) # range given is +- 45 deg
_HIP_OUTWARD_SIGN = { # direction for hip rotation matters
  "right_front": 1.0,
  "left_front": -1.0,
  "right_rear": -1.0,
  "left_rear": 1.0,
}

# hip range limits
def _hip_range(leg: str) -> list[float]:
  sign = _HIP_OUTWARD_SIGN[leg]
  bounds = sorted(
    math.radians(sign * (limit - _HIP_OPEN_AT_ZERO_DEG)) for limit in _HIP_OPEN_RANGE_DEG
  )
  return bounds

# limit the kneel, thigh link and lower-leg link should have max 130 deg 
_KNEE_OPEN_AT_ZERO_DEG = {"front": 28.00, "rear": 123.72}
_KNEE_OPEN_RANGE_DEG = {"front": (15.0, 130.0), "rear": (15.0, 130.0)}

# kneel range limits
def _knee_range(leg: str) -> list[float]:
  end = leg.split("_")[1]
  zero = _KNEE_OPEN_AT_ZERO_DEG[end]
  low, high = (math.radians(limit - zero) for limit in _KNEE_OPEN_RANGE_DEG[end])
  # Left knee joint axis (-1, 0, 0) mirrors right (1, 0, 0).
  return [low, high] if leg.startswith("right") else [-high, -low]

# given cad origin not on robot force on robot (O0)
_BASE_ORIGIN_CAD = np.array([0.0, 0.254882, 0.334871])

# given xml currently is not z up, rotate the entire body to force z up
def _move_base_frame(spec: mujoco.MjSpec) -> None:
  base = spec.body("base_link")
  # the part with battery exposed should face upward (downward would be so wrong)
  forward = -np.asarray(spec.joint("right_rear_hip_swing").axis, dtype=float)
  forward /= np.linalg.norm(forward)
  left = np.array([1.0, 0.0, 0.0])
  assert abs(forward @ left) < 1e-9
  cad_to_base = np.stack([forward, left, np.cross(forward, left)])
  rotation = np.zeros(4)
  mujoco.mju_mat2Quat(rotation, cad_to_base.flatten())
  for child in (*base.geoms, *base.bodies):
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, rotation, child.quat)
    child.pos = cad_to_base @ (child.pos - _BASE_ORIGIN_CAD)
    child.quat = quat
  # update the inertia correspondingly
  ixx, iyy, izz, ixy, ixz, iyz = base.fullinertia
  inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
  inertia = cad_to_base @ inertia @ cad_to_base.T
  base.fullinertia = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
  base.ipos = cad_to_base @ (base.ipos - _BASE_ORIGIN_CAD)
  base.quat = [1.0, 0.0, 0.0, 0.0]
  base.pos = [0.0, 0.0, 1.0]
  
# clean up xml uncessary stuff and add sensors to robot
def get_spec(visuals: bool = True) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(P2_XML))
  # mjlab adds its own actuators and terrain.
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  spec.delete(spec.geom("ground"))
  if not visuals:
    for geom in list(spec.geoms):
      if geom.group != 3:
        spec.delete(geom)
    for mesh in list(spec.meshes):
      if mesh.file.startswith("visual/"):
        spec.delete(mesh)
  _move_base_frame(spec)

  # set brake motor to corresponding position
  for name, angle in BODY_FOLD_DEG.items():
    spec.equality("brake_" + name).data[0] = math.radians(angle)

  # make leg and hip limit work
  for leg in LEGS:
    hip = spec.joint(f"{leg}_hip_swing")
    hip.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    hip.range = _hip_range(leg)

    knee = spec.joint(f"{leg}_knee_motor")
    knee.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    knee.range = _knee_range(leg)

  # put the imu on robots, the imu exist in three plates of robot, since we need
  # to avoid the encoder error from RH17:
  # the imu should match the convention: z up, x forward and y left
  imu_mounts = (
    ("imu",       "base_link",   "base_link_collision_top_plate",       (1.0, 0.0, 0.0, 0.0)),
    ("imu_mid",   "body_middle", "body_middle_collision_cross_plate_2", (-0.059401, 0.704607, 0.704607, 0.059401)),
    ("imu_front", "body_front",  "body_front_collision_top_plate",      (0.5, 0.5, 0.5, -0.5)),
  )
  # add sensor correspondingly
  for site_name, body_name, plate_name, site_quat in imu_mounts:
    plate = spec.geom(plate_name)
    pos = plate.pos + [0.0, 0.0, min(plate.size)] if body_name == "base_link" else plate.pos
    spec.body(body_name).add_site(name=site_name, pos=pos, quat=site_quat, group=5)

    spec.add_sensor(
      name=f"{site_name}_ang_vel",
      type=mujoco.mjtSensor.mjSENS_GYRO,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      objname=site_name,
    )
    spec.add_sensor(
      name=f"{site_name}_up",
      type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS,
      objtype=mujoco.mjtObj.mjOBJ_BODY,
      objname="world",
      reftype=mujoco.mjtObj.mjOBJ_SITE,
      refname=site_name,
    )
  
  #velocimeter near main imu for critic environment
  spec.add_sensor(
    name="imu_lin_vel",
    type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="imu",
  )
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="base_link",
  )
  
  for leg in LEGS:
    # center of wheel mark help finding the balance state and whether slip happens
    centre = spec.geom(f"{leg}_wheel_collision").pos
    spec.body(f"{leg}_wheel").add_site(name=f"{leg}_foot", pos=centre, group=5)
  return spec

# when training dont display things
def get_training_spec() -> mujoco.MjSpec:
  """The model without display geometry: needs only meshes/collision_rl."""
  return get_spec(visuals=False)


##
# Actuator config: PD configuration and output limit
##

# torque output for legging dynamics
# for such linkage structrue must use explicit PD otherwise kill mujoco integrator
P2_LEG_ACTUATOR = IdealPdActuatorCfg( # close to MCU explicit PD
  target_names_expr=LEG_JOINTS,
  stiffness=400.0,
  damping=4.0,
  effort_limit=97.0,
)

# implicit PD, the arm stuff only need move to what position is ok
P2_ARM_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=ARM_JOINTS,
  stiffness=40.0,
  damping=0.3,
  effort_limit=40.0,
)

# implicit PD, the wheel only cares how fast it rotates, wheel is M3508
M3508_SPEED_LOOP_GAIN = 1.0
M3508_ROTOR_INERTIA = 0.0065
M3508_CONTINUOUS_TORQUE = 3.0
# from datasheet
M3508_RATED_RPM = 469.0
P2_WHEEL_ACTUATOR_M3508 = BuiltinVelocityActuatorCfg(
  target_names_expr=WHEEL_JOINTS,
  damping=M3508_SPEED_LOOP_GAIN,
  effort_limit=4.5,
  armature=M3508_ROTOR_INERTIA,
)

# folding part motor
RH17_RATED_TORQUE = 35.0
P2_BODY_ACTUATOR = IdealPdActuatorCfg(
  target_names_expr=BODY_JOINTS,
  stiffness=400.0,
  damping=10.0,
  effort_limit=54.0,
)

##
# Keyframes config: for prone to stand range
##

# maximum / minimum height and where forearm should be
PRONE_HEIGHT = 0.1850
STAND_HEIGHT = 0.4500
ARM_DEPLOY_DEG = 100.0

# get the prone and stand config
def _pose_angle_deg(
  front_thigh: float, front_knee: float, rear_thigh: float, rear_knee: float
) -> dict[str, float]:
  return {
    **BODY_FOLD_DEG,
    "right_front_thigh_pitch": front_thigh,
    "right_front_knee_motor": front_knee,
    "right_rear_thigh_pitch": rear_thigh,
    "right_rear_knee_motor": rear_knee,
    "left_front_thigh_pitch": -front_thigh,
    "left_front_knee_motor": -front_knee,
    "left_rear_thigh_pitch": -rear_thigh,
    "left_rear_knee_motor": -rear_knee,
    "arm_deploy": ARM_DEPLOY_DEG,
    "left_arm_deploy": -ARM_DEPLOY_DEG,
  }

# thigh and lower leg configuration for minimum pose and max height pose
PRONE_ANGLE_DEG = _pose_angle_deg(148.2016, -3.4420, 4.6457, -94.2966)
STAND_ANGLE_DEG = _pose_angle_deg(113.1023, 67.8226, -29.9204, -20.8639)

def pose_joint_pos(angles_deg: dict[str, float]) -> dict[str, float]:
  """Convert deg pose dict to rad and populate four-bar follower angles."""
  pos = {name: math.radians(deg) for name, deg in angles_deg.items()}
  for leg in LEGS:
    knee = pos[f"{leg}_knee_motor"]
    pos[f"{leg}_auto_knee_linkage"] = knee
    pos[f"{leg}_auto_pushrod_linkage"] = -knee
  return pos

PRONE_JOINT_POS = pose_joint_pos(PRONE_ANGLE_DEG)
STAND_JOINT_POS = pose_joint_pos(STAND_ANGLE_DEG)

# initially should start at the prone height
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, PRONE_HEIGHT),
  joint_pos=PRONE_JOINT_POS,
  joint_vel={".*": 0.0},
)

##
# Collision config: config the forced react with robot
##

_foot_regex = r"^(right|left)_(front|rear)_wheel_collision$"
_collision_regex = r".*_collision.*"

# must use GeomCfg, CollisionCfg will remove all other collision which already in xml
FULL_COLLISION = GeomCfg(
  geom_names_expr=(_collision_regex,),
  condim={_foot_regex: 3, _collision_regex: 1}, # foot support: 1D, firction: 2D
  priority={_foot_regex: 1},
  friction={_foot_regex: (0.6,)}, # foot regex need this friction force
  solimp={_foot_regex: (0.9, 0.95, 0.023)},  # ground should be hard enough
)

##
# Simulation config
##

# 500Hz for real physics, also give it enough space to do calculation for legs
def get_p2_sim_cfg() -> SimulationCfg:
  return SimulationCfg(
    nconmax=200,
    njmax=600,
    mujoco=MujocoCfg(timestep=0.002, iterations=10, ls_iterations=20),
  )
  
##
# Packing config: pack all things above together used to compile model 
##

P2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    P2_LEG_ACTUATOR,
    P2_ARM_ACTUATOR,
    P2_BODY_ACTUATOR,  # brake at the begining 
    P2_WHEEL_ACTUATOR_M3508,
  ),
  soft_joint_pos_limit_factor=0.9, # used by RL penalty exceed means close to motor limit
)

# fresh p2_rl instance
def get_p2_robot_cfg(visuals: bool = True) -> EntityCfg:
  # A training server may hold only the collision meshes.
  visuals = visuals and (P2_XML.parent / "meshes" / "visual").is_dir()
  return EntityCfg(
    init_state=INIT_STATE,
    geoms=(FULL_COLLISION,),
    spec_fn=get_spec if visuals else get_training_spec,
    articulation=P2_ARTICULATION,
  )

# render to check
if __name__ == "__main__":
    # should not include since robot will be send to linux server gpu for training
    import argparse
    import time

    import mujoco.viewer as viewer
    from mjlab.entity.entity import Entity

    parser = argparse.ArgumentParser(description="Static pose preview for P2.")
    parser.add_argument("--pose", choices=("prone", "stand"), default="prone")
    args = parser.parse_args()

    robot = Entity(get_p2_robot_cfg(visuals=True))
    spec = robot.spec
    spec.worldbody.add_geom(
        name="preview_ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[5.0, 5.0, 0.05],
        rgba=[0.82, 0.86, 0.90, 1.0],
        contype=0,
        conaffinity=0,
    )
    model = spec.compile()
    data = mujoco.MjData(model)

    pose = PRONE_JOINT_POS if args.pose == "prone" else STAND_JOINT_POS
    height = PRONE_HEIGHT if args.pose == "prone" else STAND_HEIGHT
    data.qpos[0:7] = [0.0, 0.0, height, 1.0, 0.0, 0.0, 0.0]
    for name, val in pose.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = val
    mujoco.mj_forward(model, data)

    # launch_passive never steps physics, so the robot stays frozen in this pose.
    with viewer.launch_passive(model, data) as v:
        v.opt.sitegroup[5] = True
        v.opt.label = mujoco.mjtLabel.mjLABEL_SITE
        v.sync()
        while v.is_running():
            time.sleep(0.02)