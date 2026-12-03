"""500 Hz MuJoCo robot plant and sensor reader built directly from p2_constants."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from mjlab.entity.entity import Entity

from p2_rl.p2.p2_constants import (
  ARM_JOINTS,
  BODY_JOINTS,
  LEG_JOINTS,
  M3508_RATED_RPM,
  P2_BODY_ACTUATOR,
  P2_LEG_ACTUATOR,
  PRONE_HEIGHT,
  PRONE_JOINT_POS,
  STAND_HEIGHT,
  STAND_JOINT_POS,
  WHEEL_JOINTS,
  WHEEL_RADIUS,
  get_p2_robot_cfg,
  get_p2_sim_cfg,
)


##
# Timing and hardware limits: 500 Hz physics loop, 50 Hz policy / FSM loop
##

SIM_CFG = get_p2_sim_cfg()
PHYSICS_DT = float(SIM_CFG.mujoco.timestep) # 0.002 s (500 Hz)
DECIMATION = 10                             # 10 physics steps per policy tick
POLICY_DT = PHYSICS_DT * DECIMATION         # 0.02 s (50 Hz)

# M3508 wheel speed cap in rad/s (~49.11 rad/s), matching expert2 / expert3 clip
M3508_MAX_RAD_S = M3508_RATED_RPM * 2.0 * math.pi / 60.0

# Explicit PD gains pulled directly from p2_constants (no duplicated magic numbers)
LEG_KP = float(P2_LEG_ACTUATOR.stiffness)
LEG_KD = float(P2_LEG_ACTUATOR.damping)
LEG_EFFORT_LIMIT = float(P2_LEG_ACTUATOR.effort_limit)

BODY_KP = float(P2_BODY_ACTUATOR.stiffness)
BODY_KD = float(P2_BODY_ACTUATOR.damping)
BODY_EFFORT_LIMIT = float(P2_BODY_ACTUATOR.effort_limit)

# Shared 50D proprioceptive layout across all four experts:
#   [base_ang_vel(3), mid_ang_vel(3), front_ang_vel(3),
#    base_grav(3), mid_grav(3), front_grav(3),
#    leg_pos_rel(12), leg_vel(12), wheel_vel(4), fold_pos_rel(2), fold_vel(2)]
PROPRIO_DIM = 50


##
# Unified 50 Hz hardware control command fed into the 500 Hz PD loop
##

@dataclass
class JointControl:
  """Low-level joint targets held constant across the 10 substeps of one 50 Hz tick."""

  leg_pos: np.ndarray   # (12,) leg joint target angles (rad) in LEG_JOINTS order
  wheel_vel: np.ndarray # (4,)  M3508 wheel target velocities (rad/s) in WHEEL_JOINTS order
  fold_pos: np.ndarray  # (2,)  RH-17 body fold target angles (rad) in BODY_JOINTS order
  arm_pos: np.ndarray   # (6,)  stowed/tracked arm target angles (rad) in ARM_JOINTS order
  braked: bool = True   # True locks both RH-17 mechanical brake equalities (0 fold torque)


##
# MuJoCo plant wrapper: compiles p2_constants model, runs 500 Hz PD, reads 50D sensors
##

class P2Plant:
  """Standalone MuJoCo plant matching p2_constants.py physics, actuators, and sensors."""

  def __init__(self, visuals: bool = True):
    # Compile the exact robot spec used in training (with visual meshes for viewer).
    robot = Entity(get_p2_robot_cfg(visuals=visuals))
    spec = robot.spec

    # Add physical ground plane with a subtle checker grid so wheel motion is visible.
    tex = spec.add_texture(
      name="p2_fsm_floor_checker",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      width=512,
      height=512,
      rgb1=[0.88, 0.90, 0.92],
      rgb2=[0.78, 0.81, 0.85],
    )
    mat = spec.add_material(name="p2_fsm_floor_mat", texrepeat=[40.0, 40.0], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[40.0, 40.0, 0.1],
      material="p2_fsm_floor_mat",
    )

    # Match mjlab training solver options from get_p2_sim_cfg() (500 Hz Euler).
    spec.option.timestep = PHYSICS_DT
    spec.option.iterations = int(SIM_CFG.mujoco.iterations)
    spec.option.ls_iterations = int(SIM_CFG.mujoco.ls_iterations)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.tolerance = 1e-8

    self.model: mujoco.MjModel = spec.compile()
    self.data: mujoco.MjData = mujoco.MjData(self.model)
    self.braked: bool = True

    # Resolve joint qpos / dof indices in exact p2_constants order.
    self._leg_q = np.array([self.model.joint(n).qposadr[0] for n in LEG_JOINTS], dtype=int)
    self._leg_v = np.array([self.model.joint(n).dofadr[0] for n in LEG_JOINTS], dtype=int)
    self._hip_q = np.array(
      [self.model.joint(n).qposadr[0] for n in LEG_JOINTS if n.endswith("_hip_swing")],
      dtype=int,
    )
    self._wheel_v = np.array([self.model.joint(n).dofadr[0] for n in WHEEL_JOINTS], dtype=int)
    self._fold_q = np.array([self.model.joint(n).qposadr[0] for n in BODY_JOINTS], dtype=int)
    self._fold_v = np.array([self.model.joint(n).dofadr[0] for n in BODY_JOINTS], dtype=int)
    self._arm_q = np.array([self.model.joint(n).qposadr[0] for n in ARM_JOINTS], dtype=int)

    # Resolve actuator control indices.
    self._leg_act = np.array([self.model.actuator(n).id for n in LEG_JOINTS], dtype=int)
    self._wheel_act = np.array([self.model.actuator(n).id for n in WHEEL_JOINTS], dtype=int)
    self._fold_act = np.array([self.model.actuator(n).id for n in BODY_JOINTS], dtype=int)
    self._arm_act = np.array([self.model.actuator(n).id for n in ARM_JOINTS], dtype=int)

    # Resolve RH-17 mechanical brake equality constraints.
    self._brake_ids = np.array(
      [self.model.equality(f"brake_{n}").id for n in BODY_JOINTS], dtype=int
    )
    self._base_body_id = int(self.model.body("base_link").id)

    # Resolve 3-plate IMU sensor slices (gyro + framezaxis up-vectors).
    self._gyro_slices = tuple(
      self._sensor_slice(name)
      for name in ("imu_ang_vel", "imu_mid_ang_vel", "imu_front_ang_vel")
    )
    self._up_slices = tuple(
      self._sensor_slice(name)
      for name in ("imu_up", "imu_mid_up", "imu_front_up")
    )

    # Default joint zero-points from INIT_STATE (PRONE_JOINT_POS), used by joint_pos_rel.
    self.default_leg_pos = np.array(
      [PRONE_JOINT_POS.get(n, 0.0) for n in LEG_JOINTS], dtype=np.float32
    )
    self.default_fold_pos = np.array(
      [PRONE_JOINT_POS.get(n, 0.0) for n in BODY_JOINTS], dtype=np.float32
    )
    self.default_arm_pos = np.array(
      [PRONE_JOINT_POS.get(n, 0.0) for n in ARM_JOINTS], dtype=np.float32
    )
    self.stand_leg_pos = np.array(
      [STAND_JOINT_POS.get(n, 0.0) for n in LEG_JOINTS], dtype=np.float32
    )

    # Start in lay (prone) mode matching p2_constants INIT_STATE.
    self.reset(pose="prone")

  def _sensor_slice(self, name: str) -> slice:
    sid = self.model.sensor(name).id
    adr = int(self.model.sensor_adr[sid])
    dim = int(self.model.sensor_dim[sid])
    return slice(adr, adr + dim)

  ##
  # Pose initialization and mechanical brake control
  ##

  def reset(self, pose: str = "prone") -> JointControl:
    """Place the robot in prone (lay) or four-feet stand pose with brakes engaged."""
    if pose not in ("prone", "stand"):
      raise ValueError(f"Unsupported pose '{pose}'; expected 'prone' or 'stand'.")

    joint_map = PRONE_JOINT_POS if pose == "prone" else STAND_JOINT_POS
    height = PRONE_HEIGHT if pose == "prone" else STAND_HEIGHT

    self.data.qpos[:] = self.model.qpos0
    self.data.qvel[:] = 0.0
    self.data.ctrl[:] = 0.0
    self.data.qpos[0:7] = [0.0, 0.0, height, 1.0, 0.0, 0.0, 0.0]
    for name, val in joint_map.items():
      jid = self.model.joint(name).id
      self.data.qpos[self.model.jnt_qposadr[jid]] = val

    # Forward kinematics once so sensors and brake anchor angles match reset pose.
    mujoco.mj_forward(self.model, self.data)
    self.set_brakes(True)
    mujoco.mj_forward(self.model, self.data)

    return self.hold_current_control()

  def set_brakes(self, engaged: bool) -> None:
    """Lock or release both RH-17 fold mechanical brake equalities."""
    if engaged:
      # Anchor each brake equality at the current physical fold angle.
      for b_id, q_adr in zip(self._brake_ids, self._fold_q, strict=True):
        self.model.eq_data[b_id, 0] = self.data.qpos[q_adr]
    self.data.eq_active[self._brake_ids] = 1 if engaged else 0
    self.braked = engaged

  def hold_current_control(self) -> JointControl:
    """Build a static PD hold command at the current joint angles (zero wheel speed)."""
    return JointControl(
      leg_pos=self.leg_pos.copy(),
      wheel_vel=np.zeros(len(WHEEL_JOINTS), dtype=np.float32),
      fold_pos=self.fold_pos.copy(),
      arm_pos=self.default_arm_pos.copy(),
      braked=self.braked,
    )

  ##
  # 500 Hz explicit PD loop and 50 Hz decimated stepping
  ##

  def apply_pd(self, ctrl: JointControl) -> None:
    """Compute one 500 Hz explicit PD torque / velocity / position control tick."""
    # Toggle mechanical brakes only when the commanded brake state changes.
    if ctrl.braked != self.braked:
      self.set_brakes(ctrl.braked)

    # 1. Leg motors: explicit PD matching P2_LEG_ACTUATOR (kp=400, kd=4, +-97 N*m).
    q_leg = self.data.qpos[self._leg_q]
    dq_leg = self.data.qvel[self._leg_v]
    tau_leg = LEG_KP * (ctrl.leg_pos - q_leg) - LEG_KD * dq_leg
    self.data.ctrl[self._leg_act] = np.clip(tau_leg, -LEG_EFFORT_LIMIT, LEG_EFFORT_LIMIT)

    # 2. Body fold motors: explicit PD matching P2_BODY_ACTUATOR; 0 N*m while braked.
    if self.braked:
      self.data.ctrl[self._fold_act] = 0.0
    else:
      q_fold = self.data.qpos[self._fold_q]
      dq_fold = self.data.qvel[self._fold_v]
      tau_fold = BODY_KP * (ctrl.fold_pos - q_fold) - BODY_KD * dq_fold
      self.data.ctrl[self._fold_act] = np.clip(
        tau_fold, -BODY_EFFORT_LIMIT, BODY_EFFORT_LIMIT
      )

    # 3. Arm motors: builtin position PD (kp=40, kd=0.3, +-40 N*m).
    self.data.ctrl[self._arm_act] = ctrl.arm_pos

    # 4. Wheel motors: M3508 builtin velocity loop (gain=1.0, +-4.5 N*m), RPM-clipped.
    self.data.ctrl[self._wheel_act] = np.clip(
      ctrl.wheel_vel, -M3508_MAX_RAD_S, M3508_MAX_RAD_S
    )

  def step_500hz(self, ctrl: JointControl) -> None:
    """Run one 2 ms (500 Hz) physics step with explicit PD torque updates."""
    self.apply_pd(ctrl)
    mujoco.mj_step(self.model, self.data)

  def step_50hz(self, ctrl: JointControl) -> None:
    """Run 10 x 500 Hz physics substeps (20 ms = 50 Hz) under one control target."""
    for _ in range(DECIMATION):
      self.step_500hz(ctrl)

  ##
  # Sensor readout: exact 50D shared actor proprioception + telemetry helpers
  ##

  def read_proprio(self) -> np.ndarray:
    """Read the 50D proprioceptive vector shared by Experts 1, 2, 3, and 4.

    Note:
      - framezaxis *_up sensors report world +Z in IMU frame; negated here to match
        mjlab's projected_gravity_from_sensor() (-Z gravity direction).
      - leg_pos and fold_pos are relative to PRONE_JOINT_POS (default_joint_pos),
        matching mjlab's joint_pos_rel().
    """
    sdata = self.data.sensordata
    gyros = [sdata[sl] for sl in self._gyro_slices]
    gravs = [-sdata[sl] for sl in self._up_slices]
    leg_pos_rel = self.data.qpos[self._leg_q] - self.default_leg_pos
    leg_vel = self.data.qvel[self._leg_v]
    wheel_vel = self.data.qvel[self._wheel_v]
    fold_pos_rel = self.data.qpos[self._fold_q] - self.default_fold_pos
    fold_vel = self.data.qvel[self._fold_v]

    return np.concatenate(
      [*gyros, *gravs, leg_pos_rel, leg_vel, wheel_vel, fold_pos_rel, fold_vel]
    ).astype(np.float32, copy=False)

  @property
  def leg_pos(self) -> np.ndarray:
    return self.data.qpos[self._leg_q].astype(np.float32, copy=True)

  @property
  def fold_pos(self) -> np.ndarray:
    return self.data.qpos[self._fold_q].astype(np.float32, copy=True)

  @property
  def arm_pos(self) -> np.ndarray:
    return self.data.qpos[self._arm_q].astype(np.float32, copy=True)

  @property
  def base_height(self) -> float:
    return float(self.data.qpos[2])

  @property
  def base_gravity(self) -> np.ndarray:
    """Unit gravity vector in base_link IMU frame (matches projected_gravity)."""
    return (-self.data.sensordata[self._up_slices[0]]).astype(np.float32, copy=True)

  @property
  def tilt_deg(self) -> float:
    g = self.base_gravity
    return math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))

  @property
  def roll_deg(self) -> float:
    g = self.base_gravity
    return math.degrees(math.asin(max(-1.0, min(1.0, float(g[1])))))

  @property
  def forward_speed(self) -> float:
    """Forward linear velocity (m/s) along base heading (gimbal-free via base Y-axis)."""
    rot = self.data.xmat[self._base_body_id].reshape(3, 3)
    y_axis = rot[:2, 1]
    norm = math.hypot(float(y_axis[0]), float(y_axis[1]))
    cos_h, sin_h = float(y_axis[1]) / max(norm, 1e-6), -float(y_axis[0]) / max(norm, 1e-6)
    vx, vy = float(self.data.qvel[0]), float(self.data.qvel[1])
    return cos_h * vx + sin_h * vy

  @property
  def yaw_rate_meas(self) -> float:
    """Measured yaw angular velocity (rad/s) from rear plate IMU gyro Z."""
    return float(self.data.sensordata[self._gyro_slices[0]][2])

  @property
  def max_wheel_speed(self) -> float:
    """Peak linear tyre rim speed (m/s) across all 4 M3508 wheel encoders."""
    return float(np.max(np.abs(self.data.qvel[self._wheel_v])) * WHEEL_RADIUS)

  @property
  def max_hip_deg(self) -> float:
    """Largest absolute hip swing angle (deg) across all 4 legs (0 deg = centered)."""
    return float(math.degrees(float(np.max(np.abs(self.data.qpos[self._hip_q])))))
