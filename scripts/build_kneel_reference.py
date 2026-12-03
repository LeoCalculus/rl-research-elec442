"""Build the P2 four-feet <-> kneel-stand reference trajectory on the current RL model.

Usage:
  python scripts/build_kneel_reference.py --speed-scale 2.0

Self-contained: embeds the approved 31-waypoint sagittal kneel sequence (matching the
130 deg knee mechanical stop), converts slider angles into P2 native joint coordinates,
smooths corners with a Gaussian filter, and plays it open-loop on the exact RL physics
model (get_training_spec + explicit PD + M3508 wheel loop) starting from STAND_JOINT_POS.

Output: src/p2_rl/p2/data/kneel_reference.npz (shared by Expert 3 forward and Expert 4 reverse).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np

from p2_rl.p2.p2_constants import (
  ARM_JOINTS,
  BODY_JOINTS,
  LEG_JOINTS,
  LEGS,
  M3508_SPEED_LOOP_GAIN,
  STAND_HEIGHT,
  STAND_JOINT_POS,
  WHEEL_JOINTS,
  get_training_spec,
)

OUTPUT_PATH = (
  Path(__file__).resolve().parents[1] / "src" / "p2_rl" / "p2" / "data" / "kneel_reference.npz"
)

STEP = 0.02      # 50 Hz policy step (s)
TIMESTEP = 0.002 # 500 Hz RL physics step (s)
SMOOTH = 0.08    # Gaussian smoothing sigma (s)
RELEASE = 0.4    # Dwell time after brake release before moving (s)

# Motor rated speeds (rad/s) from hardware datasheets (motors.txt).
RATED_SPEED_RAD_S = {
  "body": 2.617994,  # RH-17: 25 rpm (150 deg/s)
  "leg": 4.188790,   # DM6248P: 40 rpm (240 deg/s)
  "arm": 3.769911,   # DM4340P: 36 rpm (216 deg/s)
}
# Enforce at most 75% of rated motor speed on any planned segment.
SPEED_SAFETY_FACTOR = 0.75

# Explicit PD gains matching p2_constants.py.
PD_GAINS = {"leg": (400.0, 4.0, 97.0), "body": (400.0, 10.0, 54.0)}
ARM_PD = (40.0, 0.3)

# Viewer-slider -> native CAD joint angle mapping (native_deg = sign * slider_deg + offset_deg).
_ANGLE_SIGN = {
  f"{side}_{end}_hip_swing": -1.0
  for side in ("right", "left")
  for end in ("front", "rear")
}
_ANGLE_OFFSET_DEG = {
  "body_rear_fold": 137.4869,
  "body_front_fold": -99.6377,
  "right_rear_hip_swing": 18.0712,
  "right_rear_thigh_pitch": -57.07839268,
  "right_rear_knee_motor": -10.72,
  "right_front_hip_swing": 0.2154,
  "right_front_thigh_pitch": 169.33696257480344,
  "right_front_knee_motor": 159.2161165321161,
  "left_front_hip_swing": -0.2154,
  "left_front_thigh_pitch": -169.33696257480344,
  "left_front_knee_motor": -159.2161165321161,
  "left_rear_hip_swing": -18.0712,
  "left_rear_thigh_pitch": 57.07839268,
  "left_rear_knee_motor": 10.72,
  "arm_deploy": 250.0,
  "left_arm_deploy": -250.0,
}
_NEUTRAL_HIP_SLIDERS = {
  name: -_ANGLE_OFFSET_DEG[name] / sign
  for name, sign in _ANGLE_SIGN.items()
  if name.endswith("_hip_swing")
}

_SEQ_JOINTS = (
  "body_rear_fold",
  "body_front_fold",
  "right_front_hip_swing",
  "right_front_thigh_pitch",
  "right_front_knee_motor",
  "right_rear_hip_swing",
  "right_rear_thigh_pitch",
  "right_rear_knee_motor",
  "arm_deploy",
)


def _pose(
  rear_fold: float,
  front_fold: float,
  front_thigh: float,
  front_knee: float,
  rear_thigh: float,
  rear_knee: float,
  arm: float,
) -> tuple[float, ...]:
  return (
    rear_fold,
    front_fold,
    _NEUTRAL_HIP_SLIDERS["right_front_hip_swing"],
    front_thigh,
    front_knee,
    _NEUTRAL_HIP_SLIDERS["right_rear_hip_swing"],
    rear_thigh,
    rear_knee,
    arm,
  )


# Approved 31-waypoint sagittal kneel sequence: (label, base_speed_deg_s, settle_s, slider_angles).
KNEEL_WAYPOINTS = [
  ("begin kneel", 8.0, 0.0, _pose(0.00, 0.00, -42.87, -106.54, 40.64, -26.37, -150.00)),
  ("kneel 1/3", 27.0, 0.0, _pose(0.00, 0.00, -41.55, -123.80, 42.43, -44.07, -150.00)),
  ("kneel 2/3", 34.0, 0.0, _pose(0.00, 0.00, -40.27, -140.43, 44.21, -61.05, -150.00)),
  ("kneel 3/3", 22.0, 0.0, _pose(0.00, 0.00, -39.28, -153.37, 45.76, -74.21, -150.00)),
  ("front aux wheels down", 9.0, 0.35, _pose(0.00, 0.00, -38.62, -162.00, 47.00, -82.98, -150.00)),
  ("shift weight 1/9", 21.0, 0.0, _pose(0.43, -4.06, -46.12, -162.40, 38.38, -66.40, -151.00)),
  ("shift weight 2/9", 33.0, 0.0, _pose(0.83, -27.80, -58.69, -162.33, 45.08, -53.63, -151.67)),
  ("shift weight 3/9", 33.0, 0.0, _pose(0.53, -39.90, -66.16, -162.27, 48.94, -46.07, -152.33)),
  ("shift weight 4/9", 33.0, 0.0, _pose(0.81, -48.82, -72.09, -162.20, 50.19, -38.84, -153.00)),
  ("shift weight 5/9", 33.0, 0.0, _pose(1.03, -58.29, -77.79, -162.13, 53.11, -33.12, -154.00)),
  ("shift weight 6/9", 33.0, 0.0, _pose(0.78, -66.01, -82.89, -162.11, 56.04, -28.91, -155.00)),
  ("shift weight 7/9", 11.0, 0.0, _pose(1.50, -72.33, -87.48, -162.08, 56.73, -24.07, -156.00)),
  ("shift weight 8/9", 11.0, 0.0, _pose(2.09, -77.59, -90.41, -162.68, 57.65, -22.82, -160.37)),
  ("shift weight 9/9", 11.0, 0.0, _pose(1.73, -88.20, -95.22, -163.48, 68.90, -26.87, -168.40)),
  ("unload rear wheels", 2.7, 0.0, _pose(3.10, -92.75, -102.30, -163.86, 65.39, -18.12, -173.05)),
  ("lift rear wheels", 3.4, 0.0, _pose(5.34, -98.64, -108.55, -163.76, 65.14, -11.20, -174.05)),
  ("settle on front wheels", 9.0, 0.4, _pose(7.69, -103.90, -114.15, -163.21, 66.51, -6.87, -171.82)),
  ("raise chassis 1/13", 11.0, 0.4, _pose(13.55, -107.89, -114.66, -163.03, 58.34, -13.13, -173.92)),
  ("raise chassis 2/13", 11.0, 0.0, _pose(19.61, -117.92, -120.03, -163.09, 60.03, -24.20, -183.00)),
  ("raise chassis 3/13", 28.0, 0.0, _pose(33.04, -106.38, -120.70, -162.37, 13.80, 2.38, -205.00)),
  ("raise chassis 4/13", 30.0, 0.0, _pose(37.01, -96.40, -125.81, -161.34, -2.92, 13.00, -223.00)),
  ("raise chassis 5/13", 32.0, 0.0, _pose(43.82, -97.36, -131.91, -158.90, -10.96, 13.00, -229.00)),
  ("raise chassis 6/13", 32.0, 0.0, _pose(55.20, -98.00, -134.51, -155.82, -23.96, 13.00, -226.86)),
  ("raise chassis 7/13", 18.0, 0.0, _pose(70.96, -112.32, -141.40, -152.78, -28.04, 13.00, -214.61)),
  ("raise chassis 8/13", 18.0, 0.0, _pose(81.54, -108.36, -143.48, -149.65, -32.85, 12.78, -209.91)),
  ("raise chassis 9/13", 18.0, 0.0, _pose(96.23, -112.43, -146.22, -146.68, -36.45, 12.46, -216.95)),
  ("raise chassis 10/13", 18.0, 0.0, _pose(109.33, -107.98, -148.84, -141.66, -41.53, 12.96, -225.16)),
  ("raise chassis 11/13", 30.0, 0.0, _pose(120.44, -107.75, -149.70, -139.51, -40.15, 12.45, -229.11)),
  ("raise chassis 12/13", 26.0, 0.0, _pose(127.81, -113.95, -152.63, -137.54, -34.89, 12.87, -232.35)),
  ("raise chassis 13/13", 21.0, 0.0, _pose(134.33, -122.02, -154.69, -137.02, -27.51, 11.73, -237.97)),
  ("upright, arms forward", 15.0, 0.4, _pose(140.00, -135.00, -160.00, -135.92, -18.00, 10.00, -248.23)),
]

TYRES = tuple(f"{leg}_wheel_collision" for leg in LEGS)
AUX = tuple(f"{leg}_aux_wheel" for leg in LEGS)
MOTORS = list(LEG_JOINTS) + list(BODY_JOINTS) + list(ARM_JOINTS)


def _waypoint_to_native_rad(slider_tuple: tuple[float, ...]) -> dict[str, float]:
  slider = dict(zip(_SEQ_JOINTS, slider_tuple))
  slider["left_arm_deploy"] = -slider["arm_deploy"]
  native_deg = {
    k: _ANGLE_SIGN.get(k, 1.0) * v + _ANGLE_OFFSET_DEG.get(k, 0.0)
    for k, v in slider.items()
  }
  for end in ("front", "rear"):
    for jt in ("hip_swing", "thigh_pitch", "knee_motor"):
      native_deg[f"left_{end}_{jt}"] = -native_deg[f"right_{end}_{jt}"]
  return {k: math.radians(v) for k, v in native_deg.items()}


def _build_rl_model() -> mujoco.MjModel:
  spec = get_training_spec()
  spec.option.timestep = TIMESTEP
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20.0, 20.0, 0.1]
  )
  for geom in spec.geoms:
    if geom.name in TYRES:
      geom.condim, geom.priority = 3, 1
      geom.friction[0] = 0.6
      geom.solimp[:3] = [0.9, 0.95, 0.023]
    elif "_collision" in geom.name:
      geom.condim = 1
  for names, grp in ((LEG_JOINTS, "leg"), (BODY_JOINTS, "body")):
    for name in names:
      act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
      act.forcerange = [-PD_GAINS[grp][2], PD_GAINS[grp][2]]
  for name in ARM_JOINTS:
    act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = ARM_PD[0]
    act.biasprm[:3] = [0.0, -ARM_PD[0], -ARM_PD[1]]
  for name in WHEEL_JOINTS:
    act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = M3508_SPEED_LOOP_GAIN
    act.biasprm[:3] = [0.0, 0.0, -M3508_SPEED_LOOP_GAIN]
    act.forcerange = [-4.5, 4.5]
  return spec.compile()


def _smooth(command: np.ndarray) -> np.ndarray:
  radius = int(4 * SMOOTH / STEP)
  kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) * STEP / SMOOTH) ** 2)
  kernel /= kernel.sum()
  rested = np.concatenate(
    [np.repeat(command[:1], radius, 0), command, np.repeat(command[-1:], radius, 0)]
  )
  padded = np.concatenate(
    [np.repeat(rested[:1], radius, 0), rested, np.repeat(rested[-1:], radius, 0)]
  )
  return np.stack(
    [np.convolve(padded[:, j], kernel, mode="valid") for j in range(command.shape[1])],
    axis=1,
  )


def build_reference(speed_scale: float = 2.0, output: Path = OUTPUT_PATH) -> None:
  model = _build_rl_model()
  data = mujoco.MjData(model)

  # Check all waypoint targets against compiled mechanical joint limits.
  group = [
    "leg" if n in LEG_JOINTS else "body" if n in BODY_JOINTS else "arm" for n in MOTORS
  ]
  fold_mask = np.array([g == "body" for g in group])
  leg_mask = np.array([g == "leg" for g in group])
  arm_mask = np.array([g == "arm" for g in group])

  cur = np.array([STAND_JOINT_POS.get(n, 0.0) for n in MOTORS], dtype=float)
  traj = [cur.copy()]
  labels = ["stand"]

  for label, base_speed_deg_s, settle_s, slider_tuple in KNEEL_WAYPOINTS:
    native = _waypoint_to_native_rad(slider_tuple)
    # Verify limits on every limited joint.
    for jname, val in native.items():
      jid = model.joint(jname).id
      if model.jnt_limited[jid]:
        lo, hi = model.jnt_range[jid]
        assert lo - 1e-4 <= val <= hi + 1e-4, (
          f"Waypoint '{label}' violates {jname} limit: {math.degrees(val):.2f} deg "
          f"outside [{math.degrees(lo):.2f}, {math.degrees(hi):.2f}]"
        )
    tgt = np.array([native.get(n, 0.0) for n in MOTORS], dtype=float)
    diffs = np.abs(tgt - cur)
    # Respect both scaled sequence speed and 75% of hardware rated motor speed.
    seq_dur = float(np.max(diffs)) / math.radians(base_speed_deg_s * speed_scale)
    motor_dur = max(
      float(np.max(diffs[fold_mask])) / (SPEED_SAFETY_FACTOR * RATED_SPEED_RAD_S["body"]),
      float(np.max(diffs[leg_mask])) / (SPEED_SAFETY_FACTOR * RATED_SPEED_RAD_S["leg"]),
      float(np.max(diffs[arm_mask])) / (SPEED_SAFETY_FACTOR * RATED_SPEED_RAD_S["arm"]),
    )
    dur = max(seq_dur, motor_dur, STEP)
    n_steps = max(1, int(math.ceil(dur / STEP)))
    for k in range(1, n_steps + 1):
      traj.append(cur + (k / n_steps) * (tgt - cur))
      labels.append(label)
    cur = tgt
    st = max(0.15, settle_s / speed_scale) if settle_s > 0.0 else 0.0
    for _ in range(int(round(st / STEP))):
      traj.append(cur.copy())
      labels.append(label)

  raw_cmd = np.array(traj, dtype=float)
  smoothed = _smooth(raw_cmd)
  pad_len = (len(smoothed) - len(labels)) // 2
  rel_steps = int(round(RELEASE / STEP))
  command = np.concatenate([np.repeat(smoothed[:1], rel_steps, 0), smoothed])
  full_labels = (
    ["brakes released"] * rel_steps
    + [labels[0]] * pad_len
    + labels
    + [labels[-1]] * (len(smoothed) - len(labels) - pad_len)
  )

  # Play open-loop on RL physics and record ground-truth reference trajectories.
  floor = model.geom("floor").id
  base = model.body("base_link").id
  all_joints = [model.joint(j).name for j in range(1, model.njnt)]
  joint_adr = np.array([model.joint(n).qposadr[0] for n in all_joints])
  ctrl = np.array([model.actuator(n).id for n in MOTORS])
  motor_q = np.array([model.joint(n).qposadr[0] for n in MOTORS])
  motor_v = np.array([model.joint(n).dofadr[0] for n in MOTORS])
  pd_mask = np.array([g != "arm" for g in group])
  kp = np.array([PD_GAINS[g][0] if g in PD_GAINS else 0.0 for g in group])
  kd = np.array([PD_GAINS[g][1] if g in PD_GAINS else 0.0 for g in group])
  lim = np.array([PD_GAINS[g][2] if g in PD_GAINS else 0.0 for g in group])
  tyre_ids = [model.geom(n).id for n in TYRES]
  aux_ids = [model.body(n).id for n in AUX]
  wheel_sites = [model.site(f"{leg}_foot").id for leg in LEGS]
  brakes = [model.equality(f"brake_{n}").id for n in BODY_JOINTS]

  def step_pd(target: np.ndarray, braked: bool = False) -> None:
    tau = kp * (target - data.qpos[motor_q]) - kd * data.qvel[motor_v]
    if braked:
      tau[fold_mask] = 0.0
    data.ctrl[ctrl] = np.where(pd_mask, np.clip(tau, -lim, lim), target)
    mujoco.mj_step(model, data)

  def heading_frame() -> np.ndarray:
    y_axis = data.xmat[base].reshape(3, 3)[:, 1]
    norm = math.hypot(y_axis[0], y_axis[1])
    cos_h, sin_h = y_axis[1] / norm, -y_axis[0] / norm
    return np.array([[cos_h, sin_h, 0.0], [-sin_h, cos_h, 0.0], [0.0, 0.0, 1.0]])

  def sample() -> dict:
    rot = data.xmat[base].reshape(3, 3)
    to_h = heading_frame()
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (to_h @ rot).flatten())
    touching = {
      c.geom2 if c.geom1 == floor else c.geom1
      for c in data.contact[: data.ncon]
      if floor in (c.geom1, c.geom2) and c.dist < 0.0
    }
    bodies = {model.geom_bodyid[g] for g in touching}
    centre = data.site_xpos[wheel_sites].mean(axis=0)
    return {
      "root_height": float(data.qpos[2]),
      "root_quat": quat.copy(),
      "gravity": (rot.T @ np.array([0.0, 0.0, -1.0])).copy(),
      "com_offset": (to_h[:2, :2] @ (data.subtree_com[base][:2] - centre[:2])).copy(),
      "contact": np.array([g in touching for g in tyre_ids] + [b in bodies for b in aux_ids]),
      "qpos": data.qpos[joint_adr].copy(),
      "motor_pos": data.qpos[motor_q].copy(),
    }

  # Settle at exact STAND_JOINT_POS with brakes engaged.
  data.qpos[:] = model.qpos0
  data.qvel[:] = 0.0
  data.qpos[:3] = [0.0, 0.0, STAND_HEIGHT + 0.005]
  data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  for n, val in STAND_JOINT_POS.items():
    data.qpos[model.joint(n).qposadr[0]] = val
  for b_i, jn in zip(brakes, BODY_JOINTS):
    model.eq_data[b_i, 0] = data.qpos[model.joint(jn).qposadr[0]]
  data.eq_active[brakes] = 1
  for _ in range(int(0.5 / TIMESTEP)):
    step_pd(command[0], braked=True)

  # Release brakes and record 50 Hz frames along the full kneel motion.
  data.eq_active[brakes] = 0
  rows = []
  max_v = {"body": 0.0, "leg": 0.0, "arm": 0.0}
  max_t = {"body": 0.0, "leg": 0.0, "arm": 0.0}
  per_row = int(round(STEP / TIMESTEP))
  for tgt in command:
    for _ in range(per_row):
      step_pd(tgt, braked=False)
      qvel = np.abs(data.qvel[motor_v])
      f = np.abs(data.actuator_force[ctrl])
      max_v["body"] = max(max_v["body"], float(qvel[fold_mask].max()))
      max_v["leg"] = max(max_v["leg"], float(qvel[leg_mask].max()))
      max_v["arm"] = max(max_v["arm"], float(qvel[arm_mask].max()))
      max_t["body"] = max(max_t["body"], float(f[fold_mask].max()))
      max_t["leg"] = max(max_t["leg"], float(f[leg_mask].max()))
      max_t["arm"] = max(max_t["arm"], float(f[arm_mask].max()))
    rows.append(sample())

  # Verify motor speed caps are respected.
  for grp in ("body", "leg", "arm"):
    assert max_v[grp] < RATED_SPEED_RAD_S[grp], (
      f"{grp} speed {max_v[grp]:.2f} exceeded rated {RATED_SPEED_RAD_S[grp]:.2f} rad/s"
    )

  # Verify 2 s upright kneel hold after engaging brakes.
  for b_i, jn in zip(brakes, BODY_JOINTS):
    model.eq_data[b_i, 0] = data.qpos[model.joint(jn).qposadr[0]]
  data.eq_active[brakes] = 1
  for _ in range(int(2.0 / TIMESTEP)):
    step_pd(command[-1], braked=True)
  held = sample()
  held_tilt = math.degrees(math.acos(np.clip(-held["gravity"][2], -1.0, 1.0)))
  assert 85.0 <= held_tilt <= 115.0, f"Unexpected end hold tilt: {held_tilt:.1f} deg"

  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    step=STEP,
    speed_scale=speed_scale,
    joint_names=np.array(MOTORS),
    joint_pos=command.astype(np.float32),
    joint_pos_actual=np.array([r["motor_pos"] for r in rows], dtype=np.float32),
    root_height=np.array([r["root_height"] for r in rows], dtype=np.float32),
    root_quat=np.array([r["root_quat"] for r in rows], dtype=np.float32),
    gravity=np.array([r["gravity"] for r in rows], dtype=np.float32),
    com_offset=np.array([r["com_offset"] for r in rows], dtype=np.float32),
    wheel_names=np.array([*TYRES, *AUX]),
    contact=np.array([r["contact"] for r in rows], dtype=bool),
    state_joint_names=np.array(all_joints),
    state_joint_pos=np.array([r["qpos"] for r in rows], dtype=np.float32),
    label=np.array(full_labels),
  )

  roll_max = max(
    abs(math.degrees(math.asin(np.clip(r["gravity"][1], -1.0, 1.0)))) for r in rows
  )
  print(f"[PASS] Built {output}")
  print(f"  rows={len(rows)}, duration={(len(rows) - 1) * STEP:.2f} s (speed_scale={speed_scale}x)")
  print(f"  start_z={rows[0]['root_height']:.3f} m -> end_z={rows[-1]['root_height']:.3f} m (2s hold tilt={held_tilt:.1f} deg)")
  print(f"  max_roll={roll_max:.2f} deg")
  print(
    f"  max_speed (rad/s): body={max_v['body']:.2f}/{RATED_SPEED_RAD_S['body']:.2f}, "
    f"leg={max_v['leg']:.2f}/{RATED_SPEED_RAD_S['leg']:.2f}, "
    f"arm={max_v['arm']:.2f}/{RATED_SPEED_RAD_S['arm']:.2f}"
  )
  print(
    f"  max_torque (N*m):  body={max_t['body']:.1f}/35.0, "
    f"leg={max_t['leg']:.1f}/97.0, arm={max_t['arm']:.1f}/12.0"
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Build P2 kneel transformation reference.")
  parser.add_argument("--speed-scale", type=float, default=2.0)
  args = parser.parse_args()
  build_reference(speed_scale=args.speed_scale)
