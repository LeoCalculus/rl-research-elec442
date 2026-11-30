"""Turn on self-collision across the whole robot in p2_rl.xml.

build_rl.py gives each limb one contact bit (body, each leg, each arm), so parts of
the same limb never touch, and MuJoCo also skips every parent-child body pair. So a
leg could fold through itself, an arm through its own links, the body through its
own segments, and a hip through the body segment it hangs from. Run this after
build_rl.py (it is idempotent; it replaces add_body_self_collision.py):

- Body: body_front and the battery get their own bit, 512, so they collide with
  base_link through the masks. The geoms that already touch at the hinge between
  them while standing keep the old mask between themselves only.
- Every other part pair the masks or the parent filter still skip gets an explicit
  <contact><pair>, if the two parts can touch at all (sampled over random joint
  angles, plus a full turn of each body fold) but are clear of each other in both
  the standing and the laying pose (1 mm apart). Pairs that touch in either pose are a
  shared joint housing or mount and stay off, or the robot would jam where it normally rests.

  python xml_model/scripts/add_self_collision.py
"""
import math
import re
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).resolve().parents[1] / "p2_rl.xml"
SEGMENTS = ("base_link", "body_middle", "body_front", "battery")
LEGS = ("right_front", "left_front", "right_rear", "left_rear")
FRONT_BIT = 512  # Free: ground 1, body 2, legs 4-32, arms 64 and 128.
OVERLAP = -5e-4  # Deeper than this counts as overlapping (m).
CLEAR = 1e-3  # A pair must be at least this far apart standing and laying, or it touches there at rest (m).
TOUCH = 0.0  # Body hinge geoms touching (distance below 0) while standing keep the shared mask.
SAMPLES = 4000
SWEEP_DEG = np.arange(-180.0, 180.0, 2.0)
MARK = "<!--self-collision: add_self_collision.py-->"
OLD_MARK = "<!--body self-collision: add_body_self_collision.py-->"

# Native joint angles in degrees of the standing and laying poses
# (rl_new_model/src/p2_rl/p2/p2_constants.py STAND_ANGLE_DEG, LAY_ANGLE_DEG).
_FOLDS = {"body_rear_fold": 130.9869, "body_front_fold": -93.1377}
_ARMS = {"arm_deploy": 100.0, "left_arm_deploy": -100.0}
STAND_DEG = {**_FOLDS, **_ARMS, "right_front_thigh_pitch": 121.4564, "right_front_knee_motor": 65.0,
             "right_rear_thigh_pitch": -17.0783, "right_rear_knee_motor": -30.72}
LAY_DEG = {**_FOLDS, **_ARMS, "right_front_thigh_pitch": 167.0676, "right_front_knee_motor": 0.0,
           "right_rear_thigh_pitch": 28.5307, "right_rear_knee_motor": -95.72}
for pose in (STAND_DEG, LAY_DEG):
  for end in ("front", "rear"):
    for joint in ("thigh_pitch", "knee_motor"):
      pose[f"left_{end}_{joint}"] = -pose[f"right_{end}_{joint}"]
# Knee motor range from the four-bar crank (p2_constants._knee_range): 15-165 deg crank.
CRANK_AT_ZERO_DEG = {"front": 38.0, "rear": 133.72}


def reset_masks(text):
  """Undo an earlier run (of this script or add_body_self_collision.py)."""
  for mark in (MARK, OLD_MARK):
    text = re.sub(r"\s*" + re.escape(mark) + r"\s*<contact>.*?</contact>", "", text, flags=re.S)
  for segment in SEGMENTS:
    text = re.sub(r'(<geom name="(?:%s)_collision[^"]*"[^>]*?) contype="\d+" conaffinity="\d+"' % segment,
                  r'\1 contype="2" conaffinity="253"', text)
  return text


def compile_text(text):
  return mujoco.MjModel.from_xml_string(text.replace('meshdir="meshes"', f'meshdir="{XML.parent / "meshes"}"'))


class Kinematics:
  def __init__(self, model):
    self.model, self.data = model, mujoco.MjData(model)
    self.fromto = np.zeros(6)
    # Four-bar followers: follower = coefficient * knee motor.
    self.followers = [(model.jnt_qposadr[model.eq_obj1id[e]], model.jnt_qposadr[model.eq_obj2id[e]], model.eq_data[e, 1])
                      for e in range(model.neq) if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[e] >= 0]

  def qpos(self, degrees):
    q = self.model.qpos0.copy()
    for name, deg in degrees.items():
      q[self.model.jnt_qposadr[self.model.joint(name).id]] = math.radians(deg)
    return q

  def set(self, q):
    for follower, driver, coefficient in self.followers:
      q[follower] = coefficient * q[driver]
    self.data.qpos[:] = q
    mujoco.mj_kinematics(self.model, self.data)

  def distance(self, a, b):
    return mujoco.mj_geomDistance(self.model, self.data, a, b, 0.05, self.fromto)


def body_masks(model, kin, stand):
  """Masks so base_link collides with body_front and the battery (not parent-child)."""
  geoms = {s: [g for g in range(model.ngeom) if model.geom_group[g] == 3 and model.body(int(model.geom_bodyid[g])).name == s]
           for s in SEGMENTS}
  front = geoms["body_front"] + geoms["battery"]
  kin.set(stand.copy())
  hinge = {g for a in geoms["base_link"] for b in front if kin.distance(a, b) < TOUCH for g in (a, b)}
  masks = {}
  for g in geoms["base_link"] + geoms["body_middle"]:
    masks[model.geom(g).name] = (2, 253 if g in hinge else 253 | FRONT_BIT)
  for g in front:
    masks[model.geom(g).name] = (FRONT_BIT, 253 if g in hinge else 255)
  return masks


def apply_masks(text, masks):
  for geom, (contype, conaffinity) in masks.items():
    text, n = re.subn(r'(<geom name="%s"[^>]*?) contype="\d+" conaffinity="\d+"' % re.escape(geom),
                      r'\1 contype="%d" conaffinity="%d"' % (contype, conaffinity), text)
    assert n == 1, geom
  return text


def skipped_pairs(model):
  """Robot geom pairs that the masks or MuJoCo's parent filter keep from colliding."""
  robot = [g for g in range(model.ngeom) if model.geom_group[g] == 3 and model.geom_bodyid[g] != 0]
  weld = model.body_weldid
  out = []
  for i, a in enumerate(robot):
    for b in robot[i + 1:]:
      ba, bb = weld[model.geom_bodyid[a]], weld[model.geom_bodyid[b]]
      if ba == bb:
        continue
      masked = (model.geom_contype[a] & model.geom_conaffinity[b]) or (model.geom_contype[b] & model.geom_conaffinity[a])
      parent = model.body_parentid[ba] == bb or model.body_parentid[bb] == ba
      if not masked or parent:
        out.append((a, b))
  return out


def random_degrees(model, rng):
  degrees = {}
  for j in range(model.njnt):
    name = model.joint(j).name
    if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or "auto_" in name or "wheel_spin" in name:
      continue
    if name.endswith("knee_motor"):
      leg = name.removesuffix("_knee_motor")
      zero = CRANK_AT_ZERO_DEG[leg.split("_")[1]]
      deg = rng.uniform(15.0 - zero, 165.0 - zero)
      degrees[name] = deg if leg.startswith("right") else -deg
    elif name.endswith("hip_swing"):
      degrees[name] = rng.uniform(-80.0, 80.0)
    else:
      degrees[name] = rng.uniform(-180.0, 180.0)
  return degrees


def main():
  text = reset_masks(XML.read_text(encoding="utf-8"))
  model = compile_text(text)
  kin = Kinematics(model)
  stand, lay = kin.qpos(STAND_DEG), kin.qpos(LAY_DEG)
  text = apply_masks(text, body_masks(model, kin, stand))
  model = compile_text(text)
  kin = Kinematics(model)
  candidates = skipped_pairs(model)

  # Clear of each other while standing and laying.
  rest = np.full(len(candidates), np.inf)
  for q in (stand, lay):
    kin.set(q.copy())
    rest = np.minimum(rest, [kin.distance(a, b) for a, b in candidates])
  candidates = [p for p, r in zip(candidates, rest) if r >= CLEAR]

  # ...and able to touch: random joint angles, then a full turn of each body fold
  # (the body pairs depend on one fold each, which random sampling covers thinly).
  rng = np.random.default_rng(0)
  reach = np.full(len(candidates), np.inf)
  configs = [kin.qpos(random_degrees(model, rng)) for _ in range(SAMPLES)]
  for joint in _FOLDS:
    adr = model.jnt_qposadr[model.joint(joint).id]
    for deg in SWEEP_DEG:
      q = stand.copy()
      q[adr] = math.radians(deg)
      configs.append(q)
  for q in configs:
    kin.set(q)
    for i, (a, b) in enumerate(candidates):
      if reach[i] >= 0:
        reach[i] = min(reach[i], kin.distance(a, b))
  pairs = [(model.geom(int(a)).name, model.geom(int(b)).name) for (a, b), r in zip(candidates, reach) if r < 0]

  block = "\n".join(f'    <pair geom1="{a}" geom2="{b}" />' for a, b in pairs)
  text = text.replace("  </worldbody>\n", f"  </worldbody>\n  {MARK}\n  <contact>\n{block}\n  </contact>\n", 1)
  XML.write_text(text, encoding="utf-8")
  print(f"{XML.name}: {len(pairs)} explicit pairs (from {len(rest)} skipped pairs; "
        f"{int((rest < CLEAR).sum())} touch or overlap standing or laying and stay off)")


if __name__ == "__main__":
  main()
