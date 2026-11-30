"""Validate P2 collision simplification, contact masks and numerical rollouts.

Usage: python xml_model/scripts/validate_rl.py [--warp] [--render]
The reports describe smoke tests, not a trained policy or a balance controller.
"""
import argparse
import copy
from collections import Counter
import hashlib
import json
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_rl import DATA, DEST, DOCS, HERE, LEGS, LIMB_BITS, SOURCE, limb_of


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(node):
    if node is None:
        return None
    return node.tag, sorted(node.attrib.items()), (node.text or "").strip(), [signature(n) for n in node]


def couple(model, qpos):
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] >= 0:
            driver = model.jnt_qposadr[model.eq_obj2id[i]]
            follower = model.jnt_qposadr[model.eq_obj1id[i]]
            qpos[follower] = np.polynomial.polynomial.polyval(qpos[driver], model.eq_data[i, :5])


def contacts(model, data):
    return [dict(geom1=model.geom(c.geom1).name, geom2=model.geom(c.geom2).name, distance_m=float(c.dist))
            for c in data.contact if c.dist < -1e-6]


def invariant_checks(source, model):
    before, after = ET.parse(SOURCE).getroot(), ET.parse(DEST).getroot()
    for tag in ("compiler", "option", "size", "equality", "actuator", "default", "visual"):
        assert signature(before.find(tag)) == signature(after.find(tag)), tag
    old_bodies, new_bodies = before.findall(".//body"), after.findall(".//body")
    assert len(old_bodies) == len(new_bodies)
    for old, new in zip(old_bodies, new_bodies):
        assert old.attrib == new.attrib, old.get("name")
        for tag in ("joint", "freejoint", "inertial"):
            assert [signature(n) for n in old.findall(tag)] == [signature(n) for n in new.findall(tag)]
        old_visuals = [signature(g) for g in old.findall("geom") if g.get("group") != "3"]
        new_visuals = [signature(g) for g in new.findall("geom") if g.get("group") != "3"]
        assert old_visuals == new_visuals, old.get("name")
    fields = ("body_parentid", "body_mass", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_inertia",
              "jnt_type", "jnt_bodyid", "jnt_pos", "jnt_axis", "jnt_range", "jnt_limited", "jnt_qposadr", "jnt_dofadr",
              "dof_damping", "dof_armature", "dof_frictionloss", "qpos0", "eq_type", "eq_obj1id", "eq_obj2id",
              "eq_data", "eq_active0", "actuator_trnid", "actuator_gear", "actuator_gainprm", "actuator_biasprm",
              "actuator_ctrlrange", "actuator_forcerange", "actuator_group", "actuator_user")
    for field in fields:
        np.testing.assert_array_equal(getattr(source, field), getattr(model, field), err_msg=field)
    # Robot contact friction stays the source value; the ground keeps its own.
    friction = [{tuple(m.geom_friction[i]) for i in range(m.ngeom) if m.geom_group[i] == 3} for m in (source, model)]
    assert friction[0] == friction[1] and len(friction[1]) == 1, friction
    for obj, count in ((mujoco.mjtObj.mjOBJ_BODY, source.nbody), (mujoco.mjtObj.mjOBJ_JOINT, source.njnt),
                       (mujoco.mjtObj.mjOBJ_ACTUATOR, source.nu)):
        assert [mujoco.mj_id2name(source, obj, i) for i in range(count)] == [mujoco.mj_id2name(model, obj, i) for i in range(count)]
    assert (source.nq, source.nv, source.nu) == (model.nq, model.nv, model.nu) == (43, 42, 24)
    return dict(status="PASS", exact_array_checks=len(fields), nq=model.nq, nv=model.nv, nu=model.nu,
                total_mass_kg=float(model.body_mass.sum()), visuals_and_hidden_references_preserved=True,
                joint_and_actuator_names_and_indices_preserved=True)


def geometry_checks(model):
    from build_rl import Geometry, MESHES, rotation, vector
    from scipy.spatial import ConvexHull
    import trimesh

    g = Geometry()
    by_name = {c["component"]: c for c in g.visible}
    manifest = json.loads((DATA / "rl_collision_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == digest(SOURCE)
    assert manifest["model_sha256"] == digest(DEST)
    records = manifest["collision_geoms"]
    xml_geoms = {n.get("name"): n for n in ET.parse(DEST).findall('.//geom')}
    shapes, covered_by = {}, {}
    for record in records:
        name = record["geom"]
        geom = model.geom(name)
        if record["type"] == "mesh":
            path = MESHES / record["mesh_file"]
            assert digest(path) == record["mesh_sha256"]
            mesh = trimesh.load_mesh(path, process=True)
            assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
            assert len(mesh.vertices) <= 48
            node = xml_geoms[name]
            vertices = (mesh.vertices @ rotation(vector(node, "quat", "1 0 0 0")).T
                        + vector(node, "pos"))
            if "wrist_link_collision_side_" in name:
                axis = model.joint("left_arm_pitch" if name.startswith("left_") else "arm_pitch").axis
                sign = -1 if name.endswith("_0") else 1
                assert np.min(sign * (vertices @ axis)) > .02, name
            equations = ConvexHull(vertices).equations
            shapes[name] = ("mesh", equations)
        else:
            shapes[name] = (record["type"], (geom.pos.copy(), rotation(geom.quat), geom.size.copy()))
        for component in record["source_components"]:
            covered_by.setdefault(component, []).append(name)
    # Check every source vertex of every selected component, including all
    # segments together for split plates. Not just fitted AABBs or mesh counts.
    worst, tested_vertices = 0.0, 0
    for component, names in covered_by.items():
        points = g.points(by_name[component])
        distance = np.full(len(points), np.inf)
        for name in names:
            kind, shape = shapes[name]
            if kind == "mesh":
                # A positive plane distance means outside the convex envelope.
                value = np.max(points @ shape[:, :3].T + shape[:, 3], axis=1)
            else:
                center, basis, size = shape
                local = (points - center) @ basis
                if kind == "box":
                    value = np.max(abs(local) - size, axis=1)
                else:
                    value = np.maximum(np.linalg.norm(local[:, :2], axis=1) - size[0], abs(local[:, 2]) - size[1])
            distance = np.minimum(distance, value)
        error = float(distance.max())
        assert error < 2e-6, (component, error)
        worst = max(worst, error)
        tested_vertices += len(points)
    for leg in LEGS:
        tire = model.geom(leg + "_wheel_collision")
        joint = model.joint(leg + "_wheel_spin")
        axis = rotation(tire.quat)[:, 2]
        assert abs(axis @ joint.axis) > 1 - 1e-10
        offset = tire.pos - joint.pos
        assert np.linalg.norm(offset - (offset @ axis) * axis) < 1e-10
        np.testing.assert_allclose(tire.size[:2], [.0600001, .0125001], atol=2e-7)
    return dict(status="PASS", collision_geoms=len(records), types=dict(Counter(r["type"] for r in records)),
                max_convex_vertices=max(r.get("vertices", 0) for r in records),
                source_components_enclosed=len(covered_by), source_vertices_checked=tested_vertices,
                max_outside_plane_distance_m=worst,
                small_parts_without_separate_envelope=len(manifest["small_parts_without_separate_envelope"]),
                wheel_axis_alignment_and_dimensions="PASS", wrist_side_clearance="PASS")


def mask_checks(model):
    collision = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    ground = model.geom("ground").id
    assert model.geom_contype[ground] == 1 and model.geom_conaffinity[ground] == 254
    for i in range(model.ngeom):
        if model.geom_group[i] in (2, 5):
            assert model.geom_contype[i] == model.geom_conaffinity[i] == 0
    tested = 0
    for i in collision:
        if i == ground:
            continue
        bit = LIMB_BITS[limb_of(model.body(model.geom_bodyid[i]).name)]
        assert model.geom_contype[i] == bit and model.geom_conaffinity[i] == 255 ^ bit
        # Both the included plane and mjlab's default (1,1) terrain match.
        assert (model.geom_contype[i] & 1) or (model.geom_conaffinity[i] & 1)
        for j in collision:
            enabled = bool((model.geom_contype[i] & model.geom_conaffinity[j]) or
                           (model.geom_contype[j] & model.geom_conaffinity[i]))
            expected = j == ground or model.geom_contype[i] != model.geom_contype[j]
            assert enabled == expected
            tested += 1
    return dict(status="PASS", pairs_checked=tested, default_mjlab_terrain="PASS", python_callbacks_required=False)


def passive_wheel_checks(model):
    """Use each actual wheel's joint, inertia and collision in a ground-roll fixture."""
    source = ET.parse(DEST)
    results = []
    for leg in LEGS:
        name = leg + "_aux_wheel"
        joint = model.joint(name + "_spin")
        assert joint.id not in model.actuator_trnid[:, 0] and not model.jnt_limited[joint.id]
        assert model.dof_damping[joint.dofadr] == model.dof_frictionloss[joint.dofadr] == 0
        wheel = copy.deepcopy(source.find(f'.//body[@name="{name}"]'))
        for geom in list(wheel.findall("geom")):
            if geom.get("group") != "3":
                wheel.remove(geom)
        collision = wheel.find("geom")
        radius = float(collision.get("size").split()[0])
        # Orient its axle along world +Y, leaving the joint and inertia intact.
        sign = np.sign(joint.axis[0])
        wheel.set("pos", "0 0 0")
        wheel.set("quat", f"{np.sqrt(.5)} 0 0 {sign * np.sqrt(.5)}")
        fixture = ET.fromstring('''<mujoco><compiler angle="radian" inertiafromgeom="false"/>
          <option timestep="0.001"/><worldbody>
          <geom name="floor" type="plane" size="1 1 .1" contype="1" conaffinity="254"/>
          <body name="carriage"><inertial pos="0 0 0" mass="0.5" diaginertia=".001 .001 .001"/>
          <joint name="travel" type="slide" axis="1 0 0"/>
          <joint name="height" type="slide" axis="0 0 1"/>
          </body></worldbody></mujoco>''')
        carriage = fixture.find('.//body')
        carriage.set("pos", f"0 0 {radius - 1e-5}")
        carriage.append(wheel)
        test = mujoco.MjModel.from_xml_string(ET.tostring(fixture, encoding="unicode"))
        data = mujoco.MjData(test)
        data.qvel[test.joint("travel").dofadr] = .3
        spin = test.joint(name + "_spin")
        assert test.nu == 0
        for _ in range(500):
            mujoco.mj_step(test, data)
        speed = float(data.qvel[test.joint("travel").dofadr][0])
        omega = float(data.qvel[spin.dofadr][0])
        angle = float(data.qpos[spin.qposadr][0])
        slip = abs(speed - radius * omega)
        assert data.ncon > 0 and np.isfinite(data.qpos).all() and not any(w.number for w in data.warning)
        assert speed > .1 and omega > 1 and angle > .5 and slip < .02, (name, speed, omega, angle, slip)
        results.append(dict(body=name,actuators=0,seconds=float(data.time),angle_rad=angle,
                            forward_speed_m_s=speed,angular_speed_rad_s=omega,rolling_slip_m_s=slip))
    return dict(status="PASS", method="Unpowered carriage released at 0.3m/s; ground contact spins each actual wheel", wheels=results)


def chassis_contact_checks(model):
    """Exercise the folding contacts, including MuJoCo's parent-body filter."""
    assert model.npair > 0
    expected_friction = model.geom_friction[model.pair_geom1][:, [0, 0, 1, 2, 2]]
    np.testing.assert_array_equal(model.pair_friction, expected_friction)
    for a, b in zip(model.pair_geom1, model.pair_geom2):
        ba, bb = model.geom_bodyid[[a, b]]
        assert limb_of(model.body(ba).name) == limb_of(model.body(bb).name) == "body"
        assert model.body_weldid[ba] != model.body_weldid[bb]
        assert model.geom_group[a] == model.geom_group[b] == 3
    # Sweep both folds to prove that all three combinations reach narrow phase,
    # including adjacent bodies that dynamic collision filtering would omit.
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in ("body_rear_fold", "body_front_fold")]
    seen = set()
    for angles in np.random.default_rng(20261115).uniform(-np.pi, np.pi, (160, 2)):
        data.qpos[addresses] = angles
        mujoco.mj_fwdPosition(model, data)
        for c in data.contact:
            bodies = [model.body(model.geom_bodyid[i]).name for i in c.geom]
            if all(b in ("base_link", "body_middle", "body_front") for b in bodies):
                seen.add(tuple(sorted(bodies)))
    assert seen == {("base_link", "body_middle"), ("base_link", "body_front"), ("body_front", "body_middle")}, seen

    # Keep actual chassis geometry, hinges and inertia; fix the base and rear
    # fold in a zero-gravity fixture. A 10 Nm front-fold torque must meet a stop.
    root = ET.parse(DEST).getroot()
    root.find("compiler").set("meshdir", str(HERE / "meshes"))
    root.find("option").set("gravity", "0 0 0")
    world = root.find("worldbody")
    for geom in list(world.findall("geom")):
        world.remove(geom)
    base = root.find('.//body[@name="base_link"]')
    base.remove(base.find("freejoint"))
    for body in root.findall(".//body"):
        for child in list(body.findall("body")):
            if child.get("name") not in ("body_middle", "body_front", "battery"):
                body.remove(child)
        for geom in list(body.findall("geom")):
            if geom.get("group") != "3":
                body.remove(geom)
    for tag in ("actuator", "equality"):
        root.remove(root.find(tag))
    start = np.deg2rad([137.4869, -99.6377])
    equality = ET.SubElement(root, "equality")
    ET.SubElement(equality, "joint", joint1="body_rear_fold", polycoef=f"{start[0]} 0 0 0 0")
    fixture = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    results = []
    for enabled, steps in ((True, 3000), (False, 1000)):
        if not enabled:
            fixture.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        data = mujoco.MjData(fixture)
        data.qpos[:] = start
        mujoco.mj_forward(fixture, data)
        assert data.ncon == 0, "The fixture starts with intersecting chassis plates"
        peak_force = 0.0
        for _ in range(steps):
            data.qfrc_applied[1] = 10.0
            mujoco.mj_step(fixture, data)
            for i in range(data.ncon):
                force = np.zeros(6)
                mujoco.mj_contactForce(fixture, data, i, force)
                peak_force = max(peak_force, float(force[0]))
        travel = float(np.rad2deg(data.qpos[1] - start[1]))
        if enabled:
            assert .5 < travel < 20 and abs(data.qvel[1]) < .01 and peak_force > 10
            assert min(c.dist for c in data.contact) > -.001
        else:
            assert travel > 20 and peak_force == 0, "Control fixture should pass through with contacts disabled"
        assert np.isfinite(data.qpos).all() and not data.warning.number.any()
        results.append(dict(contacts_enabled=enabled, seconds=float(data.time),
                            applied_torque_nm=10, front_fold_travel_deg=travel,
                            peak_contact_force_n=peak_force))
    return dict(status="PASS", explicit_pairs=model.npair, detected_chassis_body_pairs=sorted(seen),
                torque_stop_fixture=results)


def contact_and_rollout_checks(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert not contacts(model, data), contacts(model, data)
    cad_zero = data.qpos.copy()
    data.qpos[2] -= .030
    mujoco.mj_forward(model, data)
    ground = model.geom("ground").id
    ground_pairs = [c for c in data.contact if ground in (c.geom1, c.geom2)]
    assert ground_pairs, "Ground mask or fitted wheel surface failed"
    initial_ground = contacts(model, data)
    rng = np.random.default_rng(20261109)
    active_joints = [model.joint(i).id for i in range(1, model.njnt)
                     if not any(s in model.joint(i).name for s in ("auto_", "wheel_spin", "body_"))]
    self_pairs, max_pen = set(), 0.0
    # Deliberately wide random poses test that non-parent cross-limb contacts
    # really reach the narrow phase. They are not proposed safe reset states.
    for _ in range(160):
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 2.0
        data.qpos[model.jnt_qposadr[active_joints]] = rng.uniform(-1.8, 1.8, len(active_joints))
        couple(model, data.qpos)
        mujoco.mj_forward(model, data)
        for c in data.contact:
            if ground in (c.geom1, c.geom2):
                continue
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            limbs = [limb_of(model.body(b).name) for b in (b1, b2)]
            assert limbs[0] != limbs[1] or (limbs == ["body", "body"] and
                                           model.body_weldid[b1] != model.body_weldid[b2])
            self_pairs.add(tuple(sorted((model.body(b1).name, model.body(b2).name))))
            max_pen = max(max_pen, -c.dist)
    assert self_pairs, "Self contact was accidentally disabled"
    rollouts, samples = [], []
    for seed, shift in ((0, 0), (1, -.03), (2, .10)):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = cad_zero
        data.qpos[2] += shift
        if seed:
            data.qvel[6:] = np.random.default_rng(seed).uniform(-.02, .02, model.nv - 6)
        max_contacts = 0
        max_speed = 0.0
        for step in range(3000):
            mujoco.mj_step(model, data)
            max_contacts = max(max_contacts, data.ncon)
            max_speed = max(max_speed, float(abs(data.qvel).max()))
            if step % 100 == 0:
                assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                samples.append(data.qpos.copy())
        assert not data.warning.number.any(), data.warning.number
        np.testing.assert_allclose(data.time, 3.0, atol=1e-10)
        assert data.qpos[2] > -.1, "Robot passed through the ground"
        rollouts.append(dict(seed=seed, steps=3000, final_time_s=float(data.time), max_contacts=max_contacts,
                             max_abs_joint_or_base_speed=max_speed, final_base_height_m=float(data.qpos[2]), warnings=0))
    return dict(status="PASS", cad_zero_penetrations=0, lowered_pose_contacts=initial_ground,
                random_pose_count=160, detected_cross_limb_body_pairs=len(self_pairs),
                rollouts=rollouts, scope="Passive contact/numerical stability; not a balance or RL learning test"), samples


def benchmark(source, model, samples):
    # Match limb masks. The RL model additionally has explicit chassis pairs;
    # this comparison is not an isolated measurement of mesh simplification.
    for i in range(source.ngeom):
        if source.geom_group[i] == 3:
            bit = LIMB_BITS[limb_of(source.body(source.geom_bodyid[i]).name)]
            source.geom_contype[i], source.geom_conaffinity[i] = bit, 255 ^ bit
        elif source.geom_bodyid[i] == 0:
            source.geom_contype[i], source.geom_conaffinity[i] = 1, 254
    # MuJoCo caches per-body masks; update them alongside the geoms.
    for b in range(source.nbody):
        ids = np.flatnonzero(source.geom_bodyid == b)
        source.body_contype[b] = np.bitwise_or.reduce(source.geom_contype[ids], initial=0)
        source.body_conaffinity[b] = np.bitwise_or.reduce(source.geom_conaffinity[ids], initial=0)
    results = {}
    for label, m in (("source_with_matching_limb_masks", source), ("p2_rl", model)):
        d = mujoco.MjData(m)
        times = []
        for _ in range(4):
            start = time.perf_counter()
            for q in samples:
                d.qpos[:] = q
                mujoco.mj_forward(m, d)
            times.append((time.perf_counter() - start) / len(samples))
        results[label + "_median_forward_ms"] = float(np.median(times[1:]) * 1000)
    results["forward_time_ratio"] = results["source_with_matching_limb_masks_median_forward_ms"] / results["p2_rl_median_forward_ms"]
    results["scope"] = ("CPU mj_forward on the same 90 poses and limb masks; only RL has explicit chassis pairs. "
                        "No rendering; not end-to-end RL throughput or an isolated geometry comparison.")
    return results


def render_preview(model):
    from PIL import Image, ImageDraw, ImageFont
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, -.22, .57]
    camera.distance, camera.azimuth, camera.elevation = 2.2, 135, -23
    renderer = mujoco.Renderer(model, width=1000, height=850)
    panels = []
    for collision in (False, True):
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[0] = 1
        opt.geomgroup[3 if collision else 2] = 1
        renderer.update_scene(data, camera=camera, scene_option=opt)
        panels.append(Image.fromarray(renderer.render()))
    renderer.close()
    image = Image.new("RGB", (2000, 900), (19, 29, 44))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    count = sum(model.geom_group == 3)
    for i, (panel, label) in enumerate(zip(panels, ("P2 original visuals", f"P2 RL: {count} collision envelopes"))):
        image.paste(panel, (i * 1000, 50))
        draw.text((i * 1000 + 24, 12), label, fill="white", font=font)
    image.save(DOCS / "rl_collision_preview.png")


def warp_check(model):
    import os
    out = HERE.parent / "output" / "p2_rl_collision_20261109"
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_CACHE_PATH"] = str(out / "cuda_cache")
    import warp as wp
    import mujoco_warp as mjw
    wp.config.kernel_cache_dir = str(out / "warp_cache")
    wp.config.quiet = True
    wp.init()
    assert wp.is_cuda_available(), "CUDA unavailable"
    wp.set_device("cuda:0")
    data = mujoco.MjData(model)
    data.qpos[2] -= .03
    mujoco.mj_forward(model, data)
    worlds = 64
    print("Uploading 64 worlds to MuJoCo Warp; compiling contact kernels...", flush=True)
    wm = mjw.put_model(model)
    wd = mjw.put_data(model, data, nworld=worlds, nconmax=256, njmax=1024)
    mjw.step(wm, wd)
    wp.synchronize()
    print("Warp kernels ready; running 1,000 passive steps/world...", flush=True)
    with wp.ScopedCapture() as capture:
        for _ in range(10):
            mjw.step(wm, wd)
    start = time.perf_counter()
    for _ in range(100):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    elapsed = time.perf_counter() - start
    qpos, qvel = wd.qpos.numpy(), wd.qvel.numpy()
    assert np.isfinite(qpos).all() and np.isfinite(qvel).all()
    np.testing.assert_allclose(wd.time.numpy(), 1001 * model.opt.timestep, atol=3e-5)
    assert qpos[:, 2].min() > -.1
    buffers = {}
    for field in ("nacon", "nefc", "overflow"):
        value = getattr(wd, field, None)
        if value is not None and hasattr(value, "numpy"):
            raw = value.numpy()
            buffers[field] = dict(min=float(raw.min()), max=float(raw.max()))
            if field == "overflow":
                assert not raw.any(), buffers[field]
    result = dict(status="PASS", model_sha256=digest(DEST), backend="mujoco_warp", device=wp.get_device().name,
                  worlds=worlds, steps_per_world=1001, timed_seconds=elapsed,
                  environment_steps_per_second=worlds * 1000 / elapsed, buffers=buffers,
                  final_base_height_range_m=[float(qpos[:, 2].min()), float(qpos[:, 2].max())],
                  scope="Passive contact smoke test, no policy/controller; not optimized RL throughput")
    (DOCS / "rl_warp_validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warp", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    source = mujoco.MjModel.from_xml_path(str(SOURCE))
    model = mujoco.MjModel.from_xml_path(str(DEST))
    report = dict(model_sha256=digest(DEST), source_sha256=digest(SOURCE), mujoco_version=mujoco.__version__)
    report["invariants"] = invariant_checks(source, model)
    print("PASS visuals, dynamics, names and indices", flush=True)
    report["geometry"] = geometry_checks(model)
    print("PASS fitted source surface coverage and wheel axes", flush=True)
    report["masks"] = mask_checks(model)
    report["chassis_contacts"] = chassis_contact_checks(model)
    print("PASS three chassis contact combinations and torque-driven folding stop", flush=True)
    report["passive_aux_wheels"] = passive_wheel_checks(model)
    print("PASS four passive wheels roll on the ground with no actuators", flush=True)
    report["contacts"], samples = contact_and_rollout_checks(model)
    print("PASS ground/self contacts and 9,000 CPU steps", flush=True)
    report["benchmark"] = benchmark(source, model, samples)
    if args.render:
        render_preview(model)
    report["status"] = "PASS"
    (DOCS / "rl_validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["benchmark"], indent=2), flush=True)
    if args.warp:
        print(json.dumps(warp_check(model), indent=2), flush=True)


if __name__ == "__main__":
    main()
