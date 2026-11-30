"""Restore the selected inertials; group each leg's three motors under its hip.

The native snapshot retained before the first mass correction is the baseline.
If the user's original web export is still present, verify it against that snapshot.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
DATA = HERE / "data"
BASELINE = ROOT / "output/mass_correction_20261114/before"
REFERENCE = ROOT / "p2_rl_web_viewer"
if not REFERENCE.exists():
    REFERENCE = BASELINE  # The retained native snapshot is the same selected model.
NATIVE = ROOT / "output/complete_model_20261109/native/native_components.json"
TARGET_MASS = {"base_link": 2.0, "body_middle": 3.5, "body_front": 2.0, "battery": 2.0}
POLICY = ("User-selected p2_rl_web_viewer backup inertials retained. Base_link=2kg, "
          "body_middle=3.5kg, body_front=2kg and a separate 2kg battery under body_front "
          "are calibrated. Each hip is ONE 2kg group containing all THREE leg motors "
          "and their mounting adapters. Their visual and collision geometry belongs "
          "to the same hip as their existing mass accounting, not to chassis or upper "
          "leg. Chassis, hip, upper-leg and arm inertials are retained. "
          "Each auxiliary wheel has an unactuated hinge; its existing "
          "mass is split out of the lower leg, preserving their combined mass, COM "
          "and inertia at CAD zero. No additional motor or wheel mass.")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numbers(values):
    return " ".join(format(float(x), ".17g") for x in np.asarray(values).ravel())


def aggregate(items, com=None):
    mass = sum(m for m, _, _ in items)
    natural = sum(m * c for m, c, _ in items) / mass
    center = natural if com is None else np.asarray(com)
    inertia = sum(i + m * (np.dot(c - center, c - center) * np.eye(3)
                           - np.outer(c - center, c - center)) for m, c, i in items)
    eigenvalues = np.linalg.eigvalsh(inertia)
    assert eigenvalues[0] > 0 and eigenvalues[-1] <= sum(eigenvalues[:2]) + 1e-12
    return dict(mass_kg=mass, com_cad_m=center.tolist(), inertia_cad_kg_m2=inertia.tolist())


def verify_reference():
    assert read(BASELINE / "rl_collision_manifest.json")["model_sha256"] == digest(BASELINE / "p2_rl.xml")
    if REFERENCE == BASELINE:
        return
    assert read(REFERENCE / "export_manifest.json")["source_sha256"] == digest(BASELINE / "p2_rl.xml")
    # The reference differs from its native source only by web export formatting.
    expected = ET.parse(BASELINE / "p2_rl.xml").getroot()
    actual = ET.parse(REFERENCE / "p2_rl.xml").getroot()
    for mesh in expected.findall("asset/mesh"):
        if mesh.get("file").endswith(".msh"):
            mesh.set("file", mesh.get("file")[:-4] + ".stl")
    for geom in expected.findall('.//geom[@group="5"]'):
        geom.set("rgba", " ".join(geom.get("rgba").split()[:3] + ["0"]))
    expected.find('worldbody/geom[@name="ground"]').set("size", "0 0 0.1")
    assert ET.tostring(expected) == ET.tostring(actual), "Reference differs from its saved native source"


def split_aux_wheels(tree, manifest, sources, native, origins):
    """Release the four CAD wheel axles without adding mass to the assembly."""
    mates = read(NATIVE.parent / "native_mates.json")["assembly_documents"]
    joints = read(DATA / "joint_sources.json")
    joints["joints"] = {n: v for n, v in joints["joints"].items() if not n.endswith("_aux_wheel_spin")}
    bodies = {b.get("name"): b for b in tree.findall(".//body")}
    splits = {}

    def transform(component, key):
        t = np.asarray(component[key])
        return t[:9].reshape(3, 3).T, t[9:12]

    def shift(delta):
        return np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta)

    def subtract(whole, part):
        total, mass = whole["mass_kg"], part["mass_kg"]
        center, c = np.asarray(whole["com_cad_m"]), np.asarray(part["com_cad_m"])
        remaining = total - mass
        new_center = (total * center - mass * c) / remaining
        tensor = (np.asarray(whole["inertia_cad_kg_m2"]) - part["inertia_cad_kg_m2"]
                  - mass * shift(c - center) - remaining * shift(new_center - center))
        moments = np.linalg.eigvalsh(tensor)
        assert remaining > 0 and moments[0] > 0 and moments[-1] <= sum(moments[:2]) + 1e-12
        return dict(mass_kg=remaining, com_cad_m=new_center.tolist(), inertia_cad_kg_m2=tensor.tolist())

    for row in manifest["components"]:
        if row["hidden_effective"] or "小全向轮" not in row["component"]:
            continue
        name, parent = row["component"], row["visual_body"]
        leg = parent.removesuffix("_lower_leg")
        child, joint = leg + "_aux_wheel", leg + "_aux_wheel_spin"
        component = native[name]
        rotation, position = transform(component, "total_transform")
        document = (Path(native[component["parent"]]["path"].replace("\\", "/")).name if component["parent"]
                    else "Body Design 1.SLDASM")
        doc = next(d for d in mates if Path(d["path"].replace("\\", "/")).name == document)
        matches = [(m, e) for m in doc["mates"] if m["type"] == 1 and not m["suppressed"]
                   for e in m["entities"] if e.get("component", {}).get("name") == name.split("/")[-1]]
        assert len(matches) == 1, (name, matches)
        mate, entity = matches[0]
        er, ep = transform(entity["component"], "transform")
        point_part = er.T @ (np.asarray(entity["params"][:3]) - ep)
        axis_part = er.T @ np.asarray(entity["params"][3:6])
        point, axis = rotation @ point_part + position, rotation @ axis_part
        axis /= np.linalg.norm(axis)
        properties = component["mass_part_frame"]
        raw_tensor = np.asarray(properties["inertia_com_matrix_kg_m2"]).reshape(3, 3)
        tensor = rotation @ (2 * np.diag(np.diag(raw_tensor)) - raw_tensor) @ rotation.T
        center = rotation @ properties["com_m"] + position
        raw = dict(mass_kg=properties["mass_kg"], com_cad_m=center.tolist(), inertia_cad_kg_m2=tensor.tolist())
        adopted = dict(mass_kg=row["adopted_component_mass_kg"], com_cad_m=center.tolist(),
                       inertia_cad_kg_m2=(tensor * row["mass_scale"]).tolist())
        # Pick an origin on the exact bearing axis, near the wheel's axial COM.
        origins[child] = point + axis * np.dot(center - point, axis)
        body = ET.SubElement(bodies[parent], "body", name=child,
                             pos=numbers(origins[child] - origins[parent]), quat="1 0 0 0")
        ET.SubElement(body, "inertial")
        ET.SubElement(body, "joint", name=joint, type="hinge", pos="0 0 0", axis=numbers(axis),
                      limited="false", damping="0", frictionloss="0", armature="0")
        bodies[child] = body
        for kind, part in (("raw_body_inertials", raw), ("adopted_body_inertials", adopted)):
            sources[kind][parent] = subtract(sources[kind][parent], part)
            sources[kind][child] = part
        for owner in (parent, child):
            p = sources["adopted_body_inertials"][owner]
            p["com_body_m"] = (np.asarray(p["com_cad_m"]) - origins[owner]).tolist()
            inertia = np.asarray(p["inertia_cad_kg_m2"])
            bodies[owner].find("inertial").attrib.update(
                mass=numbers([p["mass_kg"]]), pos=numbers(p["com_body_m"]),
                fullinertia=numbers(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
        moving = set(row["visual_geoms"] + row["collision_geoms"])
        for geom in list(bodies[parent].findall("geom")):
            if geom.get("name") in moving:
                geom.set("pos", numbers(np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
                                         + origins[parent] - origins[child]))
                bodies[parent].remove(geom)
                body.append(geom)
        row.update(visual_body=child, mass_body=child,
                   grouping_reason="Unactuated auxiliary wheel; existing calibrated mass transferred from lower leg")
        joints["joints"][joint] = dict(parent=parent, child=child, point_cad_m=origins[child].tolist(),
            axis_cad=axis.tolist(), passive=True, evidence=dict(
                source="Native concentric mate axis through wheel part frame; rotation released by user request",
                document=document, mate=mate["name"], component=name, entity_index=entity["index"],
                component_frame_axis=True, cad_lock_rotation=mate["definition"].get("lock_rotation")))
        splits[child] = dict(parent=parent, joint=joint, component=name, mass_kg=adopted["mass_kg"])
    assert len(splits) == 4
    write(DATA / "joint_sources.json", joints)
    return splits


def main():
    verify_reference()
    sources = read(BASELINE / "inertial_sources.json")
    manifest = read(BASELINE / "component_manifest.json")
    native = {c["name"]: c for c in read(NATIVE)["components"]}
    edge = read(NATIVE.parent / "edge_fixture_70mm_mass.json")
    fallback = {c["name"]: c["legacy_mass"] for c in read(NATIVE.parent / "mass_fallback.json")["components"]}
    original = sources["adopted_body_inertials"]
    origins = {b: np.asarray(p["com_cad_m"]) - p["com_body_m"] for b, p in original.items()}
    groups = defaultdict(list)
    battery_rows = []
    motor_groups = defaultdict(list)
    for row in manifest["components"]:
        if row["hidden_effective"]:
            continue
        if row["component"].startswith("Battery Package-1/"):
            row.update(visual_body="battery", mass_body="battery")
            battery_rows.append(row)
        body = row["mass_body"]
        if body.endswith("_hip"):
            # The backup already counts all three motors and their adapters in
            # this 2kg hip inertial, but left their geoms on three different links.
            old_owner = row["visual_body"]
            part = ("swing" if old_owner in ("base_link", "body_front") else
                    "knee" if old_owner.endswith("_upper_leg") else "thigh")
            row.update(visual_body=body, motor_group_part=part,
                       grouping_reason="Three motors and adapters form one 2kg hip group; backup mass retained")
            if "DM6248P" in row["component"]:
                motor_groups[body].append(row["component"])
        if body not in TARGET_MASS:
            continue
        c = native[row["component"]]
        p = edge if row["component"].startswith("Edge Fixture-") else c.get("mass_part_frame", {})
        if p.get("mass_kg", 0) <= 0:
            p = fallback[row["component"]]
        mass = p["mass_kg"]
        if mass:
            t = np.asarray(c["total_transform"])
            rotation = t[:9].reshape(3, 3).T
            center = rotation @ p["com_m"] + t[9:12]
            tensor = np.asarray(p["inertia_com_matrix_kg_m2"]).reshape(3, 3)
            tensor = 2 * np.diag(np.diag(tensor)) - tensor
            inertia = rotation @ tensor @ rotation.T
        else:
            center, inertia = np.zeros(3), np.zeros((3, 3))
        groups[body].append((mass, center, inertia))
    assert len(battery_rows) == 30 and set(groups) == set(TARGET_MASS)
    assert len(motor_groups) == 4 and all(len(parts) == 3 for parts in motor_groups.values())
    for body, items in groups.items():
        raw = aggregate(items)
        scale = TARGET_MASS[body] / raw["mass_kg"]
        com = original[body]["com_cad_m"] if body in original else raw["com_cad_m"]
        adopted = aggregate([(m * scale, c, i * scale) for m, c, i in items], com)
        adopted["mass_kg"] = TARGET_MASS[body]
        if body == "battery":
            origins[body] = np.asarray(com)
        adopted["com_body_m"] = (np.asarray(com) - origins[body]).tolist()
        sources["raw_body_inertials"][body] = raw
        sources["adopted_body_inertials"][body] = adopted
        for row in manifest["components"]:
            if row["mass_body"] == body:
                row.update(mass_scale=scale if row["native_mass_kg"] else row["mass_scale"],
                           adopted_component_mass_kg=row["native_mass_kg"] * scale,
                           grouping_reason="User chassis/battery target mass; other groups retain backup calibration")

    tree = ET.parse(BASELINE / "p2_complete_reconfigurable.xml",
                    parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    bodies = {b.get("name"): b for b in tree.findall(".//body")}
    battery = ET.SubElement(bodies["body_front"], "body", name="battery",
                            pos=numbers(origins["battery"] - origins["body_front"]), quat="1 0 0 0")
    ET.SubElement(battery, "inertial")
    bodies["battery"] = battery
    geom_nodes = {g.get("name"): (body, g) for body in bodies.values() for g in body.findall("geom")}
    for row in manifest["components"]:
        dest = bodies[row["visual_body"]]
        for name in row["visual_geoms"] + row["collision_geoms"]:
            source, geom = geom_nodes[name]
            if source is dest:
                continue
            # All assembly body frames have the original CAD orientation.
            # Changing owner preserves the CAD-zero world position exactly.
            geom.set("pos", numbers(np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
                                     + origins[source.get("name")] - origins[dest.get("name")]))
            source.remove(geom)
            dest.append(geom)
    for body in TARGET_MASS:
        p = sources["adopted_body_inertials"][body]
        inertia = np.asarray(p["inertia_cad_kg_m2"])
        node = bodies[body].find("inertial")
        node.set("mass", numbers([p["mass_kg"]]))
        if body == "battery":
            node.set("pos", "0 0 0")
        node.set("fullinertia", numbers(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
    wheel_splits = split_aux_wheels(tree, manifest, sources, native, origins)
    tree.find('custom/text[@name="mass_policy"]').set("data", POLICY)
    ET.SubElement(tree.find("custom"), "text", name="passive_aux_wheel_policy",
                  data="Four unactuated auxiliary wheel hinges use the native CAD bearing axes. "
                       "Unlimited rotation, zero joint damping/frictionloss/armature, no actuator or equality. "
                       "Wheel mass/inertia transferred from lower leg; combined assembly properties preserved at CAD zero.")
    tree.find('custom/text[@name="source_assembly"]').set("data", "raw_model/Body Design 11.03.2026/Body Design 1.SLDASM")
    ET.indent(tree, space="  ")
    xml = HERE / "p2_complete_reconfigurable.xml"
    tree.write(xml, encoding="utf-8", xml_declaration=True)
    sources.update(policy=POLICY, adopted_total_mass_kg=sum(p["mass_kg"] for p in sources["adopted_body_inertials"].values()),
                   calibration=dict(date="2026-11-15", reference=(REFERENCE / "p2_rl.xml").relative_to(ROOT).as_posix(),
                                    reference_sha256=digest(REFERENCE / "p2_rl.xml"),
                                    target_body_masses_kg=TARGET_MASS, fixed_body_parents={"battery": "body_front"},
                                    motor_groups={b: dict(total_mass_kg=2.0, motors=parts)
                                                  for b, parts in motor_groups.items()},
                                    passive_aux_wheels=wheel_splits,
                                    unchanged_inertial_bodies=[b for b in bodies if b not in TARGET_MASS
                                                              and not b.endswith("_lower_leg")],
                                    com_policy="Original COMs retained except split lower legs; lower leg + auxiliary wheel combined COM/inertia unchanged at CAD zero"))
    write(DATA / "inertial_sources.json", sources)
    write(DATA / "component_manifest.json", manifest)
    control = read(BASELINE / "control_map.json")
    control["xml_sha256"] = digest(xml)
    compiled = mujoco.MjModel.from_xml_path(str(xml))
    for name, entry in control["actuators"].items():
        joint = compiled.joint(name).id
        entry.update(actuator_id=compiled.actuator(name).id, joint_id=joint,
                     qposadr=int(compiled.jnt_qposadr[joint]), dofadr=int(compiled.jnt_dofadr[joint]))
    control["passive_joints"] = [part["joint"] for part in wheel_splits.values()]
    write(DATA / "control_map.json", control)
    print(f"Four passive auxiliary wheel hinges; 24 motors unchanged; total {sources['adopted_total_mass_kg']:.9f} kg")


if __name__ == "__main__":
    main()
