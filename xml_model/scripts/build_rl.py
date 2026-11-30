"""Build p2_rl.xml from the complete P2 model and its component manifest.

Run with the mujoco_base environment. Only collision geometry/filtering and RL
provenance are changed. The source XML, CAD, visuals and dynamics are read-only.
Fits use P2 mesh coordinates, not P1 dimensions or P1 joint zero positions.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
import trimesh

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
DOCS = HERE / "docs"
SOURCE = HERE / "p2_complete_reconfigurable.xml"
DEST = HERE / "p2_rl.xml"
MESHES = HERE / "meshes"
COLLISION_DIR = MESHES / "collision_rl"
LEGS = ("right_front", "left_front", "right_rear", "left_rear")
LIMB_BITS = dict(zip(("body", *LEGS, "right_arm", "left_arm"), (2, 4, 8, 16, 32, 64, 128)))
# These fitted envelopes overlap in the assembled CAD zero pose. The first
# three are coaxial shaft/bearing fits: convex plates cannot retain the bores.
# The last is the fold-motor/computer housing envelope, not an external stop.
# Match the second geom by prefix because side plates have multiple pieces.
CHASSIS_MATING_PAIRS = (
    ("base_link_collision_fold_coupler", "body_middle_collision_fold_side_1_"),
    ("body_front_collision_drive_2", "body_middle_collision_fold_side_0_"),
    ("body_front_collision_fold_coupler", "body_middle_collision_fold_side_1_"),
    ("body_front_collision_drive_2", "body_middle_collision_computer"),
)


def numbers(values):
    return " ".join(format(float(x), ".16g") for x in np.asarray(values).ravel())


def vector(node, name, default="0 0 0"):
    return np.fromstring(node.get(name, default), sep=" ")


def rotation(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=float))
    return matrix.reshape(3, 3)


def quaternion(matrix):
    result = np.empty(4)
    mujoco.mju_mat2Quat(result, np.asarray(matrix).ravel())
    return result


def axis_basis(axis):
    z = np.array(axis, dtype=float)
    z /= np.linalg.norm(z)
    x = np.cross(np.eye(3)[np.argmin(abs(z))], z)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def limb_of(body):
    if body in ("base_link", "body_middle", "body_front", "battery"):
        return "body"
    if body in ("arm_link", "wrist_link", "hand_link"):
        return "right_arm"
    if body in ("left_arm_link", "left_wrist_link", "left_hand_link"):
        return "left_arm"
    return next(leg for leg in LEGS if body.startswith(leg + "_"))


class Geometry:
    def __init__(self):
        self.root = ET.parse(SOURCE).getroot()
        self.geoms = {g.get("name"): g for g in self.root.findall(".//worldbody//geom")}
        self.assets = {m.get("name"): m for m in self.root.findall("asset/mesh")}
        self.components = json.loads((DATA / "component_manifest.json").read_text(encoding="utf-8"))["components"]
        self.visible = [c for c in self.components if c["geom_group"] == 2]
        self.bodies = {b.get("name"): b for b in self.root.findall(".//body")}

    @lru_cache(maxsize=None)
    def mesh(self, name):
        asset = self.assets[name]
        path = MESHES / asset.get("file")
        if path.suffix == ".msh":
            raw = path.read_bytes()
            nv, nn, nt, nf = np.frombuffer(raw, dtype="<i4", count=4)
            vertices = np.frombuffer(raw, dtype="<f4", count=3 * nv, offset=16).reshape(-1, 3).astype(float)
            offset = 16 + 12 * (nv + nn) + 8 * nt
            faces = np.frombuffer(raw, dtype="<i4", count=3 * nf, offset=offset).reshape(-1, 3)
        else:
            mesh = trimesh.load_mesh(path, process=False)
            vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        return vertices * vector(asset, "scale", "1 1 1"), faces

    def points(self, component):
        result = []
        for name in component["visual_geoms"]:
            g = self.geoms[name]
            points, _ = self.mesh(g.get("mesh"))
            result.append(points @ rotation(vector(g, "quat", "1 0 0 0")).T + vector(g, "pos"))
        return np.concatenate(result)

    def combined(self, components):
        assert components
        return np.concatenate([self.points(c) for c in components])

    def basis(self, component):
        return rotation(vector(self.geoms[component["visual_geoms"][0]], "quat", "1 0 0 0"))

    def select(self, body, *substrings):
        return [c for c in self.visible if c["visual_body"] == body and
                (not substrings or any(s in c["component"].split("/")[-1] for s in substrings))]

    def one(self, body, substring):
        found = self.select(body, substring)
        assert len(found) == 1, (body, substring, [c["component"] for c in found])
        return found[0]


class Builder:
    def __init__(self):
        self.geo = Geometry()
        self.root = ET.fromstring(SOURCE.read_bytes(), parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
        self.root.set("model", "p2_rl")
        self.bodies = {b.get("name"): b for b in self.root.findall(".//body")}
        self.asset = self.root.find("asset")
        self.records = []
        self.assigned = set()
        frictions = set()
        for body in self.bodies.values():
            for geom in list(body.findall("geom")):
                if geom.get("group") == "3":
                    frictions.add(geom.get("friction"))
                    body.remove(geom)
        # The fitted geoms keep the contact friction of the source collision geoms.
        (self.friction,) = frictions
        assert self.friction
        used = {g.get("mesh") for g in self.root.findall(".//geom")}
        for mesh in list(self.asset.findall("mesh")):
            if mesh.get("name") not in used:
                self.asset.remove(mesh)
        ground = self.root.find("worldbody/geom[@name='ground']")
        ground.set("contype", "1")
        ground.set("conaffinity", "254")
        COLLISION_DIR.mkdir(parents=True, exist_ok=True)

    def add(self, body, label, kind, components, *, points=None, center=None, basis=None, size=None):
        name = body + "_collision" + ("_" + label if label else "")
        bit = LIMB_BITS[limb_of(body)]
        attr = dict(name=name, type=kind, group="3", contype=str(bit), conaffinity=str(255 ^ bit),
                    friction=self.friction, rgba="0.18 0.65 0.95 1", mass="0")
        rec = dict(geom=name, body=body, type=kind, contype=bit, conaffinity=255 ^ bit,
                   source_components=[c["component"] for c in components])
        self.assigned.update(c["component"] for c in components)
        if kind == "mesh":
            hull = ConvexHull(points)
            vertices = points[hull.vertices]
            remap = np.zeros(len(points), dtype=int)
            remap[hull.vertices] = np.arange(len(vertices))
            faces = remap[hull.simplices].copy()
            normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
            inward = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
            faces[inward] = faces[inward][:, [0, 2, 1]]
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0, name
            assert len(vertices) <= 48, (name, len(vertices))
            payload = trimesh.exchange.stl.export_stl(mesh)
            filename = name + ".stl"
            (COLLISION_DIR / filename).write_bytes(payload)
            ET.SubElement(self.asset, "mesh", name=name + "_mesh", file="collision_rl/" + filename)
            attr["mesh"] = name + "_mesh"
            rec.update(vertices=len(vertices), faces=len(faces), mesh_file="collision_rl/" + filename,
                       mesh_sha256=hashlib.sha256(payload).hexdigest())
        else:
            attr.update(pos=numbers(center), quat=numbers(quaternion(basis)), size=numbers(size))
            rec.update(center_m=np.asarray(center).tolist(), size_m=np.asarray(size).tolist())
        ET.SubElement(self.bodies[body], "geom", attr)
        self.records.append(rec)

    def box(self, body, label, components, basis=None):
        basis = self.geo.basis(components[0]) if basis is None else basis
        points = self.geo.combined(components) @ basis
        lo, hi = points.min(0), points.max(0)
        self.add(body, label, "box", components, center=(lo + hi) / 2 @ basis.T,
                 basis=basis, size=(hi - lo) / 2 + 1e-7)

    def cylinder(self, body, label, components, axis=None, anchor=None):
        axis = self.geo.basis(components[0])[:, 1] if axis is None else axis
        basis = axis_basis(axis)
        local = self.geo.combined(components) @ basis
        lo, hi = local.min(0), local.max(0)
        center = (lo + hi) / 2
        if anchor is not None:
            center[:2] = (np.asarray(anchor) @ basis)[:2]
        radius = np.linalg.norm(local[:, :2] - center[:2], axis=1).max()
        self.add(body, label, "cylinder", components, center=center @ basis.T, basis=basis,
                 size=[radius + 1e-7, (hi[2] - lo[2]) / 2 + 1e-7])

    def hull(self, body, label, components, basis=None):
        points = self.geo.combined(components)
        basis = self.geo.basis(components[0]) if basis is None else basis
        # The mean of the source hull vertices is strictly inside the hull.
        center = points[ConvexHull(points).vertices].mean(0)
        local = (points - center) @ basis
        directions = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)], dtype=float)
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        support = (local @ directions.T).max(0) + 1e-7
        vertices = HalfspaceIntersection(np.column_stack((directions, -support)), np.zeros(3)).intersections
        self.add(body, label, "mesh", components, points=vertices @ basis.T + center)

    def plate(self, body, label, component, splits=(0, 1), basis=None):
        points = self.geo.points(component)
        if basis is None:
            source_basis = self.geo.basis(component)
            extents = np.ptp(points @ source_basis, axis=0)
            long, thin = int(np.argmax(extents)), int(np.argmin(extents))
            cross = next(i for i in range(3) if i not in (long, thin))
            basis = source_basis[:, [long, cross, thin]].copy()
            if np.linalg.det(basis) < 0:
                basis[:, 1] *= -1
        local = points @ basis
        lo, hi = local.min(0), local.max(0)
        cuts = lo[0] + np.asarray(splits) * (hi[0] - lo[0])
        # Include triangle-edge intersections at every cut. Using only the
        # existing vertices can miss the middle of long, sparsely meshed plates.
        edges = []
        for name in component["visual_geoms"]:
            g = self.geo.geoms[name]
            v, f = self.geo.mesh(g.get("mesh"))
            v = (v @ rotation(vector(g, "quat", "1 0 0 0")).T + vector(g, "pos")) @ basis
            e = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
            edges.append(v[e])
        edges = np.concatenate(edges)
        a, b = edges[:, 0], edges[:, 1]
        angles = np.arange(12) * np.pi / 6
        normals = np.column_stack((np.cos(angles), np.sin(angles)))
        for i, (low, high) in enumerate(zip(cuts[:-1], cuts[1:])):
            pieces = [local[(local[:, 0] >= low - 1e-9) & (local[:, 0] <= high + 1e-9)]]
            for cut in (low, high):
                delta = b[:, 0] - a[:, 0]
                mask = (abs(delta) > 1e-12) & ((a[:, 0] - cut) * (b[:, 0] - cut) < 0)
                t = (cut - a[mask, 0]) / delta[mask]
                pieces.append(a[mask] + t[:, None] * (b[mask] - a[mask]))
            segment = np.concatenate(pieces)
            center = segment[:, :2].mean(0)
            support = ((segment[:, :2] - center) @ normals.T).max(0) + 1e-7
            poly = HalfspaceIntersection(np.column_stack((normals, -support)), np.zeros(2)).intersections + center
            vertices = np.concatenate([np.column_stack((poly, np.full(len(poly), z)))
                                       for z in (lo[2] - 1e-7, hi[2] + 1e-7)])
            self.add(body, f"{label}_{i}", "mesh", [component], points=vertices @ basis.T)

    def build_chassis(self):
        g = self.geo
        for body in ("base_link", "body_front"):
            top = g.one(body, "顶板")
            self.box(body, "top_plate", [top])
            self.box(body, "motor_plate", g.select(body, "电机固定板"))
            sides = g.select(body, "Side Board", "折叠轴主侧板")
            for i, c in enumerate(sides):
                # Finer strips preserve the concave folding clearance. Two
                # large convex pieces filled it and falsely blocked folding.
                self.plate(body, f"fold_side_{i}", c, np.linspace(0, 1, 11))
            # The two leg swing motors now belong to their hip groups. Keep
            # the remaining fold motor's original collision name (drive_2).
            for i, c in enumerate(g.select(body, "COT-脉塔RH"), start=2):
                self.cylinder(body, f"drive_{i}", [c])
            self.cylinder(body, "fold_coupler", g.select(body, "Axle Fixture"), axis=[1, 0, 0])
            # The controller PCB and its insulation form one housing envelope.
            pcb = [c for c in g.select(body) if c["component"].startswith("COT-云台主控板")]
            self.box(body, "controller", pcb)
            if body == "body_front":
                self.restore_battery_collision()
            for i, c in enumerate(g.select(body, "Edge Fixture", "Bottom Connection Rib")):
                self.box(body, f"brace_{i}", [c])
        body = "body_middle"
        for i, c in enumerate(g.select(body, "中段侧板", "Midle Board")):
            self.plate(body, f"fold_side_{i}", c, (0, .5, 1))
        for i, c in enumerate(g.select(body, "Middle Connection", "Edge Fixture")):
            self.box(body, f"cross_plate_{i}", [c])
        self.cylinder(body, "fold_motor", g.select(body, "COT-脉塔RH"))
        pcb = [c for c in g.select(body) if c["component"].startswith("COT-云台主控板")]
        self.box(body, "controller", pcb)
        # Keep the computer housing, left antenna and right antenna separate.
        # Hundreds of PCB components are enclosed, not separate contact pairs.
        computer = [c for c in g.select(body) if c["component"].startswith("P3766")]
        left = [c for c in computer if "P3526_WIFI_ANT_LEFT" in c["component"]]
        right = [c for c in computer if "P3526_WIFI_ANT_MODULE" in c["component"]]
        rest = [c for c in computer if c not in left and c not in right]
        self.box(body, "computer", rest, basis=np.eye(3))
        for label, components in (("antenna_left", left), ("antenna_right", right)):
            self.hull(body, label, components)

    def restore_battery_collision(self):
        # Preserve the user's original collision envelope exactly. Only its
        # owning fixed body changes; the mesh coordinates are not refitted.
        backup = HERE.parent / "output/mass_correction_20261114/before"
        root = ET.parse(backup / "p2_rl.xml").getroot()
        original = root.find('.//geom[@name="body_front_collision_battery"]')
        geom = ET.fromstring(ET.tostring(original))
        geom.set("pos", numbers(vector(geom, "pos") - vector(self.bodies["battery"], "pos")))
        self.bodies["battery"].append(geom)
        asset = root.find(f'asset/mesh[@name="{geom.get("mesh")}"]')
        self.asset.append(ET.fromstring(ET.tostring(asset)))
        old_manifest = json.loads((HERE.parent / "output/mass_correction_20261114/before/rl_collision_manifest.json").read_text(encoding="utf-8"))
        record = next(r for r in old_manifest["collision_geoms"] if r["geom"] == geom.get("name"))
        assert hashlib.sha256((MESHES / asset.get("file")).read_bytes()).hexdigest() == record["mesh_sha256"]
        record["body"] = "battery"
        self.records.append(record)
        self.assigned.update(record["source_components"])

    def build_legs(self):
        g = self.geo
        for leg in LEGS:
            hip, upper, lower, wheel = (leg + "_" + s for s in ("hip", "upper_leg", "lower_leg", "wheel"))
            parts = {part: [c for c in g.select(hip) if c["motor_group_part"] == part]
                     for part in ("swing", "thigh", "knee")}
            # One 2kg rigid body, three existing motor envelopes. A single
            # large cylinder would incorrectly fill the space between motors.
            axis = vector(g.bodies[upper].find("joint"), "axis")
            self.cylinder(hip, "swing_drive", parts["swing"])
            self.cylinder(hip, "", parts["thigh"], axis=axis)
            self.cylinder(hip, "knee_drive", parts["knee"], axis=axis)
            self.plate(upper, "frame", g.one(upper, "大腿主支板"))
            for part in ("knee_crank", "pushrod"):
                body = leg + "_" + part
                if part == "knee_crank":
                    self.plate(body, "", g.select(body)[0])
                else:
                    self.plate(body, "", g.one(body, "J2连杆."))
            axis = vector(g.bodies[wheel].find("joint"), "axis")
            along = vector(g.bodies[wheel], "pos")
            along -= (along @ axis) * axis
            along /= np.linalg.norm(along)
            basis = np.column_stack((along, np.cross(axis, along), axis))
            self.plate(lower, "shank", g.one(lower, "小腿主支板"), (0, .4, .75, 1), basis=basis)
            drive = [c for c in g.select(lower) if "SP-轮毂" in c["component"]]
            self.cylinder(lower, "wheel_drive", drive, axis=axis)
            mounts = g.select(lower, "静端垫块")
            if mounts:
                self.box(lower, "arm_mount", mounts)
            # Auxiliary omni-wheel on the shank is an external contact surface.
            auxiliary = leg + "_aux_wheel"
            axle = g.bodies[auxiliary].find("joint")
            self.cylinder(auxiliary, "", g.select(auxiliary), axis=vector(axle, "axis"),
                          anchor=vector(axle, "pos"))
            tire = g.one(wheel, "120mm包胶轮")
            anchor = vector(g.bodies[wheel].find("joint"), "pos")
            self.cylinder(wheel, "", [tire], axis=axis, anchor=anchor)
            self.cylinder(wheel, "hub", [c for c in g.select(wheel) if c is not tire], axis=axis, anchor=anchor)

    def build_arms(self):
        g = self.geo
        for prefix in ("", "left_"):
            arm, wrist, hand = (prefix + s for s in ("arm_link", "wrist_link", "hand_link"))
            for i, c in enumerate(g.select(arm, "COT-DM4340P", "DM-J4310")):
                self.cylinder(arm, f"motor_{i}", [c])
            for i, c in enumerate(g.select(arm, "link5_1.", "link5_12.", "link5_4_v2", "link5_8.")):
                self.plate(arm, f"side_{i}", c)
            motor = g.select(wrist, "4310p.", "link1_")
            self.cylinder(wrist, "motor", motor)
            cs = [c for c in g.select(wrist) if c not in motor]
            # Partition using P2's actual joint axis, not component order or
            # P1 mirror labels: the latter would bridge the wrist's open gap.
            axis = vector(g.bodies[wrist].find("joint"), "axis")
            for i, sign in enumerate((-1, 1)):
                side = [c for c in cs if np.sign(np.mean(g.points(c) @ axis)) == sign]
                assert side
                assert all(np.min(sign * (g.points(c) @ axis)) > .02 for c in side)
                self.hull(wrist, f"side_{i}", side)
            self.cylinder(hand, "motor", g.select(hand, "4310p."))
            palm = [c for c in g.select(hand) if "二段二指夹爪" not in c["component"] and "4310p." not in c["component"]]
            self.hull(hand, "palm", palm)
            for finger in (1, 2):
                cs = [c for c in g.select(hand) if f"二段二指夹爪.REF0.10.09-{finger}/" in c["component"]]
                for segment, patterns in enumerate((("finger1_1", "finger6."), ("finger2_1", "finger5."), ("finger3_1", "finger7."))):
                    self.hull(hand, f"finger_{finger}_segment_{segment}", [c for c in cs if any(s in c["component"] for s in patterns)])
                for i, c in enumerate([c for c in cs if "finger4_1" in c["component"]]):
                    self.plate(hand, f"finger_{finger}_support_{i}", c)

    def chassis_contacts(self):
        # All three chassis segments share bit 2, and adjacent segments are
        # parent/child bodies. Explicit pairs bypass both filters, without
        # enabling unwanted contacts inside the leg and arm mechanisms.
        groups = {body: [r["geom"] for r in self.records if r["body"] == body]
                  for body in ("base_link", "body_middle", "body_front")}
        groups["body_front"] += [r["geom"] for r in self.records if r["body"] == "battery"]
        contact = ET.SubElement(self.root, "contact")
        slide, spin, roll = self.friction.split()
        # Explicit pairs have their own friction; they do not inherit geoms'.
        friction = " ".join((slide, slide, spin, roll, roll))
        excluded = []
        for first, second in itertools.combinations(groups.values(), 2):
            for a, b in itertools.product(first, second):
                if any((a == shaft and b.startswith(housing)) or
                       (b == shaft and a.startswith(housing))
                       for shaft, housing in CHASSIS_MATING_PAIRS):
                    excluded.append([a, b])
                    continue
                ET.SubElement(contact, "pair", geom1=a, geom2=b, condim="3", friction=friction)
        return dict(pair_count=len(contact), assembly_envelope_exceptions=excluded)

    def finish(self):
        chassis_contacts = self.chassis_contacts()
        custom = self.root.find("custom")
        custom.find("text[@name='visual_policy']").set("data",
            "All P2 CAD visual component instances and original indexed MSH assets retained. "
            "RL collisions use CAD-fitted primitives and low-vertex convex envelopes in meshes/collision_rl. "
            "Explicit mass, inertia, body and joint parameters unchanged.")
        policy = ("P2 CAD-fitted primitive and <=48-vertex convex collision envelopes. "
                  "Ground bit 1; body 2, right_front 4, left_front 8, right_rear 16, left_rear 32, right_arm 64, left_arm 128. "
                  "Different limbs and terrain collide; same-limb pairs and normal MuJoCo parent pairs are filtered. "
                  "Explicit pairs enable contacts between all three chassis segments, including the front battery; "
                  "only documented assembly-envelope overlaps are exempt. "
                  "Keep XML masks when importing into RL. Visuals and all dynamics are copied from the P2 source. "
                  "Joint limits and reset pose are NOT copied from P1; P2 CAD zero is not a balanced reset pose.")
        ET.SubElement(custom, "text", name="rl_collision_policy", data=policy)
        ET.SubElement(custom, "text", name="rl_source_sha256", data=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        self.root.insert(1, ET.Comment("RL collision variant; regenerate with xml_model/scripts/build_rl.py. See docs/README_RL.txt for contact masks and validation."))
        ET.indent(self.root, space="  ")
        ET.ElementTree(self.root).write(DEST, encoding="utf-8", xml_declaration=True)
        # Unassigned parts are bearings, fasteners, wires and small adapters;
        # record them explicitly instead of implying full fine-part contact.
        omitted = [dict(component=c["component"], body=c["visual_body"])
                   for c in self.geo.visible if c["component"] not in self.assigned]
        manifest = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                        model_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),
                        collision_count=len(self.records), type_counts=dict(Counter(r["type"] for r in self.records)),
                        collision_geoms=self.records, chassis_contacts=chassis_contacts,
                        small_parts_without_separate_envelope=omitted)
        (DATA / "rl_collision_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Built {DEST.name}: {len(self.records)} collision geoms {manifest['type_counts']}")


def main():
    builder = Builder()
    builder.build_chassis()
    builder.build_legs()
    builder.build_arms()
    builder.finish()


if __name__ == "__main__":
    main()
