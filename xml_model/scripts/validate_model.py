"""Audit the published MJCF against native CAD exports and the full-mesh backup.

Run from any directory with the project's MuJoCo Python environment. The CAD
exports and optimization baseline under output/ must be retained. This script
reads the model/source data and refreshes the compatibility and summary reports.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
DATA = HERE / 'data'
DOCS = HERE / 'docs'
NATIVE = ROOT / 'output/complete_model_20261109'
BASELINE = ROOT / 'output/mesh_optimization_20261109/baseline'
XML = HERE / 'p2_complete_reconfigurable.xml'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, atol=1e-10):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def transform(component):
    values = np.asarray(component['total_transform'], dtype=float)
    rotation = values[:9].reshape(3, 3).T
    close(rotation.T @ rotation, np.eye(3))
    close(values[12], 1)
    return rotation, values[9:12]


def tensor(properties):
    # SolidWorks stores positive products of inertia off the diagonal.
    raw = np.asarray(properties['inertia_com_matrix_kg_m2']).reshape(3, 3)
    physical = 2 * np.diag(np.diag(raw)) - raw
    np.testing.assert_allclose(np.linalg.eigvalsh(physical),
                               sorted(properties['principal_moments_kg_m2']),
                               rtol=1e-6, atol=1e-12)
    return physical


def aggregate(items):
    mass = sum(m for m, _, _ in items)
    com = sum(m * c for m, c, _ in items) / mass
    inertia = sum(i + m * (np.dot(c - com, c - com) * np.eye(3)
                           - np.outer(c - com, c - com)) for m, c, i in items)
    return mass, com, inertia


def signature(node):
    return (node.tag, sorted(node.attrib.items()), (node.text or '').strip(),
            [signature(child) for child in node])


def main():
    report = {'xml_sha256': digest(XML), 'mujoco_version': mujoco.__version__}
    hashes = {p.replace('\\', '/'): h for p, h in read(NATIVE / 'source_hashes.json').items()}
    hashes = {p.replace('complete_design_model_raw', 'raw_model'): h
              for p, h in hashes.items() if not Path(p).name.startswith('~$')}
    changed = [p for p, h in hashes.items() if digest(ROOT / p) != h]
    assert not changed, changed
    current_cad = {p.relative_to(ROOT).as_posix() for p in
                   (ROOT / 'raw_model/Body Design 11.03.2026').rglob('*')
                   if p.is_file() and not p.name.startswith('~$')}
    hashed_cad = {Path(p).as_posix() for p in hashes
                  if Path(p).parts[0] == 'raw_model'}
    assert current_cad == hashed_cad, current_cad ^ hashed_cad
    report['source_integrity'] = {'cad_files_checked': len(current_cad),
                                  'total_source_files_checked': len(hashes),
                                  'changed_files': changed,
                                  'method': 'Current CAD SHA-256 vs read-only native export snapshot'}
    print('PASS source CAD hashes', flush=True)

    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    old = mujoco.MjModel.from_xml_path(str(BASELINE / XML.name))
    old_data = mujoco.MjData(old)
    mujoco.mj_forward(old, old_data)
    tree = ET.parse(XML).getroot()
    before = ET.parse(BASELINE / XML.name).getroot()
    for tag in ('compiler', 'option', 'size', 'equality', 'actuator', 'default'):
        a, b = tree.find(tag), before.find(tag)
        assert (a is None and b is None) or signature(a) == signature(b), tag
    old_bodies = before.findall('.//worldbody//body')
    new_bodies = tree.findall('.//worldbody//body')
    old_geoms = {g.get('name'): g for g in before.findall('.//worldbody//geom')}
    new_geoms = {g.get('name'): g for g in tree.findall('.//worldbody//geom')}
    old_collisions = {n for n, g in old_geoms.items() if g.get('group') == '3'}
    new_collisions = {n for n, g in new_geoms.items() if g.get('group') == '3'}
    assert new_collisions == old_collisions
    old_owners = {g.get('name'): b.get('name') for b in old_bodies for g in b.findall('geom')}
    new_owners = {g.get('name'): b.get('name') for b in new_bodies for g in b.findall('geom')}
    for name in old_collisions:
        assert {k: v for k, v in old_geoms[name].attrib.items() if k not in ('mesh', 'pos')} == {
            k: v for k, v in new_geoms[name].attrib.items() if k not in ('mesh', 'pos')}
        old_id, new_id = old.body(old_owners[name]).id, model.body(new_owners[name]).id
        close(old_data.xpos[old_id] + old_data.xmat[old_id].reshape(3, 3) @ np.fromstring(old_geoms[name].get('pos'), sep=' '),
              data.xpos[new_id] + data.xmat[new_id].reshape(3, 3) @ np.fromstring(new_geoms[name].get('pos'), sep=' '))
    assert len(new_bodies) == 38 and len(old_bodies) == 33
    legs = ('right_front', 'left_front', 'right_rear', 'left_rear')
    passive_parents = {leg + '_aux_wheel': leg + '_lower_leg' for leg in legs}
    new_by_name = {b.get('name'): b for b in new_bodies}
    for b in old_bodies:
        a = new_by_name[b.get('name')]
        assert a.attrib == b.attrib
        split = b.get('name') in passive_parents.values()
        if not split:
            assert a.find('inertial').get('pos') == b.find('inertial').get('pos')
            np.testing.assert_array_equal(model.body(a.get('name')).ipos, old.body(b.get('name')).ipos)
        for tag in ('joint', 'freejoint'):
            assert [signature(x) for x in a.findall(tag)] == [signature(x) for x in b.findall(tag)]
        corrected = a.get('name') in ('base_link', 'body_middle', 'body_front') or split
        if not corrected:
            assert signature(a.find('inertial')) == signature(b.find('inertial'))
    fields = np.load(BASELINE.parent / 'physical_baseline.npz').files
    fields = [f for f in fields if not f.startswith('body_') and f not in ('jnt_bodyid', 'jnt_qposadr', 'jnt_dofadr')]
    joint_map = np.array([model.joint(old.joint(j).name).id for j in range(old.njnt)])
    qpos_map = np.concatenate([np.arange(model.jnt_qposadr[j], model.jnt_qposadr[j] + (7 if i == 0 else 1))
                               for i, j in enumerate(joint_map)])
    dof_map = np.concatenate([np.arange(model.jnt_dofadr[j], model.jnt_dofadr[j] + (6 if i == 0 else 1))
                              for i, j in enumerate(joint_map)])
    for field in fields:
        actual, expected = getattr(model, field), getattr(old, field).copy()
        if field.startswith('jnt_'):
            actual = actual[joint_map]
        elif field.startswith('dof_'):
            actual = actual[dof_map]
        elif field == 'qpos0':
            actual = actual[qpos_map]
        elif field in ('eq_obj1id', 'eq_obj2id'):
            expected[expected >= 0] = joint_map[expected[expected >= 0]]
        elif field == 'actuator_trnid':
            expected[:, 0] = joint_map[expected[:, 0]]
        np.testing.assert_array_equal(actual, expected, err_msg=field)
    assert tree.find('compiler').get('inertiafromgeom') == 'false'
    report['optimization_preservation'] = {'compiled_arrays_checked_by_original_joint_name': fields,
        'body_joint_xml_exact': True, 'options_constraints_actuators_xml_exact': True,
        'unchanged_original_link_coms': 29, 'unchanged_original_inertials': 26,
        'fixed_children_added': 1, 'passive_wheel_children_added': 4}
    fixed_parents = {'battery': 'body_front'}
    assert set(new_by_name) - {b.get('name') for b in old_bodies} == set(fixed_parents) | set(passive_parents)
    for child, parent in fixed_parents.items():
        cid, pid = model.body(child).id, model.body(parent).id
        assert model.body_parentid[cid] == pid
        assert model.body_weldid[cid] == model.body_weldid[pid]
        assert not new_by_name[child].findall('joint') and not new_by_name[child].findall('freejoint')
    for child, parent in passive_parents.items():
        cid, pid = model.body(child).id, model.body(parent).id
        assert model.body_parentid[cid] == pid and model.body_weldid[cid] != model.body_weldid[pid]
        (node,) = new_by_name[child].findall('joint')
        joint = model.joint(node.get('name')).id
        assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE and not model.jnt_limited[joint]
        assert joint not in model.actuator_trnid[:, 0] and joint not in model.eq_obj1id and joint not in model.eq_obj2id
        assert model.dof_damping[model.jnt_dofadr[joint]] == model.dof_frictionloss[model.jnt_dofadr[joint]] == 0
    print('PASS retained inertials, joint settings, and four unactuated wheel hinges', flush=True)

    native = read(NATIVE / 'native/native_components.json')
    all_components = {c['name']: c for c in native['components']}
    leaves = {n: c for n, c in all_components.items()
              if not c['suppressed'] and c.get('document_type') == 1}
    rows = read(DATA / 'component_manifest.json')['components']
    baseline_rows = {r['component']: r for r in read(BASELINE / 'component_manifest.json')['components']}
    original_inertials = read(BASELINE / 'inertial_sources.json')['adopted_body_inertials']
    assert len(rows) == len(leaves) == len({r['component'] for r in rows}) == 1353
    assert set(leaves) == {r['component'] for r in rows}
    fallback = {r['name']: r['legacy_mass']
                for r in read(NATIVE / 'native/mass_fallback.json')['components']}
    edge = read(NATIVE / 'native/edge_fixture_70mm_mass.json')
    sources = read(DATA / 'inertial_sources.json')
    joint_sources = read(DATA / 'joint_sources.json')
    native_meshes = {r['name']: r for r in read(NATIVE / 'native_meshes/index.json')['components']
                     if r.get('status') == 'exported'}
    cad_rotation = data.xmat[model.body('base_link').id].reshape(3, 3)
    cad_offset = data.xpos[model.body('base_link').id].copy()
    close(cad_rotation, [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    mass_items, raw_groups, adopted_groups = {}, defaultdict(list), defaultdict(list)
    chassis_targets = {'base_link': 2.0, 'body_front': 2.0, 'body_middle': 3.5, 'battery': 2.0}
    chassis_raw = {b: sum(r['native_mass_kg'] for r in rows
                         if not r['hidden_effective'] and r['mass_body'] == b) for b in chassis_targets}
    motor_counts = defaultdict(int)
    motor_masses = defaultdict(float)
    hidden_count, zero_mass = 0, []
    bbox_errors = []

    def hidden(name):
        component = all_components[name]
        return bool(component['hidden'] or (component['parent'] and hidden(component['parent'])))

    for row in rows:
        name = row['component']
        component = leaves[name]
        is_hidden = hidden(name)
        assert is_hidden == row['hidden_effective']
        assert component['configuration'] == row['configuration']
        assert component['path'] == row['source_file']
        properties = edge if name.startswith('Edge Fixture-') else component.get('mass_part_frame', {})
        if properties.get('mass_kg', 0) <= 0:
            properties = fallback[name]
        mass = properties['mass_kg']
        close(mass, row['native_mass_kg'])
        rotation, position = transform(component)
        if mass:
            item = (mass, rotation @ properties['com_m'] + position,
                    rotation @ tensor(properties) @ rotation.T)
        else:
            zero_mass.append(name)
            item = (0., np.zeros(3), np.zeros((3, 3)))
        mass_items[name] = item
        if is_hidden:
            hidden_count += 1
            assert row['mass_body'] is None and row['adopted_component_mass_kg'] == 0
            assert row['mass_scale'] == 0 and not row['collision_geoms']
        else:
            if name.startswith('Battery Package-1/'):
                assert row['mass_body'] == row['visual_body'] == 'battery'
            elif '小全向轮' in name:
                expected_owner = baseline_rows[name]['visual_body'].removesuffix('_lower_leg') + '_aux_wheel'
                assert row['mass_body'] == row['visual_body'] == expected_owner
            else:
                assert row['mass_body'] == baseline_rows[name]['mass_body']
                expected_owner = (row['mass_body'] if row['mass_body'].endswith('_hip')
                                  else baseline_rows[name]['visual_body'])
                assert row['visual_body'] == expected_owner
            if row['mass_body'] in chassis_targets:
                expected_mass = mass * chassis_targets[row['mass_body']] / chassis_raw[row['mass_body']]
            else:
                expected_mass = baseline_rows[name]['adopted_component_mass_kg']
            if 'DM6248P' in name:
                assert row['visual_body'] == row['mass_body']
                assert row['visual_body'].endswith('_hip')
                motor_counts[row['mass_body']] += 1
                motor_masses[row['mass_body']] += expected_mass
            scale = expected_mass / mass if mass else baseline_rows[name]['mass_scale']
            close(row['mass_scale'], scale)
            close(row['adopted_component_mass_kg'], expected_mass)
            raw_groups[row['mass_body']].append(item)
            adopted_groups[row['mass_body']].append((expected_mass, item[1], item[2] * scale))
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for geom_name in row['visual_geoms']:
            g = model.geom(geom_name).id
            assert model.body(model.geom_bodyid[g]).name == row['visual_body']
            assert model.geom_group[g] == (5 if is_hidden else 2)
            assert model.geom_contype[g] == model.geom_conaffinity[g] == 0
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = (model.mesh_vert[start:start + count].astype(float)
                        @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
            low = np.minimum(low, vertices.min(axis=0))
            high = np.maximum(high, vertices.max(axis=0))
        bounds = native_meshes[name]['bbox_if_component_local_in_root_m']
        expected = np.array([bounds[0], -bounds[5], bounds[1], bounds[3], -bounds[2], bounds[4]])
        expected += np.tile(cad_offset, 2)
        error = float(np.max(abs(np.concatenate((low, high)) - expected)))
        assert error < 8.1e-5, (name, error)
        bbox_errors.append(error)
        for geom_name in row['collision_geoms']:
            g, b = model.geom(geom_name).id, old.geom(geom_name).id
            assert model.geom_contype[g] == 2 and model.geom_conaffinity[g] == 1
            for field in ('geom_friction', 'geom_condim', 'geom_solref',
                          'geom_solimp', 'geom_margin', 'geom_gap'):
                np.testing.assert_array_equal(getattr(model, field)[g], getattr(old, field)[b])
    assert hidden_count == 40
    expected_motor_counts = {leg + '_hip': 3 for leg in ('right_front', 'left_front', 'right_rear', 'left_rear')}
    assert dict(motor_counts) == expected_motor_counts
    motor_groups = {}
    for body in expected_motor_counts:
        members = [r for r in rows if not r['hidden_effective'] and r['mass_body'] == body]
        assert all(r['visual_body'] == body for r in members)
        assert {r['motor_group_part'] for r in members} == {'swing', 'thigh', 'knee'}
        close(sum(r['adopted_component_mass_kg'] for r in members), 2.0)
        motor_groups[body] = {'motor_count': motor_counts[body], 'total_mass_kg': 2.0,
                              'visual_collision_mass_ownership_matches': True}
    report['motor_groups'] = motor_groups
    assert set(zero_mass) == set(sources['zero_mass_source_parts'])
    raw = {name: aggregate(items) for name, items in raw_groups.items()}
    body_results = []
    for name, (mass, com, inertia) in raw.items():
        bid = model.body(name).id
        raw_source = sources['raw_body_inertials'][name]
        for actual, key in ((mass, 'mass_kg'), (com, 'com_cad_m'), (inertia, 'inertia_cad_kg_m2')):
            close(actual, raw_source[key])
        expected_mass, com, expected_inertia = aggregate(adopted_groups[name])
        natural_com = com.copy()
        if name in original_inertials and name not in passive_parents.values():
            com = np.asarray(original_inertials[name]['com_cad_m'])
            delta = natural_com - com
            expected_inertia += expected_mass * (delta @ delta * np.eye(3) - np.outer(delta, delta))
        moments = np.linalg.eigvalsh(expected_inertia)
        assert moments[0] > 0 and moments[-1] <= sum(moments[:2]) + 1e-12, name
        com_world = cad_rotation @ com + cad_offset
        inertia_world = cad_rotation @ expected_inertia @ cad_rotation.T
        inertial_rotation = data.ximat[bid].reshape(3, 3)
        compiled_inertia = inertial_rotation @ np.diag(model.body_inertia[bid]) @ inertial_rotation.T
        close(model.body_mass[bid], expected_mass)
        close(data.xipos[bid], com_world)
        # Check the stored full tensor tightly; MuJoCo's principal-axis
        # decomposition introduces a small additional reconstruction error.
        inertial = tree.find(".//body[@name='%s']/inertial" % name)
        close(np.fromstring(inertial.get('fullinertia'), sep=' '),
              expected_inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
        close(compiled_inertia, inertia_world, atol=1e-8)
        adopted = sources['adopted_body_inertials'][name]
        close(adopted['mass_kg'], expected_mass)
        close(adopted['com_cad_m'], com)
        close(adopted['inertia_cad_kg_m2'], expected_inertia)
        motor_mass = motor_masses[name]
        body_results.append({'body': name, 'cad_mass_kg': mass, 'adopted_mass_kg': expected_mass,
                             'leg_motor_mass_kg': motor_mass, 'other_part_mass_kg': expected_mass - motor_mass,
                             'com_policy': ('lower leg residual; combined COM preserved' if name in passive_parents.values()
                                            else 'original link COM restored' if name in original_inertials else 'CAD component COM'),
                             'com_world_m': com_world.tolist(),
                             'max_com_error_m': float(np.max(abs(data.xipos[bid] - com_world))),
                             'max_inertia_error_kg_m2': float(np.max(abs(compiled_inertia - inertia_world)))})
    for body, target in chassis_targets.items():
        close(model.body(body).mass, target)
    for body in expected_motor_counts:
        close(model.body(body).mass, 2.0)
    close(model.body_mass.sum(), sources['adopted_total_mass_kg'])
    for child, parent in passive_parents.items():
        parts = [sources['adopted_body_inertials'][b] for b in (parent, child)]
        combined = aggregate([(p['mass_kg'], np.asarray(p['com_cad_m']), np.asarray(p['inertia_cad_kg_m2'])) for p in parts])
        for actual, key in zip(combined, ('mass_kg', 'com_cad_m', 'inertia_cad_kg_m2')):
            close(actual, original_inertials[parent][key])
    all_mass, all_com, all_inertia = aggregate(list(mass_items.values()))
    root_mass = native['root_mass']
    close(all_mass, root_mass['mass_kg'], atol=2e-6)
    # The root and leaf exports differ very slightly due to native rounding.
    close(all_com, root_mass['com_m'], atol=2e-7)
    close(all_inertia, tensor(root_mass), atol=2e-6)
    close(sum(r['adopted_component_mass_kg'] for r in rows), model.body_mass.sum())
    report['mass'] = {'policy': sources['policy'], 'raw_visible_kg': sum(v[0] for v in raw.values()),
        'raw_all_leaves_kg': all_mass, 'solidworks_root_kg': root_mass['mass_kg'],
        'root_minus_leaves_kg': root_mass['mass_kg'] - all_mass,
        'adopted_total_kg': float(model.body_mass.sum()), 'zero_mass_source_parts': zero_mass,
        'bodies': body_results}
    report['geometry'] = {'instances': len(rows), 'visible': len(rows) - hidden_count,
        'hidden': hidden_count, 'max_compiled_bbox_error_m': max(bbox_errors),
        'collision_geoms_with_unchanged_placement_and_contact_settings': len(new_collisions),
        'bbox_check_is_not_a_full_surface_error_bound': True}
    print('PASS 38 bodies; split wheel mass/COM/inertia conserved; 1353 CAD instances', flush=True)

    docs = {Path(doc['path'].replace('\\', '/')).name: doc
            for doc in read(NATIVE / 'native/native_mates.json')['assembly_documents']}
    joint_results = []
    for name, source in joint_sources['joints'].items():
        joint = model.joint(name).id
        child = model.jnt_bodyid[joint]
        assert model.body(child).name == source['child']
        assert model.body(model.body_parentid[child]).name == source['parent']
        point, axis = np.asarray(source['point_cad_m']), np.asarray(source['axis_cad'])
        close(data.xanchor[joint], cad_rotation @ point + cad_offset)
        close(data.xaxis[joint], cad_rotation @ axis)
        evidence = source['evidence']
        if 'mate' in evidence:
            mate = next(m for m in docs[evidence['document']]['mates'] if m['name'] == evidence['mate'])
            assert not mate['suppressed'] and mate['type'] == 1
            if evidence.get('component_frame_axis'):
                entity = next(e for e in mate['entities'] if e['index'] == evidence['entity_index'])
                t = np.asarray(entity['component']['transform'])
                er, ep = t[:9].reshape(3, 3).T, t[9:12]
                rotation, position = transform(all_components[evidence['component']])
                lines = [(rotation @ er.T @ (np.asarray(entity['params'][:3]) - ep) + position,
                          rotation @ er.T @ np.asarray(entity['params'][3:6]))]
            else:
                rotation, position = (transform(all_components[evidence['assembly_instance']])
                                      if evidence['assembly_instance'] else (np.eye(3), np.zeros(3)))
                lines = [(rotation @ np.array(e['params'][:3]) + position,
                          rotation @ np.array(e['params'][3:6])) for e in mate['entities']]
        else:
            rotation, position = transform(leaves[evidence['component']])
            cylinder = evidence['cylinder_params_part_m']
            assert cylinder in [c['params'] for c in read(NATIVE / 'native/tire_cylinders.json')]
            lines = [(rotation @ np.array(cylinder[:3]) + position,
                      rotation @ np.array(cylinder[3:6]))]
        line_error = max(float(np.linalg.norm(np.cross(p - point, axis))) for p, _ in lines)
        direction_error = max(float(1 - abs(a @ axis / np.linalg.norm(a))) for _, a in lines)
        assert line_error < 1e-7 and direction_error < 1e-10, (name, line_error, direction_error)
        joint_results.append({'joint': name, 'parent': source['parent'], 'child': source['child'],
                              'native_axis_line_error_m': line_error,
                              'native_axis_direction_error': direction_error,
                              'limited': bool(model.jnt_limited[joint])})
    assert len(joint_results) == 36
    errors = []
    for leg, loop in joint_sources['four_bar_geometry'].items():
        points = {k: np.array(v) for k, v in loop['points_cad_m'].items()}
        close(np.linalg.norm(points['B'] - points['A']), .24)
        close(np.linalg.norm(points['C'] - points['A']), .04)
        for angle in np.linspace(-1.2, 1.2, 9):
            mujoco.mj_resetData(model, data)
            for suffix, value in (('hip_swing', .19), ('thigh_pitch', -.27), ('knee_motor', angle),
                                   ('auto_knee_linkage', angle), ('auto_pushrod_linkage', -angle)):
                data.qpos[model.joint(leg + '_' + suffix).qposadr] = value
            mujoco.mj_forward(model, data)
            push, lower = model.body(leg + '_pushrod').id, model.body(leg + '_lower_leg').id
            a = data.xpos[push] + data.xmat[push].reshape(3, 3) @ (points['D'] - points['C'])
            b = data.xpos[lower] + data.xmat[lower].reshape(3, 3) @ (points['D'] - points['B'])
            errors.append(float(np.linalg.norm(a - b)))
    assert max(errors) < 1e-8
    p1_path = ROOT / 'robot_description/mujoco/p1_reconfigurable.xml'
    if not p1_path.exists():
        p1_path = ROOT / 'output/find_angle_p2_before/p1_archive/robot_description/mujoco/p1_reconfigurable.xml'
    p1 = ET.parse(p1_path).getroot()
    assert [j.get('name') for j in tree.findall('.//worldbody//joint') if not j.get('name').endswith('_aux_wheel_spin')] == [j.get('name') for j in p1.findall('.//worldbody//joint')]
    assert [a.get('name') for a in tree.find('actuator')] == [a.get('name') for a in p1.find('actuator')]
    control = read(DATA / 'control_map.json')
    assert control['xml_sha256'] == digest(XML)
    for name, entry in control['actuators'].items():
        aid, jid = model.actuator(name).id, model.joint(name).id
        assert aid == entry['actuator_id'] and jid == entry['joint_id']
        assert model.jnt_qposadr[jid] == entry['qposadr'] and model.jnt_dofadr[jid] == entry['dofadr']
        close(model.actuator_ctrlrange[aid], entry['ctrlrange'])
        close(model.actuator_forcerange[aid], entry['forcerange'])
        close(model.actuator_user[aid], list(entry['motor'].values()))
        close(model.actuator_gear[aid], [1, 0, 0, 0, 0, 0])
    report['joints'] = {'hinges': len(joint_results), 'free_joints': 1, 'nq': model.nq, 'nv': model.nv,
        'actuators': model.nu, 'equalities': model.neq, 'original_joint_and_actuator_order_preserved': True,
        'new_passive_aux_wheel_hinges': 4,
        'four_bar_poses': len(errors), 'four_bar_max_error_m': max(errors), 'details': joint_results}
    print('PASS CAD joint axes, hierarchy, four-bars and motor mapping', flush=True)

    mujoco.mj_resetData(model, data)
    data.qpos[2] -= .03
    mujoco.mj_forward(model, data)
    ground = model.geom('ground').id
    assert model.geom_contype[ground] == 1 and model.geom_conaffinity[ground] == 2
    initial_contacts = data.ncon
    assert initial_contacts > 0 and all(ground in c.geom for c in data.contact)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    warnings = {str(i): int(w.number) for i, w in enumerate(data.warning) if w.number}
    assert not warnings, warnings
    close(data.time, 1.0)
    report['dynamics'] = {'steps': 1000, 'initial_ground_contacts': initial_contacts, 'warnings': warnings}
    report['limitations'] = [
        'Masses use user-supplied chassis/motor corrections and retained non-motor calibration; no new physical weighing.',
        'CAD verification uses saved native exports whose source CAD hashes are unchanged; SolidWorks was not rerun.',
        'CAD axis lines are checked; motor encoder zero and physical positive direction require hardware calibration.',
        'No measured joint stops, damping, friction, rotor inertia, detailed self-collision, or finger/belt dynamics.',
        'Each 2kg hip assembly contains three motors and their adapters; all corresponding visual/collision geoms now follow the hip.',
        'Auxiliary wheel inertials are split from the original lower-leg inertials; their combined CAD-zero mass, COM and inertia are conserved.',
        'Raw XML torque caps do not enforce rated speeds; viewer PD implements target speed limits.',
        'The dynamics check establishes numerical validity, not balance-control or hardware fidelity.'
    ]
    report['passed'] = True
    (DOCS / 'compatibility_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    summary = dict(model_path='../' + XML.name, xml_sha256=report['xml_sha256'],
                   mujoco_version=mujoco.__version__, nq=model.nq, nv=model.nv, nu=model.nu,
                   physical_bodies=model.nbody - 1, hinge_joints=model.njnt - 1,
                   equality_constraints=model.neq, mesh_assets=model.nmesh, geoms=model.ngeom,
                   mass_kg=float(model.body_mass.sum()),
                   physical_parameters_exactly_unchanged=fields,
                   mass_policy=sources['policy'],
                   four_bar_test_poses=len(errors), four_bar_max_endpoint_error_m=max(errors),
                   dynamics_smoke_steps=1000, dynamics_warnings=warnings,
                   ground_initial_contacts=initial_contacts, passed=True,
                   detailed_audit='compatibility_audit.json',
                   historical_mesh_optimization='optimization_report.json')
    (DOCS / 'validation_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = [
        'P2 质量修正与 CAD 核验', '',
        '当前模型：p2_complete_reconfigurable.xml；完整数值见 compatibility_audit.json。',
        f'XML SHA-256：{report["xml_sha256"]}',
        f'总质量：{model.body_mass.sum():.9f} kg。',
        'base_link 本体=2 kg；body_middle=3.5 kg；body_front 本体=2 kg。',
        'battery=2 kg，作为 body_front 的固定子 link，包含整套三块电池组件。',
        '每个 hip 包含三台电机及配套转接件，整组 2 kg；外观、碰撞和质量归属统一。',
        'base_link、body_front、upper_leg 均不再包含这三台腿部电机的外观或碰撞。',
        '四个辅助轮从小腿拆出已有质量和惯量，各增加一个无驱动、无限位的转轴。',
        '26 个非机身、非小腿原 link 的惯量完全保持备份；隐藏参考不计重。',
        '29 个原 link 的质心位置保持；小腿本体与辅助轮合计的质量、零位质心和惯量不变。',
        '逐零件缩放 CAD 中心惯量，再以平行轴定理合成到指定质心位置。',
        '这些是 CAD 分布估计，未重新实测惯量或补入未知零件质量。', '',
        'body                         非腿电机零件(kg)   腿电机(kg)    合计(kg)',
    ]
    for row in body_results:
        lines.append(f'{row["body"]:28s} {row["other_part_mass_kg"]:14.9f} '
                     f'{row["leg_motor_mass_kg"]:12.9f} {row["adopted_mass_kg"]:12.9f}')
    lines.extend(['',
        '通过：143 个 CAD 文件哈希；1,353 个实例的几何包围盒与质量归属；',
        '38 个 body 的质量、指定质心、完整惯量；36 条关节轴与控制映射；36 组四连杆闭合；',
        '1,000 步地面接触仿真，状态有限，无数值警告。',
        'battery 为固定子 link，四个辅助轮为被动转动子 link；原有关节、约束和执行器参数不变。',
        '网页导出时移除隐藏参考几何，避免 COM 开关重设透明度后恢复备用电池。',
        '复现：python xml_model/scripts/validate_model.py（需要 output/ 中的原始 CAD 导出与备份）。',
    ])
    (DOCS / 'compatibility_audit.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('PASS 1000 dynamics steps; wrote xml_model/docs/compatibility_audit.json', flush=True)


if __name__ == '__main__':
    main()
