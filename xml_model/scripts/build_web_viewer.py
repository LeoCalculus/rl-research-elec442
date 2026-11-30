"""Export both complete and RL models for viewer.robotsfan.com.

Run with the mujoco_base environment: python xml_model/scripts/build_web_viewer.py
Only the copy in output/ is changed; the simulation model remains untouched.
"""
from pathlib import Path
import hashlib
import json
import shutil
import struct
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parents[1]
OUTPUT = HERE.parent / "output" / "web_viewer_20261109"


def msh_to_stl(source, destination):
    """Copy the original triangles; do not simplify, recenter or rescale them."""
    raw = source.read_bytes()
    nv, nn, nt, nf = struct.unpack_from("<4i", raw)
    face_offset = 16 + 4 * (3 * nv + 3 * nn + 2 * nt)
    if min(nv, nn, nt, nf) < 0 or face_offset + 12 * nf != len(raw):
        raise ValueError(f"Invalid MSH layout: {source}")
    vertices = np.frombuffer(raw, dtype="<f4", count=3 * nv, offset=16).reshape(-1, 3)
    faces = np.frombuffer(raw, dtype="<i4", count=3 * nf, offset=face_offset).reshape(-1, 3)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.where(lengths > 0, lengths, 1)[:, None]
    records = np.zeros(nf, dtype=[("normal", "<f4", (3,)),
                                 ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    records["normal"], records["vertices"] = normals, triangles
    with destination.open("wb") as stream:
        stream.write(b"P2 visual mesh; original MSH triangles".ljust(80, b"\0"))
        stream.write(struct.pack("<I", nf))
        stream.write(records.tobytes())
    return nf


def build(source_xml, package):
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(source_xml, parser=parser)
    root = tree.getroot()
    # Robot Viewer overwrites all visual opacities with 0.5 when COM/axes are
    # enabled. Alpha=0 therefore cannot hide CAD alternatives reliably there.
    # Omit these massless, non-colliding reference geoms from the web copy.
    hidden = 0
    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("group") == "5":
                parent.remove(geom)
                hidden += 1
    used_meshes = {g.get("mesh") for g in root.findall(".//geom")}
    for mesh in list(root.find("asset").findall("mesh")):
        if mesh.get("name") not in used_meshes:
            root.find("asset").remove(mesh)
    meshdir = root.find("compiler").get("meshdir", "")
    package.mkdir(parents=True, exist_ok=True)
    converted, copied, triangles = 0, 0, 0
    assets = []
    for mesh in root.findall("asset/mesh"):
        relative = Path(mesh.get("file"))
        source = source_xml.parent / meshdir / relative
        output_file = relative.with_suffix(".stl") if relative.suffix == ".msh" else relative
        destination = package / meshdir / output_file
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative.suffix == ".msh":
            triangles += msh_to_stl(source, destination)
            mesh.set("file", output_file.as_posix())
            converted += 1
        else:
            shutil.copyfile(source, destination)
            copied += 1
        assets.append(destination)

    # Plane x/y sizes only set the drawn extent in MuJoCo. Zero marks the plane
    # infinite for this website, excluding its 20 m square from camera fitting.
    ground = root.find("worldbody/geom[@name='ground']")
    if ground is not None and ground.get("type") == "plane":
        ground.set("size", "0 0 " + ground.get("size").split()[2])

    xml = package / source_xml.name
    tree.write(xml, encoding="utf-8", xml_declaration=True)
    masses = {b.get("name"): float(b.find("inertial").get("mass"))
              for b in root.findall(".//body")}
    total_mass = sum(masses.values())
    readme = package / "README.txt"
    readme.write_text(f"""P2 网页查看包

1. 解压 {package.name}.zip，保留 {package.name}/ 内的目录结构。
2. 打开 https://viewer.robotsfan.com/。
3. 点击“加载文件夹 / Load Folder”，选择解压后的 {package.name} 文件夹。
   也可以把整个文件夹拖入网页；不要只拖 XML，也不要直接拖 ZIP。
4. 在文件树中选择 {source_xml.name}，打开“可视几何 / Visual”，关闭“碰撞几何 / Collision”。
   要检查碰撞体时，可单独开启 Collision。

XML 必须和 meshes/ 一起交付。源模型的 .msh 网格不能由此网站的外观加载器读取，
本包将其转换为 STL；三角形坐标、尺寸、装配位置和可见零件颜色不变。
网页切换 COM/坐标轴时会把外观透明度统一设为 0.5，使 alpha=0 的参考件重新出现。
本网页副本已移除 {hidden} 个隐藏参考 geom，包括备用电池和重复电机；保留所有真实可见零件。
原始参考几何仍保存在仿真 XML 和原 CAD 中。反复切换 COM/惯量不会恢复这些备用件。
地面使用无限显示模式，避免网页按 20 米地面自动缩放，让机器人缩成一个点；
这只改变地面的绘制范围，MuJoCo 的地面碰撞本来就是无限平面。
模型保留原 CAD 装配零位、全部碰撞体、惯量、关节、执行器、抱闸和四连杆约束。
四条腿的小全向轮各新增一个无电机驱动的 aux_wheel_spin 被动转轴，可自由整周旋转。
轮子的原有质量从对应 lower_leg 中拆出，整条腿总质量不变；没有新增电机或额外配重。
网页中的关节数值是 P2 XML 原生角度；这里不运行 find_angle.py 的 PD 和角度换算。
RL 包保留三段机身的显式碰撞配对。网页直接拖动关节只是设定姿态，
不会像 MuJoCo 的动力学仿真一样受到接触反力阻挡。

重新生成（仓库根目录，mujoco_base 环境）：
  python xml_model/scripts/build_web_viewer.py
""", encoding="utf-8")
    mass_policy = root.find("custom/text[@name='mass_policy']").get("data")
    with readme.open("a", encoding="utf-8") as stream:
        stream.write(f"\n当前模型总质量：{total_mass:.9f} kg。\n"
                     f"body_middle：{masses['body_middle']:.9f} kg。\n"
                     f"base_link 本体：{masses['base_link']:.9f} kg。\n"
                     f"body_front 本体：{masses['body_front']:.9f} kg。\n"
                     f"battery：{masses['battery']:.9f} kg（整套三块电池，body_front 的固定子 link）。\n"
                     "每条腿的三台 DM6248P 电机及配套转接件统一属于对应 hip，整组共 2 kg，四组共 8 kg。\n"
                     "点击任意一台腿部电机，都应显示对应 hip；base_link/body_front/upper_leg 不再含这些电机。\n"
                     "外观和碰撞一同归组；upper_leg 的质量、质心和惯量保持原值，没有额外叠加电机质量。\n"
                     "小腿本体和辅助轮分别计重；两者合起来的质量、CAD 零位质心和惯量保持原值。\n"
                     "其他 link 的质量、质心、惯量不变；36 个 hinge，24 路电机，nq=43、nv=42。\n")
    manifest = package / "export_manifest.json"
    manifest.write_text(json.dumps({
        "source": "xml_model/" + source_xml.name,
        "source_sha256": hashlib.sha256(source_xml.read_bytes()).hexdigest(),
        "total_mass_kg": total_mass,
        "body_mass_kg": masses,
        "mass_policy": mass_policy,
        "visual_meshes_converted": converted,
        "collision_meshes_copied": copied,
        "visual_mesh_triangles": triangles,
        "visible_visual_geoms": sum(g.get("group") == "2" for g in root.findall(".//geom")),
        "hidden_reference_geoms_removed": hidden,
        "geometry_changes": "Hidden reference geoms omitted; visible triangles and assembly transforms unchanged",
        "display_changes": "MSH to STL; group-5 geoms absent so COM cannot reveal them; infinite plane display",
        "simulation_parameter_changes": "none",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    archive = OUTPUT / (package.name + ".zip")
    # Include exactly the files referenced by this export, excluding stale extras.
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
        for file in [xml, readme, manifest, *dict.fromkeys(assets)]:
            zipped.write(file, file.relative_to(OUTPUT).as_posix())
    print(f"Exported {converted} visual meshes and {copied} collision meshes.")
    print(f"Package: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build(HERE / "p2_complete_reconfigurable.xml", OUTPUT / "p2_web_viewer")
    build(HERE / "p2_rl.xml", OUTPUT / "p2_rl_web_viewer")
