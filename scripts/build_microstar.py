"""Build the Microstar robot from the stock body and our head parts.

Reads   robot/stock/                 the body as it comes, left as it is
        robot/microstar/meshes/      head parts, mm, in the head_roll frame
Writes  robot/microstar/mujoco/      robot.xml and the two scenes
        robot/microstar/display/     model for the browser viewer (not in git)
"""

import copy
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROBOTS = Path(__file__).resolve().parents[1] / "src/microstar/robot"
BASE, OUT = ROBOTS / "stock", ROBOTS / "microstar"
BASE_GLB = ROBOTS.parent / "web/display/robot_visual.glb"

PETG = 1240.0  # kg/m3
GRAPHITE, WHITE, BLACK = (0.2, 0.2, 0.21), (0.9, 0.89, 0.86), (0.06, 0.06, 0.065)
ORANGE, GREY = (1.0, 0.42, 0.1), (0.62, 0.62, 0.64)
HEAD = {
    "shell": GRAPHITE, "forehead": WHITE, "chin": WHITE, "side_left": WHITE,
    "side_right": WHITE, "back": WHITE, "visor": BLACK, "eyes": ORANGE,
    "accent_line": ORANGE, "ear_left": GREY, "ear_right": GREY,
    "antenna_long": BLACK, "antenna_short": BLACK, "camera_bracket": BLACK,
}
# Shells our head replaces. The lower head shell and the electronics stay.
REMOVED = {"head_roll": ("p_head_roll_01", "p_head_roll_04", "p_head_roll_05"),
           "mouth": ("p_mouth_01",)}
SENSOR, SENSOR_SHIFT = "p_head_roll_03", np.array([-0.0032, 0.0, -0.0145])
# Antennas are soft and are left out of the contacts.
HULL = ("shell", "forehead", "side_left", "side_right", "back", "ear_left", "ear_right")
CONTACTS = {
    "head_roll_ground_collision": "c_head_hull",
    "head_roll_full_tof_collision": "c_head_forehead",
    "head_roll_full_face_collision": "c_head_visor",
    "mouth_ground_collision": "c_head_chin",
}


def head_part(name):
    mesh = trimesh.load(OUT / f"meshes/head_{name}.stl")
    mesh.apply_scale(0.001)
    return mesh


def base_mesh(robot, name):
    file = robot.find(f"asset/mesh[@name='{name}']").get("file")
    return trimesh.load(BASE / "meshes" / file, force="mesh")


def solid(mesh, sign=1):
    # Shells are thin and printed solid, so volume times density is the mass.
    return sign * mesh.volume * PETG, mesh.center_mass, sign * mesh.moment_inertia * PETG


def read_inertial(node):
    xx, yy, zz, xy, xz, yz = map(float, node.get("fullinertia").split())
    return (float(node.get("mass")), np.array(node.get("pos").split(), float),
            np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]))


def combine(parts):
    mass = sum(m for m, _, _ in parts)
    center = sum(m * c for m, c, _ in parts) / mass
    inertia = np.zeros((3, 3))
    for m, c, i in parts:
        d = c - center
        inertia += i + m * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, center, inertia


def write_inertial(node, mass, center, i):
    node.set("mass", f"{mass:.6g}")
    node.set("pos", " ".join(f"{v:.9g}" for v in center))
    values = (i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2])
    node.set("fullinertia", " ".join(f"{v:.9g}" for v in values))


def shift(node):
    pos = np.array(node.get("pos", "0 0 0").split(), float) + SENSOR_SHIFT
    node.set("pos", " ".join(f"{v:.9g}" for v in pos))


def build_xml():
    tree = ET.parse(BASE / "mujoco/robot.xml")
    robot = tree.getroot()
    robot.set("model", "microstar")
    asset = robot.find("asset")
    head = robot.find(".//body[@name='head_roll']")
    mouth = robot.find(".//body[@name='mouth']")
    robot.find("compiler").set("meshdir", "../../stock/meshes")

    # mass
    parts = [read_inertial(head.find("inertial"))]
    parts += [solid(base_mesh(robot, name), -1) for name in REMOVED["head_roll"]]
    parts += [solid(head_part(name)) for name in HEAD]
    before = parts[0][0]
    mass, center, inertia = combine(parts)
    write_inertial(head.find("inertial"), mass, center, inertia)
    inertial = mouth.find("inertial")
    m, c, i = read_inertial(inertial)
    left = max(m - solid(base_mesh(robot, "p_mouth_01"))[0], 0.002)
    write_inertial(inertial, left, c, i * left / m)
    print(f"head {before * 1000:.0f} g -> {mass * 1000:.0f} g, "
          f"mouth {m * 1000:.0f} g -> {left * 1000:.0f} g")

    # looks
    for body, names in ((head, REMOVED["head_roll"]), (mouth, (*REMOVED["mouth"], "v_mouth_2"))):
        for geom in body.findall("geom"):
            if geom.get("mesh") in names:
                body.remove(geom)
        for name in names:
            asset.remove(asset.find(f"mesh[@name='{name}']"))
    for name, color in HEAD.items():
        ET.SubElement(asset, "mesh", name=f"head_{name}", scale="0.001 0.001 0.001",
                      file=f"../../microstar/meshes/head_{name}.stl")
        ET.SubElement(head, "geom", name=f"visual_head_{name}", type="mesh", mesh=f"head_{name}",
                      group="2", contype="0", conaffinity="0", density="0",
                      rgba=" ".join(map(str, (*color, 1))))
    shift(head.find(f"geom[@mesh='{SENSOR}']"))
    shift(head.find("body[@name='tof']"))

    # contacts
    hull = trimesh.util.concatenate([head_part(name) for name in HULL]).convex_hull
    hull.apply_scale(1000)
    hull.export(OUT / "meshes/head_hull.stl")
    offset = -np.array(mouth.get("pos").split(), float)
    for geom_name, mesh in CONTACTS.items():
        geom = robot.find(f".//geom[@name='{geom_name}']")
        old = geom.get("mesh")
        geom.set("mesh", mesh)
        if geom_name.startswith("mouth"):
            geom.set("pos", " ".join(f"{v:.9g}" for v in offset))
        if robot.find(f".//geom[@mesh='{old}']") is None:
            asset.remove(asset.find(f"mesh[@name='{old}']"))
        ET.SubElement(asset, "mesh", name=mesh, scale="0.001 0.001 0.001",
                      file=f"../../microstar/meshes/{mesh[2:]}.stl")

    text = ET.tostring(robot, encoding="unicode")
    text = text.replace("body_yellow", "body_orange").replace("body_deep_blue", "body_white")
    text = text.replace("1 0.819607843 0 1", "1 0.48 0.08 1")
    text = text.replace("0.062745098 0.211764706 0.407843137 1", "0.95 0.95 0.96 1")
    (OUT / "mujoco").mkdir(exist_ok=True)
    (OUT / "mujoco/robot.xml").write_text(text + "\n")
    for scene in ("scene.xml", "scene_visual.xml"):
        shutil.copy(BASE / "mujoco" / scene, OUT / "mujoco" / scene)
    return mujoco.MjModel.from_xml_path(str(OUT / "mujoco/scene_visual.xml"))


def compiled(model, name):
    mesh = model.mesh(name)
    v, f = int(mesh.vertadr[0]), int(mesh.faceadr[0])
    return trimesh.Trimesh(model.mesh_vert[v:v + int(mesh.vertnum[0])],
                           model.mesh_face[f:f + int(mesh.facenum[0])], process=False)


def build_display(model):
    raw = BASE_GLB.read_bytes()
    size = struct.unpack("<I", raw[12:16])[0]
    doc, data = json.loads(raw[20:20 + size]), raw[28 + size:]

    rig = json.loads((BASE / "display/robot_kinematics.json").read_text())
    removed = {name for names in REMOVED.values() for name in names}
    replaced = set()
    for body in rig["bodies"]:
        body["geometries"] = [g for g in body["geometries"] if g["mesh"] not in removed]
        body["position"] = model.body(body["name"]).pos.tolist()
        for g in body["geometries"]:
            if g["name"] in CONTACTS or g["mesh"] == SENSOR:
                geom = model.geom(g["name"])
                if g["name"] in CONTACTS:
                    replaced.add(g["mesh"])
                    g["mesh"] = CONTACTS[g["name"]]
                g["position"], g["quaternion"] = geom.pos.tolist(), geom.quat.tolist()
        if body["name"] == "head_roll":
            for name, color in HEAD.items():
                geom = model.geom(f"visual_head_{name}")
                body["geometries"].append({
                    "name": geom.name, "mesh": f"head_{name}", "collision_only": False,
                    "position": geom.pos.tolist(), "quaternion": geom.quat.tolist(),
                    "appearance_rgba": [*color, 1.0],
                })
    (OUT / "display").mkdir(exist_ok=True)
    (OUT / "display/robot_kinematics.json").write_text(json.dumps(rig))

    drop = removed | replaced | {f"{name}__convex" for name in replaced}
    meshes, accessors, views, blob = [], [], [], bytearray()

    def add_view(content, **extra):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(content), **extra})
        blob.extend(content)
        return len(views) - 1

    def keep_accessor(index):
        accessor = copy.deepcopy(doc["accessors"][index])
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0)
        extra = {k: view[k] for k in ("byteStride", "target") if k in view}
        accessor["bufferView"] = add_view(data[start:start + view["byteLength"]], **extra)
        accessors.append(accessor)
        return len(accessors) - 1

    def new_accessor(array, kind, component, **extra):
        accessors.append({"bufferView": add_view(array.tobytes()), "byteOffset": 0, "type": kind,
                          "componentType": component, "count": len(array), **extra})
        return len(accessors) - 1

    def add_mesh(name, mesh):
        points = mesh.vertices.astype("<f4")
        attributes = {
            "POSITION": new_accessor(points, "VEC3", 5126, min=points.min(0).tolist(),
                                     max=points.max(0).tolist()),
            "NORMAL": new_accessor(mesh.vertex_normals.astype("<f4"), "VEC3", 5126),
        }
        indices = new_accessor(mesh.faces.reshape(-1).astype("<u4"), "SCALAR", 5125)
        meshes.append({"name": name, "primitives": [
            {"attributes": attributes, "indices": indices, "mode": 4}]})

    for mesh in doc["meshes"]:
        if mesh["name"] in drop:
            continue
        for primitive in mesh["primitives"]:
            primitive["attributes"] = {k: keep_accessor(v) for k, v in primitive["attributes"].items()}
            primitive["indices"] = keep_accessor(primitive["indices"])
        meshes.append(mesh)
    for name in HEAD:
        add_mesh(f"head_{name}", trimesh.graph.smooth_shade(compiled(model, f"head_{name}"), angle=0.5))
    for name in CONTACTS.values():
        mesh = compiled(model, name)
        add_mesh(name, trimesh.graph.smooth_shade(mesh, angle=0.5))
        add_mesh(f"{name}__convex", trimesh.graph.smooth_shade(mesh.convex_hull, angle=0.5))

    doc["asset"] = {"version": "2.0", "copyright": "Lamport Robotics, Microstar. See LICENSE-MODELS.md"}
    doc["nodes"] = [{"name": "world", "children": list(range(1, len(meshes) + 1))},
                    *({"name": m["name"], "mesh": i} for i, m in enumerate(meshes))]
    blob.extend(b"\0" * (-len(blob) % 4))
    doc.update(meshes=meshes, accessors=accessors, bufferViews=views,
               buffers=[{"byteLength": len(blob)}])
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    (OUT / "display/robot_visual.glb").write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob))
        + struct.pack("<I4s", len(text), b"JSON") + text
        + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


if __name__ == "__main__":
    model = build_xml()
    build_display(model)
    print(f"robot {model.body_subtreemass[model.body('trunk_base').id] * 1000:.0f} g")
