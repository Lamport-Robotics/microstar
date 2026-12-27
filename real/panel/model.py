"""The robot as the panel draws it: the display model of the simulator with far fewer triangles.

uv run --with fast-simplification python real/panel/model.py [--faces 170000]

Writes body.json, which part hangs on which joint, and body.bin, the shapes.
"""

import argparse
import json
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
SCENE = HERE.parents[1] / "src/microstar/robot/microstar/mujoco/scene_visual.xml"

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--faces", type=int, default=170000)
a = p.parse_args()
m = mujoco.MjModel.from_xml_path(str(SCENE))


def mesh(g):
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
    f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return trimesh.Trimesh(v @ R.reshape(3, 3).T + m.geom_pos[g], f, process=False)


shown = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 2]
total = sum(m.mesh_facenum[m.geom_dataid[g]] for g in shown)
bodies, blob = [], bytearray()
faces = 0
for b in range(1, m.nbody):
    parts = {}
    for g in shown:
        if m.geom_bodyid[g] == b:
            rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
            fine = m.geom(g).name.startswith("visual_head_")       # our own head has few enough already
            parts.setdefault((fine, *np.round(rgba[:3], 3).tolist()), []).append(mesh(g))
    out, points = [], []
    for (fine, *colour), group in parts.items():
        t = trimesh.util.concatenate(group)
        points.append(t.convex_hull.vertices)
        t.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
        # screws and the parts on the boards are too small to see
        label = trimesh.graph.connected_component_labels(t.face_adjacency, node_count=len(t.faces))
        order = np.argsort(label, kind="stable")
        keep = [i for i in np.split(order, np.flatnonzero(np.diff(label[order])) + 1) if np.ptp(t.vertices[t.faces[i].ravel()], axis=0).max() > 0.004]
        if not fine:
            t = t.submesh([np.concatenate(keep)], append=True)
        want = max(400, int(len(t.faces) * a.faces / total * (3 if max(colour) > 0.3 else 0.8)))
        if len(t.faces) > want and not fine:
            t = trimesh.Trimesh(*fast_simplification.simplify(t.vertices.astype(np.float32), t.faces, target_count=want, agg=3 if max(colour) > 0.3 else 6))
        t = trimesh.graph.smooth_shade(t, angle=0.5)
        v, n, f = t.vertices, np.round(t.vertex_normals * 127).astype("i1"), t.faces.astype("<u4")
        low, size = v.min(0), np.ptp(v, axis=0).max()
        v = np.round((v - low) / size * 65535).astype("<u2")
        out.append(dict(colour=colour, at=len(blob), vertices=len(v), faces=len(f), low=np.round(low, 6).tolist(), size=round(float(size), 6)))
        blob += np.pad(v, ((0, 0), (0, 1))).tobytes() + np.pad(n, ((0, 0), (0, 1))).tobytes() + f.tobytes()
        faces += len(f)
    joint = [j for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    touch = trimesh.PointCloud(np.concatenate(points)).convex_hull if points else None
    if touch is not None and len(touch.vertices) > 60:      # what can lie on the floor, in a few points
        away = touch.vertices - touch.vertices.mean(0)
        r = np.random.default_rng(0).normal(size=(60, 3))
        touch = touch.vertices[np.unique((away @ r.T).argmax(0))]
    elif touch is not None:
        touch = touch.vertices
    bodies.append(dict(name=m.body(b).name, parent=int(m.body_parentid[b]) - 1, at=np.round(m.body_pos[b], 6).tolist(), turn=np.round(m.body_quat[b], 6).tolist(),
                       joint=m.joint(joint[0]).name if joint else None, axis=np.round(m.jnt_axis[joint[0]], 6).tolist() if joint else None,
                       parts=out, touch=np.round(touch, 4).tolist() if touch is not None else []))
    if joint and np.abs(m.jnt_pos[joint[0]]).max() > 1e-6:
        raise SystemExit(f"{m.joint(joint[0]).name} doesn't turn about the origin of its body")
(HERE / "page").mkdir(exist_ok=True)
(HERE / "page/body.json").write_text(json.dumps(bodies, separators=(",", ":")))
(HERE / "page/body.bin").write_bytes(blob)
print(f"{total} triangles, now {faces}, {len(blob) / 1e6:.1f} MB")
