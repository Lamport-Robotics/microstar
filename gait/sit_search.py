"""How it sits down when its program ends: three poses, sent without looking, that let it down
softest, that keep the antennas off the floor and that it stays in when the servos let go. The balance is gone by then, so it can't be a network.

.venv/bin/python gait/sit_search.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env
import mujoco
import numpy as np
import skills
from env import RAD, STEP, TALL, unrotate

# lean, bend, toes, neck, head and seconds to get there, three times. Then the servos let go
LOW = np.array([-.6, -2.0, -.5, -.6, -.8, .1, -.8, -2.3, -.6, -1.0, -.8, .1, -1.2, -2.6, -.8, -1.6, -1.0, .3])
TOP = np.array([.5, -.5, .5, .8, 1.0, .8, .8, -1.0, .6, 1.0, 1.4, .8, 1.0, -1.2, .8, 1.0, 1.44, 1.2])
GOOD = np.array([0.16, -1.40, -0.40, -.437, .707, .17, .1, -1.35, .1, -.247, 1.4, .33, .1, -1.6, .1, -.5, 1.4, .6])
B, N = 8, 96
VISUAL = Path(__file__).resolve().parents[1] / "src/microstar/robot/microstar/mujoco/scene_visual.xml"


def antennas():
    """Their points, as the head has them. The physics knows nothing of them."""
    m, out = mujoco.MjModel.from_xml_path(str(VISUAL)), []
    for n in ("long", "short"):
        g = m.geom(f"visual_head_antenna_{n}")
        k, R = g.dataid[0], np.empty(9)
        mujoco.mju_quat2Mat(R, g.quat)
        out.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + g.pos)
    return np.concatenate(out)


TIPS = antennas()


def lowest(w, frames):
    """How high the lowest point of the antennas gets over the floor, in m."""
    m, out = w.model, np.full(len(frames[0]), 9.0)
    d, head = mujoco.MjData(m), m.body("head_roll").id
    for s in frames[20:80:10] + frames[-1:]:
        for i in range(len(s)):
            d.qpos[:] = s[i, 1:1 + m.nq]
            mujoco.mj_kinematics(m, d)
            out[i] = min(out[i], (TIPS @ d.xmat[head].reshape(3, 3)[2]).min() + d.xpos[head][2])
    return out


def poses(x):
    out = np.zeros((len(x), 3, 14))
    for k in range(3):
        lean, bend, toes, neck, head = x[:, 6 * k:6 * k + 5].T
        for i in range(len(x)):
            out[i, k] = skills.pose(lean[i], bend[i], toes[i], neck[i])
            out[i, k, 6] = head[i]
    return out


def sit(w, x, keep=False):
    n = len(x)
    p = np.concatenate([np.tile(TALL, (n, 1, 1)), poses(x)], 1)
    ends = np.cumsum(np.concatenate([np.zeros((n, 1)), x[:, [5, 11, 17]]], 1), 1)
    w.reset(np.arange(n))
    s = w.s0[np.arange(n) % 2].copy()        # standing tall, or in the ready pose
    r = np.random.default_rng(3)
    s[:, w.q] += r.uniform(-0.04, 0.04, (n, 14))
    s[:, 2 + w.model.nq:4 + w.model.nq - 1] += r.uniform(-0.08, 0.08, (n, 1))
    w.state, w.told = s, np.repeat(s[:, None, w.q], 3, 1)
    knock = tip = 0
    wait = r.integers(1, 5, (n, 1))[:, 0] * STEP       # Dyno's own `off`, the ready pose, comes first
    frames = []
    for k in range(150):
        t = k * STEP - wait
        goal = np.empty((n, 14))
        i = np.clip((t[:, None] >= ends[:, 1:]).sum(1), 0, 2)
        j = np.arange(n)
        u = env.smooth((t - ends[j, i]) / np.maximum(ends[j, i + 1] - ends[j, i], 1e-3))[:, None]
        goal = p[j, i] + (p[j, i + 1] - p[j, i]) * u
        goal = np.where((t < 0)[:, None], env.HOME, goal)
        limp = t > ends[:, 3] + 0.3
        goal = np.where(limp[:, None], w.state[:, w.q], goal)
        before = w.state[:, 1 + w.model.nq:7 + w.model.nq].copy()
        w.t[:] = 1
        f = w.act_on(goal - env.HOME)
        knock = np.maximum(knock, np.linalg.norm(f.vw - before[:, :3], axis=1))
        tip = np.maximum(tip, np.linalg.norm(f.w, axis=1))
        frames.append(w.state.copy())
    lean = np.degrees(np.arccos(np.clip(-f.down[:, 2], -1, 1)))
    high = lowest(w, frames)
    return knock + 0.12 * tip + 0.015 * np.clip(lean - 35, 0, None) + 60 * np.clip(0.008 - high, 0, None), knock, tip, lean, high, frames


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    w = skills.Rise(N * B, 3, variants=B)
    r = np.random.default_rng(seed)
    mean, std, best = (LOW + TOP) / 2, (TOP - LOW) / 3, None
    for k in range(18):
        x = np.clip(mean + std * r.normal(size=(N, len(mean))), LOW, TOP)
        x[0] = GOOD if best is None else best[1]
        got = sit(w, np.repeat(x, B, 0))
        high = got[4].reshape(N, B).min(1)
        score, knock, tip, lean = (v.reshape(N, B).mean(1) + 0.5 * v.reshape(N, B).std(1) for v in got[:4])
        order = np.argsort(score)
        mean, std = 0.4 * mean + 0.6 * x[order[:12]].mean(0), 0.5 * std + 0.5 * x[order[:12]].std(0) + 0.01 * (TOP - LOW)
        i = order[0]
        if k % 7 == 0 or k == 17:
            print(f"{k:3} best {score[i]:.2f}: knock {knock[i]:.2f} m/s, tips {tip[i]:.1f} rad/s, ends {lean[i]:.0f} deg from upright, antennas {high[i] * 1000:.0f} mm up", flush=True)
        best = (score[i], x[i].copy())
    P = poses(best[1][None])[0]
    print("poses", np.round(P, 3).tolist(), "seconds", np.round(best[1][[5, 11, 17]], 2))
