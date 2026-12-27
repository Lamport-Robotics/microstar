"""Walk the trained network in the full simulator: the fitted servos, every shell, falls and shoves.

.venv/bin/python gait/check.py gait/runs/NAME/last.pt [--seeds 12] [--net brain/upright.net]

--net also writes the network in the form that brain/net.dy reads. --ready measures the walk that came
with the robot in the same way.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "brain")]
import env
import world

ASK = {"stand still": (0, 0, 0), "slow": (0.12, 0, 0), "forward": (0.25, 0, 0), "back": (-0.1, 0, 0), "sideways": (0, 0.08, 0),
       "turn": (0, 0, 0.8), "forward and turn": (0.2, 0, 0.6)}
SECONDS, SHOVE = 8, 5


def flat(path):
    """Mean, spread and the four layers."""
    import torch
    c = torch.load(path, weights_only=False)
    mean, std = c["norm"]["mean"].copy(), np.sqrt(c["norm"]["var"] + 1e-8)
    parts = [mean, std]
    for k in range(4):
        w, b = (c["actor"][f"{2 * k}.{t}"].numpy().astype(float) for t in ("weight", "bias"))
        parts += [w, b]
    return parts


def think(net, x):
    x = (x - net[0]) / net[1]
    for k in range(4):
        x = net[2 + 2 * k] @ x + net[3 + 2 * k]
        if k < 3:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return x


def walk(net, ask, seed, shove=0.35, seconds=SECONDS, note=None, floor=None):
    np.random.seed(seed)
    rng, sim = np.random.default_rng(seed), world.simulation(floor=floor)
    sim.reset()
    m, d, ad = sim.model, sim.data, sim.adapter
    first = env.HOME if net is None else env.TALL
    d.qpos[ad.qpos_indices] = first + rng.uniform(-0.05, 0.05, 14)
    d.qpos[sim.root_qpos + 2] = 0.1125 if net is None else env.HEIGHT + 0.002
    d.qvel[sim.root_dof:sim.root_dof + 2] += rng.uniform(-0.15, 0.15, 2)
    mujoco.mj_forward(m, d)
    sim.motor.reset(d.qpos)
    ad.reset(first[ad.actuator_to_policy])
    lo, hi = env_limits(m)
    cmd, last, old, phase, log = np.zeros(3), np.zeros(14), np.zeros(14), rng.uniform(0, 6.28), []
    fell = False
    for k in range(int(seconds / 0.02)):
        cmd += (0.2 if net is None else 0.12) * (np.array(ask) - cmd)
        mujoco.mj_forward(m, d)
        x, at = np.zeros(61), ad.encoder_positions().astype(float)
        x[:3], x[3:6] = ad.body_gyro(), -d.xmat[sim.trunk].reshape(3, 3)[2]
        x[6:20], x[20:34], x[34:48], x[48:51] = at - env.HOME, old, last, cmd
        old = ad.encoder_velocities().astype(float).copy()
        if net is None:
            last = sim.session.run(None, {sim.input_name: x[None].astype(np.float32)})[0][0].astype(float)
        else:
            if np.abs(cmd / [0.02, 0.02, 0.1]).max() > 1:
                x[55:57] = np.sin(phase), np.cos(phase)
            last = think(net, x)
        phase = (phase + 2 * np.pi * env.HZ * 0.02) % (2 * np.pi)
        past = env.PAST * ((at > lo + 10 * env.RAD) & (at < hi - 10 * env.RAD))
        ad.queue_targets(np.clip(env.HOME + last, lo - past, hi + past)[ad.actuator_to_policy])
        for _ in range(4):
            sim.physics_step()
            if note:
                note(d.qpos.copy())
        if k == round(SHOVE / 0.02):
            a = rng.uniform(-np.pi, np.pi)
            d.qvel[sim.root_dof:sim.root_dof + 2] += shove * np.array([np.cos(a), np.sin(a)])
        R, H = d.xmat[sim.trunk].reshape(3, 3), d.body("head_roll").xmat.reshape(3, 3)
        f = np.hypot(*R[:2, 0])
        fw = R[:2, 0] / f
        vel = d.qvel[sim.root_dof:sim.root_dof + 2]
        p = [d.xanchor[m.joint(f"left_{j}").id] for j in ("hip_pitch", "knee", "ankle")]
        deg = lambda w: np.degrees(np.arctan2(w[:2] @ fw, -w[2]))
        ank = p[2] - d.xanchor[m.joint("right_ankle").id]
        log.append([vel @ fw, vel @ [-fw[1], fw[0]], d.qvel[sim.root_dof + 5], np.degrees(np.arctan2(R[2, 1], R[2, 2])),
                    np.degrees(np.arctan2(H[2, 1], H[2, 2])), d.qpos[sim.root_qpos + 2] * 1000, deg(p[1] - p[0]) - deg(p[2] - p[1]),
                    d.body("left_foot").xpos[2] * 1000, ank[:2] @ fw * 1000, np.abs(d.actuator_force).mean()])
        fell |= R[2, 2] < 0.5
        if fell:
            break
    return fell, np.array(log)


def env_limits(m):
    return np.array([m.joint(j).range for j in env.NAMES]).T


def job(item):
    path, name, seed, shove = item
    fell, log = walk(flat(path) if path else None, ASK[name], seed, shove)
    calm = log[100:round(SHOVE / 0.02)]
    return item, fell, calm


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--ready", action="store_true")
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--shove", type=float, default=0.35)
    p.add_argument("--net")
    a = p.parse_args()
    if a.net:
        Path(a.net).write_bytes(b"".join(x.astype("<f4").tobytes() for x in flat(a.checkpoint)))
    path = None if a.ready else a.checkpoint
    jobs = [(path, n, s, a.shove) for n in ASK for s in range(a.seeds)]
    with ProcessPoolExecutor(5, get_context("spawn")) as pool:
        out = list(pool.map(job, jobs, chunksize=3))
    total = 0
    for n in ASK:
        runs = [(f, c) for i, f, c in out if i[1] == n]
        total += sum(f for f, _ in runs)
        c = [c for f, c in runs if len(c) > 100]
        if not c:
            print(f"{n:17} fell {sum(f for f, _ in runs)}/{len(runs)} early")
            continue
        mean = np.mean([x.mean(0) for x in c], 0)
        swing = np.mean([np.ptp(x, 0) for x in c], 0)
        print(f"{n:17} fell {sum(f for f, _ in runs):2}/{len(runs)}  moved {mean[0]:5.2f} {mean[1]:5.2f} m/s {mean[2]:5.2f} rad/s  trunk rolls ±{swing[3] / 2:4.1f}  head ±{swing[4] / 2:4.1f}  "
              f"tall {mean[5]:4.0f} mm  knee {np.mean([x[:, 6].min() for x in c]):4.0f}..{np.mean([x[:, 6].max() for x in c]):3.0f}  foot up {swing[7]:3.0f} mm  step {swing[8] / 2:3.0f} mm")
    print(f"fell {total} of {len(jobs)}")
