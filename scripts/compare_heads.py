"""Run the ready policies on Microstar and on the stock body and count falls.

uv run python scripts/compare_heads.py
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

PACKAGE = Path(__file__).resolve().parents[1] / "src/microstar"
COMMANDS = {"stand still": (0, 0, 0), "forward": (0.3, 0, 0), "back": (-0.2, 0, 0),
            "sideways": (0, 0.2, 0), "turn": (0, 0, 0.8), "forward and turn": (0.25, 0, 0.6)}
POSES = ("face_down", "face_up", "left_side", "right_side")
SEEDS = 12


def make(task, policy, robot):
    from microstar.infer_velocity import VelocitySimulation, parse_args
    return VelocitySimulation(parse_args(
        [task, str(PACKAGE / "policies" / policy), "--robot-dir", str(PACKAGE / "robot" / robot)],
        replay=True))


def step(sim, seconds):
    for _ in range(round(seconds / 0.02)):
        sim.control_step()
        for _ in range(4):
            sim.physics_step()


def upright(sim):
    return sim.data.xmat[sim.trunk].reshape(3, 3)[2, 2]


def disturb(sim, rng, joints):
    index = sim.model.jnt_qposadr[sim.model.actuator_trnid[:, 0]]
    sim.data.qpos[index] += rng.uniform(-joints, joints, len(index))
    sim.data.qvel[sim.root_dof:sim.root_dof + 2] += rng.uniform(-0.15, 0.15, 2)
    mujoco.mj_forward(sim.model, sim.data)
    sim.motor.reset(sim.data.qpos)
    sim.adapter.reset(sim.home)


def walk(robot, name):
    sim, falls, speed = make("velocity", "walking.onnx", robot), 0, []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        sim.reset()
        disturb(sim, rng, 0.05)
        sim.set_velocity(COMMANDS[name])
        step(sim, 2)
        start, yaw, lost = sim.data.qpos[sim.root_qpos:sim.root_qpos + 2].copy(), 0.0, False
        dt = 0.02
        moved = np.zeros(2)
        for k in range(300):
            if k == 150:  # shove from a random side
                angle = rng.uniform(-math.pi, math.pi)
                sim.data.qvel[sim.root_dof:sim.root_dof + 2] += 0.35 * np.array(
                    [math.cos(angle), math.sin(angle)])
            step(sim, dt)
            forward = sim.data.xmat[sim.trunk].reshape(3, 3)[:2, 0]
            forward = forward / max(np.linalg.norm(forward), 1e-6)
            now = sim.data.qpos[sim.root_qpos:sim.root_qpos + 2].copy()
            moved += [(now - start) @ forward, (now - start) @ [-forward[1], forward[0]]]
            yaw += sim.data.qvel[sim.root_dof + 5] * dt
            start = now
            if upright(sim) < 0.5:
                lost = True
                break
        falls += lost
        if not lost:
            speed.append([*(moved / 6), yaw / 6])
    return falls, np.mean(speed, axis=0).round(2).tolist() if speed else None


def get_up(robot, pose):
    sim, up = make("stand", "standing.onnx", robot), 0
    sim.reset()
    step(sim, 1)
    height = sim.data.xpos[sim.trunk][2]
    for seed in range(SEEDS):
        sim.reset(pose)
        disturb(sim, np.random.default_rng(seed), 0.15)
        step(sim, 6)
        steady = True
        for _ in range(50):
            step(sim, 0.02)
            steady &= upright(sim) > 0.92 and sim.data.xpos[sim.trunk][2] > 0.8 * height
        up += bool(steady)
    return up, None


def job(item):
    kind, robot, case = item
    return item, (walk if kind == "walk" else get_up)(robot, case)


if __name__ == "__main__":
    robots = ("stock", "microstar")
    items = [(k, r, c) for k, cases in (("walk", COMMANDS), ("get up", POSES))
             for c in cases for r in robots]
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        results = dict(pool.map(job, items))
    for kind, robot, case in items:
        count, speed = results[kind, robot, case]
        what = f"fell {count}/{SEEDS}, moved {speed}" if kind == "walk" else f"stood up {count}/{SEEDS}"
        print(f"{kind:7} {case:17} {robot:11} {what}")
