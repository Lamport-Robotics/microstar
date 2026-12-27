"""Drive the simulated robot with walk.dy and with the Python loop, the same
starts and the same shoves, and count falls.

uv run python brain/compare.py --dyno path/to/dyno
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import mujoco
import numpy as np
import world

COMMANDS = {"stand still": (0, 0, 0), "forward": (0.3, 0, 0), "back": (-0.2, 0, 0),
            "sideways": (0, 0.2, 0), "turn": (0, 0, 0.8), "forward and turn": (0.25, 0, 0.6)}
SECONDS, SHOVE = 8, 5
RIM = math.radians(10)


class Track:
    """Where the robot went after its first two seconds, seen from itself."""

    def __init__(self, sim, rng):
        self.sim, self.rng = sim, rng
        self.moved, self.yaw, self.at, self.fell = np.zeros(2), 0.0, None, False
        self.path = []

    def round(self, k):
        sim, t = self.sim, k * 0.02
        self.path.append(sim.data.qpos.copy())
        if k == round(SHOVE / 0.02):
            angle = self.rng.uniform(-math.pi, math.pi)
            sim.data.qvel[sim.root_dof:sim.root_dof + 2] += 0.35 * np.array([math.cos(angle), math.sin(angle)])
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, sim.data.qpos[sim.root_qpos + 3:sim.root_qpos + 7])
        turn = turn.reshape(3, 3)
        now = sim.data.qpos[sim.root_qpos:sim.root_qpos + 2].copy()
        if t > 2 and self.at is not None:
            x = turn[:2, 0] / max(np.linalg.norm(turn[:2, 0]), 1e-6)
            step = now - self.at
            self.moved += [step @ x, step @ [-x[1], x[0]]]
            self.yaw += sim.data.qvel[sim.root_dof + 5] * 0.02
        self.at = now
        self.fell |= bool(turn[2, 2] < 0.5)
        return self.fell or t >= SECONDS


def start(seed, command):
    np.random.seed(seed)        # the delay of the motors is picked by chance
    sim, rng = world.simulation(), np.random.default_rng(seed)
    sim.reset()
    index = sim.model.jnt_qposadr[sim.model.actuator_trnid[:, 0]]
    sim.data.qpos[index] += rng.uniform(-0.05, 0.05, len(index))
    sim.data.qvel[sim.root_dof:sim.root_dof + 2] += rng.uniform(-0.15, 0.15, 2)
    mujoco.mj_forward(sim.model, sim.data)
    sim.motor.reset(sim.data.qpos)
    sim.adapter.reset(sim.home)
    sim.set_velocity(command)
    return sim, Track(sim, rng)


def with_python(seed, command):
    sim, track = start(seed, command)
    for k in range(1, 10 ** 6):
        sim.control_step()
        for _ in range(world.TICK):
            sim.physics_step()
        if track.round(k):
            return track, None


def with_dyno(seed, command):
    sim, track = start(seed, command)
    program = world.load("walk")
    worst, rounds, over, starts = 0.0, 0, False, []

    def each_round(w, k):
        nonlocal over
        if track.round(k):
            over = True     # what the joints get now is their `off` value
            raise world.Over

    asks = {"ask_forward": lambda: float(command[0]), "ask_left": lambda: float(command[1]),
            "ask_turn": lambda: float(command[2])}
    w = world.World(program, sim, asks, each_round)
    program.dyno_set(network=str(world.HERE / "walking.net"))
    # The network as onnxruntime works it out, for the same readings: the first
    # joint of a round comes with all the others behind it.
    low, high = (sim.model.jnt_range[sim.model.actuator_trnid[:, 0]][sim.adapter.policy_to_actuator].T
                 - sim.adapter.policy_reference)
    lead, last = np.zeros(3, np.float32), np.zeros(14, np.float32)
    move, got = w.move, np.zeros(14)

    def watched(i, away):
        nonlocal lead, last, worst, rounds
        move(i, away)
        got[i] = away
        if i == 0:
            starts.append(w.steps)
        if i == 13 and not over:
            lead = lead + 0.2 * (np.array(command, np.float32) - lead)
            senses = np.concatenate((w.gyro, w.down, w.angles - sim.adapter.policy_reference, w.speeds[0],
                                     last, lead, np.zeros(10)), dtype=np.float32)
            last = sim.session.run(None, {sim.input_name: senses[None]})[0][0]
            # robot.dy lets a goal go 1 rad past an end stop while the joint is
            # further than 10 degrees from both
            at = w.angles - sim.adapter.policy_reference
            past = ((at > low + RIM) & (at < high - RIM)).astype(float)
            worst = max(worst, float(abs(np.clip(last, low - past, high + past) - got).max()))
            rounds += 1
    w.move = watched
    w.run()
    assert set(np.diff(starts[:-1])) == {world.TICK}, "a round came early or late"
    return track, (worst, rounds)


def job(item):
    how, name, seed = item
    track, check = (with_dyno if how == "dyno" else with_python)(seed, COMMANDS[name])
    seconds = max(len(track.path) * 0.02 - 2, 0.02)
    return item, (track.fell, [*(track.moved / seconds), track.yaw / seconds], check, np.array(track.path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dyno", default="dyno")
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()
    world.build("walk", args.dyno)
    items = [(how, name, seed) for name in COMMANDS for how in ("python", "dyno") for seed in range(args.seeds)]
    # a Dyno program runs once in one Python
    with ProcessPoolExecutor(6, get_context("spawn"), max_tasks_per_child=1) as pool:
        results = dict(pool.map(job, items))
    for name in COMMANDS:
        for how in ("python", "dyno"):
            runs = [results[how, name, s] for s in range(args.seeds)]
            speed = np.mean([r[1] for r in runs if not r[0]] or [[np.nan] * 3], axis=0).round(2)
            print(f"{name:17} {how:7} fell {sum(r[0] for r in runs)}/{args.seeds}, moved {speed.tolist()}")
    checks = [r[2] for r in results.values() if r[2]]
    print(f"{sum(c[1] for c in checks)} rounds of 20 ms, and no joint goal further than "
          f"{max(c[0] for c in checks):.1e} rad from what onnxruntime says")
    apart = [np.abs(a[:100] - b[:100]).max() for a, b in (
        (results["python", n, s][3], results["dyno", n, s][3]) for n in COMMANDS for s in range(args.seeds))]
    print(f"the two robots are at most {np.median(apart):.1e} apart in their first 2 s (middle run), {max(apart):.1e} (worst)")
