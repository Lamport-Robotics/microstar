"""Run star.dy in the simulator through a list of things that happen to it.

uv run python brain/story.py --dyno path/to/dyno [--save run.npz]
"""

import argparse
import math

import mujoco
import numpy as np
import world

# seconds, what happens, and its values
STORY = [
    (0.0, "walk", (0, 0, 0)), (3.5, "walk", (0.3, 0, 0)), (6.5, "walk", (0.2, 0, 0.8)), (9.5, "walk", (0, 0, 0)),
    (10.5, "act", 5), (14.0, "act", 4), (16.5, "act", 6), (25.5, "walk", (0.3, 0, 0)), (27.5, "push", (0, -0.4)),
    (31.0, "walk", (0, 0, 0)), (32.0, "knock", (0, 1.6)), (35.5, "walk", (0.3, 0, 0)), (39.0, "walk", (0, 0, 0)), (40.5, "over", None),
]       # it begins on its back. Act 4 is a hop, 5 a bow and 6 a dance

NETS = {"walking": "upright.net", "rising": "rise.net", "hopping": "hop.net"}


class Story:
    def __init__(self, sim, story):
        self.sim, self.left = sim, sorted(story, key=lambda e: e[0])
        self.walk, self.act = (0.0, 0.0, 0.0), None
        self.frames = []

    def push(self, forward, left):
        sim = self.sim
        yaw = math.atan2(*sim.data.xmat[sim.trunk].reshape(3, 3)[[1, 0], 0])
        c, s = math.cos(yaw), math.sin(yaw)
        sim.data.qvel[sim.root_dof:sim.root_dof + 2] += (c * forward - s * left, s * forward + c * left)

    def round(self, w, k):
        t = k * 0.02
        while self.left and self.left[0][0] <= t:
            _, what, value = self.left.pop(0)
            if what == "over":
                raise world.Over
            if what == "walk":
                self.walk = value
            elif what == "act":
                self.act = value
            else:
                self.push(*value)

    def take_act(self):
        act, self.act = self.act, None
        return act


def run(story, seed=0, each_step=None, each_round=None, lying=False):
    np.random.seed(seed)
    sim = world.simulation(floor="full")
    sim.reset()
    if lying:
        sim.data.qpos[sim.root_qpos + 2] = 0.09
        sim.data.qpos[sim.root_qpos + 3:sim.root_qpos + 7] = [0.7071, 0, -0.7071, 0]
        mujoco.mj_forward(sim.model, sim.data)
        sim.motor.reset(sim.data.qpos)
    program = world.load("star")
    tale = Story(sim, story)

    def rounds(w, k):
        tale.round(w, k)
        if each_round:
            each_round(w, k)

    asks = {"ask_forward": lambda: float(tale.walk[0]), "ask_left": lambda: float(tale.walk[1]),
            "ask_turn": lambda: float(tale.walk[2]), "ask_act": tale.take_act}
    w = world.World(program, sim, asks, rounds, each_step)
    program.dyno_set(**{k: str(world.HERE / f) for k, f in NETS.items()})
    w.run()
    return w


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dyno", default="dyno")
    parser.add_argument("--save")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    world.build("star", args.dyno)
    log, joints = [], []

    def note(w, k):
        log.append((k * 0.02, w.upright, *w.gyro, w.sim.data.xpos[w.sim.trunk][2], w.angles[7], *w.sim.data.qpos[:3]))

    def pose(w):
        joints.append(w.sim.data.qpos.copy())

    w = run(STORY, args.seed, pose, note, lying=True)
    log = np.array(log)
    for second in range(0, int(log[-1, 0]) + 1):
        part = log[(log[:, 0] >= second) & (log[:, 0] < second + 1)]
        events = [f"{what} {value}" for t, what, value in STORY if second <= t < second + 1]
        print(f"{second:3} s  upright {part[:, 1].min():5.2f}  tipping {np.abs(part[:, 2]).max():4.1f} rad/s  "
              f"height {part[:, 5].mean() * 1000:4.0f} mm  head {np.degrees(part[:, 6].mean()):4.0f} deg  {', '.join(events)}")
    if args.save:
        names = [w.sim.model.joint(i).name for i in range(w.sim.model.njnt)]
        np.savez(args.save, qpos=np.array(joints), names=names, address=w.sim.model.jnt_qposadr)
