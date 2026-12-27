"""Run star.dy in the simulator through a list of things that happen to it.

uv run python brain/story.py --dyno path/to/dyno [--moves | --run] [--save run.npz]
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
# a wave, a surprise, a ball for each foot, 32 beats of music, and a doze
MOVES = [
    (0.0, "walk", (0, 0, 0)), (1.5, "act", 7), (5.0, "act", 8), (8.5, "ball", (0.088, 0.043)), (9.5, "act", 10), (14.0, "ball", (0.088, -0.043)),
    (15.0, "act", 11), (19.0, "ball", (-3.0, 0.0)), (19.5, "music", 112), (37.2, "music", 0), (39.5, "act", 9), (55.0, "over", None),
]
# out of a walk into a run, round a bend, and a shove on the way
RUN = [
    (0.0, "walk", (0, 0, 0)), (1.5, "walk", (0.25, 0, 0)), (4.0, "walk", (0.4, 0, 0)), (9.0, "walk", (0.36, 0, 0.6)), (12.0, "walk", (0.4, 0, 0)),
    (13.5, "push", (0, 0.3)), (16.0, "walk", (0.25, 0, 0)), (18.0, "walk", (0, 0, 0)), (20.0, "over", None),
]

NETS = {"walking": "upright.net", "running": "run.net", "rising": "rise.net", "hopping": "hop.net", "swaying": "sway.net", "kicking": "kick.net"}


class Story:
    def __init__(self, sim, story):
        self.sim, self.left = sim, sorted(story, key=lambda e: e[0])
        self.walk, self.act = (0.0, 0.0, 0.0), None
        self.pace, self.since, self.now = 0.0, 0.0, 0.0
        self.frames = []

    def push(self, forward, left):
        sim = self.sim
        yaw = math.atan2(*sim.data.xmat[sim.trunk].reshape(3, 3)[[1, 0], 0])
        c, s = math.cos(yaw), math.sin(yaw)
        sim.data.qvel[sim.root_dof:sim.root_dof + 2] += (c * forward - s * left, s * forward + c * left)

    def round(self, w, k):
        t = self.now = k * 0.02
        while self.left and self.left[0][0] <= t:
            _, what, value = self.left.pop(0)
            if what == "over":
                raise world.Over
            if what == "walk":
                self.walk = value
            elif what == "act":
                self.act = value
            elif what == "ball":        # metres in front of it and to its left
                world.lay_ball(self.sim, *value)
            elif what == "music":       # beats a minute, or 0 when it ends
                self.pace, self.since = value, t
            else:
                self.push(*value)

    def take_act(self):
        act, self.act = self.act, None
        return act

    def take_beat(self):
        return (self.now - self.since + 0.1) * self.pace / 60 if self.pace else None


def run(story, seed=0, each_step=None, each_round=None, lying=False, ball=False):
    np.random.seed(seed)
    sim = world.simulation(floor="full", ball=ball)
    sim.reset()
    if ball:
        world.lay_ball(sim, -3, 0)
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
            "ask_turn": lambda: float(tale.walk[2]), "ask_act": tale.take_act, "ask_beat": tale.take_beat}
    w = world.World(program, sim, asks, rounds, each_step)
    program.dyno_set(**{k: str(world.HERE / f) for k, f in NETS.items()})
    w.run()
    return w


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dyno", default="dyno")
    parser.add_argument("--moves", action="store_true", help="the moves on the spot, and not the walk")
    parser.add_argument("--run", action="store_true", help="a run out of a walk and back into it")
    parser.add_argument("--save")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    world.build("star", args.dyno)
    log, joints = [], []

    def note(w, k):
        log.append((k * 0.02, w.upright, *w.gyro, w.sim.data.xpos[w.sim.trunk][2], w.angles[7], *w.sim.data.qpos[:3]))

    def pose(w):
        joints.append(w.sim.data.qpos.copy())

    story = RUN if args.run else MOVES if args.moves else STORY
    w = run(story, args.seed, pose, note, lying=not (args.moves or args.run), ball=args.moves)
    log = np.array(log)
    for second in range(0, int(log[-1, 0]) + 1):
        part = log[(log[:, 0] >= second) & (log[:, 0] < second + 1)]
        events = [f"{what} {value}" for t, what, value in story if second <= t < second + 1]
        print(f"{second:3} s  upright {part[:, 1].min():5.2f}  tipping {np.abs(part[:, 2]).max():4.1f} rad/s  "
              f"height {part[:, 5].mean() * 1000:4.0f} mm  head {np.degrees(part[:, 6].mean()):4.0f} deg  {', '.join(events)}")
    if args.save:
        names = [w.sim.model.joint(i).name for i in range(w.sim.model.njnt)]
        np.savez(args.save, qpos=np.array(joints), names=names, address=w.sim.model.jnt_qposadr)
