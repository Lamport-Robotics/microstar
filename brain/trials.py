"""star.dy through everything it can do, many times, on robots that are not quite like the model.

.venv/bin/python brain/trials.py --dyno path/to/dyno [--seeds 8] [--only hop]

Every run has its own robot: servo zeros up to 1.5 degrees off, a gyro board that sits up to 1.4
degrees crooked, noise on every reading, and a shove of 0.35 m/s while it walks.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import mujoco
import numpy as np
import story
import world

WALK = {"forward": (0.25, 0, 0), "back": (-0.1, 0, 0), "sideways": (0, 0.08, 0), "turn": (0, 0, 0.8), "round a bend": (0.2, 0, 0.6), "stands": (0, 0, 0)}
RUN = {"run": (0.4, 0, 0), "run round a bend": (0.36, 0, 0.6)}      # out of a walk and back into one, with a shove
ACTS = {"bow": 5, "dance": 6, "wave": 7, "surprise": 8, "doze": 9}
KICKS = {"kick left": 10, "kick right": 11}


class Rough(world.World):
    def __init__(self, *a, seed=0, **k):
        r = self.r = np.random.default_rng(seed + 1000)
        self.zero, self.crooked = np.radians(r.uniform(-1.5, 1.5, 14)), r.uniform(-0.025, 0.025, 3)
        super().__init__(*a, **k)

    def look(self):
        super().look()
        r = self.r
        self.true_down = self.down.copy()
        self.angles = self.angles + self.zero + r.uniform(-0.01, 0.01, 14)
        self.gyro = self.gyro + r.uniform(-0.1, 0.1, 3)
        self.down = self.down + self.crooked + r.uniform(-0.01, 0.01, 3)

    def move(self, i, away):
        super().move(i, away)
        self.goals[i] -= self.zero[i]


def one(item):
    what, seed, volts, told = item
    r = np.random.default_rng(seed)
    way = r.uniform(-math.pi, math.pi)
    shove = lambda v: (v * math.cos(way), v * math.sin(way))
    if what in WALK:
        events = [(0, "walk", (0, 0, 0)), (1, "walk", WALK[what]), (5 + seed % 5 * 0.1, "push", shove(0.35)), (9, "over", None)]
    elif what in RUN:
        events = [(0, "walk", (0, 0, 0)), (1, "walk", (0.25, 0, 0)), (2.5, "walk", RUN[what]), (6 + seed % 5 * 0.07, "push", shove(0.3)), (8.5, "walk", (0.25, 0, 0)), (10, "walk", (0, 0, 0)), (12, "over", None)]
    elif what == "hop":
        events = [(0, "walk", (0, 0, 0)), (1.5, "act", 4), (4.5, "act", 4), (8, "over", None)]
    elif what in ACTS:
        events = [(0, "walk", (0, 0, 0)), (1.5, "act", ACTS[what]), (17 if what == "doze" else 11 if what == "dance" else 6, "over", None)]
    elif what == "music":       # a slow and a fast one, a shove, and a walk in between
        pace = r.uniform(76, 150)
        events = [(0, "walk", (0, 0, 0)), (1.5, "music", pace), (12, "push", shove(0.25)), (20, "walk", (0.2, 0, 0)), (22, "walk", (0, 0, 0)), (27, "music", 0), (29, "over", None)]
    elif what in KICKS:         # the ball never lies quite where it should
        side = 1 if what == "kick left" else -1
        events = [(0, "walk", (0, 0, 0)), (1.4, "ball", (0.088 + r.uniform(-0.01, 0.012), side * (0.043 + r.uniform(-0.012, 0.012)))), (1.5, "act", KICKS[what]), (6, "over", None)]
    elif what == "knocked":
        events = [(0, "walk", (0.2 * (seed % 2), 0, 0)), (2, "knock", shove(1.6)), (3, "walk", (0, 0, 0)), (9, "over", None)]
    else:
        events = [(0, "walk", (0, 0, 0)), (8, "over", None)]
    np.random.seed(seed)
    sim = world.simulation(floor="full", volts=volts, ball=what in KICKS)
    sim.reset()
    if what in KICKS:
        world.lay_ball(sim, -3, 0)      # out of the way until it stands
    if what == "lying":
        q = r.normal(size=4)
        sim.data.qpos[sim.root_qpos + 2] = 0.15
        sim.data.qpos[sim.root_qpos + 3:sim.root_qpos + 7] = q / np.linalg.norm(q)
        mujoco.mj_forward(sim.model, sim.data)
        sim.motor.reset(sim.data.qpos)
    tale = story.Story(sim, events)
    log, feet, ball, off = [], [], [], []
    m, d = sim.model, sim.data
    soles = []
    for side in ("left", "right"):
        g = m.geom(f"{side}_foot_collision").id
        k = m.geom_dataid[g]
        soles.append((g, m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]))

    def rounds(w, k):
        tale.round(w, k)
        v = d.qvel[sim.root_dof:sim.root_dof + 2]
        R = d.xmat[sim.trunk].reshape(3, 3)
        log.append((k * 0.02, R[2, 2], d.xpos[sim.trunk][2], v @ R[:2, 0], v @ R[:2, 1], d.qvel[sim.root_dof + 5], math.degrees(math.atan2(R[2, 1], R[2, 2]))))
        if what in KICKS:
            q = int(m.joint("ball_free").qposadr[0])
            ball.append([*d.qpos[q:q + 2], *d.xpos[sim.trunk][:2], *R[:2, 0]])
        if what == "music" or what in ACTS:
            off.append([d.geom_xpos[g][:2].copy() for g, _ in soles])

    def steps(w):
        if what == "hop" or what in RUN:
            feet.append(min((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min() for g, v in soles))

    asks = {"ask_forward": lambda: float(tale.walk[0]), "ask_left": lambda: float(tale.walk[1]), "ask_turn": lambda: float(tale.walk[2]), "ask_act": tale.take_act, "ask_beat": tale.take_beat}
    program = world.load("star")
    w = Rough(program, sim, asks, rounds, steps, seed=seed)
    w.volts = told or volts
    program.dyno_set(**{k: str(world.HERE / f) for k, f in story.NETS.items()})
    w.run()
    log = np.array(log)
    fell = (log[:, 1] < 0.5).any()
    stands = (log[-15:, 1] > 0.92).all() and log[-1, 2] > 0.1
    out = dict(fell=fell, stands=stands)
    if what in WALK:
        c = log[(log[:, 0] > 2.5) & (log[:, 0] < 5)]
        out |= dict(ahead=c[:, 3].mean(), left=c[:, 4].mean(), turn=c[:, 5].mean(), veer=math.degrees(abs((c[:, 5] - WALK[what][2]).mean() * 2.5)), rolls=np.ptp(c[:, 6]) / 2)
    elif what in RUN:
        c = log[(log[:, 0] > 4) & (log[:, 0] < 6)]
        up = np.array(feet)[int(4 / world.STEP):int(6 / world.STEP)]
        out |= dict(ahead=c[:, 3].mean(), left=c[:, 4].mean(), turn=c[:, 5].mean(), veer=math.degrees(abs((c[:, 5] - RUN[what][2]).mean() * 2)), rolls=np.ptp(c[:, 6]) / 2,
                    airborne=(up > 0.001).mean() * 100, highest=np.percentile(up, 98) * 1000)
    elif what == "hop":
        feet = np.array(feet)
        half = int(4.2 / world.STEP)
        out |= dict(up=(max(feet[:half]) * 1000 + max(feet[half:]) * 1000) / 2, air=(feet > 0.002).sum() * world.STEP / 2)
    elif what in KICKS:
        b = np.array(ball)
        began = int(1.44 / 0.02)
        way = b[-1, :2] - b[began, :2]
        ahead = b[began, 4:] / np.linalg.norm(b[began, 4:])
        out |= dict(rolls=np.linalg.norm(way), aside=math.degrees(abs(math.atan2(ahead[0] * way[1] - ahead[1] * way[0], way @ ahead))),
                    fast=np.linalg.norm(np.diff(b[began:, :2], axis=0), axis=1).max() / 0.02, went=np.linalg.norm(b[-1, 2:4] - b[began, 2:4]))
    elif what == "music" or what in ("surprise", "doze"):
        f = np.array(off)[60:900 if what == "music" else None]
        out |= dict(feet_went=np.linalg.norm(f[-1] - f[0], axis=1).max())
    elif what in ("knocked", "lying"):
        since = 0 if what == "lying" else 2
        low = log[(log[:, 1] < 0.7) & (log[:, 0] > since), 0]
        out |= dict(took=low.max() - since if len(low) and stands else math.nan)
    return item, out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dyno", default="dyno")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--only", nargs="*")
    p.add_argument("--volts", type=float, default=7.7, help="the battery")
    p.add_argument("--told", type=float, help="what the program is told about it")
    a = p.parse_args()
    world.build("star", a.dyno)
    names = a.only or [*WALK, *RUN, "hop", *ACTS, "music", *KICKS, "knocked", "lying"]
    # a Dyno program runs once in a process
    with ProcessPoolExecutor(a.jobs, get_context("spawn"), max_tasks_per_child=1) as pool:
        done = list(pool.map(one, [(n, s, a.volts, a.told) for n in names for s in range(a.seeds)]))
    for n in names:
        rows = [o for (what, *_), o in done if what == n]
        rest = [k for k in rows[0] if k not in ("fell", "stands")]
        print(f"{n:16} fell {sum(r['fell'] for r in rows):2} of {len(rows)}, stands at the end {sum(r['stands'] for r in rows):2}   "
              + "  ".join(f"{k} {np.nanmean([r[k] for r in rows]):.2f}" for k in rest), flush=True)
