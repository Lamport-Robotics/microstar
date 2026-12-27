"""Can it jump at all? Looks for the crouch and the push that lift both feet highest.

.venv/bin/python gait/hop_search.py [--rounds 25] [--threads 3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env
import mujoco
import numpy as np

# crouch: lean, bend, toes, neck, seconds. push: the same. tuck: the same. landing: the same
LOW = np.array([-.3, -1.9, -.3, -.6, .12, -.4, -.3, -.9, -.6, .04, -.4, -1.6, -.4, -.6, .03, -.4, -1.4, -.4, -.4, .1])
TOP = np.array([.4, -.4, .3, .6, .5, .5, .8, .3, .6, .25, .5, 0., .5, .6, .3, .4, -.1, .4, .4, .5])


def goals(x):
    """Joint goals for every round: stand, crouch, push, tuck, land, stand."""
    n, T = len(x), 60
    x = x.reshape(n, 4, 5)
    legs = np.zeros((n, 5, 14))
    legs[:, 4] = env.TALL
    for k in range(4):
        lean, bend, up, neck, _ = x[:, k].T
        thigh, shank = lean + bend / 2, lean - bend / 2
        left = np.stack([np.full(n, env.LEG[0]), np.full(n, env.LEG[1]), env.HIP - thigh, env.KNEE - bend, env.ANKLE + shank - up], 1)
        legs[:, k, :5], legs[:, k, 9:] = left, -left
        legs[:, k, 5] = neck
        legs[:, k, 6] = neck
    ends = 0.2 + np.cumsum(x[:, :, 4], 1)
    t = np.arange(T) * env.STEP
    out = np.tile(env.TALL, (n, T, 1))
    for k in range(4):
        a, b = (0.2 if k == 0 else ends[:, k - 1]), ends[:, k]
        out = np.where(((t >= np.reshape(a, (-1, 1))) & (t < b[:, None]))[..., None], legs[:, k, None], out)
    # the crouch is slow: half its time is the way down
    down = np.clip((t - 0.2) / np.maximum(x[:, 0, 4:5] * 0.6, 1e-3), 0, 1)
    crouch = (t < ends[:, :1])[..., None]
    out = np.where(crouch, env.TALL + (legs[:, :1] - env.TALL) * env.smooth(down)[..., None], out)
    return out


def fly(w, x, lag=5):
    n, g = len(x), goals(x)
    s = np.tile(w.s0[0], (n, 1))
    low, states = [], []
    lo, hi = w.lo, w.hi
    told = [np.tile(env.TALL, (n, 1))] * 3
    for k in range(g.shape[1]):
        at = s[:, w.q]
        past = env.PAST * ((at > lo + 10 * env.RAD) & (at < hi - 10 * env.RAD))
        told = [np.clip(g[:, k], lo - past, hi + past), *told[:2]]
        ctrl = np.zeros((n, env.TICKS, 14))
        for i in range(env.TICKS):
            ctrl[:, i][:, w.act] = told[-((i - lag) // env.TICKS)]
        st, sd = np.zeros((n, env.TICKS, w.size)), np.zeros((n, env.TICKS, w.model.nsensordata))
        w.pool.rollout(w.models[:n], w.datas, s, ctrl, nstep=env.TICKS, state=st, sensordata=sd)
        s = np.nan_to_num(st[:, -1])
        h = []
        for i, name in enumerate(("left_foot", "right_foot")):
            p, o = w.see[f"{name}_pos"], w.see[f"{name}_quat"]
            h += [sd[:, -1, p + 2] + env.rotate(sd[:, -1, o:o + 4], np.broadcast_to(c, (n, 3)))[:, 2] for c in w.sole[i]]
        low.append(np.min(h, 0))
        states.append(s.copy())
    low, states = np.stack(low, 1), np.stack(states, 1)
    down = env.unrotate(states[:, :, 4:8], np.broadcast_to([0., 0, -1], (n, low.shape[1], 3)))
    # the soft ankles don't hold it up without a balance, so only the first flight counts
    until = np.minimum(12 + (x[:, 4] + x[:, 9]) / env.STEP + 12, low.shape[1] - 1).astype(int)
    here = np.arange(low.shape[1]) <= until[:, None]
    top = np.where(here, low, 0).argmax(1)
    i = np.arange(n)
    high, air = low[i, top], ((low > 0.002) & here).sum(1) * env.STEP
    lean = np.degrees(np.arccos(np.clip(-down[i, top, 2], -1, 1)))
    spin = np.abs(states[i, top, 1 + w.model.nq + 4])
    gone = np.abs(states[i, top, 1])
    stood = lean < 12
    rise = np.where(here, states[:, :, 1 + w.model.nq + 2], 0).max(1)      # how fast it leaves the floor
    score = high * 1000 + 20 * rise - 0.25 * np.clip(lean - 6, 0, None) - 0.8 * np.clip(spin - 1, 0, None) - 40 * np.clip(gone - 0.03, 0, None)
    return score, high, air, stood, gone, states


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=25)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--robots", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--varied", action="store_true", help="on robots that are not quite like the model, each try on eight of them")
    a = p.parse_args()
    w = env.Gait(a.robots * (8 if a.varied else 1), a.threads, calm=not a.varied, variants=8)
    r = np.random.default_rng(a.seed)
    mean, std = r.uniform(LOW * 0.7 + TOP * 0.3, LOW * 0.3 + TOP * 0.7), (TOP - LOW) / 3
    best = None
    for k in range(a.rounds):
        x = np.clip(mean + std * r.normal(size=(a.robots, len(mean))), LOW, TOP)
        if best is not None:
            x[0] = best[1]
        if a.varied:
            got = [v.reshape(a.robots, 8) for v in fly(w, np.repeat(x, 8, 0))[:5]]
            score, high, air, stood, gone = [v.mean(1) for v in got]
        else:
            score, high, air, stood, gone, _ = fly(w, x)
        top = np.argsort(-score)[:a.robots // 10]
        mean, std = 0.3 * mean + 0.7 * x[top].mean(0), 0.5 * std + 0.5 * x[top].std(0) + 0.02 * (TOP - LOW) * 0.95 ** k
        i = top[0]
        if best is None or score[i] > best[0]:
            best = (score[i], x[i].copy())
        print(f"{k:3} score {score[i]:6.1f}  feet {high[i] * 1000:5.1f} mm up for {air[i]:.2f} s  upright {stood[i]:.0%}  moved {gone[i] * 100:.0f} cm   {stood.mean():.0%} of all upright", flush=True)
    np.save(Path(__file__).resolve().parent / f"runs/hop{a.seed}.npy", best[1])
    print(np.round(best[1].reshape(4, 5), 3))
