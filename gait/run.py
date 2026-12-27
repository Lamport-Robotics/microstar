"""A run: small quick steps, and between two of them both feet are off the floor.

The legs do what they do in the walk, at a faster clock, and a wave comes on top of it that pushes
off harder and pulls the feet up. run_search.py found the wave. The network starts from the walk and
learns to stay on its feet with it. brain/run.dy has the same wave.
"""

import env
import numpy as np
from env import HEIGHT, RAD, STEP, Gait
from moves import block, leg

HZ = 2.76          # strides a second
FAST = 0.45         # m/s
RUNS = 0.28         # m/s, from here on it runs
FADE = 0.3          # seconds that the wave takes to come and to go
# the middle, once a stride (cos, sin) and twice a stride
KNEE = [0.978, 0.707, -0.569, 0.032, 0.204]
LEAN = [0.001, -0.281, 0.078, 0.018, -0.183]
TOES = [0.055, 0.124, -0.154, -0.193, 0.18]
ROLL = [-0.051, 0.039]            # only once a stride
WAVE = np.array(KNEE + LEAN + TOES + ROLL)
W_RUN = dict(lin=2.0, lag=-0.8, ang=2.0, veer=-7.0, alive=0.3, fly=15.0, light=2.5, double=-1.5, tilt=-8.0, head=-4.0, neck=-5.0, turnxy=-0.02, sunk=-0.4, flat=-1.0,
             slip=-1.0, bang=-0.2, torque=-0.4, rate=-0.05, vel=-2e-4, limit=-3.0, aside=-1.0)


def wave(p, phase):
    """What the run adds to the legs of the walk."""
    p, phase = np.atleast_2d(p), np.asarray(phase)
    out = np.zeros((len(phase), 14))
    for i, s in enumerate((phase, phase + np.pi)):
        turn = np.stack([np.ones_like(s), np.cos(s), np.sin(s), np.cos(2 * s), np.sin(2 * s)], 1)
        bend, lean, toes = ((p[:, 5 * k:5 * k + 5] * turn).sum(1) for k in range(3))
        roll = (p[:, 15:17] * turn[:, 1:3]).sum(1)
        zero = np.zeros_like(bend)
        joints = leg(bend, lean, roll, zero, zero, toes) - leg(*[zero] * 5)
        out[:, 9 * i:9 * i + 5] = joints if i == 0 else -joints
    return out


# the other way round, as in a mirror: the legs change places, and so does everything that has a side
OTHER = np.r_[9:14, 5:9, 0:5]
SIGN = np.array([-1.0] * 5 + [1, 1, -1, -1] + [-1.0] * 5)


def mirror(joints):
    return joints[:, OTHER] * SIGN


def mirrored(x):
    """What a robot in the mirror feels, and what the critic is told on top of it."""
    y = x.copy()
    y[:, [0, 2, 4, 49, 50, 53, 54, 55, 56]] *= -1
    for k in (6, 20, 34):
        y[:, k:k + 14] = mirror(x[:, k:k + 14])
    if x.shape[1] > 61:
        y[:, 62] *= -1
        y[:, 65:71] = x[:, [66, 65, 68, 67, 70, 69]] * [1, 1, 1, 1, -1, -1]
    return y


class Run(Gait):
    LOSS = 0.02, 0.13
    SHOW = ("fell", "ahead", "asked", "both_up", "gap", "double", "sunk", "tilt", "neck", "veer", "torque")

    def __init__(self, n=2048, *a, **k):
        self.amount, self.off = np.zeros(n), np.zeros(n)     # how much of a run it is, and how much too fast it turns to its left
        self.flip = np.arange(n) % 2 == 1        # these learn it in a mirror, so that no side is the better one
        super().__init__(n, *a, **k)
        self.flip &= not self.calm
        block(self)

    @property
    def HZ(self):
        return env.HZ + (HZ - env.HZ) * self.amount

    def order(self, idx):
        r, k = self.rng, len(idx)
        c = np.zeros((k, 3))
        kind = r.random(k)
        c[:, 0] = r.uniform(0.32, FAST, k)
        bend = kind < 0.6       # the program asks for a turn too when it drifts off its course
        c[bend, 2] = r.uniform(-1.1, 1.1, bend.sum())
        walks = kind > 0.8
        c[walks, 0] = r.uniform(0.1, 0.27, walks.sum())
        self.ask[idx], self.head[idx] = c, 0

    def reset(self, idx):
        super().reset(idx)
        k = len(idx)
        if not k:
            return
        # it may come out of a walk
        s, nq = self.state[idx], 1 + self.model.nq
        yaw, v = 2 * np.arctan2(s[:, 7], s[:, 4]), self.rng.uniform(0, 0.3, k)
        s[:, nq] += v * np.cos(yaw)
        s[:, nq + 1] += v * np.sin(yaw)
        self.state[idx], self.cmd[idx, 0], self.amount[idx] = s, v, 0
        self.off[idx] = 0

    def sight(self, noise):
        out = super().sight(noise)
        out[:, 57] = self.amount
        return out

    def observe(self):
        return tuple(np.where(self.flip[:, None], mirrored(x), x) for x in super().observe())

    def step(self, a):
        n, r = self.n, self.rng
        a = np.where(self.flip[:, None], mirror(a), a)
        was = self.state[:, 1 + self.model.nq + 2].copy()
        self.amount = np.clip(self.amount + np.where(self.cmd[:, 0] > RUNS, 1, -1) * STEP / FADE, 0, 1)
        f = self.act_on(a + self.amount[:, None] * wave(WAVE, self.phase))
        a, q = np.clip(a, -4, 4), f.q
        torque = np.clip(env.KP * (self.told[:, 1] - q), -env.PEAK, env.PEAK)
        self.off += 0.06 * (f.w[:, 2] - self.cmd[:, 2] - self.off)      # over a stride
        off = f.low > 0.002
        both = off.all(1)
        fore, aside = np.cos(f.yaw) * f.head[:, 0] + np.sin(f.yaw) * f.head[:, 1], -np.sin(f.yaw) * f.head[:, 0] + np.cos(f.yaw) * f.head[:, 1]
        miss = (f.vx - self.cmd[:, 0]) ** 2 + (f.vy - self.cmd[:, 1]) ** 2
        term = dict(
            lin=np.exp(-miss / 0.02), lag=np.sqrt(miss) / 0.2, ang=np.exp(-(f.w[:, 2] - self.cmd[:, 2]) ** 2 / 0.3), veer=np.abs(self.off), alive=np.ones(n),
            fly=both * np.clip(f.low.min(1) / 0.004, 0, 1) * self.amount, light=np.clip((was - f.vw[:, 2]) / STEP / 9.81 - 0.3, 0, 0.7) * self.amount, double=~off.any(1) * self.amount,
            tilt=(f.down[:, :2] ** 2 * [0.5, 1]).sum(1), head=fore ** 2 + aside ** 2, neck=(q[:, 5:9] ** 2).sum(1), turnxy=(f.w[:, :2] ** 2).sum(1),
            sunk=np.clip(HEIGHT - 0.004 - f.z, 0, 0.03) / 0.01, flat=((f.up ** 2 + f.roll ** 2) * f.touch).sum(1),
            slip=(f.slide ** 2 * f.touch).sum(1).clip(0, 4), bang=np.clip(f.vw[:, 2] - was - 0.25, 0, None) ** 2 * 10,
            torque=(torque ** 2).sum(1), rate=((a - self.last) ** 2).sum(1), vel=(f.v ** 2).sum(1), aside=np.abs(f.vy),
            limit=(np.clip(self.lo + RAD - q, 0, None) + np.clip(q - self.hi + RAD, 0, None)).sum(1))
        reward = sum(W_RUN[k] * x for k, x in term.items()) * STEP
        fell = (f.down[:, 2] > -0.7) | (f.z < 0.075)
        reward = np.where(fell, -5.0, np.clip(reward, -0.5, 1))
        timeout = (self.t >= env.EPISODE) & ~fell
        done = fell | timeout
        info = {k: float(x.mean()) for k, x in term.items()}
        runs = self.amount > 0.99
        some = lambda x: float(x[runs].mean()) if runs.any() else 0.0
        info |= dict(fell=float(fell.mean()), both_up=some(both), gap=float(f.low[both].min(1).mean() * 1000) if both.any() else 0.0,
                     ahead=some(f.vx), asked=some(self.cmd[:, 0]), sunk=some((HEIGHT - f.z) * 1000))
        self.feel, self.last = dict(up=f.up, gap=f.low, low=f.low), a
        self.track = dict(vx=f.vx, vy=f.vy, w=f.w, z=f.z, low=f.low, down=f.down)
        if not self.calm:
            hit = np.nonzero(r.random(n) < 1 / 200)[0]
            angle, hard = r.uniform(-np.pi, np.pi, len(hit)), r.uniform(0.05, 0.4, len(hit))
            self.state[hit, f.nq] += hard * np.cos(angle)
            self.state[hit, f.nq + 1] += hard * np.sin(angle)
            self.order(np.nonzero((self.t % 150 == 0) & ~done)[0])
        self.reset(np.nonzero(done)[0])
        return reward, done, timeout, info
