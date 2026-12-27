"""Two more things to learn: a hop on the spot, and falling and getting up.

The hop has a plan, four poses that hop_search.py found. The network adds what keeps it upright, and
is told how far the hop is (inputs 57 and 58). Getting up starts from the network that came with the
robot and is made softer in the fall and surer on a robot that is not quite like the model.
"""

import env
import mujoco
import numpy as np
from env import ANKLE, HEIGHT, HIP, HOME, KNEE, LEG, RAD, STEP, TALL, Gait, rotate, smooth, unrotate

# lean, bend, toes, neck and seconds of the crouch, the push, the flight and the landing
HOP = np.array([[-0.136, -1.900, -0.262, 0.599, 0.490], [-0.397, 0.800, 0.300, -0.600, 0.040],
                [0.083, -1.600, -0.400, 0.583, 0.120], [-0.200, -0.700, 0.000, 0.000, 0.300]])
RISE = 0.4          # seconds from the landing to standing tall
HOPS = float(HOP[:, 4].sum() + RISE)
W_HOP = dict(high=60.0, off=6.0, tilt=-14.0, turnxy=-0.04, spin=-0.3, drift=-0.8, alive=0.4, pose=-1.2, flat=-1.0, even=-0.4, bang=-0.6, torque=-0.15, rate=-0.05, vel=-2e-4, slip=-1.0, limit=-2.0)
W_RISE = dict(up=1.0, tall=1.2, pose=0.8, far=-1.2, calm=-0.25, bang=-0.8, head=-1.0, torque=-0.25, rate=-0.04, vel=-5e-4, limit=-2.0, drift=-0.4, feet=0.4)


def pose(lean, bend, toes, neck):
    thigh, shank = lean + bend / 2, lean - bend / 2
    left = np.array([LEG[0], LEG[1], HIP - thigh, KNEE - bend, ANKLE + shank - toes])
    return np.concatenate([left, [neck, neck, 0, 0], -left])


KEYS = np.array([pose(*k[:4]) for k in HOP])


def plan(t):
    """Where the joints are sent, `t` seconds into the hop. Standing tall before it and after it."""
    t = np.asarray(t, float)
    out, ends = np.tile(TALL, (len(t), 1)), np.cumsum(HOP[:, 4])
    s = smooth(t / (0.6 * HOP[0, 4]))[:, None]
    out = np.where(((t > 0) & (t < ends[0]))[:, None], TALL + (KEYS[0] - TALL) * s, out)
    for k in (1, 2, 3):
        out = np.where(((t >= ends[k - 1]) & (t < ends[k]))[:, None], KEYS[k], out)
    s = smooth((t - ends[3]) / RISE)[:, None]
    return np.where(((t >= ends[3]) & (t < HOPS))[:, None], KEYS[3] + (TALL - KEYS[3]) * s, out)


class Hop(Gait):
    SPREAD = 0.45       # it takes all that the motors have, so on a much weaker robot there is no hop to learn
    SHOW = ("fell", "top", "off", "high", "tilt", "drift", "bang", "torque")

    def reset(self, idx):
        super().reset(idx)
        if not hasattr(self, "hop"):
            self.hop, self.best, self.tops = np.full(self.n, -1.0), np.zeros(self.n), 0.0
        k = len(idx)
        s = np.tile(self.s0[0], (k, 1))
        yaw = self.rng.uniform(-np.pi, np.pi, k)
        s[:, 4], s[:, 7] = np.cos(yaw / 2), np.sin(yaw / 2)
        s[:, self.q] += self.rng.uniform(-0.05, 0.05, (k, 14))
        self.state[idx], self.told[idx] = s, s[:, None, self.q]
        self.ask[idx], self.cmd[idx], self.head[idx] = 0, 0, 0
        self.hop[idx] = -self.rng.uniform(0.3, 1.2, k)      # seconds until it starts
        self.best[idx] = 0

    def order(self, idx):
        self.ask[idx], self.head[idx] = 0, 0

    def sight(self, noise):
        out = super().sight(noise)
        u = np.clip(self.hop / HOPS, 0, 1)
        out[:, 57], out[:, 58] = u, 4 * u * (1 - u)
        return out

    def step(self, a):
        n, r = self.n, self.rng
        fall = self.state[:, 1 + self.model.nq + 2].copy()
        f = self.act_on(a + plan(self.hop) - TALL)
        a = np.clip(a, -4, 4)
        self.hop += STEP
        ends = np.cumsum(HOP[:, 4])
        fly = (self.hop > ends[1]) & (self.hop < ends[2] + 0.04)
        quiet = (self.hop < 0) | (self.hop > HOPS - 0.1)
        jump = (self.hop > 0) & ~quiet
        self.best = np.maximum(self.best * (self.hop > 0), f.low.min(1) * fly)
        torque = np.clip(env.KP * (self.told[:, 1] - f.q), -env.PEAK, env.PEAK)
        after = np.where(quiet, 1.0, 0.15)
        push = (self.hop > ends[0]) & (self.hop < ends[2])
        term = dict(
            off=np.clip(f.vw[:, 2], 0, 0.6) * push, high=np.clip(f.low.min(1) / 0.015, 0, 1.2) * fly, tilt=(f.down[:, :2] ** 2).sum(1), turnxy=(f.w[:, :2] ** 2).sum(1),
            spin=f.w[:, 2] ** 2, drift=np.hypot(f.vx, f.vy) / 0.2, alive=np.ones(n),
            pose=((f.q - TALL) ** 2).sum(1) * after, flat=((f.up ** 2 + f.roll ** 2) * f.touch).sum(1) * 4 * (self.hop > ends[2] + 0.06),
            even=np.abs(f.low[:, 0] - f.low[:, 1]) / 0.01, bang=np.clip(np.abs(f.vw[:, 2] - fall) - 0.25, 0, None) ** 2 * 10 * (self.hop > ends[2]),
            torque=(torque ** 2).sum(1), rate=((a - self.last) ** 2).sum(1), vel=(f.v ** 2).sum(1), slip=(f.slide ** 2 * f.touch).sum(1).clip(0, 4) * ~jump,
            limit=(np.clip(self.lo + RAD - f.q, 0, None) + np.clip(f.q - self.hi + RAD, 0, None)).sum(1))
        reward = sum(W_HOP[k] * x for k, x in term.items()) * STEP
        fell = (f.down[:, 2] > -0.6) | (f.z < 0.05)
        reward = np.where(fell, -2.0, np.clip(reward, -0.5, 1))
        over = self.hop > HOPS + 0.8
        timeout = (self.t >= 400) & over & ~fell
        done = fell | timeout
        landed = over & ~done
        if (over | fell).any():
            self.tops = 0.95 * self.tops + 0.05 * float(self.best[over | fell].mean())
        self.hop[landed] = -r.uniform(0.02, 0.6, landed.sum())
        info = {k: float(x.mean()) for k, x in term.items()} | dict(fell=float(fell.mean()), top=self.tops * 1000)
        self.feel, self.last = dict(up=f.up, gap=f.low, low=f.low), a
        hit = np.nonzero(r.random(n) < 1 / 300)[0]
        angle, hard = r.uniform(-np.pi, np.pi, len(hit)), r.uniform(0.03, 0.3, len(hit))
        self.state[hit, f.nq] += hard * np.cos(angle)
        self.state[hit, f.nq + 1] += hard * np.sin(angle)
        self.reset(np.nonzero(done)[0])
        return reward, done, timeout, info


class Rise(Gait):
    WHOLE = True
    LOW = 0.1125        # how high it stands when it has got up; the walk makes it taller
    SHOW = ("stands", "quick", "up", "tall", "pose", "far", "bang", "head", "torque")

    def reset(self, idx):
        super().reset(idx)
        r, k = self.rng, len(idx)
        if not hasattr(self, "rose"):
            self.rose, self.length, self.stood, self.took = np.zeros(self.n), np.full(self.n, 300), 0.0, 6.0
        nq = 1 + self.model.nq
        s = np.tile(self.s0[0], (k, 1))
        lies = r.random(k) < 0.55
        # lying in any way, dropped from a few centimetres
        quat = r.normal(size=(k, 4))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        yaw = r.uniform(-np.pi, np.pi, k)
        up = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
        s[:, 4:8] = np.where(lies[:, None], quat, up)
        s[lies, 3] = r.uniform(0.11, 0.17, lies.sum())
        loose = np.clip(TALL + r.normal(0, 0.6, (k, 14)), self.lo + 2 * RAD, self.hi - 2 * RAD)
        s[:, self.q] = np.where(lies[:, None], loose, s[:, self.q] + r.uniform(-0.15, 0.15, (k, 14)))
        # or on its way down, after somebody knocked it
        way, hard = r.uniform(-np.pi, np.pi, k), r.uniform(0.7, 1.8, k) * ~lies
        s[:, nq], s[:, nq + 1] = hard * np.cos(way), hard * np.sin(way)
        tip = r.uniform(1, 6, k) * ~lies
        world = np.stack([-np.sin(way) * tip, np.cos(way) * tip, 0 * tip], 1)
        s[:, nq + 3:nq + 6] = unrotate(s[:, 4:8], world)
        self.state[idx], self.told[idx] = s, s[:, None, self.q]
        self.ask[idx], self.cmd[idx], self.head[idx] = 0, 0, 0
        self.rose[idx] = 0

    def order(self, idx):
        self.ask[idx], self.head[idx] = 0, 0

    def step(self, a):
        n, r = self.n, self.rng
        before = self.state[:, 1 + self.model.nq:4 + self.model.nq].copy()
        p = self.see["head_roll_pos"] + 2
        high = np.nan_to_num(self.sensors[:, -1, p]).copy()
        f = self.act_on(a)
        a = np.clip(a, -4, 4)
        torque = np.clip(env.KP * (self.told[:, 1] - f.q), -env.PEAK, env.PEAK)
        upright = -f.down[:, 2]
        near = smooth((upright - 0.7) / 0.25)
        head = f.sd[:, -1, p]
        knock = np.linalg.norm(f.vw - before, axis=1)
        tall = near * np.exp(-((f.z - self.LOW) / 0.018) ** 2)
        term = dict(
            up=(upright + 1) / 2, tall=tall, pose=near * np.exp(-((f.q - HOME) ** 2).sum(1) / 1.0), far=near * np.abs(f.q - HOME).mean(1), calm=near * ((f.w ** 2).sum(1) * 0.05 + np.abs(f.v).sum(1) * 0.03),
            bang=np.clip(knock - 0.35, 0, None) ** 2 * 5, head=np.clip((high - head) / STEP - 0.3, 0, None) * (head < 0.07) * (self.t > 2),
            torque=(torque ** 2).sum(1), rate=((a - self.last) ** 2).sum(1), vel=(f.v ** 2).sum(1),
            limit=(np.clip(self.lo + RAD - f.q, 0, None) + np.clip(f.q - self.hi + RAD, 0, None)).sum(1),
            drift=near * np.hypot(f.vx, f.vy) / 0.2, feet=near * f.touch.mean(1))
        reward = np.clip(sum(W_RISE[k] * x for k, x in term.items()) * STEP, -0.5, 1)
        up = (upright > 0.94) & (f.z > self.LOW - 0.012)
        first = up & (self.rose == 0)
        self.rose[first] = self.t[first]
        done = timeout = self.t >= self.length
        if done.any():
            self.stood = 0.95 * self.stood + 0.05 * float(up[done].mean())
            if (up & done).any():
                self.took = 0.95 * self.took + 0.05 * float(self.rose[up & done].mean() * STEP)
        info = {k: float(x.mean()) for k, x in term.items()} | dict(fell=float(1 - self.stood), stands=self.stood, quick=self.took)
        self.feel, self.last = dict(up=f.up, gap=f.low, low=f.low), a
        self.reset(np.nonzero(done)[0])
        return reward, done, timeout, info


WORLDS, WEIGHTS = dict(walk=Gait, hop=Hop, rise=Rise), dict(walk=env.W, hop=W_HOP, rise=W_RISE)
