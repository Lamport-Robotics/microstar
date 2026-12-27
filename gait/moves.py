"""Two more skills on the spot: a body that follows a posture, and a kick with either foot.

Both have a plan of where every joint goes, and the network adds what keeps the robot on its feet, as
in the hop. The plans are written down a second time in brain/sway.dy and brain/kick.dy.
"""

import env
import mujoco
import numpy as np
from env import ANKLE, HEIGHT, HIP, KNEE, LEG, RAD, STEP, TALL, Gait, rotate, smooth

LONG, WIDE = 0.108, 0.0175      # a straight leg, and from the middle of the trunk to where a leg hangs, m
MOST = np.array([1.5, 0.13, 0.28, 0.28])        # crouch, tip, bow and twist, rad
LEAST = np.array([0.0, -0.13, -0.2, -0.28])
W_SWAY = dict(near=2.0, off=-5.0, body=2.0, tall=0.8, head=0.8, flat=-1.5, lost=-0.8, slip=-1.5, drift=-0.6, turnxy=-0.015, torque=-0.12, rate=-0.05, vel=-2e-4, limit=-2.0, alive=0.2)


def leg(crouch, lean, tip, bow, twist, up=0.0):
    """Five joints of a left leg. `crouch` folds the knee, `lean` puts the foot in front of the hip."""
    thigh, shank = lean - crouch / 2, lean + crouch / 2
    return np.stack([LEG[0] + twist, LEG[1] - tip, HIP - thigh - bow, KNEE + crouch, ANKLE + shank - up], -1)


def posture(p):
    """Where the joints are for a crouch, a tip to the right, a bow and a twist to the left, both feet flat."""
    crouch, tip, bow, twist = np.asarray(p, float).T
    down = LONG * (1 - np.cos(crouch / 2))
    legs = []
    for side in (1, -1):
        d = np.clip(down - side * WIDE * np.sin(tip), 0, 0.05)
        fold = 2 * np.arccos(1 - d / LONG)
        lean = 0.7 * bow + side * WIDE * np.sin(twist) / LONG
        legs.append(leg(fold, lean, side * tip, bow, side * twist))
    out = np.zeros((len(crouch), 14))
    out[:, :5], out[:, 9:] = legs[0], -legs[1]
    return out


def block(world):
    """A hip rolls inward only 8 degrees from standing tall, and then its bracket is at the trunk. The
    program doesn't know that, so the goals may still go past it."""
    for m in {id(m): m for m in [world.model, *world.models]}.values():
        m.joint("left_hip_roll").range[1] = LEG[1] + 9 * RAD
        m.joint("right_hip_roll").range[0] = -LEG[1] - 9 * RAD


def lying(p):
    """Where down is, seen from a trunk that tips and bows."""
    tip, bow = p[:, 1], p[:, 2]
    return np.stack([np.sin(bow), -np.cos(bow) * np.sin(tip), -np.cos(bow) * np.cos(tip)], 1)


def tail(info, f):
    return info | dict(fell=float(f.mean()))


class Sway(Gait):
    LOSS = 0.02, 0.13       # with less, it falls in the full simulator, where a servo under load rubs more
    SHOW = ("fell", "near", "off", "body", "head", "lost", "slip", "torque")

    def reset(self, idx):
        super().reset(idx)
        n, k, r = self.n, len(idx), self.rng
        if not hasattr(self, "want"):
            block(self)
            self.want, self.kind, self.size4, self.hz = np.zeros((n, 4)), np.zeros(n, int), np.zeros((n, 4)), np.zeros((n, 4))
            self.at, self.quick, self.left = np.zeros((n, 4)), np.full(n, 0.1), np.zeros(n)
            self.head_size, self.head_hz, self.head_at = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4))
        if not k:
            return
        s = np.tile(self.s0[0], (k, 1))
        yaw = r.uniform(-np.pi, np.pi, k)
        s[:, 4], s[:, 7] = np.cos(yaw / 2), np.sin(yaw / 2)
        s[:, self.q] += r.uniform(-0.05, 0.05, (k, 14))
        self.state[idx], self.told[idx] = s, s[:, None, self.q]
        self.cmd[idx], self.ask[idx], self.want[idx], self.head[idx] = 0, 0, 0, 0
        self.fresh(idx)
        self.kind[idx] = 0          # it always begins by standing
        self.left[idx] = r.uniform(0.2, 0.8, k)

    def order(self, idx):
        self.ask[idx] = 0

    def fresh(self, idx):
        r, k = self.rng, len(idx)
        self.kind[idx] = r.choice(3, k, p=[0.15, 0.4, 0.45])        # stands, holds something, moves to a beat
        size = r.uniform(LEAST, MOST, (k, 4)) * (r.random((k, 4)) < 0.6)
        beat = r.uniform(0.6, 1.3, k)[:, None]
        self.size4[idx] = size
        self.hz[idx] = beat * r.choice([0.5, 1.0], (k, 4)) * [2, 1, 1, 1]       # the knees bend on every beat, the rest on every other
        self.at[idx] = r.uniform(0, 2 * np.pi, (k, 4))
        self.quick[idx] = np.exp(r.uniform(np.log(0.05), np.log(0.6), k))
        self.left[idx] = r.uniform(1.0, 4.0, k)
        self.head_size[idx] = r.uniform(-1, 1, (k, 4)) * [0.35, 0.45, 1.0, 0.26] * (r.random((k, 4)) < 0.6)
        self.head_hz[idx], self.head_at[idx] = beat * r.choice([0.5, 1.0, 2.0], (k, 4)), r.uniform(0, 2 * np.pi, (k, 4))

    def sight(self, noise):
        out = super().sight(noise)
        if hasattr(self, "want"):       # it sees its joints and what is down as if it stood tall
            out[:, 57:61] = self.want
            out[:, 6:20] -= posture(self.want) - TALL
            out[:, 3:6] -= lying(self.want) - [0, 0, -1]
        return out

    def step(self, a):
        n = self.n
        plan = posture(self.want)
        f = self.act_on(a + plan - TALL)
        a = np.clip(a, -4, 4)
        legs = f.q - plan
        legs[:, 5:9] = 0
        crouch, tip, bow, twist = self.want.T
        down = lying(self.want)
        torque = np.clip(env.KP * (self.told[:, 1] - f.q), -env.PEAK, env.PEAK)
        headq = f.q[:, 5:9] - self.head
        term = dict(
            near=np.exp(-(legs ** 2).sum(1) / 0.06), off=np.abs(legs).mean(1), body=np.exp(-((f.down - down) ** 2).sum(1) / 0.008),
            tall=np.exp(-((f.z - HEIGHT + LONG * (1 - np.cos(crouch / 2))) / 0.008) ** 2), head=np.exp(-(headq ** 2 * [1, 0.7, 0.5, 1]).sum(1) / 0.05),
            flat=(f.up ** 2 + f.roll ** 2).sum(1) * 4, lost=(~f.touch).sum(1), slip=(f.slide ** 2).sum(1).clip(0, 4), drift=np.hypot(f.vx, f.vy) / 0.2,
            turnxy=(f.w[:, :2] ** 2).sum(1), torque=(torque ** 2).sum(1), rate=((a - self.last) ** 2).sum(1), vel=(f.v ** 2).sum(1),
            limit=(np.clip(self.lo + RAD - f.q, 0, None) + np.clip(f.q - self.hi + RAD, 0, None)).sum(1), alive=np.ones(n))
        reward = sum(W_SWAY[k] * x for k, x in term.items()) * STEP
        fell = (f.down[:, 2] > -0.7) | (f.z < 0.06)
        reward = np.where(fell, -4.0, np.clip(reward, -0.5, 1))
        timeout = (self.t >= 600) & ~fell
        done = fell | timeout
        info = tail({k: float(x.mean()) for k, x in term.items()}, fell)
        self.feel, self.last = dict(up=f.up, gap=f.low, low=f.low), a
        shove(self, f, 0.3)
        self.reset(np.nonzero(done)[0])
        self.follow()
        return reward, done, timeout, info

    def follow(self):
        """The posture for the next round."""
        t = self.t * STEP
        self.left -= STEP
        self.fresh(np.nonzero(self.left < 0)[0])
        moves, holds = (self.kind == 2)[:, None], (self.kind == 1)[:, None]
        wave = np.sin(2 * np.pi * self.hz * t[:, None] + self.at)
        # knees go down and up again, the rest goes to both sides
        goal = np.where(moves, self.size4 * np.concatenate([0.35 + 0.35 * wave[:, :1], wave[:, 1:]], 1), self.size4 * holds)
        goal[:, 0] = np.where(moves[:, 0], np.minimum(goal[:, 0], 0.9), goal[:, 0])
        rate = np.where(moves[:, 0], 0.35, STEP / self.quick)[:, None].clip(0, 0.35)
        self.want += rate * (goal - self.want)
        look = np.where(moves, self.head_size * np.sin(2 * np.pi * self.head_hz * t[:, None] + self.head_at) * 0.7, self.head_size * holds)
        self.head += rate * (look - self.head)


def shove(w, f, most):
    if w.calm:
        return
    hit = np.nonzero(w.rng.random(w.n) < 1 / 300)[0]
    way, hard = w.rng.uniform(-np.pi, np.pi, len(hit)), w.rng.uniform(0.03, most, len(hit))
    w.state[hit, f.nq] += hard * np.cos(way)
    w.state[hit, f.nq + 1] += hard * np.sin(way)


# The kick with the left foot. For each part: the kicking leg's crouch, lean and toes, the other leg's
# crouch and lean, the tip of the trunk to the other side, and how long it lasts.
KICK = np.array([
    [0.05, 0.00, 0.00, 0.60, 0.00, 0.13, 0.36],      # over to the other foot
    [0.90, -0.36, 0.00, 0.25, 0.00, 0.13, 0.20],     # back
    [0.45, 0.60, 0.05, 0.20, 0.03, 0.13, 0.13],      # the kick
    [0.85, 0.20, 0.05, 0.25, 0.03, 0.13, 0.14],      # folds again
    [0.10, 0.00, 0.00, 0.35, 0.00, 0.08, 0.20],      # down
])
ENDS = np.cumsum(KICK[:, 6])
STANDS = 0.45                   # back to standing tall
KICKS = float(ENDS[-1] + STANDS)
AHEAD = 0.055                   # where the toes meet the ball, in front of where the trunk was, m
W_KICK = dict(hit=14.0, sweep=1.2, like=1.5, lifted=1.5, straight=-2.0, scuff=-1.0, tilt=-6.0, turnxy=-0.03, spin=-0.25, drift=-0.5, alive=0.4, pose=-1.0, flat=-1.0, slip=-1.0,
              torque=-0.15, rate=-0.05, vel=-2e-4, limit=-2.0, back=-3.0)


def poses():
    out = []
    for fold, lean, up, fold2, lean2, tip, _ in KICK:
        out.append(np.concatenate([leg(fold, lean, tip, 0, 0, up), np.zeros(4), -leg(fold2, lean2, -tip, 0, 0)]))
    return np.array(out)


def mirror(q):
    """The same pose the other way round."""
    q = np.asarray(q)
    out = np.empty_like(q)
    out[..., :5], out[..., 9:] = -q[..., 9:], -q[..., :5]
    out[..., 5:7], out[..., 7:9] = q[..., 5:7], -q[..., 7:9]
    return out


KEYS = poses()


def kick(t, side):
    """Where the joints are sent, `t` seconds into a kick with the left (1) or right (-1) foot."""
    t = np.asarray(t, float)
    out = np.tile(TALL, (len(t), 1))
    begins, last = 0.0, TALL
    for k, key in enumerate(KEYS):
        s = smooth((t - begins) / (KICK[k, 6] * (0.6 if k in (0, 4) else 0.5)))[:, None]
        out = np.where(((t > begins) & (t <= ENDS[k]))[:, None], last + (key - last) * s, out)
        begins, last = ENDS[k], key
    s = smooth((t - ENDS[-1]) / STANDS)[:, None]
    out = np.where(((t > ENDS[-1]) & (t < KICKS))[:, None], last + (TALL - last) * s, out)
    return np.where(np.reshape(side, (-1, 1)) > 0, out, mirror(out))


def tips(t, side):
    """How far the trunk tips to its right on the way."""
    at, to = np.concatenate([[0], ENDS, [KICKS]]), np.concatenate([[0], KICK[:, 5], [0]])
    return np.interp(t, at, to) * side


LEGS = np.array([1.0] * 5 + [0.2] * 4 + [1.0] * 5)


class Kick(Gait):
    LOSS = 0.03, 0.15
    SPREAD = 0.6
    SHOW = ("fell", "speed", "hit", "like", "lifted", "straight", "scuff", "tilt", "drift", "torque")
    MIDWAY = 0.35      # of all starts are in the middle of a kick

    def reset(self, idx):
        super().reset(idx)
        n, k, r = self.n, len(idx), self.rng
        if not hasattr(self, "kick"):
            block(self)
            self.kick, self.side, self.best, self.tops = np.full(n, -1.0), np.ones(n), np.zeros(n), 0.0
            self.from_x, self.from_yaw = np.zeros((n, 2)), np.zeros(n)
            self.tall = self.heights()
        if not k:
            return
        s = np.tile(self.s0[0], (k, 1))
        yaw = r.uniform(-np.pi, np.pi, k)
        s[:, 4], s[:, 7] = np.cos(yaw / 2), np.sin(yaw / 2)
        s[:, self.q] += r.uniform(-0.05, 0.05, (k, 14))
        self.state[idx], self.told[idx] = s, s[:, None, self.q]
        self.ask[idx], self.cmd[idx], self.head[idx] = 0, 0, 0
        self.again(idx, 0.3, 1.0)
        mid = idx[r.random(k) < self.MIDWAY]
        if len(mid):
            t = r.uniform(0.1, ENDS[3], len(mid))
            self.kick[mid] = t
            tip = tips(t, self.side[mid])
            s = self.state[mid]
            s[:, self.q] = kick(t, self.side[mid]) + r.uniform(-0.04, 0.04, (len(mid), 14))
            s[:, 4:8] = np.stack([np.cos(tip / 2), np.sin(tip / 2), 0 * tip, 0 * tip], 1)
            s[:, 3] = np.interp(t, *self.tall) + 0.001
            s[:, 1:3] = 0
            self.state[mid], self.told[mid] = s, s[:, None, self.q]
            self.from_x[mid], self.from_yaw[mid] = 0, 0

    def heights(self):
        """How high the trunk is when the lower foot of the plan is on the floor."""
        times = np.arange(0, KICKS, STEP)
        q, tip = kick(times, np.ones(len(times))), tips(times, 1.0)
        z = []
        for a, t in zip(q, tip):
            self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[self.q - 1] = 0, [np.cos(t / 2), np.sin(t / 2), 0, 0], a
            mujoco.mj_forward(self.model, self.d)
            z.append(-min((self.sole[i] @ self.d.body(n).xmat.reshape(3, 3).T + self.d.body(n).xpos)[:, 2].min() for i, n in enumerate(("left_foot", "right_foot"))))
        return times, np.array(z)

    def again(self, idx, lo, hi):
        self.kick[idx] = -self.rng.uniform(lo, hi, len(idx))
        self.side[idx] = self.rng.choice([-1.0, 1.0], len(idx))
        self.best[idx] = 0

    def order(self, idx):
        self.ask[idx], self.head[idx] = 0, 0

    def sight(self, noise):
        out = super().sight(noise)
        u = np.clip(self.kick / KICKS, 0, 1)
        out[:, 57], out[:, 58] = u, 4 * u * (1 - u)
        out[:, 59] = self.side * (self.kick > 0) * (self.kick < KICKS)
        return out

    def step(self, a):
        n, r = self.n, self.rng
        f = self.act_on(a + kick(self.kick, self.side) - TALL)
        a = np.clip(a, -4, 4)
        t0 = self.kick.copy()
        self.kick += STEP
        begins = (t0 <= 0) & (self.kick > 0)
        self.from_x[begins], self.from_yaw[begins] = self.state[begins, 1:3], f.yaw[begins]
        on = (self.kick > 0) & (self.kick < KICKS)
        air = (self.kick > ENDS[0] + 0.04) & (self.kick < ENDS[3])
        hits = (self.kick > ENDS[1]) & (self.kick < ENDS[2] + 0.06)
        # the tip of the toes of the kicking foot, seen from where the kick began
        foot, i = np.where(self.side > 0, 0, 1), np.arange(n)
        c, s = np.cos(self.from_yaw), np.sin(self.from_yaw)
        toe = np.zeros((2, 2, n, 3))
        for k, name in enumerate(("left_foot", "right_foot")):
            p, o = self.see[f"{name}_pos"], self.see[f"{name}_quat"]
            tip = (self.sole[k][2] + self.sole[k][3]) / 2 + self.toe[k][0] * 0.006
            for j, tick in enumerate((0, -1)):
                toe[k, j] = f.sd[:, tick, p:p + 3] + rotate(f.sd[:, tick, o:o + 4], np.broadcast_to(tip, (n, 3)))
        now, was = toe[foot, 1, i], toe[foot, 0, i]
        v = (now - was) / 0.015
        ahead = c * (now[:, 0] - self.from_x[:, 0]) + s * (now[:, 1] - self.from_x[:, 1])
        aside = -s * (now[:, 0] - self.from_x[:, 0]) + c * (now[:, 1] - self.from_x[:, 1])
        fast, slant = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]
        high = now[:, 2]
        good = np.exp(-((ahead - AHEAD) / 0.018) ** 2) * np.exp(-(np.clip(np.abs(high - 0.018) - 0.01, 0, None) / 0.006) ** 2)
        speed = np.clip(fast, 0, 1.6) * good * hits
        self.best = np.maximum(self.best, speed)
        torque = np.clip(env.KP * (self.told[:, 1] - f.q), -env.PEAK, env.PEAK)
        quiet = ~on | (self.kick > KICKS - 0.15)
        after = np.where(quiet, 1.0, 0.1)
        moved = np.hypot(self.state[:, 1] - self.from_x[:, 0], self.state[:, 2] - self.from_x[:, 1])
        plant = f.slide[i, 1 - foot] ** 2 * f.touch[i, 1 - foot]
        term = dict(
            hit=speed * 2, sweep=np.clip(fast, 0, 1.2) * hits, straight=hits * (np.abs(slant) + np.abs(aside - self.side * 0.043) * 20) * 0.5,
            scuff=air * f.touch[i, foot], tilt=f.down[:, 0] ** 2 + (f.down[:, 1] + np.sin(tips(self.kick, self.side) * on)) ** 2, turnxy=(f.w[:, :2] ** 2).sum(1), spin=f.w[:, 2] ** 2, drift=np.hypot(f.vx, f.vy) / 0.2,
            alive=np.ones(n), pose=((f.q - TALL) ** 2).sum(1) * after, like=np.exp(-((f.q - kick(self.kick, self.side)) ** 2 * LEGS).sum(1) / 0.5) * on,
            lifted=np.clip(f.low[i, foot] / 0.008, 0, 1) * air * (f.low[i, 1 - foot] < 0.004),
            flat=((f.up ** 2 + f.roll ** 2) * f.touch).sum(1) * 4, slip=plant.clip(0, 4) + quiet * (f.slide ** 2 * f.touch).sum(1).clip(0, 4),
            torque=(torque ** 2).sum(1), rate=((a - self.last) ** 2).sum(1), vel=(f.v ** 2).sum(1),
            limit=(np.clip(self.lo + RAD - f.q, 0, None) + np.clip(f.q - self.hi + RAD, 0, None)).sum(1), back=np.clip(moved - 0.03, 0, None) * on * 5)
        reward = sum(W_KICK[k] * x for k, x in term.items()) * STEP
        fell = (f.down[:, 2] > -0.6) | (f.z < 0.07)
        reward = np.where(fell, -2.0, np.clip(reward, -0.5, 1))
        over = self.kick > KICKS + 0.5
        timeout = (self.t >= 400) & over & ~fell
        done = fell | timeout
        if (over | fell).any():
            self.tops = 0.99 * self.tops + 0.01 * float(self.best[over | fell].mean())
        self.again(np.nonzero(over & ~done)[0], 0.02, 0.5)
        info = tail({k: float(x.mean()) for k, x in term.items()}, fell) | dict(speed=self.tops)
        self.feel, self.last = dict(up=f.up, gap=f.low, low=f.low), a
        shove(self, f, 0.25)
        self.reset(np.nonzero(done)[0])
        return reward, done, timeout, info
