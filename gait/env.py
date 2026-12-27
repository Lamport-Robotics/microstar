"""Many Microstars learning one upright walk at once, on the cores of a laptop.

It starts from the ready walk and is led away from it. The network keeps the 61 inputs and 14 outputs,
so the program in brain/ can run either one. Two inputs that the ready walk never uses (55 and 56)
carry the clock of the stride.
"""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from mujoco import rollout

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "brain"))

STEP, TICKS = 0.02, 4
RAD = np.pi / 180
LEGS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
NAMES = [f"left_{j}" for j in LEGS] + ["neck_pitch", "head_pitch", "head_yaw", "head_roll"] + [f"right_{j}" for j in LEGS]
SIDE = np.array([1.0] * 9 + [-1.0] * 5)     # the right leg turns the other way
HOME = np.array([-0.0107378652, -0.073631078, -0.386563152, 0, 0.386563152, 0.411106855, 0.349747628, 0, 0,
                 0.0107378652, 0.073631078, 0.386563152, 0, -0.386563152])
# Where a leg is straight: the hip, the knee and the ankle on one plumb line. The end stop of the knee
# is 11 degrees further, and that is all the forward bend there is.
HIP, KNEE, ANKLE = -58.32 * RAD, -58.83 * RAD, -0.51 * RAD
LEG = np.array([-0.0107378652, -0.073631078, HIP, KNEE, ANKLE])
TALL = np.concatenate([LEG, np.zeros(4), -LEG])
HZ, DOWN = 2.0, 0.58        # strides a second, and the share of one that a foot is on the floor
REACH = 0.108               # hip to sole, m
HEIGHT = 0.1223             # the trunk with straight legs, m
LIFT = 0.006                # m
FOLD = 6.5                  # how far the knee bends in the air, degrees. Below 0 it bends like a bird's
PAST = 0.0                  # how far past an end stop a goal may lie, rad. The real robot allows nothing
HUMAN = 1.0                 # 0 is how the ready walk holds itself, 1 is upright
EPISODE = 500
KP, KD, PEAK = 0.166 * 0.21832355753825228 * 15 * 1.0823163, 0.37865889463616276 ** 2 / 2.693919963478532 + 0.0017, 1.0823163
W = dict(lag=-1.2, lin=1.6, ang=1.0, alive=0.15, legs=1.5, legs_far=-6.0, foot=0.8, time=1.2, lift=-1.5, tilt=-20.0, head=-12.0, head_at=0.6, turnxy=-0.04,
         bob=-1.0, low=-0.5, bird=-3.0, hips=-1.5, slip=-1.5, torque=-0.4, rate=-0.05, vel=-4e-4, limit=-4.0, still=-0.4)


def build(whole=False):
    """The robot of brain/world.py with its motors as plain servos and three more things to measure.
    `whole` lets all of it touch the floor and not only the soles."""
    from microstar import infer_velocity as iv
    kept = {}
    old = mujoco.MjSpec.from_file

    class Spy(mujoco.MjSpec):
        @staticmethod
        def from_file(path):
            kept["spec"] = old(path)
            return kept["spec"]
    iv.mujoco.MjSpec, real = Spy, mujoco.MjSpec
    try:
        import world
        world.simulation(floor="full" if whole else None)
    finally:
        iv.mujoco.MjSpec = real
    s = kept["spec"]
    # one hull for each part that can lie on the floor is enough
    lies = ("trunk_base_ground", "hip_roll_ground", "hip_pitch_full_2", "hip_pitch_full_3", "knee_self", "foot_upper", "neck_pitch", "head_pitch_full_2",
            "head_bottom", "head_roll_ground", "head_roll_full_face", "mouth_ground")
    touches = lambda g: any(k in g.name for k in lies)
    # Only the soles and the floor, for speed. brain/world.py has the rest, and check.py runs there.
    weigh = s.compile().body_mass.copy()
    for g in list(s.geoms):
        if g.name.endswith("foot_collision") or (whole and touches(g)):
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                s.mesh(g.meshname).maxhullvert = 24
            g.contype, g.conaffinity = 1, 0
        elif g.name == "ground":
            g.contype, g.conaffinity = 0, 1
        else:
            s.delete(g)
    used = {g.meshname for g in s.geoms}
    for mesh in list(s.meshes):
        if mesh.name not in used:
            s.delete(mesh)
    for name in ("left_foot", "right_foot", "head_roll"):
        for kind, tag in ((mujoco.mjtSensor.mjSENS_FRAMEPOS, "pos"), (mujoco.mjtSensor.mjSENS_FRAMEQUAT, "quat")):
            s.add_sensor(name=f"{name}_{tag}", type=kind, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=name)
    m = s.compile()
    assert np.allclose(m.body_mass, weigh)
    m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = KP, -KP, 0
    m.actuator_forcerange[:] = -PEAK, PEAK
    m.dof_damping[6:], m.dof_frictionloss[6:] = KD, 0.03
    m.opt.iterations, m.opt.ls_iterations, m.opt.tolerance = 5, 8, 1e-6
    return m


def unrotate(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2 * np.cross(v, u)
    return v + w * t + np.cross(t, u)


def rotate(q, v):
    return unrotate(q * [1, -1, -1, -1], v)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def shares(phase):
    """Where the left and the right foot are in their stride: on the floor until DOWN, then in the air."""
    return (np.asarray(phase)[..., None] / (2 * np.pi) + [0, 0.5]) % 1


def stride(share, ahead):
    """How a person moves a leg, for a walk of `ahead` m/s: the hip, knee and ankle of a left leg, and
    how far the toes point up."""
    a = np.clip(ahead * DOWN / HZ / (2 * REACH), -0.45, 0.45)[..., None]
    u = np.clip((share - DOWN) / (1 - DOWN), 0, 1)
    leg = np.where(share < DOWN, a * (1 - 2 * share / DOWN), -a * np.cos(np.pi * u))     # ahead is positive
    bend = (3 + FOLD * np.sin(np.pi * u) ** 2) * RAD
    w = np.clip(ahead / 0.2, 0, 1)[..., None]
    heel, toe = 11 * RAD * w, 18 * RAD * w      # lands on the heel, leaves on the toes
    up = np.where(share < DOWN, heel * (1 - smooth(share / 0.12)) - toe * smooth((share - 0.4) / (DOWN - 0.4)),
                  -toe + (toe + heel) * smooth(u / 0.7))
    thigh, shank = leg + bend / 2, leg - bend / 2
    return np.stack([HIP - thigh, KNEE - bend, ANKLE + shank - up], -1), up


class Gait:
    na, n_obs, n_priv = 14, 61, 61 + 10
    WHOLE = False
    SPREAD = 1.0        # how far the robots may be from the model
    LOSS = 0.01, 0.09   # friction in the servos, Nm
    HZ = HZ

    def __init__(self, n=2048, threads=6, seed=0, variants=96, calm=False):
        self.n, self.rng, self.calm = n, np.random.default_rng(seed), calm
        r = self.rng
        self.model = m = build(self.WHOLE)
        self.act = np.array([m.actuator(j).id for j in NAMES])
        self.q = 1 + np.array([m.joint(j).qposadr[0] for j in NAMES])
        self.dof = np.array([m.joint(j).dofadr[0] for j in NAMES])
        self.v = 1 + m.nq + self.dof
        self.lo, self.hi = np.array([m.joint(j).range for j in NAMES]).T
        self.see = {f"{b}_{t}": int(m.sensor(f"{b}_{t}").adr[0]) for b in ("left_foot", "right_foot", "head_roll") for t in ("pos", "quat")}
        kinds = [copy.copy(m) for _ in range(1 if calm else min(variants, n))]
        self.d = d = mujoco.MjData(m)
        near = lambda lo, hi, mid=1.0, size=None: mid + (r.uniform(lo, hi, size) - mid) * self.SPREAD
        for k in kinds[:0 if calm else None]:
            k.geom_friction[:, 0] = r.uniform(0.6, 1.25)
            k.body_mass[:] = m.body_mass * r.uniform(0.92, 1.08, m.nbody)
            k.body_inertia[:] = m.body_inertia * (k.body_mass / np.maximum(m.body_mass, 1e-9))[:, None]
            head = m.body("head_roll").id
            k.body_ipos[head] = m.body_ipos[head] + r.uniform(-0.004, 0.004, 3)
            trunk = m.body("trunk_base").id
            k.body_ipos[trunk] = m.body_ipos[trunk] + r.uniform(-0.004, 0.004, 3)
            k.dof_frictionloss[self.dof] = near(*self.LOSS, 0.03) * r.uniform(0.8, 1.2, 14)
            k.dof_damping[self.dof] = KD * near(0.85, 1.2, size=14)
            g = KP * near(0.85, 1.1) * near(0.95, 1.05, size=14)
            k.actuator_gainprm[:, 0], k.actuator_biasprm[:, 1] = g, -g
            p = PEAK * near(0.8, 1.05)
            k.actuator_forcerange[:] = -p, p
            # a floor that is not level, up to 3 degrees
            slope, way = r.uniform(0, 3 * RAD * self.SPREAD), r.uniform(0, 2 * np.pi)
            k.opt.gravity[:] = 9.81 * np.array([np.sin(slope) * np.cos(way), np.sin(slope) * np.sin(way), -np.cos(slope)])
            mujoco.mj_setConst(k, d)
        self.pull = np.array([k.opt.gravity / np.linalg.norm(k.opt.gravity) for k in kinds])[np.arange(n) % len(kinds)]
        self.models = [kinds[i % len(kinds)] for i in range(n)]
        self.pool, self.datas = rollout.Rollout(nthread=threads), [mujoco.MjData(m) for _ in range(threads)]
        # corners of the soles, from the foot frame
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        self.sole, self.toe = [], []
        for side in ("left", "right"):
            g, b = m.geom(f"{side}_foot_collision").id, m.body(f"{side}_foot").id
            k = m.geom_dataid[g]
            at = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            lo, hi = at.min(0), at.max(0)
            xy = [(x, y) for x in (lo[0] + 0.006, hi[0] - 0.006) for y in (lo[1] + 0.006, hi[1] - 0.006)]
            R = d.xmat[b].reshape(3, 3)
            self.sole.append((np.array([[x, y, lo[2]] for x, y in xy]) - d.xpos[b]) @ R)
            self.toe.append((R.T @ [1, 0, 0], R.T @ [0, 1, 0]))
        H = d.body("head_roll").xmat.reshape(3, 3)
        # the head is level when it is level with the neck upright
        d.qpos[self.q - 1] = TALL
        mujoco.mj_forward(m, d)
        self.head_up = d.body("head_roll").xmat.reshape(3, 3).T @ [0, 0, 1]
        self.size = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.s0 = np.zeros((2, self.size))
        for i, (q, z) in enumerate(((TALL, HEIGHT + 0.002), (HOME, 0.1125))):
            mujoco.mj_resetData(m, d)
            d.qpos[2], d.qpos[3], d.qpos[self.q - 1] = z, 1, q
            mujoco.mj_getState(m, d, self.s0[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.zeros((n, self.size))
        self.states, self.sensors = np.zeros((n, TICKS, self.size)), np.zeros((n, TICKS, m.nsensordata))
        self.told = np.tile(TALL, (n, 3, 1))        # the last three goals, the newest first
        self.lag = np.zeros(n, int)
        self.zero, self.level = np.zeros((n, 14)), np.zeros((n, 3))     # how far a servo's zero and the gyro board are off
        self.last, self.cmd, self.head = np.zeros((n, 14)), np.zeros((n, 3)), np.zeros((n, 4))
        self.ask, self.old_v = np.zeros((n, 3)), np.zeros((n, 14))
        self.phase, self.t = np.zeros(n), np.zeros(n, int)
        self.feel = dict(up=np.zeros((n, 2)), gap=np.zeros((n, 2)), low=np.ones((n, 2)))
        self.reset(np.arange(n))
        self.t[:] = r.integers(0, EPISODE, n)

    def order(self, idx):
        """Somebody wants something else."""
        r, k = self.rng, len(idx)
        c = np.stack([r.uniform(-0.12, 0.3, k), r.uniform(-0.1, 0.1, k), r.uniform(-0.9, 0.9, k)], 1)
        kind = r.random(k)
        ahead = kind < 0.4
        c[ahead, 0], c[ahead, 1:] = r.uniform(0.08, 0.3, ahead.sum()), 0
        c[(kind > 0.4) & (kind < 0.5), :2] = 0
        c[(kind > 0.5) & (kind < 0.6), 2] = 0
        aside = (kind > 0.7) & (kind < 0.85)
        c[aside, 1] = r.choice([-1, 1], aside.sum()) * r.uniform(0.04, 0.12, aside.sum())
        c[aside, 0] = c[aside, 2] = 0
        c[kind > 0.85] = 0
        self.ask[idx] = c
        h = r.uniform(-1, 1, (k, 4)) * [0.12, 0.25, 0.9, 0.22]
        h[r.random(k) < 0.5] = 0
        self.head[idx] = h

    def reset(self, idx):
        if not len(idx):
            return
        r, k = self.rng, len(idx)
        s = self.s0[(r.random(k) < 1 - 0.85 * HUMAN).astype(int)].copy()
        yaw = r.uniform(-np.pi, np.pi, k)
        s[:, 4], s[:, 7] = np.cos(yaw / 2), np.sin(yaw / 2)
        s[:, self.q] += r.uniform(-0.06, 0.06, (k, 14))
        s[:, 3] += 0.002
        nq = 1 + self.model.nq
        s[:, nq:nq + 2] = r.uniform(-0.15, 0.15, (k, 2))
        self.state[idx] = s
        self.told[idx] = s[:, None, self.q]
        self.last[idx] = 0
        self.old_v[idx], self.cmd[idx], self.t[idx] = 0, 0, 0
        self.lag[idx] = r.integers(3, 7, k)
        if not self.calm:
            self.zero[idx], self.level[idx] = r.uniform(-1.5, 1.5, (k, 14)) * RAD * self.SPREAD, r.uniform(-0.025, 0.025, (k, 3))
        self.phase[idx] = r.uniform(0, 2 * np.pi, k)
        self.order(idx)

    @property
    def moving(self):
        return np.abs(self.cmd / [0.02, 0.02, 0.1]).max(1) > 1

    def sight(self, noise):
        s, r, n = self.state, self.rng, self.n
        quat, nq = s[:, 4:8], 1 + self.model.nq
        out = np.zeros((n, 61))
        out[:, 0:3] = s[:, nq + 3:nq + 6]
        out[:, 3:6] = unrotate(quat, self.pull)
        out[:, 6:20] = s[:, self.q] - HOME
        out[:, 20:34] = self.old_v
        out[:, 34:48] = self.last
        out[:, 48:51], out[:, 51:55] = self.cmd, self.head
        go = self.moving
        out[:, 55], out[:, 56] = np.sin(self.phase) * go, np.cos(self.phase) * go
        if noise:
            out[:, :3] += r.uniform(-0.2, 0.2, (n, 3))
            out[:, 3:6] += self.level + r.uniform(-0.02, 0.02, (n, 3))
            out[:, 6:20] += self.zero + r.uniform(-0.015, 0.015, (n, 14))
            out[:, 20:34] += r.uniform(-0.6, 0.6, (n, 14))
        return out

    def observe(self):
        true, s, nq = self.sight(False), self.state, 1 + self.model.nq
        vel = unrotate(s[:, 4:8], s[:, nq:nq + 3])
        extra = np.concatenate([vel * 4, s[:, 3:4] / HEIGHT, self.feel["gap"] / LIFT, self.feel["up"], s[:, self.v[[2, 11]]] * 0.1], 1)
        return (true if self.calm else self.sight(True)), np.concatenate([true, extra], 1)

    def act_on(self, a):
        """One round of the robots with these answers of the network, and what there is to see after it."""
        n = self.n
        a = np.clip(a, -4, 4)
        at = self.state[:, self.q] + self.zero
        past = PAST * ((at > self.lo + 10 * RAD) & (at < self.hi - 10 * RAD))
        goal = np.clip(HOME + a, self.lo - past, self.hi + past)
        self.told = np.concatenate([goal[:, None], self.told[:, :2]], 1)
        ctrl = np.zeros((n, TICKS, 14))
        for i in range(TICKS):
            ctrl[:, i][:, self.act] = self.told[np.arange(n), -((i - self.lag) // TICKS)] - self.zero
        self.old_v = self.state[:, self.v].copy()
        self.pool.rollout(self.models, self.datas, self.state, ctrl, nstep=TICKS, state=self.states, sensordata=self.sensors)
        self.state = s = self.states[:, -1].copy()
        s[~np.isfinite(s).all(1)] = 0
        self.t += 1
        self.phase = (self.phase + 2 * np.pi * self.HZ * STEP) % (2 * np.pi)
        self.cmd += 0.12 * (self.ask - self.cmd)
        go, nq = self.moving, 1 + self.model.nq
        quat = s[:, 4:8] + (np.abs(s[:, 4:8]).sum(1, keepdims=True) == 0) * [1.0, 0, 0, 0]
        yaw = np.arctan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]), 1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        c, si = np.cos(yaw), np.sin(yaw)
        vw = s[:, nq:nq + 3]
        vx, vy = c * vw[:, 0] + si * vw[:, 1], -si * vw[:, 0] + c * vw[:, 1]
        w = s[:, nq + 3:nq + 6]
        down = unrotate(quat, np.broadcast_to([0.0, 0, -1], (n, 3)))
        q, v, z = s[:, self.q], s[:, self.v], s[:, 3]
        sd = np.nan_to_num(self.sensors)
        low, up, roll, slide = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
        for i, name in enumerate(("left_foot", "right_foot")):
            p, o = self.see[f"{name}_pos"], self.see[f"{name}_quat"]
            for corner in range(4):
                h = sd[:, -1, p + 2] + rotate(sd[:, -1, o:o + 4], np.broadcast_to(self.sole[i][corner], (n, 3)))[:, 2]
                low[:, i] = h if corner == 0 else np.minimum(low[:, i], h)
            up[:, i] = np.arcsin(np.clip(rotate(sd[:, -1, o:o + 4], np.broadcast_to(self.toe[i][0], (n, 3)))[:, 2], -1, 1))
            roll[:, i] = rotate(sd[:, -1, o:o + 4], np.broadcast_to(self.toe[i][1], (n, 3)))[:, 2]
            slide[:, i] = np.linalg.norm(sd[:, -1, p:p + 2] - sd[:, 0, p:p + 2], axis=1) / 0.015
        low = np.maximum(low, 0)
        touch = low < 0.0025
        o = self.see["head_roll_quat"]
        head = rotate(sd[:, -1, o:o + 4], np.broadcast_to(self.head_up, (n, 3)))
        return SimpleNamespace(a=a, go=go, nq=nq, quat=quat, yaw=yaw, vw=vw, vx=vx, vy=vy, w=w, down=down, q=q, v=v, z=z, sd=sd,
                               low=low, up=up, roll=roll, slide=slide, touch=touch, head=head)

    def step(self, a):
        n, r = self.n, self.rng
        f = self.act_on(a)
        a, go, nq, yaw, vw, vx, vy, w, down, q, v, z = f.a, f.go, f.nq, f.yaw, f.vw, f.vx, f.vy, f.w, f.down, f.q, f.v, f.z
        low, up, roll, slide, touch, head = f.low, f.up, f.roll, f.slide, f.touch, f.head
        share = shares(self.phase)
        air = (share > DOWN) & go[:, None]
        u = np.clip((share - DOWN) / (1 - DOWN), 0, 1)
        want, toes = stride(share, self.cmd[:, 0])
        rest = HUMAN * np.array([HIP - 1.5 * RAD, KNEE - 3 * RAD, ANKLE - 1.5 * RAD]) + (1 - HUMAN) * HOME[2:5]
        want = np.where(go[:, None, None], want, rest)
        toes = toes * go[:, None]
        legs = np.stack([q[:, 2:5], -q[:, 11:14]], 1)
        # what it was asked to hold its head at, seen in the direction it looks
        look = yaw + q[:, 7]
        fore, aside = np.cos(look) * head[:, 0] + np.sin(look) * head[:, 1], -np.sin(look) * head[:, 0] + np.cos(look) * head[:, 1]
        tip = (fore - np.sin(self.head[:, 1] - 0 * self.head[:, 0])) ** 2 + (aside + np.sin(self.head[:, 3])) ** 2
        headq = q[:, 5:9] - HUMAN * TALL[5:9] - (1 - HUMAN) * HOME[5:9] - self.head
        bird = np.clip(legs[:, :, 1] - (KNEE + 4 * RAD), 0, None)     # the knee behind the line
        torque = np.clip(KP * (self.told[:, 1] - q), -PEAK, PEAK)
        term = dict(
            lag=np.hypot(vx - self.cmd[:, 0], vy - self.cmd[:, 1]) / 0.2,
            lin=np.exp(-((vx - self.cmd[:, 0]) ** 2 + (vy - self.cmd[:, 1]) ** 2) / 0.012),
            ang=np.exp(-(w[:, 2] - self.cmd[:, 2]) ** 2 / 0.2),
            alive=np.ones(n),
            legs=np.exp(-((legs - want) ** 2).sum((1, 2)) / 0.16),
            legs_far=np.abs(legs - want).mean((1, 2)),
            foot=np.exp(-((up - toes) ** 2).sum(1) / 0.05 - (roll ** 2 * touch).sum(1) / 0.02),
            time=(touch != air).mean(1),
            lift=(np.clip(1 - low / (LIFT * np.sin(np.pi * u) + 1e-9), 0, 1) * air * np.sin(np.pi * u)).sum(1),
            tilt=(down[:, :2] ** 2).sum(1), head=tip,
            head_at=np.exp(-(headq ** 2 * [1, 0.3, 1.5, 0.3]).sum(1) / 0.05),
            turnxy=(w[:, :2] ** 2).sum(1), bob=(vw[:, 2] / 0.1) ** 2 * 0.3,
            low=(np.clip(HEIGHT - 0.005 - 0.012 * (1 - HUMAN) - z, 0, None) / 0.01) ** 2,
            bird=(bird ** 2).sum(1) * HUMAN ** 3,
            hips=((q - TALL)[:, [0, 1, 9, 10]] ** 2 * [1, 0.6, 1, 0.6]).sum(1),
            slip=(slide ** 2 * touch).sum(1).clip(0, 4),
            torque=(torque ** 2).sum(1),
            rate=((a - self.last) ** 2).sum(1) , vel=(v ** 2).sum(1),
            limit=(np.clip(self.lo + 1 * RAD - q, 0, None) + np.clip(q - self.hi + 1 * RAD, 0, None)).sum(1),
            still=np.abs(v).sum(1) * 0.1 * ~go + (~touch).sum(1) * ~go,
        )
        reward = sum(W[k] * x for k, x in term.items()) * STEP
        fell = (down[:, 2] > -0.7) | (z < 0.075)
        reward = np.where(fell, -1.5, np.clip(reward, -0.5, 1))
        timeout = (self.t >= EPISODE) & ~fell
        done = fell | timeout
        info = {k: float(x.mean()) for k, x in term.items()}
        info |= dict(fell=float(fell.mean()), knee=float((KNEE - legs[:, :, 1]).mean() / RAD), rolls=float(np.abs(down[:, 1]).mean() / RAD),
                     off=float(np.hypot(vx - self.cmd[:, 0], vy - self.cmd[:, 1]).mean()), z=float(z.mean()),
                     legoff=float(np.sqrt(((legs - want) ** 2).mean()) / RAD),
                     air=float(low[air].mean() * 1000) if air.any() else 0.0)
        self.feel = dict(up=up, gap=low, low=low)
        self.last = a
        if not self.calm:
            hit = np.nonzero(r.random(n) < 1 / 200)[0]
            angle, hard = r.uniform(-np.pi, np.pi, len(hit)), r.uniform(0.05, 0.6, len(hit))
            self.state[hit, nq] += hard * np.cos(angle)
            self.state[hit, nq + 1] += hard * np.sin(angle)
            self.order(np.nonzero((self.t % 200 == 0) & ~done)[0])
        self.track = dict(vx=vx, vy=vy, w=w, z=z, legs=legs, low=low, up=up, down=down, head=np.stack([fore, aside], 1))
        self.reset(np.nonzero(done)[0])
        return reward, done, timeout, info
