"""The simulated robot around a Dyno program: its sensors, its motors, its clock.

The program runs `main` and the world only moves on while it waits, so the two
keep step however fast or slow this computer is.
"""

import importlib
import subprocess
import sys
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "src/microstar"
STEP = 0.005
TICK = 4            # steps in one round of the program


class Over(Exception):
    """The run is long enough."""


def build(name, dyno="dyno"):
    out = HERE / "build"
    out.mkdir(exist_ok=True)
    subprocess.run([dyno, "sim", f"../{name}.dy", "--release"], cwd=out, check=True)


def load(name):
    sys.path.insert(0, str(HERE / "build"))
    return importlib.import_module(name)


def simulation(task="velocity", robot="microstar", floor=None, volts=7.7, ball=False):
    """`floor="full"` lets the whole body touch the floor and not only the feet. `volts` is the battery.
    With `ball` there is one of 70 mm and 15 g, which `lay_ball` puts somewhere."""
    from microstar import infer_velocity
    from microstar.infer_velocity import VelocitySimulation, parse_args
    policy = {"velocity": "walking.onnx", "stand": "standing.onnx"}[task]
    build = infer_velocity.build_model
    if ball:
        infer_velocity.build_model = lambda args, calibration, foot: build(args, calibration, "left")
    try:
        sim = VelocitySimulation(parse_args(
            [task, str(PACKAGE / "policies" / policy), "--robot-dir", str(PACKAGE / "robot" / robot), "--vin", str(volts),
             *(["--collision-profile", floor] if floor else [])], replay=True))
    finally:
        infer_velocity.build_model = build
    sim.volts = volts
    return sim


def lay_ball(sim, ahead, left):
    """On the floor, this far from the middle of the trunk, and still."""
    d, j = sim.data, sim.model.joint("ball_free")
    R = d.xmat[sim.trunk].reshape(3, 3)[:2, 0]
    c, s = R / np.linalg.norm(R)
    q, v = int(j.qposadr[0]), int(j.dofadr[0])
    d.qpos[q:q + 3] = *(d.xpos[sim.trunk][:2] + [c * ahead - s * left, s * ahead + c * left]), 0.0355
    d.qpos[q + 3:q + 7], d.qvel[v:v + 6] = [1, 0, 0, 0], 0


class World:
    def __init__(self, program, sim, asks, each_round=None, each_step=None):
        """`asks` gives the program's other sensors by name, each a function."""
        self.program, self.sim = program, sim
        self.each_round, self.each_step = each_round, each_step
        self.steps, self.clock = 0, 0.0
        self.names = sim.adapter.joint_names
        self.goals = sim.adapter.policy_reference.astype(float).copy()
        self.quiet = set()      # sensors that stopped answering
        self.told = np.zeros(14)
        self.sent = 0
        self.speeds = deque([np.zeros(14)] * (TICK + 1), maxlen=TICK + 1)
        self.look()
        program.time(now=lambda: self.clock, sleep=self.wait)
        for i, name in enumerate(self.names):
            program.sensor(f"angle_{name}", lambda i=i: self.reading("angle", self.angles[i]))
            program.sensor(f"speed_{name}", lambda i=i: self.reading("speed", self.speeds[0][i]))
            program.motor(f"move_{name}", lambda v, i=i: self.move(i, v))
        program.sensor("turning", lambda: self.reading("turning", self.gyro))
        program.sensor("falling", lambda: self.reading("falling", self.down))
        self.volts, self.heat = sim.volts, 310.0
        program.sensor("battery", lambda: self.volts)
        program.sensor("hottest", lambda: self.heat)
        program.sensor("awake_yet", lambda: True)
        for name, ask in asks.items():
            program.sensor(name, ask)

    def reading(self, sensor, value):
        if sensor in self.quiet:
            return None
        return tuple(map(float, value)) if np.ndim(value) else float(value)

    def look(self):
        sim = self.sim
        mujoco.mj_forward(sim.model, sim.data)
        self.angles = sim.adapter.encoder_positions()
        self.gyro = sim.adapter.body_gyro()
        self.down = -sim.data.xmat[sim.trunk].reshape(3, 3)[2]

    def move(self, i, away):
        self.told[i] = away
        self.sent += 1
        self.goals[i] = self.sim.adapter.policy_reference[i] + away

    def wait(self, seconds):
        # A wait can be the billionth of a second that rounding left over. The
        # clock takes it, and the world only steps when a whole step is due.
        self.clock += seconds
        while self.steps * STEP < self.clock - 1e-6:
            sim = self.sim
            sim.adapter.queue_targets(self.goals[sim.adapter.actuator_to_policy])
            sim.physics_step()
            self.steps += 1
            if self.steps % TICK == 0:
                if self.each_round:
                    self.each_round(self, self.steps // TICK)
                self.look()
            # the servos tell their speed one round late
            self.speeds.append(sim.adapter.encoder_velocities().copy())
            if self.each_step:
                self.each_step(self)

    def run(self):
        try:
            self.program.main()
        except Over:
            pass

    @property
    def upright(self):
        return -self.down[2]
