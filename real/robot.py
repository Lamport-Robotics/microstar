"""A Microstar to try the real program on: the simulated robot behind a serial port.

.venv/bin/python real/robot.py --dyno path/to/dyno [--save run.npz] [--kill]
.venv/bin/python real/robot.py --dyno path/to/dyno --panel      and then http://localhost:8088

It answers on the bus as the servos and the gyro board do, in real time, and star runs on it as it
will on the robot: the same program, the same star_hw.c, the same bytes. Keys are pressed for it.
"""

import argparse
import math
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import time
import tty
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "brain"))
import world

ORDER = [20, 21, 22, 23, 24, 30, 31, 32, 33, 10, 11, 12, 13, 14, 34]     # the joints as the program has them, then the beak
MOUNT = np.array([0.5] * 4)
# seconds after it stands, and what happens
STORY = [(1.0, "key", "w", 4.0), (5.5, "key", "a", 2.5), (8.5, "key", "x", 0), (17.0, "push", (0, -0.35), 0), (19.0, "key", "w", 3.0),
         (20.5, "knock", (0, 1.6), 0), (25.0, "key", "w", 2.5), (28.5, "key", "b", 0), (31.5, "end", None, 0)]
# a wave, a surprise, both kicks, twelve seconds of beats, and a doze that a walk ends
MOVES = [(1.0, "key", "v", 0), (4.5, "key", "o", 0), (8.0, "key", "k", 0), (11.5, "key", "l", 0), (15.0, "key", "m", 0), (28.5, "key", "z", 0), (34.0, "key", "w", 2.5), (38.0, "end", None, 0)]

RUN = [(1.0, "key", "w", 2.0), (3.0, "key", "f", 5.0), (6.0, "push", (0, 0.3), 0), (8.0, "key", "w", 2.0), (12.0, "key", "f", 3.0), (17.0, "end", None, 0)]

def times(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def packet(who, error, data):
    body = bytes([who, len(data) + 2, error]) + data
    return b"\xff\xff" + body + bytes([~sum(body) & 255])


class Robot:
    """The registers of fifteen servos and the gyro board in front of the simulator."""

    def __init__(self, port, lying):
        self.port, self.buffer, self.steps = port, b"", 0
        self.sim = s = world.simulation(floor="full")
        s.reset()
        self.regs = {i: bytearray(80) for i in ORDER}
        for r in self.regs.values():
            r[21], r[44:46] = 15, struct.pack("<H", 1000)      # the running time that a power cut leaves
        self.asked = self.wrote = self.bad = 0
        self.gaps, self.last = [], None
        if lying:
            s.data.qpos[s.root_qpos + 2] = 0.09
            s.data.qpos[s.root_qpos + 3:s.root_qpos + 7] = [math.cos(0.7), 0, math.sin(0.7), 0]
            mujoco.mj_forward(s.model, s.data)
            s.motor.reset(s.data.qpos)
        self.low = np.array([s.model.joint(n).range for n in s.adapter.joint_names])
        self.look()

    def look(self):
        s = self.sim
        self.angles = np.append(s.adapter.encoder_positions(), 0)
        self.speeds = np.append(s.adapter.encoder_velocities(), 0)
        self.gyro, self.quat = s.adapter.body_gyro(), s.data.qpos[s.root_qpos + 3:s.root_qpos + 7].copy()

    def feedback(self, who):
        if who == 200:
            q = times(self.quat, MOUNT)
            w = np.array([self.gyro[1], self.gyro[2], self.gyro[0]])       # the trunk's x, y, z are the board's z, x, y
            out = struct.pack("<3h", *(np.clip(w / math.radians(0.035), -32767, 32767).astype(int)))
            most = int(np.abs(q).argmax())
            q, bits, slot = q * np.sign(q[most]), most << 45, 0
            for i in range(4):
                if i != most:
                    bits |= (int(round(q[i] * 16383 * math.sqrt(2))) & 0x7FFF) << (15 * slot)
                    slot += 1
            return out + bits.to_bytes(6, "little")
        j = ORDER.index(who)
        at = int(np.clip(round(2048 - self.angles[j] * 4096 / (2 * np.pi)), 0, 4095))
        v = -int(round(self.speeds[j] * 4096 / (2 * np.pi)))
        return struct.pack("<HHHBBBBBB", at, abs(v) | (0x8000 if v < 0 else 0), 0, 78, 36, 0, 0, 0, 0)

    def hear(self):
        while select.select([self.port], [], [], 0)[0]:
            self.buffer += os.read(self.port, 4096)
        while len(self.buffer) >= 6:
            b = self.buffer
            if b[:2] != b"\xff\xff":
                self.buffer, self.bad = b[1:], self.bad + 1
                continue
            n = b[3] + 4
            if len(b) < n:
                return
            self.buffer = b[n:]
            if sum(b[2:n]) & 255 != 255:
                self.bad += 1
                continue
            what, d = b[4], b[5:n - 1]
            if what == 0x82:
                self.asked += 1
                start, length, ids = d[0], d[1], d[2:]
                out = b""
                for who in ids:
                    data = self.feedback(who) if start == 56 else bytes(self.regs[who][start:start + length])
                    out += packet(who, 0, data)
                os.write(self.port, out)
            elif what == 0x83:
                start, length = d[0], d[1]
                if start == 40 and d[3]:
                    self.power = True
                if start == 42:
                    t = time.monotonic()
                    self.gaps.append(t - self.last if self.last else 0.02)
                    self.last, self.wrote = t, self.wrote + 1
                for k in range(2, len(d), length + 1):
                    self.regs[d[k]][start:start + length] = d[k + 1:k + 1 + length]

    @property
    def on(self):
        return np.array([self.regs[i][40] for i in ORDER]) == 1

    def step(self):
        s = self.sim
        goal = np.array([(2048 - struct.unpack("<H", self.regs[i][42:44])[0]) * 2 * np.pi / 4096 for i in ORDER])
        here = np.append(s.adapter.encoder_positions(), 0)
        goal = np.where(self.on, goal, here)[:14]
        if self.on.any() and ((goal < self.low[:, 0] - 0.01) | (goal > self.low[:, 1] + 0.01)).any():
            self.past = True
        s.adapter.queue_targets(goal[s.adapter.actuator_to_policy])
        s.physics_step()
        if self.held:           # somebody holds it in the air
            q, v = s.root_qpos, s.root_dof
            s.data.qpos[q:q + 7], s.data.qvel[v:v + 6] = [0, 0, 0.4, 1, 0, 0, 0], 0
        self.steps += 1
        if self.steps % 2 == 0:
            mujoco.mj_forward(s.model, s.data)
            self.look()

    past = power = held = False

    @property
    def upright(self):
        return self.sim.data.xmat[self.sim.trunk].reshape(3, 3)[2, 2]


def beside_panel(robot, star, nets, port, web, host):
    panel = subprocess.Popen([sys.executable, str(HERE / "panel/panel.py"), "--host", host, "--port", str(web), "--star", str(star),
                              *(f"{k}={v}" for k, v in nets.items())], env=dict(os.environ, STAR_PORT=os.ttyname(port)), start_new_session=True)
    start = time.monotonic()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, signal.default_int_handler)
    try:
        while panel.poll() is None:
            behind = time.monotonic() - start - robot.steps * world.STEP
            if behind > 0.5:        # the computer slept
                start += behind
            while robot.steps * world.STEP > time.monotonic() - start:
                robot.hear()
                time.sleep(0.0005)
            robot.hear()
            robot.step()
    except KeyboardInterrupt:
        panel.terminate()
    end = time.monotonic() + 6      # the robot sits down by itself, whatever ended the panel
    while (panel.poll() is None or robot.on.any()) and time.monotonic() < end:
        robot.hear()
        robot.step()
        time.sleep(world.STEP)
    print(f"the panel is gone. The robot {'let go of' if not robot.on.any() else 'still holds'} its joints, {robot.sim.data.qpos[robot.sim.root_qpos + 2] * 100:.0f} cm above the floor, "
          f"{'upright' if robot.upright > 0.7 else 'on its side'}; {robot.bad} broken packets, past an end stop: {robot.past}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dyno", default="dyno")
    p.add_argument("--save")
    p.add_argument("--lying", action="store_true", help="it starts on its back and not standing")
    p.add_argument("--check", action="store_true", help="run check.dy, with every joint moving, and not star.dy")
    p.add_argument("--moves", action="store_true", help="the moves on the spot, and not the walk")
    p.add_argument("--run", action="store_true", help="a run out of a walk and back into it, with a shove")
    p.add_argument("--end", action="store_true", help="only stand and sit down again")
    p.add_argument("--kill", action="store_true", help="end the program with kill -9 while it walks")
    p.add_argument("--panel", action="store_true", help="leave it to the panel in the browser, until Ctrl+C")
    p.add_argument("--port", type=int, default=8088)
    p.add_argument("--wifi", action="store_true", help="with --panel: a phone in the same network may open it too")
    a = p.parse_args()
    out = HERE / "build"
    out.mkdir(exist_ok=True)
    name = "check" if a.check else "star"
    subprocess.run([a.dyno, "build", f"../../brain/{name}.dy", "../star_hw.c", "--release", "-o", name], cwd=out, check=True)
    np.random.seed(0)
    ours, theirs = pty.openpty()
    keys, stdin = pty.openpty()
    tty.setraw(ours)
    robot = Robot(ours, a.lying)
    robot.held = a.check
    nets = {n: HERE.parent / "brain" / f for n, f in (("walking", "upright.net"), ("running", "run.net"), ("rising", "rise.net"), ("hopping", "hop.net"), ("swaying", "sway.net"), ("kicking", "kick.net"))}
    if a.panel:
        return beside_panel(robot, out / name, nets, theirs, a.port, "0.0.0.0" if a.wifi else "127.0.0.1")
    star = subprocess.Popen([str(out / name), *(["moving=true"] if a.check else [f"{k}={v}" for k, v in nets.items()])], stdin=stdin, cwd=out,
                            env=dict(os.environ, STAR_PORT=os.ttyname(theirs)))
    story = [(3.0, "kill", None, 0)] if a.kill else RUN if a.run else MOVES if a.moves else STORY
    story = [(1.0, "key", "w", 4.0), *story] if a.kill else ([] if a.check else list(story))
    if a.end:
        story = [(1.5, "end", None, 0)]
    start = time.monotonic()
    woke = ended = loose = None
    held, frames, late = [], [], 0.0
    note = lambda t, text: print(f"{t:6.2f} s  {text}", flush=True)
    was, bang, lean, speed = True, 0.0, 1.0, np.zeros(3)
    while True:
        t = time.monotonic() - start
        while robot.steps * world.STEP > time.monotonic() - start:
            robot.hear()
            time.sleep(0.0002)
        robot.hear()
        robot.step()
        late = max(late, time.monotonic() - start - robot.steps * world.STEP)
        frames.append(robot.sim.data.qpos.copy())
        if woke is None and robot.on.all():
            woke = t + 2.2
            note(t, "the servos are on")
        since = t - woke if woke else -1
        while story and since >= story[0][0]:
            _, what, value, lasts = story.pop(0)
            note(t, f"{what} {value or ''}")
            if what == "key":
                held.append([value, since + lasts, 0])
            elif what in ("push", "knock"):
                s = robot.sim
                yaw = math.atan2(*s.data.xmat[s.trunk].reshape(3, 3)[[1, 0], 0])
                f, l = value
                s.data.qvel[s.root_dof:s.root_dof + 2] += [math.cos(yaw) * f - math.sin(yaw) * l, math.sin(yaw) * f + math.cos(yaw) * l]
            elif star.poll() is None:
                star.send_signal(signal.SIGKILL if what == "kill" else signal.SIGINT)
        for h in list(held):
            if since >= h[2]:
                os.write(keys, h[0].encode())
                h[2] = since + 0.1
            if since >= h[1]:
                held.remove(h)
        up = robot.upright > 0.7
        v = robot.sim.data.qvel[robot.sim.root_dof:robot.sim.root_dof + 3].copy()
        if ended:
            bang, lean = max(bang, np.linalg.norm(v - speed)), min(lean, robot.upright)
        speed = v
        if up != was:
            note(t, "it stands" if up else "it fell")
            was = up
        if star.poll() is not None and ended is None:
            ended = t
            note(t, f"the program is gone ({star.returncode})")
        if ended and not robot.on.any() and not loose and (robot.power or t > ended + 1):
            loose = t
            note(t, "it let go of its joints")
        if loose and t > loose + 0.5:
            break
        if t > 45:
            note(t, "time is up")
            star.kill()
            break
    gaps = np.array(robot.gaps[5:]) * 1000
    print(f"{robot.asked} questions, {robot.wrote} times goals, {robot.bad} broken packets; goals every {np.median(gaps):.1f} ms, 99% under {np.percentile(gaps, 99):.1f}; "
          f"sent past an end stop: {robot.past}; the simulator was at most {late * 1000:.0f} ms late")
    print(f"sitting down: hardest knock {bang:.2f} m/s in one step, tipped at most {math.degrees(math.acos(min(1, lean))):.0f} deg")
    if a.save:
        s = robot.sim
        np.savez(a.save, qpos=np.array(frames), names=[s.model.joint(i).name for i in range(s.model.njnt)], address=s.model.jnt_qposadr)


if __name__ == "__main__":
    main()
