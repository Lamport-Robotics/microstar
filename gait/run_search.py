"""Look for a leg movement that takes both feet off the floor between two steps.

The walk keeps the balance at a faster clock, and this adds a wave to the knees, the hips and the
toes. Every robot tries its own wave, and the next round tries more like the best ones.
"""

import sys
import time

import env
import numpy as np
import torch
from env import STEP, Gait
from moves import block
from run import wave

N, ROUNDS, SECONDS = 1280, 14, 3.0
# the middle, once a stride (cos, sin) and twice a stride, for knee, leg and toes, then the hip roll and the pace of the clock
MID = np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
WIDE = np.array([0.4, 0.5, 0.5, 0.3, 0.3, 0.1, 0.2, 0.2, 0.1, 0.1, 0.15, 0.3, 0.3, 0.2, 0.2, 0.06, 0.06, 0.4])


class Look(Gait):
    SPREAD, LOSS = 0.6, (0.02, 0.13)

    def order(self, idx):
        self.ask[idx], self.head[idx] = [0.4, 0, 0], 0


TALL = 0.0       # how much it minds a crouch


def main(seed):
    c = torch.load("gait/upright.pt", weights_only=False)
    mean, std = c["norm"]["mean"], np.sqrt(c["norm"]["var"] + 1e-8)
    net = [(torch.tensor(np.asarray(c["actor"][f"{2 * k}.weight"]), dtype=torch.float32), torch.tensor(np.asarray(c["actor"][f"{2 * k}.bias"]), dtype=torch.float32)) for k in range(4)]

    def think(x):
        x = torch.tensor((x - mean) / std, dtype=torch.float32)
        for k, (w, b) in enumerate(net):
            x = x @ w.T + b
            x = torch.nn.functional.elu(x) if k < 3 else x
        return x.numpy()

    torch.set_num_threads(3)
    r, mid, wide = np.random.default_rng(seed), MID.copy(), WIDE.copy()
    world = Look(N, 4, seed)
    block(world)
    for turn in range(ROUNDS):
        t0 = time.time()
        p = r.normal(mid, wide, (N, 18))
        p[0] = mid
        p[:, 17] = np.clip(p[:, 17], 2.0, 4.0)
        world.reset(np.arange(N))
        world.HZ = p[:, 17]
        alive, sums, steps = np.ones(N, bool), np.zeros((8, N)), int(SECONDS / STEP)
        for k in range(steps):
            fade = np.clip((k * STEP - 0.3) / 0.6, 0, 1)
            a = think(world.observe()[0])
            was = world.state[:, 1 + world.model.nq + 2].copy()
            f = world.act_on(a + fade * wave(p, world.phase))
            world.last = np.clip(a, -4, 4)      # what the network itself said
            alive &= (f.down[:, 2] < -0.75) & (f.z > 0.08)
            if k * STEP > 1.2:
                up = f.low > 0.002
                torque = np.clip(env.KP * (world.told[:, 1] - f.q), -env.PEAK, env.PEAK)
                sums += [up.all(1), up[:, 0] ^ up[:, 1], f.vx, (f.down[:, :2] ** 2).sum(1), (torque ** 2).sum(1), f.low.max(1), np.clip((was - f.vw[:, 2]) / STEP / 9.81 - 0.3, 0, 0.7) + 2 * np.clip(f.vw[:, 2], 0, 0.3), env.HEIGHT - f.z]
        air, one, vx, tilt, torque, high, light, sunk = sums / (steps - int(1.2 / STEP) - 1)
        score = 5 * np.clip(air / 0.2, 0, 1.2) + 6 * light + 0.7 * one - 0.7 * np.clip(np.abs(vx - 0.4) / 0.1, 0, 3) - 4 * tilt - 0.05 * torque - 4 * ~alive - TALL * sunk / 0.01 - 0.4 * TALL * (torque - 0.8)
        best = np.argsort(-score)[:N // 12]
        mid, wide = 0.3 * mid + 0.7 * p[best].mean(0), np.maximum(0.3 * wide + 0.7 * p[best].std(0), 0.15 * WIDE)
        print(f"{turn:2} {time.time() - t0:4.0f} s  best score {score[best].mean():5.2f}  light {light[best].mean():.2f}  airborne {air[best].mean() * 100:4.1f}%  one foot {one[best].mean() * 100:3.0f}%  "
              f"pace {vx[best].mean():.2f}  alive {alive[best].mean() * 100:3.0f}% (all {alive.mean() * 100:3.0f}%)  torque {torque[best].mean():.2f}  lifted {high[best].mean() * 1000:.1f} mm  clock {mid[17]:.2f}  sunk {sunk[best].mean() * 1000:.0f} mm", flush=True)
        np.save(f"gait/runs/wave{seed}.npy", mid)
    print(repr(mid.round(3)))


if __name__ == "__main__":
    TALL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
