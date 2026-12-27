"""Train the upright walk on this computer.

.venv/bin/python gait/train.py NAME [--from runs/other/last.pt] [--updates 1500]

The learning itself (PPO) is walkbook's, github.com/nothingcanstopp/walkbook, looked for next to this
repository or in WALKBOOK.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ.get("WALKBOOK", str(HERE.parent.parent / "walkbook"))]

import env
import moves
import run
import numpy as np
import skills
import torch
from walkbook import ppo

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("name")
p.add_argument("--from", dest="start")
p.add_argument("--skill", choices=("walk", "hop", "rise", "sway", "kick", "run"), default="walk")
p.add_argument("--updates", type=int, default=1500)
p.add_argument("--robots", type=int, default=3072)
p.add_argument("--threads", type=int, default=6)
p.add_argument("--noise", type=float, default=0.1, help="how far it tries other things. The one of --from is kept when that is a walk, unless --louder")
p.add_argument("--louder", action="store_true")
p.add_argument("--set", nargs="*", default=[], help="weights of the reward, such as bird=-6")
p.add_argument("--at", type=float, default=0.0, help="how upright the walk in --from already is, 0 to 1")
p.add_argument("--kl", type=float, default=0.006, help="how much one update may change the walk")
p.add_argument("--lead", type=float, nargs=2, metavar=("HOLD", "TAKES"), help="updates before and during the way from the ready walk to the upright one")
a = p.parse_args()
skills.WORLDS |= dict(sway=moves.Sway, kick=moves.Kick, run=run.Run)
skills.WEIGHTS |= dict(sway=moves.W_SWAY, kick=moves.W_KICK, run=run.W_RUN)
for pair in a.set:
    k, v = pair.split("=")
    if k in skills.WEIGHTS[a.skill]:
        skills.WEIGHTS[a.skill][k] = float(v)
    else:
        setattr(env, k, float(v))


def ready(agent, net="walking.net"):
    """A network that came with the robot, as the place to start."""
    x = np.fromfile(HERE.parent / "brain" / net, "<f4").astype(float)
    mean, std, x = x[:61], x[61:122], x[122:]
    std[55:61] = 1
    # these numbers stay as they are: a count this high leaves nothing for a new reading to change
    agent.norm.mean, agent.norm.var, agent.norm.count = mean, std ** 2, 1e15
    layers, sizes = [], [61, 512, 256, 128, 14]
    for n, m in zip(sizes, sizes[1:]):
        layer = torch.nn.Linear(n, m)
        layer.weight.data = torch.tensor(x[:n * m].reshape(m, n), dtype=torch.float32)
        layer.bias.data = torch.tensor(x[n * m:n * m + m], dtype=torch.float32)
        layers += [layer, torch.nn.ELU()]
        x = x[n * m + m:]
    with torch.no_grad():
        layers[0].weight[:, 57:] = 0        # inputs that it never used
    agent.actor = torch.nn.Sequential(*layers[:-1])
    agent.opt = torch.optim.Adam([*agent.actor.parameters(), *agent.critic.parameters(), agent.log_std], lr=1e-3)


out = HERE / "runs" / a.name
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(0)
world = skills.WORLDS[a.skill](a.robots, a.threads)
agent = ppo.Agent(world.n_obs, world.n_priv, world.na, a.noise)
ready(agent, "standing.net" if a.skill == "rise" else "walking.net")
if a.start:
    agent.load(Path(a.start))
    agent.iter = 0
    if a.skill in ("hop", "sway", "kick", "run") and a.skill not in a.start:       # the walk makes nothing of the inputs that tell the rest
        with torch.no_grad():
            agent.actor[0].weight[:, 57:] = 0
        agent.norm.mean[57:], agent.norm.var[57:] = 0, 1
        agent.log_std.data.fill_(float(np.log(a.noise)))
if a.louder:
    agent.log_std.data.fill_(float(np.log(a.noise)))
(out / "how.json").write_text(json.dumps(dict(vars(a), weights=skills.WEIGHTS[a.skill]), indent=1))
t0, last_fold, BIRD = time.time(), env.FOLD, -58
with (out / "log.jsonl").open("w") as log:
    while agent.iter < a.updates:
        if a.lead:
            env.HUMAN = min(1, a.at + max(0, (agent.iter - a.lead[0]) / a.lead[1]))
            env.FOLD = BIRD + (last_fold - BIRD) * env.HUMAN
        warm = agent.iter < 25      # the critic first has to find out what this walk is worth
        for q in agent.actor.parameters():
            q.requires_grad_(not warm)
        if agent.iter == 25:
            agent.lr = 2e-5
        ppo.KL = a.kl
        batch, logs = ppo.collect(agent, world)
        logs |= ppo.update(agent, batch)
        agent.iter += 1
        logs |= dict(iter=agent.iter, minutes=(time.time() - t0) / 60, noise=float(agent.log_std.detach().exp().mean()), lr=agent.lr)
        log.write(json.dumps({k: round(v, 4) for k, v in logs.items()}) + "\n")
        log.flush()
        if agent.iter % 10 == 0 and a.skill != "walk":
            print(f"{agent.iter:5} {logs['minutes']:5.1f} min  reward {logs['reward']:6.2f}  " + "  ".join(f"{k} {logs[k]:.3g}" for k in world.SHOW) + f"  noise {logs['noise']:.2f}  lr {agent.lr:.0e}", flush=True)
        elif agent.iter % 10 == 0:
            print(f"{agent.iter:5} {logs['minutes']:5.1f} min  reward {logs['reward']:6.2f}  falls {logs['fell'] * 5000:5.1f}%/s  lin {logs['lin']:.2f}  legs {logs['legs']:.2f} "
                  f"({logs['legoff']:.1f} deg off)  time {logs['time']:.2f}  lifted {logs['air']:.1f} mm  knee {logs['knee']:5.1f}  z {logs['z'] * 1000:.0f}  rolls {logs['rolls']:.1f}  noise {logs['noise']:.2f}  human {env.HUMAN:.2f}  lr {agent.lr:.0e}", flush=True)
        if agent.iter % 25 == 0:
            agent.save(out / "last.pt")
agent.save(out / "last.pt")
