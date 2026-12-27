# The training

Five networks, trained on a Mac without a GPU.

**The upright walk.** The walk it started with goes on bent legs with the knees behind it, like a bird. This one stands on straight legs with the neck up. It lands on the heel, and the knee bends forward, up to the 11 degrees that its end stop allows. It is led to the new posture bit by bit: starting from nothing, the robot learned to stand and never lifted a foot.

**Getting up.** From any side, on robots that all differ a little.

**The run.** Asked to go faster, the walk only takes quicker steps and never leaves the floor, and paying it for that didn't help. So `run_search.py` first looks for a wave that comes on top of the legs of the walk: a harder push and feet that are pulled up, at 2.76 strides a second. It pays for a robot that gets light on its feet, and the first moments in the air come from there. Then the training teaches the network to stay up with it, to hold its neck upright and to go where it is asked. Half of the robots learn it in a mirror, because without that it ran to the left whatever it was asked. The wave is written down in `run.py` and in `brain/run.dy`.

**The hop.** `hop_search.py` looks for four poses that throw the robot into the air, and the training adds what keeps it on its feet. The poses are written down twice, in `skills.py` and in `brain/hop.dy`.

**The kick.** Over to one foot, the other one back, forward through the place where the ball lies, and down again. A hip rolls inward only 8 degrees before its bracket is at the trunk, so there is no standing on one foot for long. The kick is as short as a step. The training knows no ball: it is paid for toes that come through there fast, at the right height and straight ahead. The poses are written down in `moves.py` and in `brain/kick.dy`.

**The posture.** Both feet stay on the floor while the body crouches, tips, bows and twists the way it is told, up to 2.6 times a second. The network is the walk again: it is shown its joints as if it stood tall, so it keeps its balance in a crouch the way it does standing, and the training only had to polish that. The dance, the surprise and the doze are only lists of postures in `brain/mind.dy`, so a new move of that kind needs no training.

| | |
|---|---|
| `env.py` | thousands of robots at once on the CPU, and what the walk is rewarded for |
| `skills.py` | the same for the hop and for getting up |
| `moves.py` | the same for the kick and for the posture |
| `run.py` | the same for the run |
| `train.py` | the training |
| `hop_search.py`, `run_search.py`, `sit_search.py` | the poses of the hop, the wave of the run, and the way it sits down when its program ends |
| `check.py` | the walk in the full simulator, with falls, shoves and measurements |
| `upright.pt`, `run.pt`, `rise.pt`, `hop.pt`, `kick.pt`, `sway.pt` | the finished networks |

```bash
.venv/bin/python gait/train.py NAME --skill walk          # or run, hop, rise, kick, sway
.venv/bin/python gait/check.py gait/upright.pt --net brain/upright.net
.venv/bin/python gait/check.py --ready
```

A servo of the robot takes no goal past an end stop, so the simulator doesn't either.

In the full simulator, 56 walks of 8 seconds with a shove of 0.35 m/s in each: it fell 3 times. The trunk tips 10 degrees to each side, the bent-legged walk 4: with straight legs the pelvis has to lift the foot.

Simulation only. No real robot has walked with it.
