# The training

Three networks, trained on a Mac without a GPU.

**The upright walk.** The walk it started with goes on bent legs with the knees behind it, like a bird. This one stands on straight legs with the neck up. It lands on the heel, and the knee bends forward, up to the 11 degrees that its end stop allows. It is led to the new posture bit by bit: starting from nothing, the robot learned to stand and never lifted a foot.

**Getting up.** From any side, on robots that all differ a little.

**The hop.** `hop_search.py` looks for four poses that throw the robot into the air, and the training adds what keeps it on its feet. The poses are written down twice, in `skills.py` and in `brain/hop.dy`.

| | |
|---|---|
| `env.py` | thousands of robots at once on the CPU, and what the walk is rewarded for |
| `skills.py` | the same for the hop and for getting up |
| `train.py` | the training |
| `hop_search.py`, `sit_search.py` | the poses of the hop, and the way it sits down when its program ends |
| `check.py` | the walk in the full simulator, with falls, shoves and measurements |
| `upright.pt`, `rise.pt`, `hop.pt` | the finished networks |

```bash
.venv/bin/python gait/train.py NAME --skill walk          # or hop, rise
.venv/bin/python gait/check.py gait/upright.pt --net brain/upright.net
.venv/bin/python gait/check.py --ready
```

A servo of the robot takes no goal past an end stop, so the simulator doesn't either.

In the full simulator, 56 walks of 8 seconds with a shove of 0.35 m/s in each: it fell 3 times. The trunk tips 10 degrees to each side, the bent-legged walk 4: with straight legs the pelvis has to lift the foot.

Simulation only. No real robot has walked with it.
