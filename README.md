# Microstar

A small walking robot with Instar's head, about 29 cm tall, made by Lamport Robotics. It has 15 motors: five in each leg, four in the neck and head, and one for the mouth.

The program that runs it is written in [Dyno](https://github.com/dyno-lang/dyno), a language for robots. It reads the joints and the balance sensor 50 times a second, works out its networks without any library, and checks every command before a servo gets it.

What it does:

- walks upright, forward, back, sideways and round a bend
- runs: between two steps both feet are off the floor
- hops, bows and dances: steps to both sides in time with its head, a turn each way, and a hop at the end
- dances to music on the beat, its own tune or a song of yours
- kicks a ball with either foot
- waves with its head, is surprised, and dozes off when you tell it to
- keeps its course: it feels how far it really turned and makes up for the rest
- gets up by itself from any side it falls on
- looks where it is about to turn, looks around when nothing happens, looks at who pushed it, nods, shakes and tilts its head
- sits down and lets go of its servos when its program ends, whatever ends it
- is steered from a page in the browser, on a computer or a phone, behind a password

All of this is tested in simulation. It has not run on a real robot yet.

| Folder | |
|---|---|
| [`brain/`](brain) | the program, in Dyno, with its networks and tests |
| [`gait/`](gait) | how the walk and the other moves were trained, on a Mac without a GPU |
| [`real/`](real) | the servos, the balance sensor and the browser page that steers the real robot |
| [`head/`](head) | the head, ready to print |
| `src/microstar/` | the robot model, a simulator in the browser and training tasks for a GPU |

## Set up

Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Dyno 0.5.

```bash
uv sync
uv run python scripts/build_microstar.py
```

The second command puts the robot model together from the body and the head parts. Run it again after you change a head part.

## Run the program

```bash
uv run python brain/story.py --dyno dyno       # half a minute of walking, hopping, being pushed and knocked over
uv run python brain/trials.py --dyno dyno      # everything it can do, on robots that all differ a little
uv run python real/robot.py --dyno dyno        # the program for the real robot, with a simulated one on the serial port
```

On the robot itself: [`real/README.md`](real/README.md).

## Drive it in a browser

The ready policies in the browser viewer, no GPU needed. Start one of these, open http://localhost:8765 and use the arrow keys.

```bash
P=src/microstar/policies
uv run replay-policy velocity $P/walking.onnx --host 127.0.0.1
uv run replay-policy stand $P/standing.onnx --host 127.0.0.1
```

In `stand`, pick a start pose such as face down and it gets up.

## The robot model

| Folder | What it is |
|---|---|
| `src/microstar/robot/stock/` | the body as it comes: meshes, joints, motor calibration |
| `src/microstar/robot/microstar/meshes/` | the head, one file per printed part, in millimetres |
| `src/microstar/robot/microstar/mujoco/` | the two put together, written by the build script |

The build script takes the stock head shells out, adds the head parts with their weight worked out from their volume, moves the distance sensor and sets the colours. In the model the head goes from 193 g to 295 g and the robot from 780 g to 872 g.

### Does the head change the walk

```bash
uv run python scripts/compare_heads.py
```

This runs the ready policies on the stock body and on Microstar, 12 starts for each case, each walk with a shove from a random side.

| | Stock | Microstar |
|---|---|---|
| Walking, six commands | fell 0 of 72 | fell 0 of 72 |
| Getting up, four start poses | 48 of 48 | 48 of 48 |

The policies in `src/microstar/policies/` were trained with the stock head. These numbers are from simulation on a flat floor. Nothing here has run on a real Microstar yet.

## Train on a GPU

Needs an NVIDIA GPU, RTX 3060 or better.

| Task | |
|---|---|
| `Mjlab-Velocity-Flat-Microstar` | walk and turn |
| `Mjlab-StandUp-Flat-Microstar` | get up from the ground |
| `Mjlab-SitStand-Flat-Microstar` | sit down, stand up |
| `Mjlab-VelStand-Rough-Microstar` | walk and get up in one policy |
| `Mjlab-BallKick-Left-Flat-Microstar` | kick with the left foot |
| `Mjlab-BallKick-Right-Flat-Microstar` | kick with the right foot |

```bash
uv run train Mjlab-Velocity-Flat-Microstar --env.scene.num-envs 4096
uv run scripts/export.py Mjlab-Velocity-Flat-Microstar \
  --checkpoint-file model.pt --onnx-file walking.onnx
```

The walk-and-get-up task does not start from nothing. It continues from a trained walk and checks that the checkpoint you give it is the one `src/microstar/policies/walking.onnx` was exported from. The checkpoint behind the bundled walk is not in this repository, so train and export your own walk first.

```bash
MICROSTAR_WARM_START=1 uv run train Mjlab-VelStand-Rough-Microstar \
  --env.scene.num-envs 4096 --init-checkpoint path/to/walk/model.pt
```

## Tests

```bash
uv run pytest
```

## Licence

The code and the networks are Apache 2.0. The body models are not: see [LICENSE-MODELS.md](LICENSE-MODELS.md). Open-source code that Microstar builds on is named in [NOTICE.md](NOTICE.md).
