# The program that runs Microstar

Written in [Dyno](https://github.com/dyno-lang/dyno). It reads the joints and the balance sensor 50 times a second, works out the network that fits the moment, and tells the 14 joints where to go.

| File | |
|---|---|
| `star.dy` | the whole program |
| `mind.dy` | the character: head first when it turns, looks around, looks at who pushed it, keeps its course, bows, dances to a beat, waves with its head, is surprised, dozes off, gets up |
| `run.dy` | the run: what the legs do on top of the walk, and `run.net` keeps it on its feet |
| `hop.dy` | the hop: four poses, and `hop.net` keeps its balance through them |
| `kick.dy` | the kick with either foot: five poses, and `kick.net` keeps it on the other foot |
| `sway.dy` | the body as a posture: how far it crouches, tips, bows and twists. `sway.net` does the rest |
| `robot.dy` | the joints, their end stops, and the rules every command has to pass |
| `net.dy` | works out a network, without a library |
| `feel.dy` | what a network is given |
| `check.dy` | the first program for a new robot: reads everything, then moves one joint after the other |
| `walk.dy` | a plain walk without the character, for `compare.py` |

| Network | |
|---|---|
| `upright.net` | the upright walk |
| `run.net` | balance during the run |
| `rise.net` | getting up |
| `hop.net` | balance during the hop |
| `kick.net` | balance during the kick |
| `sway.net` | a body that follows a posture, for the dance to music, the surprise and the doze |
| `walking.net`, `standing.net` | an earlier walk on bent legs and an earlier way of getting up. The training of the others began with these |

How they were trained is in [`gait/`](../gait).

```bash
uv run python brain/story.py --dyno dyno       # Microstar through 40 seconds of things that happen
uv run python brain/story.py --dyno dyno --moves   # a wave, a surprise, two kicks at a ball, a dance to a beat and a doze
uv run python brain/story.py --dyno dyno --run     # a run out of a walk, round a bend, with a shove
uv run python brain/trials.py --dyno dyno      # each thing it can do, 12 times
dyno test brain/mind.dy                        # the rules and the character, without a simulator
```

## How well it does

`trials.py`, 12 runs of each. Every run has its own robot, with servo zeros up to 1.5 degrees off, a balance sensor that sits up to 1.4 degrees crooked, and noise on every reading. Whatever walks or stands gets a shove of 0.35 m/s from a random side.

| | |
|---|---|
| walking forward, back, sideways, turning, round a bend, standing | fell 1 of 72 |
| running straight on and round a bend, out of a walk and back into it, with a shove of 0.3 m/s | fell 1 of 24 |
| hop, both feet 17 mm off the floor | fell 0 of 12, two hops in each |
| bow | fell 0 of 12 |
| dance with steps, and a hop at its end | fell 0 of 12 |
| dance to music, 76 to 150 beats a minute, with a shove of 0.25 m/s in it | fell 0 of 12 |
| wave, surprise, doze | fell 0 of 36 |
| kick at a ball of 70 mm and 15 g that lies up to 12 mm off its place | fell 0 of 24, and the ball rolls 2 m, 5.5 degrees off to a side |
| knocked over | stood again 12 of 12, after 0.7 s |
| dropped on the floor any way round | stood 12 of 12, after 0.8 s |

It walks 0.20 m/s when asked for 0.25, and 0.04 backward when asked for 0.1. Walking straight on it is 4 degrees off its course after 2.5 seconds.

It runs 0.40 m/s, and a quarter of the time both feet are off the floor. It turns less than it is asked to: 0.44 rad/s for 0.6. The motors work about three times as hard as in the walk, so it is for short stretches.

Simulation on a flat floor. It has not run on a real robot yet.
