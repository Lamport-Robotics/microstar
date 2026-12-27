# The program that runs Microstar

Written in [Dyno](https://github.com/dyno-lang/dyno). It reads the joints and the balance sensor 50 times a second, works out the network that fits the moment, and tells the 14 joints where to go.

| File | |
|---|---|
| `star.dy` | the whole program |
| `mind.dy` | the character: head first when it turns, looks around, looks at who pushed it, keeps its course, bows, dances, gets up |
| `hop.dy` | the hop: four poses, and `hop.net` keeps its balance through them |
| `robot.dy` | the joints, their end stops, and the rules every command has to pass |
| `net.dy` | works out a network, without a library |
| `feel.dy` | what a network is given |
| `check.dy` | the first program for a new robot: reads everything, then moves one joint after the other |
| `walk.dy` | a plain walk without the character, for `compare.py` |

| Network | |
|---|---|
| `upright.net` | the upright walk |
| `rise.net` | getting up |
| `hop.net` | balance during the hop |
| `walking.net`, `standing.net` | an earlier walk on bent legs and an earlier way of getting up. The training of the first three began with these |

How they were trained is in [`gait/`](../gait).

```bash
uv run python brain/story.py --dyno dyno       # Microstar through 40 seconds of things that happen
uv run python brain/trials.py --dyno dyno      # each thing it can do, 12 times
dyno test brain/mind.dy                        # the rules and the character, without a simulator
```

## How well it does

`trials.py`, 12 runs of each. Every run has its own robot, with servo zeros up to 1.5 degrees off, a balance sensor that sits up to 1.4 degrees crooked, and noise on every reading. Whatever walks or stands gets a shove of 0.35 m/s from a random side.

| | |
|---|---|
| walking forward, back, sideways, turning, round a bend, standing | fell 1 of 72 |
| hop, both feet 17 mm off the floor | fell 0 of 12, two hops in each |
| bow | fell 0 of 12 |
| dance, with a hop at its end | fell 0 of 12 |
| knocked over | stood again 12 of 12, after 0.7 s |
| dropped on the floor any way round | stood 12 of 12, after 0.8 s |

It walks 0.20 m/s when asked for 0.25, and 0.04 backward when asked for 0.1. Walking straight on it is 4 degrees off its course after 2.5 seconds.

Simulation on a flat floor. It has not run on a real robot yet.
