# On the robot

`brain/star.dy` with the real servos and the real gyro behind it.

| | |
|---|---|
| `star_hw.c` | the bus of the robot, fifteen servos and the gyro board, and the keys that steer it |
| `build.sh` | writes the C code and the networks into `robot/`, and copies them to a robot |
| `run.sh` | runs there: stops the robot's own software, starts ours, and puts the old one back after it |
| `robot.py` | the simulated robot behind a serial port, to try all of that without one |
| `../brain/check.dy` | what to run first: it reads every joint and the gyro, then moves one joint after the other |

```bash
.venv/bin/python real/robot.py --lying     # gets up, walks, hops, is pushed and knocked over
.venv/bin/python real/robot.py --check     # check.dy, held in the air
.venv/bin/python real/robot.py --kill      # what is left when the program is killed
```

When the program ends, a second process lowers the robot and takes the torque off the servos, also
after `kill -9`. It doesn't get up with less than 7.2 V in the battery, and sits down when that stays under 7.0 V for
half a minute, or under 6.6 V or a servo over 75 degrees for three seconds. A joint that doesn't answer for 60 ms goes to the standing pose.

It has not run on a real robot yet.
