# On the robot

`brain/star.dy` with the real servos and the real gyro behind it.

| | |
|---|---|
| `star_hw.c` | the bus of the robot, fifteen servos and the gyro board, and what steers it |
| `panel/` | the page that steers the robot from a browser, and the small server behind it |
| `build.sh` | writes the C code and the networks into `robot/`, and copies them to a robot |
| `run.sh` | runs there: stops the robot's own software, starts ours, and puts the old one back after it. It can also let ours start with the robot |
| `robot.py` | the simulated robot behind a serial port, to try all of that without one |
| `../brain/check.dy` | what to run first: it reads every joint and the gyro, then moves one joint after the other |

## The panel

The robot is steered from a browser. There is no app for it and no gamepad.

```bash
.venv/bin/python real/robot.py --lying --panel     # the simulated robot, and then http://localhost:8088
.venv/bin/python real/robot.py --lying --panel --wifi   # and from a phone in the same network, once a password is chosen
```

On the robot, after `build.sh`: `./run.sh password` once, and `./run.sh panel`. The page is then on
`http://ADDRESS-OF-THE-ROBOT:8088`, for a computer or a phone in the same network. With `./run.sh boot` it starts with the robot. The robot stays down until somebody
signs in and presses Stand up.

W A S D or the arrow keys walk and turn, Q and E step to the side, as long as they are held down. F runs, and A or D with it takes it round a bend. J hops, B bows,
K and L kick with the left and the right foot, 1 2 3 and V move the head, O is a surprise, Z a doze, X a dance with steps, and Escape sits it down. On a phone, upright or on its side, the same buttons are there for the thumbs. When a key goes up, the page goes away or the connection breaks, the
robot stops walking within half a second. When the panel itself ends, the robot sits down.

M is a dance to music. The page plays it, on the speaker of the computer or the phone, and tells the robot twice a second
which beat it is on. The tune is worked out in `tune.js`. *Own song* takes a file from your device instead: `beat.js` finds
its beats right there in the browser, and the file goes nowhere. It works best with a clear beat between 76 and 152 a minute. When the music
stops, or the page goes away, the robot stands still within two seconds.

What is drawn is the robot as its joints and its gyro say it is, and the footprints are counted from its own steps.
`panel/model.py` makes the shapes from the display model.

The password is kept as a scrypt hash that only the robot's user can read, and after five wrong ones the panel makes a computer wait. The
page is plain http: on a network with people that you don't trust, somebody could listen in. Don't open the port to the internet.

## Trying it without a robot

```bash
.venv/bin/python real/robot.py --lying     # gets up, walks, hops, is pushed and knocked over
.venv/bin/python real/robot.py --moves     # waves, is surprised, kicks, dances and dozes off
.venv/bin/python real/robot.py --run       # runs out of a walk and back into it, with a shove
.venv/bin/python real/robot.py --check     # check.dy, held in the air
.venv/bin/python real/robot.py --kill      # what is left when the program is killed
```

When the program ends, a second process lowers the robot and takes the torque off the servos, also
after `kill -9`. It doesn't get up with less than 7.2 V in the battery, and sits down when that stays under 7.0 V for
half a minute, or under 6.6 V or a servo over 75 degrees for three seconds. A joint that doesn't answer for 60 ms goes to the standing pose.

It has not run on a real robot yet.
