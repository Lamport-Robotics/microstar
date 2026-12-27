#!/bin/sh
# Starts Microstar on the robot. Run it there, over ssh:
#
#     ./run.sh check                 only reads, no servo gets power
#     ./run.sh check moving=true     held in the air: every joint moves a little
#     ./run.sh                       the robot stands up. Ctrl+C sits it down again
#
# w s forward and back, a d turn, q e to the side, r t round a bend, held down.
# j hop, b bow, x dance, 1 nod, 2 shake of the head, 3 tilt. A gamepad works too.
set -e
cd "$(dirname "$0")"
name=star
[ "$1" = check ] && { name=check; shift; }

# the bus of the servos. A robot with another main board has it somewhere else
port="${STAR_PORT:-/dev/ttyS3}"
if [ -S /run/arduino-router.sock ] || [ ! -c "$port" ]; then
    echo "this robot has another main board: no servos on $port. Nothing was started" >&2
    exit 1
fi

# made on the robot, from the C that build.sh wrote on the computer
if [ ! -x "$name" ] || [ "$name.c" -nt "$name" ] || [ star_hw.c -nt "$name" ]; then
    gcc -O2 -std=gnu11 -fwrapv -fno-strict-aliasing -ffp-contract=off -o "$name" "$name.c" star_hw.c -lm -lpthread
fi

# how the gyro board sits, as the robot's own software measured it
level=$(python3 - <<'PY'
import json
try:
    print(",".join(map(str, json.load(open("/etc/robot/imu-pair.json"))["alignments"]["id200"]["rotation_wxyz"])))
except FileNotFoundError:
    pass
PY
)

running=no
systemctl is-active --quiet robotd && running=yes
again() {
    # the robot sits down by itself first
    sleep 3
    if [ $running = yes ]; then sudo systemctl start robotd; fi
}
if [ $running = yes ]; then sudo systemctl stop robotd; fi
trap again EXIT
trap : INT
[ "$name" = star ] && set -- walking=upright.net rising=rise.net hopping=hop.net "$@"
STAR_PORT="$port" STAR_LEVEL="$level" "./$name" "$@"
