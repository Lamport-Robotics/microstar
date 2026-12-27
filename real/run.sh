#!/bin/sh
# Microstar, on the robot itself. Run it there, over ssh:
#
#     ./run.sh check                 only reads, no servo gets power
#     ./run.sh check moving=true     held in the air: every joint moves a little
#     ./run.sh password              the password of the panel
#     ./run.sh panel                 the panel: http://ADDRESS-OF-THE-ROBOT:8088 in a browser
#     ./run.sh boot                  the panel starts with the robot from now on
#     ./run.sh boot off              and no longer. The robot's first software starts again
#     ./run.sh                       without a browser: it stands up, and Ctrl+C sits it down
#
# Without a browser: w s forward and back, a d turn, q e to the side, r t round a bend,
# held down. j hop, b bow, x dance, 1 nod, 2 shake of the head, 3 tilt.
set -e
cd "$(dirname "$0")"
unit=/etc/systemd/system/microstar.service

if [ "$1" = password ]; then exec python3 panel/panel.py password; fi

if [ "$1" = boot ] && [ "$2" = off ]; then
    sudo systemctl disable --now microstar
    sudo rm -f "$unit"
    sudo systemctl daemon-reload
    if systemctl cat robotd >/dev/null 2>&1; then sudo systemctl enable --now robotd; fi
    echo "the panel no longer starts with the robot"
    exit
fi

# the bus of the servos. A robot with another main board has it somewhere else
port="${STAR_PORT:-/dev/ttyS3}"
if [ -S /run/arduino-router.sock ] || [ ! -c "$port" ]; then
    echo "this robot has another main board: no servos on $port. Nothing was started" >&2
    exit 1
fi

# made on the robot, from the C that build.sh wrote on the computer
make() {
    if [ ! -x "$1" ] || [ "$1.c" -nt "$1" ] || [ star_hw.c -nt "$1" ]; then
        gcc -O2 -std=gnu11 -fwrapv -fno-strict-aliasing -ffp-contract=off -o "$1" "$1.c" star_hw.c -lm -lpthread
    fi
}

if [ "$1" = boot ]; then
    make star
    if [ ! -f "$HOME/.microstar/panel.json" ]; then python3 panel/panel.py password; fi
    # it only reads until somebody signs in and asks it to stand. When it is stopped, all
    # of it is asked to end and has the time to sit down
    sudo tee "$unit" >/dev/null <<UNIT
[Unit]
Description=Microstar and its panel
Conflicts=robotd.service
After=robotd.service network.target

[Service]
User=$(id -un)
SupplementaryGroups=$(stat -c %G "$port")
WorkingDirectory=$(pwd)
ExecStart=/bin/sh $(pwd)/run.sh serve
Restart=always
RestartSec=5
KillMode=control-group
TimeoutStopSec=15
NoNewPrivileges=yes
ProtectSystem=full
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
UNIT
    sudo systemctl daemon-reload
    if systemctl cat robotd >/dev/null 2>&1; then sudo systemctl disable --now robotd; fi
    sudo systemctl enable microstar
    sudo systemctl restart microstar
    sleep 2
    systemctl --no-pager --lines 5 status microstar
    exit
fi

if [ ! -r "$port" ] || [ ! -w "$port" ]; then
    echo "$(id -un) may not use $port. Once: sudo usermod -aG $(stat -c %G "$port") $(id -un), and sign in again" >&2
    exit 1
fi

name=star
[ "$1" = check ] && { name=check; shift; }
make "$name"

# how the gyro board sits, as the robot's own software measured it
level=$(python3 - <<'PY'
import json
try:
    print(",".join(map(str, json.load(open("/etc/robot/imu-pair.json"))["alignments"]["id200"]["rotation_wxyz"])))
except (OSError, KeyError):
    pass
PY
)
export STAR_PORT="$port" STAR_LEVEL="$level"
nets="walking=upright.net running=run.net rising=rise.net hopping=hop.net swaying=sway.net kicking=kick.net"

# from the unit above, which keeps the robot's first software away by itself
if [ "$1" = serve ]; then exec python3 panel/panel.py --star ./star $nets; fi

if systemctl is-active --quiet microstar; then
    echo "the panel is running already. First: sudo systemctl stop microstar" >&2
    exit 1
fi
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
if [ "$1" = panel ]; then
    python3 panel/panel.py --star ./star $nets
elif [ "$name" = star ]; then
    ./star $nets "$@"
else
    ./check "$@"
fi
