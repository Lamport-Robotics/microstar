#!/bin/sh
# Writes everything the robot needs into real/robot/, and with an address
# copies it there:   real/build.sh USER@192.168.1.50
set -e
cd "$(dirname "$0")"
dyno="${DYNO:-dyno}"
mkdir -p robot
for name in star check; do "$dyno" emit "../brain/$name.dy" --release > "robot/$name.c"; done
cp star_hw.c run.sh ../brain/upright.net ../brain/rise.net ../brain/hop.net robot/
chmod +x robot/run.sh
if [ -n "$1" ]; then
    ssh "$1" 'mkdir -p microstar'
    scp robot/* "$1:microstar/"
    echo "there. Now: ssh -t $1 microstar/run.sh check"
fi
