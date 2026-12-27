#!/bin/sh
# Writes everything the robot needs into real/robot/, and with an address
# copies it there:   real/build.sh USER@192.168.1.50
set -e
cd "$(dirname "$0")"
dyno="${DYNO:-dyno}"
mkdir -p robot
for name in star check; do "$dyno" emit "../brain/$name.dy" --release > "robot/$name.c"; done
cp star_hw.c run.sh ../brain/upright.net ../brain/run.net ../brain/rise.net ../brain/hop.net ../brain/sway.net ../brain/kick.net robot/
chmod +x robot/run.sh
rm -rf robot/panel
mkdir -p robot/panel/vendor
cp panel/panel.py robot/panel/
cp -R panel/page robot/panel/
vendor=../src/microstar/web/static/vendor
cp $vendor/three.module.js $vendor/three.core.js $vendor/THREE-LICENSE.txt robot/panel/vendor/
if [ -n "$1" ]; then
    ssh "$1" 'mkdir -p microstar'
    scp -r robot/* "$1:microstar/"
    echo "there. Now: ssh -t $1 microstar/run.sh check"
fi
