#!/usr/bin/env bash
# Runs on the Orin, started by bench/floor/run.sh. Applies the idle-power changes
# one after another (cumulatively) and measures the idle floor and lithium at
# 30 fps after each one; everything is undone on exit, however the script ends.
#
#   floor_remote.sh <out dir> <engine> <commit>
set -u
export LC_ALL=C
OUT=$1 ENGINE=$2 COMMIT=$3

sudo -v || { echo "sudo failed"; exit 1; }
( while true; do sudo -n true 2> /dev/null; sleep 50; done ) &
KEEPALIVE=$!

TARGET0=$(systemctl get-default)
ISOLATED=0
GOVERNOR0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
restore() {
    echo "restoring: cores online, governor $GOVERNOR0, radios unblocked, $TARGET0"
    for c in 4 5; do echo 1 | sudo tee /sys/devices/system/cpu/cpu$c/online > /dev/null 2>&1; done
    for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
        echo "$GOVERNOR0" | sudo tee "$f" > /dev/null 2>&1
    done
    sudo rfkill unblock wifi; sudo rfkill unblock bluetooth
    [ "$ISOLATED" = 1 ] && sudo systemctl isolate "$TARGET0" > /dev/null 2>&1
    kill "$KEEPALIVE" 2> /dev/null
}
trap restore EXIT

measure() {
    echo
    echo "################ $1"
    sleep 20
    python3 ~/lithium-bench/src/bench/sweep.py --out "$OUT/$1" --only "$ENGINE" --caps 30 \
        --repeats 3 --idle 30 --commit "$COMMIT" | grep -E "idle|30 "
}

measure 0-baseline

# "systemctl isolate" stops every unit outside the target, which on this Orin also took down the USB
# network link to the PC. It is only worth doing when a desktop is actually running; the Orin already
# boots to multi-user.target, so there the headless step is a no-op and is skipped.
if systemctl is-active --quiet graphical.target; then
    ISOLATED=1
    sudo systemctl isolate multi-user.target
    measure 1-headless
else
    echo "graphical.target is not active (already headless), skipping the headless step"
fi

sudo rfkill block wifi; sudo rfkill block bluetooth
measure 2-radios-off

for c in 4 5; do echo 0 | sudo tee /sys/devices/system/cpu/cpu$c/online > /dev/null; done
measure 3-four-cores

for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -f "$f" ] && echo powersave | sudo tee "$f" > /dev/null
done
measure 4-powersave
