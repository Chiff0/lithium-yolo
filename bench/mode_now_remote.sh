#!/usr/bin/env bash
# Runs on the Orin, detached by mode_now.sh. Measures the power mode the Orin is in
# right now (no sudo needed) into <results>/<stamp>/<mode name>/, then writes
# <results>/<stamp>/<mode name>.DONE.
#
#   mode_now_remote.sh <stamp> <engines> <caps> <repeats> <commit>
set -u
export LC_ALL=C
STAMP=$1 ENGINES=$2 CAPS=$3 REPEATS=$4 COMMIT=$5
R=~/lithium-bench/results
ID=$(nvpmodel -q 2> /dev/null | sed -n 2p)
NAME=$(grep -oP "ID=$ID NAME=\K\S+" /etc/nvpmodel.conf | head -1)
mkdir -p "$R/$STAMP"
python3 ~/lithium-bench/src/bench/sweep.py --out "$R/$STAMP/$NAME" --only "$ENGINES" \
    --caps "$CAPS" --repeats "$REPEATS" --commit "$COMMIT"
touch "$R/$STAMP/$NAME.DONE"
