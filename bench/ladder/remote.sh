#!/usr/bin/env bash
# Runs on the Orin, detached by ladder/run.sh (nohup + setsid), so a lost ssh
# connection or a closed session on the PC cannot stop the measurement. Writes
# $R/<stamp>/DONE when everything, including the merge of the CPU step, is finished.
#
#   remote.sh <stamp> <engines> <caps> <repeats> <commit>
set -u
STAMP=$1 ENGINES=$2 CAPS=$3 REPEATS=$4 COMMIT=$5
R=~/lithium-bench/results
SWEEP=~/lithium-bench/src/bench/sweep.py

python3 "$SWEEP" --out "$R/$STAMP" --only "$ENGINES" --caps "$CAPS" --repeats "$REPEATS" --commit "$COMMIT"
python3 "$SWEEP" --out "$R/$STAMP-cpu" --only ladder_00 --caps 0 --repeats 3 --window 90 \
    --settle 10 --idle 5 --commit "$COMMIT"
python3 - "$R/$STAMP" <<'PY'
import csv, sys
root = sys.argv[1]
rows = list(csv.DictReader(open(root + "/results.csv")))
extra = list(csv.DictReader(open(root + "-cpu/results.csv")))
with open(root + "/results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
    w.writeheader()
    w.writerows(extra + rows)
PY
touch "$R/$STAMP/DONE"
