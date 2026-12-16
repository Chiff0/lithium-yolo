#!/usr/bin/env bash
# Wait for the ladder measurement started by run.sh, then fetch it and write the
# statistics (stats.md/csv, thesis/tabele) and the ladder figure and table.
#
#   bench/ladder/finish.sh [stamp]       default: the last one started
set -euo pipefail
JETSON="${JETSON:-chiff0@192.168.55.1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(dirname "$HERE")"
STAMP="${1:-$(cat "$BENCH/results/.ladder-stamp")}"
R="~/lithium-bench/results"

until ssh "$JETSON" "test -f $R/$STAMP/DONE"; do
    ssh "$JETSON" "tail -1 $R/$STAMP.log" | cut -c1-110
    sleep 120
done
mkdir -p "$BENCH/results/$STAMP"
scp -q "$JETSON:lithium-bench/results/$STAMP/*" "$BENCH/results/$STAMP/"
"$BENCH/.venv/bin/python" "$BENCH/stats.py" "$BENCH/results/$STAMP" --tex "$BENCH/../thesis/tabele"
"$BENCH/.venv/bin/python" "$BENCH/plot_ladder.py" "$BENCH/results/$STAMP"
echo "results: $BENCH/results/$STAMP"
