#!/usr/bin/env bash
# Start the optimisation-ladder measurement on the Orin, detached: every step built
# by build.sh plus TensorRT, Darknet and the final lithium builds as references,
# uncapped and at 30 fps, in the Orin's current power mode. No sudo needed.
#
#   bench/ladder/run.sh [sweep.py options]      REPEATS=10 by default
#   bench/ladder/finish.sh                      wait, fetch, statistics, figure, tables
#
# The measurement (about 4 hours) runs under nohup on the Orin, so closing this
# shell or session does not stop it. Step 00 (the CPU backend, 0.26 fps) cannot fill
# a 15 s window, so remote.sh measures it separately (90 s window, 3 repeats).
set -euo pipefail
JETSON="${JETSON:-chiff0@192.168.55.1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(dirname "$HERE")"
STAMP="ladder-$(ssh "$JETSON" date +%Y%m%d-%H%M%S)"
CAPS="${CAPS:-0,30}"
REPEATS="${REPEATS:-10}"

ENGINES="$(grep -v '^#' "$HERE/steps.tsv" | cut -f1 | grep -v '^00$' | sed 's/^/ladder_/' | paste -sd,)"
ENGINES="$ENGINES,lithium_fp16_cutlass_graphs,lithium_int8"
ENGINES="$ENGINES,tensorrt_fp16,tensorrt_fp16_graph,tensorrt_fp32,tensorrt_fp32_graph,tensorrt_int8_graph"
ENGINES="$ENGINES,darknet_cudnn_fp16,darknet_cudnn_fp32"

"$BENCH/sync.sh" > /dev/null
ssh "$JETSON" 'pkill -f "lithium-bench/src/bench/[d]ash.py" || true; sleep 1'
COMMIT="$(git -C "$BENCH/.." rev-parse --short HEAD)$(git -C "$BENCH/.." diff --quiet -- src test CMakeLists.txt || echo -dirty)"
ssh "$JETSON" "nohup setsid bash ~/lithium-bench/src/bench/ladder/remote.sh $STAMP $ENGINES $CAPS $REPEATS $COMMIT \
    > ~/lithium-bench/results/$STAMP.log 2>&1 < /dev/null & sleep 1; echo started"
echo "$STAMP" > "$BENCH/results/.ladder-stamp"
echo "ladder measurement started on the Orin: $STAMP"
echo "progress: ssh $JETSON tail -3 ~/lithium-bench/results/$STAMP.log"
