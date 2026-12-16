#!/usr/bin/env bash
# Start the power/throughput benchmark for the Orin's CURRENT power mode, detached
# on the Orin (no sudo). Results go to bench/results/<stamp>/<mode>/ when fetched.
#
#   STAMP=modes-final bench/mode_now.sh          start (15W by default after a boot)
#   STAMP=modes-final bench/mode_now.sh fetch    wait for it, fetch, plot and statistics
#
# Switching to another mode needs sudo and a human: see thesis/gradivo/TOMORROW.md.
set -euo pipefail
JETSON="${JETSON:-chiff0@192.168.55.1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
STAMP="${STAMP:-modes-final}"
CAPS="${CAPS:-0,60,30,15}"
REPEATS="${REPEATS:-5}"
ENGINES="${ENGINES:-lithium_fp16_cutlass_graphs,lithium_int8,lithium_fp32,tensorrt_fp16_graph,tensorrt_fp16,tensorrt_int8_graph,tensorrt_fp32,darknet_cudnn_fp16,darknet_cudnn_fp32}"
R="~/lithium-bench/results"

if [ "${1:-}" = fetch ]; then
    NAME="$(ssh "$JETSON" 'ID=$(nvpmodel -q | sed -n 2p); grep -oP "ID=$ID NAME=\K\S+" /etc/nvpmodel.conf | head -1')"
    until ssh "$JETSON" "test -f $R/$STAMP/$NAME.DONE"; do sleep 60; done
    mkdir -p "$HERE/results/$STAMP/$NAME"
    scp -q "$JETSON:lithium-bench/results/$STAMP/$NAME/*" "$HERE/results/$STAMP/$NAME/"
    "$HERE/.venv/bin/python" "$HERE/plot.py" "$HERE/results/$STAMP/$NAME" > /dev/null
    "$HERE/.venv/bin/python" "$HERE/stats.py" "$HERE/results/$STAMP/$NAME"
    echo "fetched: $HERE/results/$STAMP/$NAME"
    exit 0
fi

"$HERE/sync.sh" > /dev/null
ssh "$JETSON" 'pkill -f "lithium-bench/src/bench/[d]ash.py" || true; sleep 1'
COMMIT="$(git -C "$HERE/.." rev-parse --short HEAD)$(git -C "$HERE/.." diff --quiet -- src test CMakeLists.txt || echo -dirty)"
ssh "$JETSON" "nohup setsid bash ~/lithium-bench/src/bench/mode_now_remote.sh $STAMP $ENGINES $CAPS $REPEATS $COMMIT \
    > ~/lithium-bench/results/$STAMP-now.log 2>&1 < /dev/null & sleep 1; echo started"
echo "started in mode: $(ssh "$JETSON" 'nvpmodel -q | head -1')"
