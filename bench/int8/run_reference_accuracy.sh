#!/usr/bin/env bash
# COCO accuracy of Darknet and TensorRT on the images of a run_accuracy.sh run, to
# validate the evaluation and to compare the engines (run on the PC, no sudo).
#
#   bench/int8/run_reference_accuracy.sh <accuracy dir>   e.g. bench/results/accuracy-...
#
# Darknet runs three ways: its own letterbox, a plain stretch resize (how the
# yolov3-tiny weights were trained) and lithium's exact input tensor. TensorRT
# runs on lithium's input tensor and its raw heads are decoded like lithium's.
set -euo pipefail
JETSON="${JETSON:-chiff0@192.168.55.1}"
COCO="${COCO:-$HOME/datasets/coco}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(dirname "$HERE")"
REPO="$(dirname "$BENCH")"
PY="$BENCH/.venv/bin/python"
DIR="${1:?accuracy result directory}"
CFG=reference/yolov3-tiny-letterbox.cfg
WTS=reference/yolov3-tiny.weights
ANN="$COCO/annotations/instances_val2017.json"
TMP="$(mktemp -d "$HOME/datasets/refacc.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

"$BENCH/sync.sh" > /dev/null
ssh "$JETSON" 'bash ~/lithium-bench/src/bench/jetson_build.sh fp32 2>&1 | grep -E "^-- (fp|dark|trt)|rror"'
scp -q "$DIR/eval.txt" "$JETSON:lithium-eval/eval.txt"

echo "== lithium's preprocessed input (float32 NCHW)"
ssh "$JETSON" "set -e; cd ~/lithium-bench/src; rm -rf ~/lithium-eval/inputs; mkdir -p ~/lithium-eval/inputs
    ../build/fp32/dump_outputs inputs $CFG $WTS ~/lithium-eval/eval.txt ~/lithium-eval/inputs 2>&1 | tail -1"

run_darknet() {   # name binary mode [input dir]
    local dir="${4:-}"
    echo "== $1"
    ssh "$JETSON" "cd ~/lithium-bench/src && ../bin/$2 $CFG $WTS ~/lithium-eval/inputs/index.tsv /tmp/det.json $3 $dir 2>&1 | tail -1"
    scp -q "$JETSON:/tmp/det.json" "$TMP/det.json"
    "$PY" "$HERE/evaluate.py" --detections "$TMP/det.json" "$DIR/index.tsv" "$ANN" | tee "$DIR/$1.txt" | tail -1
}
cp "$DIR/eval.txt" "$TMP/" 
scp -q "$JETSON:lithium-eval/inputs/index.tsv" "$DIR/index.tsv"
run_darknet darknet_fp32_letterbox darknet_eval_cuda letterbox
run_darknet darknet_fp32_stretch   darknet_eval_cuda stretch
run_darknet darknet_fp32_input     darknet_eval_cuda input '~/lithium-eval/inputs'
run_darknet darknet_fp16_letterbox darknet_eval_cuda_fp16 letterbox
run_darknet darknet_fp16_stretch   darknet_eval_cuda_fp16 stretch

for plan in fp32 fp16 fp16_opt5 int8 best_opt5; do
    echo "== tensorrt_$plan"
    ssh "$JETSON" "set -e; rm -rf ~/lithium-eval/trt; mkdir -p ~/lithium-eval/trt
        ~/lithium-bench/bin/trt_eval ~/trt/yolov3-tiny_$plan.plan ~/lithium-eval/inputs/index.tsv ~/lithium-eval/inputs ~/lithium-eval/trt 2>&1 | tail -1"
    rm -rf "$TMP/trt"; mkdir -p "$TMP/trt"
    ssh "$JETSON" "tar cf - -C ~/lithium-eval/trt ." | tar xf - -C "$TMP/trt"
    "$PY" "$HERE/evaluate.py" "$REPO/$CFG" "$TMP/trt" "$ANN" --nchw | tee "$DIR/tensorrt_$plan.txt" | tail -1
done
ssh "$JETSON" 'rm -rf ~/lithium-eval/trt ~/lithium-eval/inputs /tmp/det.json'

echo
for f in "$DIR"/*.txt; do
    printf '%-26s ' "$(basename "$f" .txt)"
    grep -h "mAP@0.5:0.95" "$f" | sed 's/^images [0-9]*  detections //' || true
done
