#!/usr/bin/env bash
# Final accuracy table: every engine on the same COCO val2017 images (run on the PC,
# no sudo). The first CALIB images (by id) calibrate INT8, the other 4800 are the
# evaluation set. Heads are dumped in chunks so the PC never holds more than one.
#
#   bench/int8/run_accuracy_full.sh
#
# lithium FP32 / FP16 / INT8, TensorRT (fp32, fp16, fp16 opt5, int8, best opt5) and
# Darknet (FP32 and FP16, its own letterbox). Needs COCO under $COCO with all 5000
# images in ~/coco/val2017 on the Orin. Results: bench/results/accuracy-full-*/.
set -euo pipefail
JETSON="${JETSON:-chiff0@192.168.55.1}"
COCO="${COCO:-$HOME/datasets/coco}"
CALIB="${CALIB:-200}"
CHUNK="${CHUNK:-400}"
LITHIUM="${LITHIUM:-fp32 fp16_cutlass_graphs int8}"
PLANS="${PLANS:-fp32 fp16 fp16_opt5 int8 best_opt5}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(dirname "$HERE")"
REPO="$(dirname "$BENCH")"
PY="$BENCH/.venv/bin/python"
OUT="$BENCH/results/accuracy-full-$(date +%Y%m%d-%H%M%S)"
CFG=reference/yolov3-tiny-letterbox.cfg
WTS=reference/yolov3-tiny.weights
ANN="$COCO/annotations/instances_val2017.json"
WORK="$(mktemp -d "$HOME/datasets/accfull.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT/det"

ls "$COCO/val2017" | sort > "$OUT/all.txt"
N="$(wc -l < "$OUT/all.txt")"
sed -n "1,${CALIB}p" "$OUT/all.txt" | sed 's|^|/home/chiff0/coco/val2017/|' > "$OUT/calib.txt"
sed -n "$((CALIB + 1)),${N}p" "$OUT/all.txt" | sed 's|^|/home/chiff0/coco/val2017/|' > "$OUT/eval.txt"
EVAL_N="$(wc -l < "$OUT/eval.txt")"
echo "calibration: $CALIB images, evaluation: $EVAL_N images, chunks of $CHUNK"

"$BENCH/sync.sh" > /dev/null
ssh "$JETSON" "mkdir -p ~/lithium-eval; test \$(ls ~/coco/val2017/*.jpg | wc -l) -ge $N || echo 'MISSING IMAGES on the Orin'"
ssh "$JETSON" 'bash ~/lithium-bench/src/bench/jetson_build.sh fp32 fp16_cutlass_graphs int8 2>&1 | grep -E "^-- (fp|int)|rror"'

# calibration on the FP32 build
scp -q "$OUT/calib.txt" "$JETSON:lithium-eval/calib.txt"
ssh "$JETSON" "cd ~/lithium-bench/src && ../build/fp32/dump_outputs stats $CFG $WTS ~/lithium-eval/calib.txt" > "$OUT/stats.tsv"
"$PY" "$HERE/calibrate.py" "$REPO/$CFG" "$OUT/stats.tsv" > "$REPO/reference/yolov3-tiny-letterbox.int8"
cp "$REPO/reference/yolov3-tiny-letterbox.int8" "$OUT/"
"$BENCH/sync.sh" > /dev/null
echo "INT8 scales written"

# chunks
split -l "$CHUNK" -d -a 3 "$OUT/eval.txt" "$WORK/chunk"
for list in "$WORK"/chunk[0-9]*; do
    c="$(basename "$list")"
    echo "== $c"
    scp -q "$list" "$JETSON:lithium-eval/chunk.txt"
    ssh "$JETSON" "set -e; cd ~/lithium-bench/src; rm -rf ~/lithium-eval/inputs; mkdir -p ~/lithium-eval/inputs
        ../build/fp32/dump_outputs inputs $CFG $WTS ~/lithium-eval/chunk.txt ~/lithium-eval/inputs 2> /dev/null"
    scp -q "$JETSON:lithium-eval/inputs/index.tsv" "$WORK/$c.index"

    fetch_and_decode() {   # name, remote dir, extra evaluate.py flags
        rm -rf "$WORK/dump"; mkdir -p "$WORK/dump"
        ssh "$JETSON" "tar cf - -C $2 ." | tar xf - -C "$WORK/dump"
        "$PY" "$HERE/evaluate.py" "$REPO/$CFG" "$WORK/dump" "$ANN" --out "$OUT/det/$1.$c.json" --no-score $3 > /dev/null
        ssh "$JETSON" "rm -rf $2"
    }
    for v in $LITHIUM; do
        ssh "$JETSON" "set -e; cd ~/lithium-bench/src; rm -rf ~/lithium-eval/h; mkdir -p ~/lithium-eval/h
            ../build/$v/dump_outputs heads $CFG $WTS ~/lithium-eval/chunk.txt ~/lithium-eval/h 2> /dev/null"
        fetch_and_decode "lithium_$v" "~/lithium-eval/h" ""
    done
    for plan in $PLANS; do
        ssh "$JETSON" "set -e; rm -rf ~/lithium-eval/t; mkdir -p ~/lithium-eval/t
            ~/lithium-bench/bin/trt_eval ~/trt/yolov3-tiny_$plan.plan ~/lithium-eval/inputs/index.tsv ~/lithium-eval/inputs ~/lithium-eval/t 2> /dev/null"
        fetch_and_decode "tensorrt_$plan" "~/lithium-eval/t" "--nchw"
    done
done
ssh "$JETSON" 'rm -rf ~/lithium-eval/inputs ~/lithium-eval/chunk.txt'

# Darknet runs on the whole evaluation list itself
awk '{printf "%d\t%s\t0\t0\t0\n", NR-1, $0}' "$OUT/eval.txt" > "$OUT/eval.index"
scp -q "$OUT/eval.index" "$JETSON:lithium-eval/eval.index"
for pair in "darknet_fp32:darknet_eval_cuda" "darknet_fp16:darknet_eval_cuda_fp16"; do
    name="${pair%%:*}"; bin="${pair#*:}"
    echo "== $name"
    ssh "$JETSON" "cd ~/lithium-bench/src && ../bin/$bin $CFG $WTS ~/lithium-eval/eval.index /tmp/det.json letterbox 2>&1 | tail -1"
    scp -q "$JETSON:/tmp/det.json" "$OUT/det/$name.all.json"
done

# scoring
echo
for name in $(ls "$OUT/det" | sed 's/\.[^.]*\.json$//' | sort -u); do
    files="$(ls "$OUT"/det/"$name".*.json | paste -sd, -)"
    "$PY" "$HERE/evaluate.py" --detections "$files" "$OUT/eval.index" "$ANN" > "$OUT/$name.txt"
    printf '%-26s %s\n' "$name" "$(grep -h 'mAP@0.5:0.95' "$OUT/$name.txt" | sed 's/^images [0-9]*  detections //')"
done | tee "$OUT/summary.txt"
echo "results: $OUT"
