#!/usr/bin/env bash
# INT8 calibration and COCO accuracy of lithium FP32 / FP16 / INT8 (run on the PC).
#
#   bench/int8/run_accuracy.sh
#
# 1. picks COCO val2017 subsets: the first EVAL images by id for evaluation and
#    the next CALIB images for calibration (disjoint), copies them to the Orin
# 2. builds the fp32, fp16_cutlass_graphs and int8 variants
# 3. calibrates on the FP32 build and writes reference/yolov3-tiny-letterbox.int8
# 4. dumps the YOLO heads of every variant on the evaluation images, fetches them
#    and scores them with pycocotools (bench/int8/evaluate.py)
#
# Needs COCO under $COCO (val2017/ and annotations/instances_val2017.json) and
# pycocotools in bench/.venv. Dumps (~0.9 MB per image and variant) go to
# $DUMPS, outside the repository; the scores land in bench/results/accuracy-*/.
set -euo pipefail
JETSON="${JETSON:-chiff0@192.168.55.1}"
COCO="${COCO:-$HOME/datasets/coco}"
DUMPS="${DUMPS:-$HOME/datasets/lithium-dumps}"
EVAL="${EVAL:-500}"
CALIB="${CALIB:-200}"
VARIANTS="${VARIANTS:-fp32 fp16_cutlass_graphs int8}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(dirname "$HERE")"
REPO="$(dirname "$BENCH")"
PY="$BENCH/.venv/bin/python"
STAMP="accuracy-$(date +%Y%m%d-%H%M%S)"
OUT="$BENCH/results/$STAMP"
CFG=reference/yolov3-tiny-letterbox.cfg
WTS=reference/yolov3-tiny.weights
mkdir -p "$OUT" "$DUMPS"

# 1. image subsets
# (no "| head" after sort: head closing the pipe early kills the script under pipefail)
ls "$COCO/val2017" | sort > "$OUT/all.txt"
sed -n "1,$((EVAL + CALIB))p" "$OUT/all.txt" > "$OUT/subset.txt"
sed -n "1,${EVAL}p" "$OUT/subset.txt" | sed 's|^|/home/chiff0/coco/val2017/|' > "$OUT/eval.txt"
sed -n "$((EVAL + 1)),$((EVAL + CALIB))p" "$OUT/subset.txt" | sed 's|^|/home/chiff0/coco/val2017/|' > "$OUT/calib.txt"
rm "$OUT/all.txt"
ssh "$JETSON" 'mkdir -p ~/coco/val2017 ~/lithium-eval'
tar cf - -C "$COCO/val2017" -T "$OUT/subset.txt" | ssh "$JETSON" 'tar xf - -C ~/coco/val2017'
scp -q "$OUT/eval.txt" "$OUT/calib.txt" "$JETSON:lithium-eval/"
echo "images: $EVAL for evaluation, $CALIB for calibration"

# 2. builds
"$BENCH/sync.sh" > /dev/null
ssh "$JETSON" "bash ~/lithium-bench/src/bench/jetson_build.sh $VARIANTS" | grep -E '^-- (fp|int)|rror'

# 3. calibration on the FP32 build
ssh "$JETSON" "cd ~/lithium-bench/src && ../build/fp32/dump_outputs stats $CFG $WTS ~/lithium-eval/calib.txt" \
    > "$OUT/stats.tsv"
"$PY" "$HERE/calibrate.py" "$REPO/$CFG" "$OUT/stats.tsv" > "$REPO/reference/yolov3-tiny-letterbox.int8"
cp "$REPO/reference/yolov3-tiny-letterbox.int8" "$OUT/"
"$BENCH/sync.sh" > /dev/null
echo "scales: reference/yolov3-tiny-letterbox.int8"

# 4. dumps and scores
for v in $VARIANTS; do
    echo "== $v"
    ssh "$JETSON" "set -e; rm -rf ~/lithium-eval/$v; mkdir -p ~/lithium-eval/$v; cd ~/lithium-bench/src
        ../build/$v/dump_outputs heads $CFG $WTS ~/lithium-eval/eval.txt ~/lithium-eval/$v 2>&1 | tail -1"
    rm -rf "$DUMPS/$v"
    mkdir -p "$DUMPS/$v"
    ssh "$JETSON" "tar cf - -C ~/lithium-eval/$v ." | tar xf - -C "$DUMPS/$v"
    ssh "$JETSON" "rm -rf ~/lithium-eval/$v"
    "$PY" "$HERE/evaluate.py" "$REPO/$CFG" "$DUMPS/$v" "$COCO/annotations/instances_val2017.json" \
        --out "$DUMPS/$v/detections.json" | tee "$OUT/$v.txt" | tail -1
done

echo
grep -h "mAP@0.5:0.95" "$OUT"/*.txt | paste <(printf '%s\n' $VARIANTS) -
echo "results: $OUT"
