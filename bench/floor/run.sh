#!/usr/bin/env bash
# Idle-floor experiment from the PC: applies the changes in floor_remote.sh one
# after another and measures idle power and lithium at 30 fps after each, then
# fetches the results and writes summary.md. Asks for the Orin's sudo password.
#
#   bench/floor/run.sh            ENGINE=lithium_fp16_cutlass_graphs by default
#
# Results land in bench/results/floor-<timestamp>/.
set -euo pipefail
JETSON="${JETSON:-chiff0@192.168.55.1}"
ENGINE="${ENGINE:-lithium_fp16_cutlass_graphs}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(dirname "$HERE")"
STAMP="floor-$(ssh "$JETSON" date +%Y%m%d-%H%M%S)"
COMMIT="$(git -C "$BENCH/.." rev-parse --short HEAD)$(git -C "$BENCH/.." diff --quiet -- src test CMakeLists.txt || echo -dirty)"

"$BENCH/sync.sh" > /dev/null
ssh "$JETSON" 'pkill -f "lithium-bench/src/bench/[d]ash.py" || true; sleep 1'
ssh -t "$JETSON" "bash ~/lithium-bench/src/bench/floor/floor_remote.sh ~/lithium-bench/results/$STAMP $ENGINE $COMMIT"

mkdir -p "$BENCH/results/$STAMP"
scp -q -r "$JETSON:lithium-bench/results/$STAMP/*" "$BENCH/results/$STAMP/"
"$BENCH/.venv/bin/python" - "$BENCH/results/$STAMP" "$ENGINE" <<'EOF'
import csv, json, os, statistics, sys
root, engine = sys.argv[1], sys.argv[2]
lines = ["# Idle floor", "", f"engine at 30 fps: {engine}", "",
         "| step | idle W | W @30 fps | above idle |", "|---|---:|---:|---:|"]
for step in sorted(os.listdir(root)):
    d = os.path.join(root, step)
    if not os.path.isfile(os.path.join(d, "meta.json")):
        continue
    idle = json.load(open(os.path.join(d, "meta.json")))["idle"]["vdd_in"]
    rows = [r for r in csv.DictReader(open(os.path.join(d, "results.csv"))) if not r["error"]]
    w = statistics.mean(float(r["vdd_in"]) for r in rows) if rows else float("nan")
    lines.append(f"| {step} | {idle:.3f} | {w:.3f} | {w - idle:.3f} |")
open(os.path.join(root, "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
EOF
echo
echo "results: $BENCH/results/$STAMP"
