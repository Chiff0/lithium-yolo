#!/usr/bin/env bash
# Compile every figure source in this folder to a PDF in ../ (thesis/slike/).
#   thesis/slike/izvori/build.sh [name ...]      default: all slika_*.tex
set -euo pipefail
cd "$(dirname "$0")"
names=("$@")
[ ${#names[@]} -eq 0 ] && names=($(ls slika_*.tex | sed 's/\.tex$//'))
for n in "${names[@]}"; do
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=.. "$n.tex" > "$n.log" 2>&1 \
        && echo "ok   $n" || { echo "FAIL $n (see izvori/$n.log)"; grep -m3 -A2 '^!' "$n.log"; }
    rm -f "../$n.aux" "../$n.log"
done
