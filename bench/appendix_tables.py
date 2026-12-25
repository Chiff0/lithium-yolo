#!/usr/bin/env python3
"""Appendix tables of every measurement of one power mode (Slovene, decimal comma).

  bench/.venv/bin/python bench/appendix_tables.py bench/results/modes-final/7W thesis/tabele/priloga_7W.tex

Reads results.csv and meta.json of the mode directory; one block of rows per engine, one row per fps cap.
"""
import csv
import json
import os
import statistics
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lang  # noqa: E402

ORDER = ["lithium_fp16_cutlass_graphs", "lithium_int8", "lithium_fp32", "tensorrt_fp16_graph", "tensorrt_fp16",
         "tensorrt_int8_graph", "tensorrt_fp32", "darknet_cudnn_fp16", "darknet_cudnn_fp32"]


def c(x, d):
    return f"{x:.{d}f}".replace(".", "{,}")


def main():
    mode_dir = sys.argv[1].rstrip("/")
    out = sys.argv[2]
    mode = os.path.basename(mode_dir)
    meta = json.load(open(os.path.join(mode_dir, "meta.json")))
    idle = meta["idle"]["vdd_in"]
    groups = OrderedDict()
    labels = {}
    for r in csv.DictReader(open(os.path.join(mode_dir, "results.csv"))):
        if r.get("error"):
            continue
        groups.setdefault((r["engine"], int(r["cap"])), []).append(r)
        labels[r["engine"]] = r["label"]

    def col(rows, key, scale=1.0):
        return [float(r[key]) * scale for r in rows if r.get(key) not in (None, "")]

    def mean(rows, key, scale=1.0):
        return statistics.mean(col(rows, key, scale))

    def sd(rows, key):
        v = col(rows, key)
        return statistics.stdev(v) if len(v) > 1 else 0.0

    lines = []
    for e in ORDER:
        caps = sorted([k[1] for k in groups if k[0] == e], key=lambda x: (x == 0, x))
        if not caps:
            continue
        for i, cap in enumerate(caps):
            rs = groups[(e, cap)]
            name = lang.translate(labels[e]).replace(" *", "").replace("darknet", "Darknet") if i == 0 else ""
            lines.append(" & ".join([
                name, "brez" if cap == 0 else str(cap),
                f"${c(mean(rs, 'fps'), 1)} \\pm {c(sd(rs, 'fps'), 1)}$",
                f"${c(mean(rs, 'vdd_in'), 2)} \\pm {c(sd(rs, 'vdd_in'), 2)}$",
                c(mean(rs, "vdd_cpu_gpu_cv"), 2), c(mean(rs, "vdd_soc"), 2),
                c(mean(rs, "j_per_frame", 1000), 1), c(mean(rs, "j_per_frame_marginal", 1000), 1),
                f"{mean(rs, 'gpu_mhz'):.0f}", c(mean(rs, "lat_p50"), 2), c(mean(rs, "lat_p99"), 2)]) + r" \\")
        lines.append(r"\addlinespace[2pt]")
    lines.pop()
    tag = mode.lower()
    mode_tex = mode.replace("W", "\\,W") if mode != "MAXN" else "MAXN"
    with open(out, "w") as f:
        f.write(f"% ustvarjeno iz bench/results/modes-final/{mode}/results.csv (bench/appendix_tables.py), ne urejajte ročno\n"
                "\\begin{table}[p]\n\\centering\n"
                f"\\caption{{Vse meritve v načinu {mode_tex} (5 ponovitev, povprečje, pri hitrosti in moči tudi standardni odklon). "
                f"\\texttt{{VDD\\_IN}} je skupna moč modula, mirovna poraba v tem načinu je {c(idle, 2)}\\,W. MHz je povprečna frekvenca GPE, "
                "p50 in p99 sta percentila časa slike.}\n"
                f"\\label{{tab:priloga-{tag}}}\n\\resizebox{{\\textwidth}}{{!}}{{%\n\\begin{{tabular}}{{lrrrrrrrrrr}}\n\\toprule\n"
                " & omejitev & & \\texttt{VDD\\_IN} & \\texttt{CPU\\_GPU\\_CV} & \\texttt{SOC} & $E$ & $E_\\text{m}$ & & p50 & p99 \\\\\n"
                "okolje & [sl/s] & sl/s & [W] & [W] & [W] & [mJ/sl.] & [mJ/sl.] & MHz & [ms] & [ms] \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    print(out)


if __name__ == "__main__":
    main()
