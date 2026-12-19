#!/usr/bin/env python3
"""Every headline number of the thesis with its source, computed from the ladder results.

  bench/.venv/bin/python bench/headline_numbers.py bench/results/<ladder run> [out.md]

Ratios carry a 95 % CI and Welch p-value (same method as stats.py). Use this file, not memory, when a number is needed in the text.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats as S  # noqa: E402

FINAL, TRT_G, TRT, DARK = "lithium_fp16_cutlass_graphs", "tensorrt_fp16_graph", "tensorrt_fp16", "darknet_cudnn_fp16"
INT8, TRT_I8 = "lithium_int8", "tensorrt_int8_graph"


def main():
    root = sys.argv[1].rstrip("/")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "headline.md")
    groups, labels, meta = S.load(root)
    st = {k: S.stats_for(v) for k, v in groups.items()}
    idle = meta["idle"]["vdd_in"]
    run = os.path.basename(root)
    L = []

    def fps(e):
        return st[(e, 0)]["fps"]

    def w30(e):
        return st[(e, 30)]["w"]

    def add(name, value, how):
        L.append(f"| {name} | {value} | {how} |")

    def c(x, d=2):
        return f"{x:.{d}f}".replace(".", ",")

    def rat(name, a, b, how):
        r, lo, hi, p = S.ratio(a, b)
        add(name, f"{c(r, 3)} [{c(lo, 3)}; {c(hi, 3)}], " + ("p < 1e-12" if p < 1e-12 else f"p = {p:.2g}"), how)

    add("idle floor of this run [W]", c(idle, 3), f"{run}/meta.json idle.vdd_in")
    for e, name in [("ladder_01", "step 01 (first GPU version)"), ("ladder_12", "step 12"), ("ladder_13", "step 13"),
                    ("ladder_16", "step 16 (last ladder step)"), (FINAL, "final lithium build (FP16, CUTLASS, graphs)"),
                    (INT8, "lithium INT8"), (TRT, "TensorRT FP16"), (TRT_G, "TensorRT FP16 + graph"),
                    (TRT_I8, "TensorRT INT8 + graph (uncalibrated)"), (DARK, "Darknet cuDNN FP16")]:
        f = fps(e)
        add(f"{name}: sl/s uncapped", f"{c(f['mean'], 1)} ± {c(f['sd'], 1)}, 95 % CI [{c(f['lo'], 1)}; {c(f['hi'], 1)}]",
            f"stats.csv: {e}, cap 0, fps_*")
        add(f"{name}: ms per frame (p50 / p99)", f"{c(st[(e, 0)]['lat_p50']['mean'], 3)} / {c(st[(e, 0)]['lat_p99']['mean'], 3)}",
            f"stats.csv: {e}, cap 0, lat_*")
        add(f"{name}: mJ per frame uncapped", c(st[(e, 0)]["mj"]["mean"], 1), f"stats.csv: {e}, cap 0, mJ_per_frame_mean")
        if (e, 30) in st and st[(e, 30)]["fps"]["mean"] > 28.5:
            w = w30(e)
            add(f"{name}: board W at 30 sl/s (and above idle)", f"{c(w['mean'], 2)} ± {c(w['sd'], 2)} ({c(w['mean'] - idle, 2)} above idle)",
                f"stats.csv: {e}, cap 30, W_mean − idle")
            add(f"{name}: mJ per frame at 30 sl/s (total / above idle)",
                f"{c(st[(e, 30)]['mj']['mean'], 1)} / {c(st[(e, 30)]['mj_marg']['mean'], 1)}",
                f"stats.csv: {e}, cap 30, mJ_per_frame_mean / mJ_marginal_mean")
    L.append("| | | |")
    rat("speed-up step 16 / step 01", fps("ladder_16"), fps("ladder_01"), "Welch/delta-method on the 10 repeats")
    rat("speed-up final build / step 01", fps(FINAL), fps("ladder_01"), "same")
    rat("step 13 / step 12 (device memory)", fps("ladder_13"), fps("ladder_12"), "same")
    rat("step 09 / step 08 (CUTLASS)", fps("ladder_09"), fps("ladder_08"), "same")
    rat("step 12 / step 11 (conv + maxpool fused)", fps("ladder_12"), fps("ladder_11"), "same")
    rat("step 11 / step 10 (direct layer-0 kernel)", fps("ladder_11"), fps("ladder_10"), "same")
    rat("final build / TensorRT FP16 + graph", fps(FINAL), fps(TRT_G), "TensorRT is faster if < 1")
    rat("final build / TensorRT FP16 (no graph)", fps(FINAL), fps(TRT), "")
    rat("final build / Darknet FP16", fps(FINAL), fps(DARK), "")
    rat("lithium INT8 / lithium FP16 (final)", fps(INT8), fps(FINAL), "")
    rat("lithium INT8 / TensorRT INT8 + graph", fps(INT8), fps(TRT_I8), "")
    L.append("| | | |")
    for e1, e2, name in [(FINAL, TRT_G, "final build vs TensorRT FP16 + graph"), (FINAL, TRT, "final build vs TensorRT FP16"),
                         (INT8, TRT_I8, "lithium INT8 vs TensorRT INT8 + graph")]:
        a, b = w30(e1)["mean"] - idle, w30(e2)["mean"] - idle
        add(f"{name}: power above idle at 30 sl/s", f"{c(a, 2)} vs {c(b, 2)} W ({c(100 * (a / b - 1), 1)} %)", "stats.csv, cap 30, W_mean − idle")
        a, b = st[(e1, 30)]["mj"]["mean"], st[(e2, 30)]["mj"]["mean"]
        add(f"{name}: whole-board mJ/frame at 30 sl/s", f"{c(a, 1)} vs {c(b, 1)} ({c(100 * (a / b - 1), 1)} %)", "stats.csv, cap 30, mJ_per_frame_mean")
        a, b = st[(e1, 0)]["mj"]["mean"], st[(e2, 0)]["mj"]["mean"]
        add(f"{name}: mJ/frame uncapped", f"{c(a, 1)} vs {c(b, 1)} ({c(100 * (a / b - 1), 1)} %)", "stats.csv, cap 0, mJ_per_frame_mean")
    a = w30("ladder_01")["mean"] - idle
    b = w30("ladder_16")["mean"] - idle
    add("engine power above idle at 30 sl/s, step 01 → step 16", f"{c(a, 2)} → {c(b, 2)} W ({c(100 * (b / a - 1), 1)} %)",
        "stats.csv, cap 30, W_mean − idle")
    with open(out, "w") as f:
        f.write("# Headline numbers\n\nGenerated by `bench/headline_numbers.py` from `" + run + "`. Mean ± sample sd over 10 repeats "
                "unless stated; CI = 95 % Student t; ratios = delta method + Welch.\n\n"
                "| quantity | value | source |\n|---|---|---|\n" + "\n".join(L) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
