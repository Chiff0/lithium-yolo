#!/usr/bin/env python3
"""Full statistics for a sweep result directory (runs on the PC, standard library only).

  bench/.venv/bin/python bench/stats.py bench/results/<run> [--tex thesis/tabele]

Reads results.csv (one row per engine, fps cap and repeat) and writes, next to it:

  stats.csv   every engine and cap: repeats, mean, sample sd, 95% confidence
              interval (Student t) and coefficient of variation of throughput,
              power and energy per frame; per-frame latency (mean, within-window sd,
              median, p95, p99, p99.9, max); GPU clock and temperature
  stats.md    the same as readable tables; for a ladder run a step-by-step table
              with the speed-up over the previous step, its 95% confidence interval
              and the Welch t-test p-value (is the step real or noise?)

With --tex DIR also writes LaTeX tables (Slovenian captions, decimal comma) for the
thesis. Statistical notes: sd is across repeats (each repeat is one window of
--window seconds); the speed-up interval uses the delta method on the log of the
ratio of means with Welch-Satterthwaite degrees of freedom.
"""

import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lang

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = os.path.join(HERE, "ladder", "steps.tsv")


# ---------------------------------------------------------------- Student t, no scipy
def _betacf(a, b, x):
    tiny, eps = 1e-300, 1e-14
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_ppf(p, df):
    """Quantile of Student's t by bisection (p in (0.5, 1))."""
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def summary(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "lo": math.nan, "hi": math.nan,
                "cv": math.nan, "min": math.nan, "max": math.nan}
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    half = t_ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else math.nan
    return {"n": n, "mean": m, "sd": sd, "lo": m - half, "hi": m + half,
            "cv": 100 * sd / m if m else math.nan, "min": min(xs), "max": max(xs)}


def ratio(a, b):
    """Ratio of means a/b with a 95% CI (delta method on the log) and Welch t-test p-value."""
    if a["n"] < 2 or b["n"] < 2 or not a["mean"] or not b["mean"]:
        return math.nan, math.nan, math.nan, math.nan
    va, vb = a["sd"] ** 2 / a["n"], b["sd"] ** 2 / b["n"]
    r = a["mean"] / b["mean"]
    se_log = math.sqrt(va / a["mean"] ** 2 + vb / b["mean"] ** 2)
    if va + vb == 0:
        return r, r, r, 0.0
    df = (va + vb) ** 2 / (va ** 2 / (a["n"] - 1) + vb ** 2 / (b["n"] - 1))
    q = t_ppf(0.975, df)
    t = (a["mean"] - b["mean"]) / math.sqrt(va + vb)
    p = 2 * (1 - t_cdf(abs(t), df))
    return r, r * math.exp(-q * se_log), r * math.exp(q * se_log), p


# ---------------------------------------------------------------- loading
def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def load(root):
    groups = defaultdict(list)
    labels = {}
    with open(os.path.join(root, "results.csv")) as f:
        for row in csv.DictReader(f):
            if row.get("error"):
                continue
            groups[(row["engine"], int(row["cap"]))].append(row)
            labels[row["engine"]] = row["label"]
    meta = json.load(open(os.path.join(root, "meta.json")))
    return groups, labels, meta


def column(rows, key, scale=1.0):
    return [None if num(r.get(key)) is None else num(r[key]) * scale for r in rows]


def stats_for(rows):
    out = {
        "fps": summary(column(rows, "fps")),
        "w": summary(column(rows, "vdd_in")),
        "w_cpu_gpu": summary(column(rows, "vdd_cpu_gpu_cv")),
        "mj": summary(column(rows, "j_per_frame", 1000.0)),
        "mj_marg": summary(column(rows, "j_per_frame_marginal", 1000.0)),
        "mhz": summary(column(rows, "gpu_mhz")),
        "temp": summary(column(rows, "gpu_temp_end")),
        "lat_mean": summary(column(rows, "lat_mean")),
        "lat_sd": summary(column(rows, "lat_sd")),
        "lat_p50": summary(column(rows, "lat_p50")),
        "lat_p95": summary(column(rows, "lat_p95")),
        "lat_p99": summary(column(rows, "lat_p99")),
        "lat_p999": summary(column(rows, "lat_p999")),
        "lat_max": summary(column(rows, "lat_max")),
        "frames": summary(column(rows, "frames")),
        "w_win_sd": summary(column(rows, "vdd_in_sd")),
    }
    return out


def ladder_steps():
    steps = []
    if os.path.exists(STEPS):
        with open(STEPS) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    sid, commit, _api, _opts, label = line.rstrip("\n").split("\t")
                    steps.append({"id": int(sid), "engine": f"ladder_{sid}", "commit": commit, "label": label})
    return steps


# ---------------------------------------------------------------- output
def fmt(x, digits=2):
    return "—" if x is None or not math.isfinite(x) else f"{x:.{digits}f}"


def write_csv(path, all_stats, labels):
    cols = [("fps", "fps"), ("w", "W"), ("w_cpu_gpu", "W_compute"), ("mj", "mJ_per_frame"),
            ("mj_marg", "mJ_marginal"), ("mhz", "gpu_mhz")]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        head = ["engine", "label", "cap", "repeats"]
        for _, name in cols:
            head += [f"{name}_mean", f"{name}_sd", f"{name}_ci_lo", f"{name}_ci_hi", f"{name}_cv_pct",
                     f"{name}_min", f"{name}_max"]
        head += ["lat_mean_ms", "lat_sd_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "lat_p999_ms",
                 "lat_max_ms", "frames_per_window", "power_sd_within_window_W", "gpu_temp_end"]
        w.writerow(head)
        for (engine, cap), s in sorted(all_stats.items()):
            row = [engine, labels[engine], cap, s["fps"]["n"]]
            for key, _ in cols:
                x = s[key]
                row += [x["mean"], x["sd"], x["lo"], x["hi"], x["cv"], x["min"], x["max"]]
            row += [s["lat_mean"]["mean"], s["lat_sd"]["mean"], s["lat_p50"]["mean"], s["lat_p95"]["mean"],
                    s["lat_p99"]["mean"], s["lat_p999"]["mean"], s["lat_max"]["max"], s["frames"]["mean"],
                    s["w_win_sd"]["mean"], s["temp"]["mean"]]
            w.writerow(row)


def markdown(all_stats, labels, meta, steps):
    lines = ["# Statistics", "",
             f"- device {meta.get('host')}, power mode {meta.get('power_mode')}, commit {meta.get('commit')}",
             f"- {meta['window_s']} s window after {meta['settle_s']} s settle; idle floor "
             f"{meta['idle']['vdd_in']:.3f} W",
             "- ± is the sample standard deviation across repeats, [..] the 95 % confidence interval of the mean "
             "(Student t); CV = sd / mean",
             "- latency: per-frame time from forward start to sync over the whole window; p50/p95/p99 are means "
             "of the per-repeat percentiles, max the worst frame of any repeat", ""]

    def row(engine, cap):
        s = all_stats.get((engine, cap))
        if s is None or s["fps"]["n"] == 0:
            return None
        return s

    for cap, title in ((0, "Uncapped (maximum throughput)"), (30, "Held at 30 fps")):
        lines += [f"## {title}", "",
                  "| engine | n | fps | 95% CI | CV % | lat mean ms | sd ms | p50 | p95 | p99 | p99.9 | max | W | ± | mJ/frame | ± |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        order = [s["engine"] for s in steps] + sorted(e for e in labels if not e.startswith("ladder_"))
        for engine in order:
            s = row(engine, cap)
            if s is None:
                continue
            f, w, mj = s["fps"], s["w"], s["mj"]
            lines.append(
                f"| {labels[engine]} | {f['n']} | {f['mean']:.1f} ± {f['sd']:.2f} | "
                f"[{fmt(f['lo'], 1)}, {fmt(f['hi'], 1)}] | {fmt(f['cv'], 2)} | "
                f"{s['lat_mean']['mean']:.3f} | {s['lat_sd']['mean']:.3f} | {s['lat_p50']['mean']:.3f} | "
                f"{s['lat_p95']['mean']:.3f} | {s['lat_p99']['mean']:.3f} | {s['lat_p999']['mean']:.3f} | "
                f"{s['lat_max']['max']:.3f} | {w['mean']:.3f} | {w['sd']:.3f} | {mj['mean']:.2f} | {mj['sd']:.2f} |")
        lines.append("")

    ladder = [s for s in steps if row(s["engine"], 0)]
    if ladder:
        lines += ["## Ladder, step by step (uncapped throughput)", "",
                  "| # | step | fps ± sd | × previous [95% CI] | p (Welch) | × first GPU | W @30 fps | Δ W vs previous | mJ/frame |",
                  "|---:|---|---:|---|---:|---:|---:|---:|---:|"]
        prev = None
        first = None
        for st in ladder:
            a = all_stats[(st["engine"], 0)]["fps"]
            if first is None and st["id"] >= 1:
                first = a
            cells = [f"{st['id']:02d}", st["label"], f"{a['mean']:.1f} ± {a['sd']:.2f}"]
            if prev is not None:
                r, lo, hi, p = ratio(a, prev)
                cells += [f"{r:.3f} [{lo:.3f}, {hi:.3f}]", "<0.001" if p < 0.001 else f"{p:.3f}"]
            else:
                cells += ["", ""]
            cells.append(f"{a['mean'] / first['mean']:.2f}" if first and st["id"] >= 1 else "")
            w30 = row(st["engine"], 30)
            pw = row(prev_engine, 30) if prev is not None else None
            cells.append(f"{w30['w']['mean']:.3f} ± {w30['w']['sd']:.3f}" if w30 else "—")
            if w30 and pw:
                d = w30["w"]["mean"] - pw["w"]["mean"]
                cells.append(f"{d:+.3f}")
            else:
                cells.append("")
            cells.append(f"{all_stats[(st['engine'], 0)]['mj']['mean']:.1f}")
            lines.append("| " + " | ".join(cells) + " |")
            prev = a
            prev_engine = st["engine"]
        lines.append("")
    return "\n".join(lines)


def latex_ladder(all_stats, labels, steps, path):
    def comma(x, d):
        return f"{x:.{d}f}".replace(".", "{,}")

    rows = []
    prev = None
    for st in steps:
        s = all_stats.get((st["engine"], 0))
        if not s or s["fps"]["n"] == 0:
            continue
        a = s["fps"]
        w30 = all_stats.get((st["engine"], 30))
        cells = [f"{st['id']:02d}", lang.translate(st["label"]).replace("&", r"\&"),
                 f"${comma(a['mean'], 1)} \\pm {comma(a['sd'], 1)}$"]
        if prev is not None:
            r, lo, hi, p = ratio(a, prev)
            cells.append(f"${comma(r, 2)}$ [{comma(lo, 2)}; {comma(hi, 2)}]")
        else:
            cells.append("")
        cells.append(comma(s["lat_p99"]["mean"], 2))
        cells.append(f"${comma(w30['w']['mean'], 2)} \\pm {comma(w30['w']['sd'], 2)}$" if w30 and w30["fps"]["n"] else "--")
        cells.append(comma(s["mj"]["mean"], 1))
        rows.append(" & ".join(cells) + r" \\")
        prev = a
    body = "\n".join(rows)
    with open(path, "w") as f:
        f.write("% ustvarjeno z bench/stats.py, ne urejajte ročno\n"
                "\\begin{table}[htbp]\n\\centering\\scriptsize\n"
                "\\caption{Lestvica optimizacij: povprečje $\\pm$ standardni odklon prek ponovitev, "
                "pospešek proti prejšnjemu koraku z 95\\,\\% intervalom zaupanja, 99.\\ percentil časa slike, "
                "moč modula pri \\SI{30}{sl/s} in energija na sliko pri neomejeni hitrosti.}\n"
                "\\label{tab:lestvica-statistika}\n"
                "\\begin{tabular}{rp{4.6cm}rrrrr}\n\\toprule\n"
                "\\# & korak & sl/s & $\\times$ prejšnji & p99 [ms] & W pri 30 sl/s & mJ/sl. \\\\\n\\midrule\n"
                f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    print(f"  {path}")


STEP_REFS = [("darknet_cudnn_fp16", "Darknet cuDNN FP16"), ("tensorrt_fp16", "TensorRT FP16"),
             ("tensorrt_fp16_graph", "TensorRT FP16 + graf")]


def latex_steps(all_stats, labels, meta, steps, outdir):
    """One small table per ladder step: the step, the previous best (the previous step),
    Darknet FP16, TensorRT FP16 and TensorRT FP16 with graphs, with the ratio of this step to each row."""
    def comma(x, d):
        return f"{x:.{d}f}".replace(".", "{,}")

    idle = meta["idle"]["vdd_in"]

    def above(engine):
        s = all_stats.get((engine, 30))
        if not s or s["fps"]["n"] == 0 or s["fps"]["mean"] < 28.5:
            return "--"
        return comma(s["w"]["mean"] - idle, 2)

    def row(name, engine, this):
        s = all_stats[(engine, 0)]
        f = s["fps"]
        if this is None:
            cmp = "--"
        else:
            r, lo, hi, p = ratio(this["fps"], f)
            cmp = f"${comma(r, 2)}$ [{comma(lo, 2)}; {comma(hi, 2)}]"
        return " & ".join([name, f"${comma(f['mean'], 1)} \\pm {comma(f['sd'], 1)}$", cmp,
                           comma(s["lat_p99"]["mean"], 2), above(engine), comma(s["mj"]["mean"], 1)]) + r" \\"

    written = 0
    for i, st in enumerate(steps):
        this = all_stats.get((st["engine"], 0))
        if not this or this["fps"]["n"] == 0 or st["id"] < 1:
            continue
        rows = []
        prev = steps[i - 1] if i > 0 else None
        if prev and (prev["engine"], 0) in all_stats:
            rows.append(row(f"prejšnji korak ({prev['id']:02d})", prev["engine"], this))
        rows.append(row(f"\\textbf{{ta korak ({st['id']:02d})}}", st["engine"], None))
        for engine, name in STEP_REFS:
            if (engine, 0) in all_stats:
                rows.append(row(name, engine, this))
        body = "\n".join(rows)
        label = lang.translate(st["label"]).replace("&", r"\&")
        path = os.path.join(outdir, f"korak_{st['id']:02d}.tex")
        with open(path, "w") as f:
            f.write("% ustvarjeno z bench/stats.py, ne urejajte ročno\n"
                    "\\begin{table}[htbp]\n\\centering\\scriptsize\n"
                    f"\\caption{{Korak {st['id']:02d} ({label}) v primerjavi s prejšnjim korakom, orodjem Darknet in orodjem TensorRT "
                    "(15\\,W, isto delo na sliko). Stolpec $\\times$ pove, kolikokrat je ta korak hitrejši od vrstice "
                    "(95\\,\\% interval zaupanja). Moč je podana nad mirovno porabo (" + comma(idle, 2) + "\\,W) pri "
                    "\\SI{30}{\\slika\\per\\second}, energija pri neomejeni hitrosti.}\n"
                    f"\\label{{tab:korak-{st['id']:02d}}}\n"
                    "\\begin{tabular}{lrrrrr}\n\\toprule\n"
                    "& sl/s & $\\times$ ta korak & p99 [ms] & nad mir. [W] & mJ/sl. \\\\\n\\midrule\n"
                    f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
        written += 1
    print(f"  {written} x {outdir}/korak_NN.tex")


COMPARE = ["lithium_fp16_cutlass_graphs", "tensorrt_fp16_graph", "tensorrt_fp16", "lithium_int8",
           "tensorrt_int8_graph", "tensorrt_fp32_graph", "darknet_cudnn_fp16", "darknet_cudnn_fp32"]


def latex_compare(all_stats, labels, meta, path):
    def comma(x, d):
        return f"{x:.{d}f}".replace(".", "{,}")

    idle = meta["idle"]["vdd_in"]
    rows = []
    for engine in COMPARE:
        a, b = all_stats.get((engine, 0)), all_stats.get((engine, 30))
        if not a or not b or a["fps"]["n"] == 0:
            continue
        f, w = a["fps"], b["w"]
        rows.append(" & ".join([
            lang.translate(labels[engine]).replace("&", r"\&"),
            f"${comma(f['mean'], 1)} \\pm {comma(f['sd'], 1)}$",
            f"[{comma(f['lo'], 1)}; {comma(f['hi'], 1)}]",
            comma(a["lat_p99"]["mean"], 2),
            f"${comma(w['mean'], 2)} \\pm {comma(w['sd'], 2)}$",
            comma(w["mean"] - idle, 2),
            comma(a["mj"]["mean"], 1),
        ]) + r" \\")
    body = "\n".join(rows)
    with open(path, "w") as f:
        f.write("% ustvarjeno z bench/stats.py, ne urejajte ročno\n"
                "\\begin{table}[htbp]\n\\centering\\scriptsize\n"
                "\\caption{Primerjava izvajalnih okolij (15\\,W, ista enota dela): prepustnost, 99.\\ percentil časa slike, "
                "moč modula pri \\SI{30}{\\slika\\per\\second}, ta moč nad mirovno porabo (" + comma(idle, 2) + "\\,W) in energija "
                "na sliko pri neomejeni hitrosti. Pri TensorRT INT8 je načrt neumerjen (le hitrost).}\n"
                "\\label{tab:primerjava}\n"
                "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
                "okolje & sl/s & 95\\,\\% IZ & p99 [ms] & W pri 30 sl/s & nad mir. [W] & mJ/sl. \\\\\n\\midrule\n"
                f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    print(f"  {path}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    root = args[0].rstrip("/")
    groups, labels, meta = load(root)
    all_stats = {k: stats_for(rows) for k, rows in groups.items()}
    steps = ladder_steps()
    write_csv(os.path.join(root, "stats.csv"), all_stats, labels)
    with open(os.path.join(root, "stats.md"), "w") as f:
        f.write(markdown(all_stats, labels, meta, steps))
    print(f"  {os.path.join(root, 'stats.csv')}\n  {os.path.join(root, 'stats.md')}")
    if "--tex" in sys.argv:
        out = sys.argv[sys.argv.index("--tex") + 1]
        os.makedirs(out, exist_ok=True)
        latex_ladder(all_stats, labels, steps, os.path.join(out, "lestvica_statistika.tex"))
        latex_compare(all_stats, labels, meta, os.path.join(out, "primerjava.tex"))
        latex_steps(all_stats, labels, meta, steps, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
