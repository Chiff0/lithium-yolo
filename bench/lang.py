"""Slovene figure text for the thesis. FIG_LANG=sl switches plot.py, plot_ladder.py and
plot_modes.py to Slovene labels and decimal commas; figures are then written as <name>_sl.{png,pdf}."""

import os
import re

SL = os.environ.get("FIG_LANG", "en") == "sl"

_DICT = {
    "CPU backend (im2col + GEMM)": "CPE (im2col + GEMM)",
    "GPU: im2col + cuBLAS FP32, NCHW": "GPE: im2col + cuBLAS FP32, NCHW",
    "TF32 GEMMs": "GEMM v TF32",
    "FP16 GEMM inputs": "FP16 vhodi v GEMM",
    "batchnorm folding": "zlitje batchnorm",
    "NHWC + weight reorder": "NHWC + preureditev uteži",
    "FP16 end to end": "FP16 skozi celotno mrežo",
    "bias + leaky fused": "bias + leaky zlito",
    "bias + leaky + maxpool fused": "bias + leaky + maxpool zlito",
    "CUTLASS implicit GEMM": "implicitni GEMM (CUTLASS)",
    "layer 0 on CUTLASS (padded) + autotuning": "sloj 0 na CUTLASS (z dopolnitvijo) + samodejna izbira",
    "direct layer-0 kernel": "neposredno jedro za sloj 0",
    "layer-0 conv + maxpool fused": "sloj 0: konvolucija + maxpool zlito",
    "constant memory + device memory": "konstantni + napravni pomnilnik",
    "CUDA graphs": "grafi CUDA",
    "bias + leaky in the CUTLASS epilogue": "bias + leaky v epilogu CUTLASS",
    "YOLO convs on CUTLASS, route alias, upsample into route":
        "YOLO konvolucije na CUTLASS, alias route, upsample v route",
    "lithium (ours)": "lithium (naš pogon)",
    "lithium GPU FP16 CUTLASS graphs": "lithium GPE FP16 CUTLASS + grafi",
    "lithium GPU INT8 calibrated": "lithium GPE INT8 (umerjen)",
    "idle floor": "mirovna poraba",
    "rest of board": "preostanek modula",
    "Throughput": "Prepustnost",
    "Power at 30 fps": "Moč pri 30 sl/s",
    "frames per second, uncapped": "slik na sekundo, brez omejitve",
    "board power at 30 fps, W (grey = idle floor)": "moč modula pri 30 sl/s, W (siva = mirovna poraba)",
    "cannot hold 30 fps": "ne zmore 30 sl/s",
    "frames per second (log)": "slik na sekundo (logaritemska os)",
    "board power, W": "moč modula, W",
    "board W at 30 fps": "moč modula pri 30 sl/s, W",
    "idle": "mirovna",
    "not run": "ni izmerjeno",
}


def N(x, fmt=".2f"):
    s = format(x, fmt)
    return s.replace(".", ",") if SL else s


def T(s):
    return _DICT.get(s, s) if SL else s


def L(label):
    """Translate an engine / ladder label when FIG_LANG=sl."""
    return translate(label) if SL else label


def translate(label):
    """Translate an engine / ladder label (optional '12 ' prefix, optional ' *' caveat mark)."""
    m = re.match(r"^(\d\d )?(.*?)( \*)?$", label)
    pre, body, star = m.group(1) or "", m.group(2), m.group(3) or ""
    body = _DICT.get(body, body)
    body = body.replace(" + graph", " + graf").replace("lithium GPU", "lithium GPE")
    return pre + body + star


def tick_formatter():
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: N(v, "g"))
