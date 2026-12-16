#!/usr/bin/env python3
"""INT8 activation scales from dump_outputs statistics (AI-assisted INT8 path).

  calibrate.py <cfg> <stats.tsv> [--peak]  >  <cfg without .cfg>.int8

stats.tsv comes from `dump_outputs stats` run on an FP32 build over the
calibration images. Every convolution output gets scale = |x| / 127, where |x|
is the mean 99.99th percentile over the images (or the largest value seen, with
--peak). Layers that only move values (maxpool, upsample, yolo, a route with
one source) inherit the scale of their source, and every source of a
concatenating route is forced onto one shared scale, because the engine copies
the raw INT8 values into the concatenation without rescaling.
"""

import sys


def read_cfg(path):
    layers = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("["):
                layers.append({"type": line.strip("[]")})
            elif "=" in line and layers:
                key, value = (s.strip() for s in line.split("=", 1))
                layers[-1][key] = value
    return [l for l in layers if l["type"] != "net"]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    layers = read_cfg(sys.argv[1])
    column = "peak" if "--peak" in sys.argv else "p9999"

    stats = {}
    with open(sys.argv[2]) as f:
        header = f.readline().split()
        while header[:1] != ["index"]:      # the backend may print a banner first
            header = f.readline().split()
        for line in f:
            row = dict(zip(header, line.split()))
            stats[int(row["index"])] = float(row[column])
    if len(stats) != len(layers):
        print(f"stats have {len(stats)} layers, the cfg {len(layers)}", file=sys.stderr)
        return 1

    # root[i]: the convolution whose scale layer i carries
    root = list(range(len(layers)))
    sources = {}
    for i, layer in enumerate(layers):
        kind = layer["type"]
        if kind in ("maxpool", "upsample", "yolo"):
            root[i] = root[i - 1]
        elif kind == "route":
            refs = [int(r) for r in layer["layers"].split(",")]
            refs = [i + r if r < 0 else r for r in refs]
            sources[i] = refs
            root[i] = root[refs[0]]
        elif kind != "convolutional":
            print(f"layer {i}: unsupported type {kind}", file=sys.stderr)
            return 1

    scale = {i: max(stats[i], 1e-6) / 127.0 for i, l in enumerate(layers) if l["type"] == "convolutional"}

    # concatenating routes: one shared scale for all their source convolutions
    for i, refs in sources.items():
        if len(refs) > 1:
            group = {root[r] for r in refs}
            shared = max(scale[g] for g in group)
            for g in group:
                scale[g] = shared
            print(f"route {i}: layers {sorted(group)} share scale {shared:.6g}", file=sys.stderr)

    for i in range(len(layers)):
        print(f"{i} {scale[root[i]]:.8g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
