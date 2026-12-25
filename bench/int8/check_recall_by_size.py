import json, io, contextlib
from collections import defaultdict
from pycocotools.coco import COCO
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO("/home/flp/datasets/coco/annotations/instances_val2017.json")
det = json.load(open("det/darknet_fp32.all.json"))
by_img = defaultdict(list)
for d in det: by_img[d["image_id"]].append(d)
def iou(a, b):
    ax2, ay2, bx2, by2 = a[0]+a[2], a[1]+a[3], b[0]+b[2], b[1]+b[3]
    w = max(0, min(ax2, bx2) - max(a[0], b[0])); h = max(0, min(ay2, by2) - max(a[1], b[1]))
    i = w*h; return i / (a[2]*a[3] + b[2]*b[3] - i + 1e-9)
bins = {"small(<32^2)": (0, 32**2), "medium": (32**2, 96**2), "large(>96^2)": (96**2, 1e12)}
tot = defaultdict(int); hit = defaultdict(int); hit_any = defaultdict(int); hit_conf = defaultdict(int)
for img, ds in by_img.items():
    for a in gt.loadAnns(gt.getAnnIds(imgIds=img, iscrowd=False)):
        ar = a["area"]
        for n, (lo, hi) in bins.items():
            if lo <= ar < hi:
                tot[n] += 1
                m = [iou(a["bbox"], d["bbox"]) for d in ds if d["category_id"] == a["category_id"]]
                m_any = [iou(a["bbox"], d["bbox"]) for d in ds]
                m_conf = [iou(a["bbox"], d["bbox"]) for d in ds if d["category_id"] == a["category_id"] and d["score"] > 0.25]
                hit[n] += any(x >= 0.5 for x in m); hit_any[n] += any(x >= 0.5 for x in m_any); hit_conf[n] += any(x >= 0.5 for x in m_conf)
for n in bins:
    print(f"{n:14s} GT {tot[n]:6d}  recall(class, IoU.5, any score) {hit[n]/tot[n]:.3f}  class-agnostic {hit_any[n]/tot[n]:.3f}  with score>0.25 {hit_conf[n]/tot[n]:.3f}")
