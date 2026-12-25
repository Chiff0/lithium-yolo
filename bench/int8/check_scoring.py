import json, sys, io, contextlib
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
ann = "/home/flp/datasets/coco/annotations/instances_val2017.json"
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(ann)
det = json.load(open("det/darknet_fp32.all.json"))
ids = sorted({d["image_id"] for d in det})
print("images with detections", len(ids), "detections", len(det))

def run(dets, ids, quiet=True):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox"); ev.params.imgIds = ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev

# 1. ground truth as detections must give AP = 1
anns = [a for a in gt.loadAnns(gt.getAnnIds(imgIds=ids)) if not a["iscrowd"]]
gtdet = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 1.0} for a in anns]
ev = run(gtdet, ids)
print("GT as detections: AP50:95 %.3f AP50 %.3f" % (ev.stats[0], ev.stats[1]))

# 2. real detections, per-size and per-class
ev = run(det, ids)
print("darknet fp32: AP50:95 %.4f AP50 %.4f | small %.3f medium %.3f large %.3f" % (ev.stats[0], ev.stats[1], ev.stats[3], ev.stats[4], ev.stats[5]))
# per class AP50
prec = ev.eval["precision"]  # T,R,K,A,M
cats = ev.params.catIds
rows = []
for k, c in enumerate(cats):
    p = prec[0, :, k, 0, 2]
    p = p[p > -1]
    rows.append((float(p.mean()) if p.size else float("nan"), gt.cats[c]["name"]))
rows.sort()
print("lowest 8:", [(n, round(a, 2)) for a, n in rows[:8]])
print("highest 8:", [(n, round(a, 2)) for a, n in rows[-8:]])
print("classes with AP50 < 0.05:", sum(1 for a, _ in rows if a < 0.05))
print("median class AP50: %.3f" % np.nanmedian([a for a, _ in rows]))
# 3. score as if class labels were off by one slot in COCO_IDS (sanity of mapping): evaluate class-agnostic
for d in det: d["category_id"] = 1
ag = [dict(a, category_id=1) for a in gtdet]
with contextlib.redirect_stdout(io.StringIO()):
    gt2 = COCO(); gt2.dataset = {"images": [gt.imgs[i] for i in ids], "annotations": [dict(a, category_id=1, id=i+1, iscrowd=0) for i, a in enumerate(anns)], "categories": [{"id": 1, "name": "obj"}]}; gt2.createIndex()
    dt2 = gt2.loadRes(det); e2 = COCOeval(gt2, dt2, "bbox"); e2.params.imgIds = ids; e2.evaluate(); e2.accumulate(); e2.summarize()
print("class-agnostic (every box one class): AP50:95 %.3f AP50 %.3f" % (e2.stats[0], e2.stats[1]))
