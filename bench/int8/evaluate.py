#!/usr/bin/env python3
"""COCO accuracy of one engine from its YOLO head dumps (runs on the PC).

  evaluate.py <cfg> <dump dir> <instances_val2017.json> [--out detections.json] [--nchw]
  evaluate.py --detections <detections.json[,more.json,...]> <index.tsv> <instances_val2017.json>
  (--no-score: only decode and write --out, for chunked runs that are scored together later)

<dump dir> is what `dump_outputs heads` or `trt_eval` wrote (--nchw: the heads are
stored channel-first, as TensorRT writes them; the sigmoid flag in index.tsv says
whether the activation was applied). With --detections the boxes are already
decoded (darknet_eval) and only scored. The heads are decoded the way
lithium's decoder does it (darknet YOLO formulas, letterbox undone with the same
integer fit), boxes above a 0.005 score go through per-class NMS (IoU 0.45),
and pycocotools scores the result on exactly the images in the dump. Prints
mAP@0.5:0.95 and mAP@0.5.
"""

import json
import os
import sys

import numpy as np

# darknet's 80 classes in COCO category-id order
COCO_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27,
            28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
            54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80,
            81, 82, 84, 85, 86, 87, 88, 89, 90]
SCORE = 0.005
NMS_IOU = 0.45


def read_cfg(path):
    sections = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("["):
                sections.append({"type": line.strip("[]")})
            elif "=" in line and sections:
                key, value = (s.strip() for s in line.split("=", 1))
                sections[-1][key] = value
    net = sections[0]
    yolos = []
    for s in sections[1:]:
        if s["type"] == "yolo":
            anchors = [float(a) for a in s["anchors"].split(",")]
            anchors = list(zip(anchors[0::2], anchors[1::2]))
            mask = [int(m) for m in s["mask"].split(",")]
            yolos.append({"anchors": [anchors[m] for m in mask], "classes": int(s["classes"])})
    return int(net["width"]), int(net["height"]), yolos


def letterbox_fit(image_w, image_h, net_w, net_h):
    # integer arithmetic exactly as src/letterbox.cpp
    if image_w / net_w > image_h / net_h:
        fit_w, fit_h = net_w, image_h * net_w // image_w
    else:
        fit_w, fit_h = image_w * net_h // image_h, net_h
    return fit_w, fit_h, (net_w - fit_w) // 2, (net_h - fit_h) // 2


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def nms(boxes, scores):
    order = scores.argsort()[::-1]
    keep = []
    x1, y1 = boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2
    x2, y2 = boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2
    area = boxes[:, 2] * boxes[:, 3]
    while order.size:
        i = order[0]
        keep.append(i)
        w = np.maximum(0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]))
        h = np.maximum(0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]))
        inter = w * h
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-12)
        order = order[1:][iou <= NMS_IOU]
    return keep


def decode(heads, yolos, shapes, sigmoid_applied, image_w, image_h, net_w, net_h):
    fit_w, fit_h, pad_w, pad_h = letterbox_fit(image_w, image_h, net_w, net_h)
    boxes, scores, classes = [], [], []
    for data, yolo, (c, h, w) in zip(heads, yolos, shapes):
        t = data.reshape(h, w, c)
        entries = 5 + yolo["classes"]
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        for a, (aw, ah) in enumerate(yolo["anchors"]):
            p = t[:, :, a * entries:(a + 1) * entries]
            tx, ty, tw, th, obj, cls = p[..., 0], p[..., 1], p[..., 2], p[..., 3], p[..., 4], p[..., 5:]
            if not sigmoid_applied:
                tx, ty, obj, cls = sigmoid(tx), sigmoid(ty), sigmoid(obj), sigmoid(cls)
            x = (cols + tx) / w
            y = (rows + ty) / h
            bw = np.exp(tw) * aw / net_w
            bh = np.exp(th) * ah / net_h
            # undo the letterbox (src/yolo.cpp revert_sizes)
            x = (x * net_w - pad_w) / fit_w * image_w
            y = (y * net_h - pad_h) / fit_h * image_h
            bw = bw * net_w / fit_w * image_w
            bh = bh * net_h / fit_h * image_h
            prob = cls * obj[..., None]
            r, q, k = np.nonzero(prob > SCORE)
            boxes.append(np.stack([x[r, q], y[r, q], bw[r, q], bh[r, q]], axis=1))
            scores.append(prob[r, q, k])
            classes.append(k)
    boxes = np.concatenate(boxes)
    scores = np.concatenate(scores)
    classes = np.concatenate(classes)
    out = []
    for k in np.unique(classes):
        sel = np.nonzero(classes == k)[0]
        for i in nms(boxes[sel], scores[sel]):
            out.append((boxes[sel][i], float(scores[sel][i]), int(k)))
    out.sort(key=lambda d: -d[1])
    return out[:100]


def coco_score(annotations, detections, image_ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(annotations)
    if not detections:
        print("no detections")
        return 1
    dt = gt.loadRes(detections)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = sorted(image_ids)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    print(f"\nimages {len(image_ids)}  detections {len(detections)}  "
          f"mAP@0.5:0.95 {ev.stats[0]:.4f}  mAP@0.5 {ev.stats[1]:.4f}")
    return 0


def main():
    if "--detections" in sys.argv:
        detections_path, index_path, annotations = [a for a in sys.argv[2:] if not a.startswith("--")][:3]
        detections = []
        for path in detections_path.split(","):
            with open(path) as f:
                detections += json.load(f)
        with open(index_path) as f:
            ids = [int(os.path.splitext(os.path.basename(line.split("\t")[1]))[0]) for line in f if line.strip()]
        return coco_score(annotations, detections, ids)

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 3:
        print(__doc__)
        return 2
    cfg, dump, annotations = args[:3]
    out_path = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    nchw = "--nchw" in sys.argv
    net_w, net_h, yolos = read_cfg(cfg)

    shapes = []
    with open(os.path.join(dump, "heads.tsv")) as f:
        for line in f:
            _, c, h, w = (int(v) for v in line.split())
            shapes.append((c, h, w))

    detections, image_ids = [], []
    with open(os.path.join(dump, "index.tsv")) as f:
        for line in f:
            n, path, image_w, image_h, sig = line.rstrip("\n").split("\t")
            data = np.fromfile(os.path.join(dump, f"{n}.bin"), dtype=np.float32)
            heads, offset = [], 0
            for c, h, w in shapes:
                head = data[offset:offset + c * h * w]
                if nchw:
                    head = head.reshape(c, h, w).transpose(1, 2, 0).copy()
                heads.append(head.reshape(-1))
                offset += c * h * w
            image_id = int(os.path.splitext(os.path.basename(path))[0])
            image_ids.append(image_id)
            for (x, y, bw, bh), score, k in decode(heads, yolos, shapes, sig == "1",
                                                     int(image_w), int(image_h), net_w, net_h):
                detections.append({"image_id": image_id, "category_id": COCO_IDS[k],
                                   "bbox": [float(x - bw / 2), float(y - bh / 2), float(bw), float(bh)],
                                   "score": round(score, 5)})

    if out_path:
        with open(out_path, "w") as f:
            json.dump(detections, f)
    if "--no-score" in sys.argv:
        return 0

    return coco_score(annotations, detections, image_ids)


if __name__ == "__main__":
    sys.exit(main())
