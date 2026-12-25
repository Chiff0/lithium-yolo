# Is the low absolute AP (19.4 AP50 vs 33.1 published) a bug? Checks of 2026-12-25

Result: no bug found; five independent checks agree. The gap to the published number is unexplained and must stay an open question.

| # | Check | Result |
|---|---|---|
| 1 | cfg vs the official yolov3-tiny.cfg (anchors, masks, layer sizes, 5.565 GFLOP) | identical; masks 3,4,5 -> 13x13 head, 0,1,2 -> 26x26 head |
| 2 | weights file | 35 434 956 B (official size), header `seen` = 32 013 312 = 500 208 iterations x 64 (official training run) |
| 3 | both heads on the Darknet reference dump of dog.jpg, decoded separately | dog 0.81, car 0.71, bicycle 0.38 (13x13 head) and truck 0.62 (26x26 head): both heads work and anchors fit the boxes |
| 4 | ground truth fed through the scorer as detections (bench/int8/check_scoring.py) | AP = 1.000 (ids, boxes, pycocotools plumbing correct); per-class AP50 pattern is plausible (train 0.60, cat 0.59, bear 0.58; ~0 for hair drier, toaster, baseball glove) so the class mapping is right |
| 5 | Darknet's own `darknet detector map` (own image loading, resize, decode, NMS, AP code) on all 5 000 val2017 images | mAP@0.50 = 19.48 % (letterbox and stretch cfg give identical output: the flag may not take effect in `map`) |
| 6 | earlier (Oct 2026) independent evaluation with a separate script on all 5 000 images | mAP@0.50 = 18.86 %, mAP@0.5:0.95 = 9.04 % |
| 7 | Darknet with stretch resize vs letterbox, 500 images (accuracy-20261215-202156) | 24.7 vs 24.2 AP50: preprocessing is not the cause |

Where the AP is lost (bench/int8/check_recall_by_size.py, 4 800 images, any score): recall of GT at IoU 0.5 is 91 % for large
objects, 41 % for medium, 5 % for small (area < 32^2 px in the original image); AP_small = 0.000, AP_medium = 0.050,
AP_large = 0.277. So the model is fine on large objects and weak on small and medium ones.

Open: why this is far below 33.1 AP50 (published on COCO test-dev for YOLOv3-tiny at 416). Possibilities not tested: the
published figure's evaluation protocol, a different checkpoint behind the published number. Say exactly this in the thesis and
cite where the 33.1 comes from (read the source yourself).
