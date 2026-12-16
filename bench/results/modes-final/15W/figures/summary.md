# Benchmark 2026-12-16T10:01:31

- device: chiff0-desktop, # R36 (release), REVISION: 4.2, GCID: 38685322, BOARD: generic, EABI: aarch64, DATE: Fri Dec 13 00:16:27 UTC 2024
- power mode: 15W
- idle floor: 4.904 W board, 0.570 W CPU+GPU+CV
- window 15.0 s after 5.0 s settle, 5 repeat(s)

## Uncapped

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 565.4 | 1.76 | 9.263 | 3.783 | 612 | 16.38 | 7.71 |
| TensorRT INT8 + graph * | 554.9 | 1.80 | 10.576 | 3.703 | 612 | 19.06 | 10.22 |
| lithium GPU FP16 CUTLASS graphs | 416.3 | 2.40 | 10.613 | 4.476 | 612 | 25.50 | 13.71 |
| TensorRT FP16 + graph | 428.2 | 2.33 | 11.555 | 4.479 | 612 | 26.98 | 15.53 |
| TensorRT FP16 | 396.8 | 2.51 | 11.166 | 4.262 | 612 | 28.14 | 15.78 |
| TensorRT FP32 | 197.9 | 5.04 | 11.700 | 4.532 | 612 | 59.10 | 34.33 |
| darknet cuDNN FP16 | 98.5 | 10.13 | 10.204 | 3.500 | 612 | 103.57 | 53.80 |
| darknet cuDNN FP32 | 86.6 | 11.54 | 11.327 | 4.120 | 612 | 130.86 | 74.21 |
| lithium GPU FP32 | 65.7 | 15.20 | 10.847 | 4.553 | 612 | 165.02 | 90.41 |

## 15 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 15.0 | 4.07 | 5.027 | 0.645 | 306 | 335.16 | 8.24 |
| TensorRT INT8 + graph * | 15.0 | 4.01 | 5.070 | 0.646 | 306 | 338.03 | 11.10 |
| lithium GPU FP16 CUTLASS graphs | 15.0 | 5.23 | 5.136 | 0.715 | 306 | 342.40 | 15.48 |
| TensorRT FP16 + graph | 15.0 | 5.12 | 5.162 | 0.705 | 306 | 344.11 | 17.19 |
| TensorRT FP16 | 15.0 | 5.24 | 5.164 | 0.703 | 306 | 344.25 | 17.33 |
| TensorRT FP32 | 15.0 | 10.06 | 5.472 | 0.864 | 306 | 364.77 | 37.85 |
| darknet cuDNN FP16 | 15.0 | 18.59 | 5.791 | 1.009 | 306 | 386.03 | 59.11 |
| darknet cuDNN FP32 | 15.0 | 21.77 | 6.114 | 1.171 | 306 | 407.60 | 80.68 |
| lithium GPU FP32 | 15.0 | 28.48 | 6.369 | 1.484 | 339 | 424.57 | 97.65 |

## 30 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 30.0 | 3.99 | 5.145 | 0.721 | 306 | 171.52 | 8.06 |
| TensorRT INT8 + graph * | 30.0 | 3.97 | 5.240 | 0.727 | 306 | 174.66 | 11.20 |
| lithium GPU FP16 CUTLASS graphs | 30.0 | 5.17 | 5.357 | 0.848 | 306 | 178.57 | 15.11 |
| TensorRT FP16 + graph | 30.0 | 5.06 | 5.407 | 0.828 | 306 | 180.24 | 16.78 |
| TensorRT FP16 | 30.0 | 5.16 | 5.420 | 0.839 | 306 | 180.66 | 17.20 |
| TensorRT FP32 | 30.0 | 9.99 | 6.018 | 1.152 | 306 | 200.60 | 37.14 |
| darknet cuDNN FP16 | 30.0 | 18.35 | 6.653 | 1.441 | 306 | 221.76 | 58.30 |
| darknet cuDNN FP32 | 30.0 | 21.57 | 7.287 | 1.751 | 306 | 242.89 | 79.43 |
| lithium GPU FP32 | 30.0 | 18.28 | 7.699 | 2.405 | 510 | 256.64 | 93.18 |

## 60 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 60.0 | 3.99 | 5.405 | 0.894 | 306 | 90.08 | 8.35 |
| TensorRT INT8 + graph * | 60.0 | 3.96 | 5.579 | 0.893 | 306 | 92.99 | 11.26 |
| lithium GPU FP16 CUTLASS graphs | 60.0 | 5.16 | 5.787 | 1.116 | 306 | 96.46 | 14.73 |
| TensorRT FP16 + graph | 60.0 | 5.05 | 5.931 | 1.112 | 306 | 98.85 | 17.12 |
| TensorRT FP16 | 60.0 | 5.16 | 5.952 | 1.122 | 306 | 99.21 | 17.47 |
| TensorRT FP32 | 60.0 | 9.99 | 7.119 | 1.732 | 306 | 118.65 | 36.92 |
| darknet cuDNN FP16 | 60.0 | 12.01 | 8.256 | 2.390 | 510 | 137.62 | 55.88 |
| darknet cuDNN FP32 | 60.0 | 11.94 | 9.428 | 3.075 | 612 | 157.15 | 75.41 |
| lithium GPU FP32 | 60.0 | 15.20 | 10.317 | 4.185 | 612 | 171.98 | 90.23 |

## Caveats

- **TensorRT INT8 + graph ***: built with INT8 enabled and no calibration data; speed only
- **lithium GPU INT8 calibrated ***: AI-assisted INT8 build; YOLO sigmoid applied when decoding, not on the GPU
