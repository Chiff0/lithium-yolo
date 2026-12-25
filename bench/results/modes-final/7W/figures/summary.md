# Benchmark 2026-12-25T12:13:01

- device: chiff0-desktop, # R36 (release), REVISION: 4.2, GCID: 38685322, BOARD: generic, EABI: aarch64, DATE: Fri Dec 13 00:16:27 UTC 2024
- power mode: 7W
- idle floor: 4.777 W board, 0.451 W CPU+GPU+CV
- window 15.0 s after 5.0 s settle, 5 repeat(s)

## Uncapped

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 222.7 | 4.48 | 6.617 | 1.675 | 408 | 29.72 | 8.26 |
| TensorRT INT8 + graph * | 230.4 | 4.33 | 7.375 | 1.712 | 408 | 32.00 | 11.27 |
| lithium GPU FP16 CUTLASS graphs | 171.7 | 5.82 | 7.290 | 1.992 | 408 | 42.46 | 14.64 |
| TensorRT FP16 + graph | 182.5 | 5.47 | 7.887 | 2.036 | 408 | 43.21 | 17.04 |
| TensorRT FP16 | 175.4 | 5.69 | 7.812 | 1.999 | 408 | 44.54 | 17.30 |
| TensorRT FP32 | 81.0 | 12.34 | 7.858 | 2.025 | 408 | 97.07 | 38.05 |
| darknet cuDNN FP16 | 40.6 | 24.59 | 7.227 | 1.633 | 408 | 177.86 | 60.29 |
| darknet cuDNN FP32 | 35.8 | 27.88 | 7.688 | 1.832 | 408 | 214.46 | 81.21 |
| lithium GPU FP32 | 24.7 | 40.39 | 7.179 | 1.903 | 408 | 290.14 | 97.06 |

## 15 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 15.0 | 6.53 | 4.839 | 0.470 | 306 | 322.59 | 4.12 |
| TensorRT INT8 + graph * | 15.0 | 6.31 | 4.889 | 0.471 | 306 | 325.95 | 7.48 |
| lithium GPU FP16 CUTLASS graphs | 15.0 | 8.28 | 4.948 | 0.521 | 306 | 329.87 | 11.40 |
| TensorRT FP16 + graph | 15.0 | 7.82 | 4.983 | 0.520 | 306 | 332.22 | 13.75 |
| TensorRT FP16 | 15.0 | 7.97 | 4.987 | 0.520 | 306 | 332.46 | 13.99 |
| TensorRT FP32 | 15.0 | 16.63 | 5.325 | 0.682 | 306 | 355.01 | 36.54 |
| darknet cuDNN FP16 | 15.0 | 31.38 | 5.668 | 0.836 | 319 | 377.85 | 59.38 |
| darknet cuDNN FP32 | 15.0 | 35.45 | 6.008 | 0.996 | 326 | 400.56 | 82.08 |
| lithium GPU FP32 | 15.0 | 40.73 | 6.255 | 1.332 | 408 | 416.98 | 98.50 |

## 30 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 30.0 | 6.49 | 4.979 | 0.559 | 306 | 165.97 | 6.74 |
| TensorRT INT8 + graph * | 30.0 | 6.30 | 5.075 | 0.560 | 306 | 169.17 | 9.94 |
| lithium GPU FP16 CUTLASS graphs | 30.0 | 8.27 | 5.187 | 0.665 | 306 | 172.90 | 13.67 |
| TensorRT FP16 + graph | 30.0 | 7.80 | 5.262 | 0.650 | 306 | 175.40 | 16.16 |
| TensorRT FP16 | 30.0 | 7.93 | 5.274 | 0.664 | 306 | 175.80 | 16.56 |
| TensorRT FP32 | 30.0 | 16.63 | 5.938 | 0.992 | 306 | 197.93 | 38.69 |
| darknet cuDNN FP16 | 30.0 | 25.07 | 6.594 | 1.317 | 408 | 219.79 | 60.55 |
| darknet cuDNN FP32 | 30.0 | 28.35 | 7.228 | 1.621 | 408 | 240.99 | 81.71 |
| lithium GPU FP32 | 24.7 | 40.40 | 7.206 | 1.915 | 408 | 291.27 | 98.18 |

## 60 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 60.0 | 6.51 | 5.247 | 0.721 | 306 | 87.44 | 7.83 |
| TensorRT INT8 + graph * | 60.0 | 6.29 | 5.436 | 0.720 | 306 | 90.60 | 10.99 |
| lithium GPU FP16 CUTLASS graphs | 60.0 | 8.26 | 5.658 | 0.949 | 306 | 94.32 | 14.69 |
| TensorRT FP16 + graph | 60.0 | 7.80 | 5.801 | 0.920 | 306 | 96.70 | 17.08 |
| TensorRT FP16 | 60.0 | 7.92 | 5.833 | 0.954 | 306 | 97.22 | 17.60 |
| TensorRT FP32 | 60.0 | 12.67 | 7.078 | 1.610 | 408 | 117.96 | 38.35 |
| darknet cuDNN FP16 | 40.6 | 24.58 | 7.227 | 1.632 | 408 | 177.83 | 60.28 |
| darknet cuDNN FP32 | 35.8 | 27.87 | 7.700 | 1.839 | 408 | 214.81 | 81.55 |
| lithium GPU FP32 | 24.7 | 40.40 | 7.193 | 1.907 | 408 | 290.74 | 97.66 |

## Caveats

- **TensorRT INT8 + graph ***: built with INT8 enabled and no calibration data; speed only
- **lithium GPU INT8 calibrated ***: AI-assisted INT8 build; YOLO sigmoid applied when decoding, not on the GPU
