# Benchmark 2026-12-16T12:56:19

- device: chiff0-desktop, # R36 (release), REVISION: 4.2, GCID: 38685322, BOARD: generic, EABI: aarch64, DATE: Fri Dec 13 00:16:27 UTC 2024
- power mode: MAXN
- idle floor: 4.985 W board, 0.649 W CPU+GPU+CV
- window 15.0 s after 5.0 s settle, 5 repeat(s)

## Uncapped

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 887.1 | 1.12 | 13.914 | 7.937 | 1020 | 15.69 | 10.07 |
| TensorRT INT8 + graph * | 890.9 | 1.12 | 17.554 | 7.916 | 1020 | 19.70 | 14.11 |
| lithium GPU FP16 CUTLASS graphs | 683.2 | 1.46 | 18.340 | 9.936 | 1020 | 26.85 | 19.55 |
| TensorRT FP16 + graph | 684.8 | 1.45 | 19.700 | 9.687 | 1020 | 28.77 | 21.49 |
| TensorRT FP16 | 628.3 | 1.58 | 18.828 | 9.148 | 1020 | 29.97 | 22.03 |
| TensorRT FP32 | 296.3 | 3.37 | 19.508 | 8.818 | 1020 | 65.84 | 49.02 |
| darknet cuDNN FP16 | 154.6 | 6.46 | 16.573 | 7.322 | 1020 | 107.18 | 74.94 |
| darknet cuDNN FP32 | 135.2 | 7.39 | 18.643 | 8.498 | 1020 | 137.94 | 101.06 |
| lithium GPU FP32 | 109.0 | 9.16 | 18.716 | 10.023 | 1020 | 171.63 | 125.92 |

## 15 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 15.0 | 4.01 | 5.092 | 0.702 | 306 | 339.49 | 7.18 |
| TensorRT INT8 + graph * | 15.0 | 4.00 | 5.141 | 0.703 | 306 | 342.71 | 10.39 |
| lithium GPU FP16 CUTLASS graphs | 15.0 | 5.30 | 5.194 | 0.756 | 306 | 346.24 | 13.92 |
| TensorRT FP16 + graph | 15.0 | 5.11 | 5.228 | 0.752 | 306 | 348.52 | 16.21 |
| TensorRT FP16 | 15.0 | 5.21 | 5.255 | 0.773 | 306 | 350.34 | 18.02 |
| TensorRT FP32 | 15.0 | 10.13 | 5.518 | 0.901 | 306 | 367.85 | 35.53 |
| darknet cuDNN FP16 | 15.0 | 18.47 | 5.833 | 1.043 | 306 | 388.88 | 56.56 |
| darknet cuDNN FP32 | 15.0 | 21.69 | 6.186 | 1.236 | 306 | 412.42 | 80.11 |
| lithium GPU FP32 | 15.0 | 28.27 | 6.457 | 1.591 | 347 | 430.46 | 98.14 |

## 30 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 30.0 | 4.00 | 5.223 | 0.783 | 306 | 174.08 | 7.93 |
| TensorRT INT8 + graph * | 30.0 | 3.97 | 5.334 | 0.799 | 306 | 177.80 | 11.64 |
| lithium GPU FP16 CUTLASS graphs | 30.0 | 5.30 | 5.454 | 0.933 | 306 | 181.80 | 15.64 |
| TensorRT FP16 | 30.0 | 5.18 | 5.504 | 0.905 | 306 | 183.48 | 17.32 |
| TensorRT FP16 + graph | 30.0 | 5.05 | 5.509 | 0.914 | 306 | 183.64 | 17.48 |
| TensorRT FP32 | 30.0 | 9.99 | 6.066 | 1.226 | 306 | 202.21 | 36.05 |
| darknet cuDNN FP16 | 30.0 | 18.35 | 6.685 | 1.509 | 306 | 222.83 | 56.67 |
| darknet cuDNN FP32 | 30.0 | 21.56 | 7.311 | 1.821 | 306 | 243.70 | 77.54 |
| lithium GPU FP32 | 30.0 | 19.15 | 7.832 | 2.554 | 490 | 261.08 | 94.91 |

## 60 fps cap

| engine | fps | ms | board W | compute W | GPU MHz | mJ/frame | mJ above idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| lithium GPU INT8 calibrated * | 60.0 | 3.99 | 5.501 | 0.983 | 306 | 91.68 | 8.60 |
| TensorRT INT8 + graph * | 60.0 | 3.97 | 5.634 | 0.971 | 306 | 93.89 | 10.82 |
| lithium GPU FP16 CUTLASS graphs | 60.0 | 5.31 | 5.884 | 1.225 | 306 | 98.07 | 14.99 |
| TensorRT FP16 | 60.0 | 5.15 | 5.989 | 1.188 | 306 | 99.83 | 16.74 |
| TensorRT FP16 + graph | 60.0 | 5.05 | 5.995 | 1.199 | 306 | 99.92 | 16.84 |
| TensorRT FP32 | 60.0 | 9.99 | 7.179 | 1.827 | 306 | 119.65 | 36.57 |
| darknet cuDNN FP16 | 60.0 | 12.00 | 8.260 | 2.440 | 510 | 137.71 | 54.61 |
| darknet cuDNN FP32 | 60.0 | 11.60 | 10.469 | 3.174 | 612 | 174.51 | 91.42 |
| lithium GPU FP32 | 60.0 | 10.64 | 11.569 | 5.607 | 918 | 192.91 | 109.79 |

## Caveats

- **TensorRT INT8 + graph ***: built with INT8 enabled and no calibration data; speed only
- **lithium GPU INT8 calibrated ***: AI-assisted INT8 build; YOLO sigmoid applied when decoding, not on the GPU
