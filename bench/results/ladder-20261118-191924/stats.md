# Statistics

- device chiff0-desktop, power mode 15W, commit ladder
- 15.0 s window after 5.0 s settle; idle floor 4.921 W
- ± is the sample standard deviation across repeats, [..] the 95 % confidence interval of the mean (Student t); CV = sd / mean
- latency: per-frame time from forward start to sync over the whole window; p50/p95/p99 are means of the per-repeat percentiles, max the worst frame of any repeat

## Uncapped (maximum throughput)

| engine | n | fps | 95% CI | CV % | lat mean ms | sd ms | p50 | p95 | p99 | p99.9 | max | W | ± | mJ/frame | ± |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 CPU backend (im2col + GEMM) | 3 | 0.3 ± 0.00 | [0.3, 0.3] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.756 | 0.002 | 22139.66 | 7.70 |
| 01 GPU: im2col + cuBLAS FP32, NCHW | 3 | 42.9 ± 0.08 | [42.7, 43.1] | 0.19 | nan | nan | nan | nan | nan | nan | nan | 10.237 | 0.020 | 238.53 | 0.04 |
| 02 TF32 GEMMs | 3 | 59.8 ± 0.27 | [59.1, 60.5] | 0.45 | nan | nan | nan | nan | nan | nan | nan | 10.252 | 0.046 | 171.44 | 0.25 |
| 03 FP16 GEMM inputs | 3 | 61.5 ± 0.42 | [60.5, 62.6] | 0.68 | nan | nan | nan | nan | nan | nan | nan | 9.296 | 0.015 | 151.08 | 0.98 |
| 04 batchnorm folding | 3 | 63.4 ± 0.10 | [63.2, 63.7] | 0.16 | nan | nan | nan | nan | nan | nan | nan | 9.291 | 0.019 | 146.53 | 0.48 |
| 05 NHWC + weight reorder | 3 | 69.8 ± 0.48 | [68.6, 71.0] | 0.69 | nan | nan | nan | nan | nan | nan | nan | 9.412 | 0.048 | 134.83 | 0.26 |
| 06 FP16 end to end | 3 | 74.8 ± 0.31 | [74.0, 75.5] | 0.42 | nan | nan | nan | nan | nan | nan | nan | 9.079 | 0.072 | 121.42 | 0.63 |
| 07 bias + leaky fused | 3 | 79.8 ± 0.61 | [78.3, 81.3] | 0.76 | nan | nan | nan | nan | nan | nan | nan | 9.069 | 0.050 | 113.69 | 0.28 |
| 08 bias + leaky + maxpool fused | 3 | 85.6 ± 0.23 | [85.1, 86.2] | 0.27 | nan | nan | nan | nan | nan | nan | nan | 9.027 | 0.010 | 105.44 | 0.18 |
| 09 CUTLASS implicit GEMM | 3 | 145.9 ± 1.24 | [142.8, 149.0] | 0.85 | nan | nan | nan | nan | nan | nan | nan | 8.856 | 0.028 | 60.71 | 0.32 |
| 10 layer 0 on CUTLASS (padded) + autotuning | 3 | 178.7 ± 0.73 | [176.9, 180.5] | 0.41 | nan | nan | nan | nan | nan | nan | nan | 8.606 | 0.036 | 48.15 | 0.01 |
| 11 direct layer-0 kernel | 3 | 178.4 ± 4.17 | [168.1, 188.8] | 2.34 | nan | nan | nan | nan | nan | nan | nan | 8.615 | 0.099 | 48.29 | 0.59 |
| 12 layer-0 conv + maxpool fused | 3 | 206.0 ± 14.04 | [171.1, 240.9] | 6.82 | nan | nan | nan | nan | nan | nan | nan | 8.233 | 0.258 | 40.03 | 1.54 |
| 13 constant memory + device memory | 3 | 345.1 ± 1.02 | [342.6, 347.6] | 0.30 | nan | nan | nan | nan | nan | nan | nan | 9.989 | 0.026 | 28.95 | 0.16 |
| 14 CUDA graphs | 3 | 373.5 ± 0.70 | [371.8, 375.3] | 0.19 | nan | nan | nan | nan | nan | nan | nan | 10.260 | 0.014 | 27.47 | 0.07 |
| 15 bias + leaky in the CUTLASS epilogue | 3 | 388.0 ± 0.61 | [386.5, 389.5] | 0.16 | nan | nan | nan | nan | nan | nan | nan | 10.341 | 0.048 | 26.65 | 0.16 |
| 16 YOLO convs on CUTLASS, route alias, upsample into route | 3 | 421.6 ± 2.39 | [415.7, 427.6] | 0.57 | nan | nan | nan | nan | nan | nan | nan | 10.568 | 0.073 | 25.07 | 0.26 |
| darknet cuDNN FP16 | 3 | 98.5 ± 0.22 | [98.0, 99.1] | 0.22 | nan | nan | nan | nan | nan | nan | nan | 10.153 | 0.048 | 103.05 | 0.29 |
| darknet cuDNN FP32 | 3 | 86.4 ± 0.26 | [85.8, 87.1] | 0.30 | nan | nan | nan | nan | nan | nan | nan | 11.229 | 0.073 | 129.91 | 0.55 |
| TensorRT FP16 | 3 | 397.9 ± 0.90 | [395.7, 400.2] | 0.23 | nan | nan | nan | nan | nan | nan | nan | 11.065 | 0.034 | 27.81 | 0.02 |
| TensorRT FP32 | 3 | 198.1 ± 0.15 | [197.7, 198.5] | 0.08 | nan | nan | nan | nan | nan | nan | nan | 11.622 | 0.003 | 58.67 | 0.05 |

## Held at 30 fps

| engine | n | fps | 95% CI | CV % | lat mean ms | sd ms | p50 | p95 | p99 | p99.9 | max | W | ± | mJ/frame | ± |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 CPU backend (im2col + GEMM) | 3 | 0.3 ± 0.00 | [0.3, 0.3] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.767 | 0.003 | 22181.73 | 12.63 |
| 01 GPU: im2col + cuBLAS FP32, NCHW | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 8.726 | 0.011 | 290.86 | 0.36 |
| 02 TF32 GEMMs | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 7.664 | 0.016 | 255.46 | 0.54 |
| 03 FP16 GEMM inputs | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 7.161 | 0.043 | 238.69 | 1.45 |
| 04 batchnorm folding | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 7.102 | 0.080 | 236.75 | 2.67 |
| 05 NHWC + weight reorder | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 6.925 | 0.034 | 230.84 | 1.14 |
| 06 FP16 end to end | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 6.669 | 0.006 | 222.30 | 0.19 |
| 07 bias + leaky fused | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 6.575 | 0.004 | 219.16 | 0.15 |
| 08 bias + leaky + maxpool fused | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 6.444 | 0.007 | 214.80 | 0.24 |
| 09 CUTLASS implicit GEMM | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.793 | 0.030 | 193.10 | 1.00 |
| 10 layer 0 on CUTLASS (padded) + autotuning | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.570 | 0.005 | 185.66 | 0.16 |
| 11 direct layer-0 kernel | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.572 | 0.011 | 185.74 | 0.37 |
| 12 layer-0 conv + maxpool fused | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.455 | 0.026 | 181.85 | 0.87 |
| 13 constant memory + device memory | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.397 | 0.007 | 179.91 | 0.22 |
| 14 CUDA graphs | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.395 | 0.002 | 179.83 | 0.06 |
| 15 bias + leaky in the CUTLASS epilogue | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.370 | 0.004 | 179.00 | 0.13 |
| 16 YOLO convs on CUTLASS, route alias, upsample into route | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.357 | 0.005 | 178.55 | 0.17 |
| darknet cuDNN FP16 | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 6.628 | 0.012 | 220.93 | 0.40 |
| darknet cuDNN FP32 | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 7.263 | 0.020 | 242.09 | 0.65 |
| TensorRT FP16 | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 5.442 | 0.016 | 181.40 | 0.53 |
| TensorRT FP32 | 3 | 30.0 ± 0.00 | [30.0, 30.0] | 0.00 | nan | nan | nan | nan | nan | nan | nan | 6.007 | 0.011 | 200.22 | 0.36 |

## Ladder, step by step (uncapped throughput)

| # | step | fps ± sd | × previous [95% CI] | p (Welch) | × first GPU | W @30 fps | Δ W vs previous | mJ/frame |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 00 | CPU backend (im2col + GEMM) | 0.3 ± 0.00 |  |  |  | 5.767 ± 0.003 |  | 22139.7 |
| 01 | GPU: im2col + cuBLAS FP32, NCHW | 42.9 ± 0.08 | 165.071 [164.310, 165.835] | <0.001 | 1.00 | 8.726 ± 0.011 | +2.958 | 238.5 |
| 02 | TF32 GEMMs | 59.8 ± 0.27 | 1.393 [1.379, 1.408] | <0.001 | 1.39 | 7.664 ± 0.016 | -1.062 | 171.4 |
| 03 | FP16 GEMM inputs | 61.5 ± 0.42 | 1.029 [1.015, 1.043] | 0.006 | 1.43 | 7.161 ± 0.043 | -0.503 | 151.1 |
| 04 | batchnorm folding | 63.4 ± 0.10 | 1.031 [1.015, 1.047] | 0.012 | 1.48 | 7.102 ± 0.080 | -0.058 | 146.5 |
| 05 | NHWC + weight reorder | 69.8 ± 0.48 | 1.101 [1.083, 1.119] | 0.001 | 1.63 | 6.925 ± 0.034 | -0.177 | 134.8 |
| 06 | FP16 end to end | 74.8 ± 0.31 | 1.071 [1.056, 1.086] | <0.001 | 1.74 | 6.669 ± 0.006 | -0.256 | 121.4 |
| 07 | bias + leaky fused | 79.8 ± 0.61 | 1.067 [1.050, 1.084] | 0.001 | 1.86 | 6.575 ± 0.004 | -0.094 | 113.7 |
| 08 | bias + leaky + maxpool fused | 85.6 ± 0.23 | 1.073 [1.056, 1.091] | 0.001 | 1.99 | 6.444 ± 0.007 | -0.131 | 105.4 |
| 09 | CUTLASS implicit GEMM | 145.9 ± 1.24 | 1.704 [1.669, 1.740] | <0.001 | 3.40 | 5.793 ± 0.030 | -0.651 | 60.7 |
| 10 | layer 0 on CUTLASS (padded) + autotuning | 178.7 ± 0.73 | 1.225 [1.205, 1.246] | <0.001 | 4.16 | 5.570 ± 0.005 | -0.223 | 48.2 |
| 11 | direct layer-0 kernel | 178.4 ± 4.17 | 0.998 [0.944, 1.056] | 0.914 | 4.16 | 5.572 ± 0.011 | +0.002 | 48.3 |
| 12 | layer-0 conv + maxpool fused | 206.0 ± 14.04 | 1.155 [0.988, 1.349] | 0.066 | 4.80 | 5.455 ± 0.026 | -0.117 | 40.0 |
| 13 | constant memory + device memory | 345.1 ± 1.02 | 1.675 [1.416, 1.981] | 0.003 | 8.04 | 5.397 ± 0.007 | -0.058 | 28.9 |
| 14 | CUDA graphs | 373.5 ± 0.70 | 1.082 [1.076, 1.089] | <0.001 | 8.70 | 5.395 ± 0.002 | -0.002 | 27.5 |
| 15 | bias + leaky in the CUTLASS epilogue | 388.0 ± 0.61 | 1.039 [1.035, 1.043] | <0.001 | 9.04 | 5.370 ± 0.004 | -0.025 | 26.6 |
| 16 | YOLO convs on CUTLASS, route alias, upsample into route | 421.6 ± 2.39 | 1.087 [1.072, 1.101] | <0.001 | 9.82 | 5.357 ± 0.005 | -0.013 | 25.1 |
