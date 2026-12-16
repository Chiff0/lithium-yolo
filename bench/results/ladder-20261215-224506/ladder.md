# Optimisation ladder

- device: chiff0-desktop, 15W, # R36 (release), REVISION: 4.2, GCID: 38685322, BOARD: generic, EABI: aarch64, DATE: Fri Dec 13 00:16:27 UTC 2024
- idle floor 4.868 W; 15.0 s window after 5.0 s settle, 10 repeat(s)
- every row: input uploaded from pinned host memory, forward incl. YOLO activation, head outputs downloaded to host memory

| # | step | commit | ms | fps | × previous | × first GPU | vs TensorRT FP16 + graph | W @30 fps | mJ/frame uncapped |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 00 | CPU backend (im2col + GEMM) | `4e9317d` | 3846.15 | 0.3 |  |  | 0% | — | 21919.9 |
| 01 | GPU: im2col + cuBLAS FP32, NCHW | `4e9317d` | 23.22 | 43.1 | 165.63× | 1.00× | 10% | 8.69 | 238.0 |
| 02 | TF32 GEMMs | `11f53ed` | 16.77 | 59.6 | 1.38× | 1.38× | 14% | 7.69 | 171.4 |
| 03 | FP16 GEMM inputs | `f9631d0` | 16.10 | 62.1 | 1.04× | 1.44× | 15% | 7.12 | 150.3 |
| 04 | batchnorm folding | `1a2fac8` | 15.79 | 63.3 | 1.02× | 1.47× | 15% | 7.04 | 146.3 |
| 05 | NHWC + weight reorder | `a5c6794` | 14.20 | 70.4 | 1.11× | 1.64× | 16% | 6.89 | 134.0 |
| 06 | FP16 end to end | `a85800e` | 13.33 | 75.0 | 1.07× | 1.74× | 18% | 6.62 | 120.9 |
| 07 | bias + leaky fused | `c5f3245` | 12.49 | 80.0 | 1.07× | 1.86× | 19% | 6.54 | 113.5 |
| 08 | bias + leaky + maxpool fused | `ab2bc6c` | 11.71 | 85.4 | 1.07× | 1.98× | 20% | 6.41 | 105.6 |
| 09 | CUTLASS implicit GEMM | `346ddb3` | 6.86 | 145.7 | 1.71× | 3.38× | 34% | 5.73 | 60.9 |
| 10 | layer 0 on CUTLASS (padded) + autotuning | `c0a77cc` | 5.48 | 182.5 | 1.25× | 4.24× | 43% | 5.51 | 47.7 |
| 11 | direct layer-0 kernel | `420601e` | 5.49 | 182.1 | 1.00× | 4.23× | 43% | 5.51 | 47.7 |
| 12 | layer-0 conv + maxpool fused | `f784e36` | 4.88 | 204.7 | 1.12× | 4.75× | 48% | 5.36 | 40.1 |
| 13 | constant memory + device memory | `a439c86` | 2.91 | 343.5 | 1.68× | 7.98× | 80% | 5.33 | 29.0 |
| 14 | CUDA graphs | `a439c86` | 2.69 | 372.3 | 1.08× | 8.65× | 87% | 5.31 | 27.4 |
| 15 | bias + leaky in the CUTLASS epilogue | `38b7ad5` | 2.58 | 387.2 | 1.04× | 8.99× | 90% | 5.31 | 26.6 |
| 16 | YOLO convs on CUTLASS, route alias, upsample into route | `6a05cf6` | 2.39 | 418.4 | 1.08× | 9.72× | 98% | 5.31 | 25.2 |
| | **lithium GPU FP16 CUTLASS graphs** | | 2.38 | 419.3 |  |  | 98% | 5.30 | 25.1 |
| | **lithium GPU INT8 calibrated *** | | 1.76 | 567.0 |  |  | 132% | 5.12 | 16.2 |
| | **TensorRT FP16 + graph** | | 2.34 | 427.9 |  |  | 100% | 5.38 | 26.8 |
| | **TensorRT FP16** | | 2.52 | 397.0 |  |  | 93% | 5.39 | 28.0 |
| | **TensorRT FP32 + graph** | | 4.83 | 206.9 |  |  | 48% | 5.97 | 57.3 |
| | **TensorRT FP32** | | 5.06 | 197.7 |  |  | 46% | 5.99 | 58.8 |
| | **TensorRT INT8 + graph *** | | 1.80 | 555.5 |  |  | 130% | 5.20 | 18.9 |
| | **darknet cuDNN FP16** | | 10.16 | 98.4 |  |  | 23% | 6.59 | 103.1 |
| | **darknet cuDNN FP32** | | 11.56 | 86.5 |  |  | 20% | 7.22 | 129.7 |

— = cannot hold 30 fps
