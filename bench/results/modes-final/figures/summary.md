# Power modes

- commit: 77d4b6d-dirty
- device: chiff0-desktop, # R36 (release), REVISION: 4.2, GCID: 38685322, BOARD: generic, EABI: aarch64, DATE: Fri Dec 13 00:16:27 UTC 2024
- window 15.0 s after 5.0 s settle, 5 repeat(s)

## 15W

idle floor 4.904 W

| engine | max fps | mJ/frame | W @60 | W @30 | W @15 |
|---|---:|---:|---:|---:|---:|
| lithium GPE INT8 (umerjen) * | 565.4 | 16.4 | 5.40 | 5.15 | 5.03 |
| TensorRT INT8 + graf * | 554.9 | 19.1 | 5.58 | 5.24 | 5.07 |
| lithium GPE FP16 CUTLASS + grafi | 416.3 | 25.5 | 5.79 | 5.36 | 5.14 |
| TensorRT FP16 | 396.8 | 28.1 | 5.95 | 5.42 | 5.16 |
| TensorRT FP16 + graf | 428.2 | 27.0 | 5.93 | 5.41 | 5.16 |
| TensorRT FP32 | 197.9 | 59.1 | 7.12 | 6.02 | 5.47 |
| darknet cuDNN FP16 | 98.5 | 103.6 | 8.26 | 6.65 | 5.79 |
| darknet cuDNN FP32 | 86.6 | 130.9 | 9.43 | 7.29 | 6.11 |
| lithium GPE FP32 | 65.7 | 165.0 | 10.32 | 7.70 | 6.37 |

## MAXN

idle floor 4.985 W

| engine | max fps | mJ/frame | W @60 | W @30 | W @15 |
|---|---:|---:|---:|---:|---:|
| lithium GPE INT8 (umerjen) * | 887.1 | 15.7 | 5.50 | 5.22 | 5.09 |
| TensorRT INT8 + graf * | 890.9 | 19.7 | 5.63 | 5.33 | 5.14 |
| lithium GPE FP16 CUTLASS + grafi | 683.2 | 26.8 | 5.88 | 5.45 | 5.19 |
| TensorRT FP16 | 628.3 | 30.0 | 5.99 | 5.50 | 5.26 |
| TensorRT FP16 + graf | 684.8 | 28.8 | 6.00 | 5.51 | 5.23 |
| TensorRT FP32 | 296.3 | 65.8 | 7.18 | 6.07 | 5.52 |
| darknet cuDNN FP16 | 154.6 | 107.2 | 8.26 | 6.68 | 5.83 |
| darknet cuDNN FP32 | 135.2 | 137.9 | 10.47 | 7.31 | 6.19 |
| lithium GPE FP32 | 109.0 | 171.6 | 11.57 | 7.83 | 6.46 |

— = cannot hold that frame rate in this mode
