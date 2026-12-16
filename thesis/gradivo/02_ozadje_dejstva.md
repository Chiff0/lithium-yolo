# Chapter 2 fact sheet: background (`poglavja/02_ozadje.tex`)

Working material, not thesis text. This chapter has the least repo evidence, so it is the one most likely to run over: write it
**last among the technical chapters** and only explain what chapters 3–5 use. About 12–15 pages. Numbers marked
**derived** were computed from the cfg or from NVIDIA's published specifications; recompute or cite them, do not copy blindly.
Items marked **[verify]** I am not certain of: check them in the datasheet or paper before printing.

## 1. What the reader needs, section by section

| Section | Must explain | Used later in |
|---|---|---|
| 2.1 CNN, convolution | definition, stride/padding, output size, FLOPs, leaky ReLU, max-pool, batch norm | 3.1, 3.4 |
| 2.1 image as tensor | NCHW vs NHWC (Fig. 2.1, done) | 3.4 (step 05) |
| 2.1 YOLOv3-tiny | architecture (Fig. 2.2, done), anchors, head output, decoding, COCO | 3, 4.7 |
| 2.1 conv as GEMM | im2col, implicit GEMM (Fig. 2.3, done) | 3.3, 3.4 (step 09) |
| 2.2 GPU / CUDA | threads, warps, SMs; memory hierarchy; coalescing; tensor cores; launch/stream/graph | 3.4 |
| 2.3 Jetson Orin Nano | shared DRAM, power modes, DVFS, INA3221 | 3.4 (step 13), 4.4 |
| 2.4 runtimes | Darknet, cuDNN, TensorRT, CUTLASS (what each is, how they differ) | 4.2 |
| 2.5 energy | power vs energy per frame, idle floor, race-to-idle vs pacing | 4.5, 5 |
| 2.6 quantisation | symmetric linear INT8, scales, calibration, requantisation | 3.5 |

## 2. Formulas to state (all checked against the code)

* **Convolution** (cross-correlation, as in every DL framework), NHWC with KRSC weights:
  `y[i,j,k] = b_k + Σ_{r,s,c} w[k,r,s,c] · x[i·S + r − P, j·S + s − P, c]`.
  Output size `H_out = ⌊(H + 2P − R)/S⌋ + 1`. Cost per layer `2·H_out·W_out·K·C·R·S` FLOP (2 per multiply-add).
* **Leaky ReLU** `f(v) = v` for `v > 0`, else `0.1·v` (Darknet's slope). **Max-pool** 2×2 stride 2 (and one 2×2 stride-1 layer).
* **Batch norm folding** (inference): `w' = w·γ/√(σ²+ε)`, `b' = β − μ·γ/√(σ²+ε)`; ε = 1e-5 in the code.
* **YOLO decode** (Darknet convention, matches `src/yolo.cpp` and `bench/int8/evaluate.py`), per cell `(c_x, c_y)` and anchor `(p_w, p_h)`:
  `b_x = (σ(t_x)+c_x)/W_grid`, `b_y = (σ(t_y)+c_y)/H_grid`, `b_w = e^{t_w}·p_w/W_net`, `b_h = e^{t_h}·p_h/H_net`,
  objectness `σ(t_o)`, class scores `σ(t_i)`; detection score = objectness × class score; per-class NMS (IoU 0.45).
* **Head layout:** 3 anchors × (4 box + 1 objectness + 80 classes) = **255 channels**; heads at 13×13 (anchors 3,4,5 = 81×82,
  135×169, 344×319) and 26×26 (anchors 0,1,2 = 10×14, 23×27, 37×58).

## 3. Numbers for the model (derived from `reference/yolov3-tiny-letterbox.cfg`)

* 24 layers: 13 convolutions, 6 max-pools, 2 routes, 1 upsample, 2 YOLO.
* **8.86 M parameters** (17.7 MB in FP16, 35.4 MB in FP32; the `.weights` file is 33.8 MiB).
* **5.565 GFLOP** per 416×416 frame (convolutions only, 2 FLOP per MAC). Per layer (MFLOP):

  | layer | 0 | 2,4,6,8,10 | 12 | 13 | 14 | 15 | 18 | 21 | 22 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | conv | 150 | 399 each | **1 595** | 89 | 399 | 44 | 11 | **1 196** | 88 |

  Layers 12 and 21 are half of all FLOPs (29 % + 21 %). **Layer 0 is only 2.7 % of the FLOPs but took 17 % of the kernel
  time in the profile** (0.57 of 3.34 ms): low arithmetic intensity (3 input channels), which is why it earned its own kernel.
* Achieved at 419.3 fps: 5.565 GFLOP × 419.3 = **2.33 TFLOPS**.

## 4. Hardware (derived / to verify)

* Jetson Orin Nano (Super) 8 GB: Ampere GPU, **8 SMs / 1 024 CUDA cores / 32 tensor cores [verify]**, shared LPDDR5
  (**102 GB/s [verify]**), 6 × Cortex-A78AE. CPU and GPU share one DRAM: this is what makes managed memory attractive
  and, here, expensive (§3.4.7 of the thesis).
* GPU clock: capped at **612 MHz in the 15 W mode** (`devfreq max_freq`), 1 020 MHz is the highest frequency the
  governor lists (MAXN).
* **Peak FP16 tensor-core rate (derived, assumption stated):** NVIDIA quotes 67 TOPS INT8 *sparse* at 1 020 MHz [verify];
  dense is half (33.5), FP16 dense is half of INT8 dense: ≈ 16.7 TFLOPS at 1 020 MHz = `8 SMs × 2 048 FLOP/clk/SM × f`.
  At 612 MHz: **10.0 TFLOPS**. Utilisation of lithium: 2.33/10.0 = **23 %** in 15 W mode (14 % of the MAXN peak).
  Print the percentage only after checking the per-SM rate against NVIDIA's documentation, or call it "roughly a quarter".
* Power: 3 INA3221 rails (VDD_IN board input, VDD_CPU_GPU_CV, VDD_SOC); `nvpmodel` modes 7W / 15W / MAXN; DVFS lowers
  the GPU clock when the load is light (frame time at 30 fps is ≈ 5.1 ms instead of 2.4 ms: the governor slows down).

## 5. Concepts and the sentence to build each one from

* **Coalescing.** A warp's 32 loads are merged into 32-byte sectors (128-byte lines); consecutive threads on consecutive
  addresses ⇒ few sectors. NHWC makes a pixel's channels contiguous; the layer-0 kernel writes exactly one sector per thread.
* **Memory-bound vs compute-bound** (roofline, \cite{williams2009roofline}): arithmetic intensity = FLOP per byte moved; layer 0
  and every elementwise kernel sit under the bandwidth roof, which is why fusing them away pays.
* **Why fusion pays:** a separate bias/leaky/pool kernel reads and writes the whole activation tensor once more; the fused
  kernel keeps it in registers. Layer 0's intermediate: 416·416·16·2 B = 5.5 MB per frame.
* **Implicit GEMM:** same product as im2col+GEMM, but A tiles are gathered from the input while loading them
  (Fig. 2.3). CUTLASS builds this from templates: threadblock tile → warp tile → tensor-core instruction (16×8×16 FP16,
  16×8×32 INT8), a software pipeline of `stages` buffers, and an **epilogue** that applies bias/activation/requantisation
  before the result is written.
* **Streams, graphs:** launches in one stream run in order; a graph records a sequence once and replays it with one call.

## 6. Sources: which are already in `literatura.bib` and what is still missing

In the `.bib` (20 entries, flagged ones need a check): YOLO, YOLOv3, batch norm, COCO, im2col (Chellapilla), cuDNN,
roofline, mixed precision, integer-only quantisation (Jacob), quantisation white papers (Krishnamoorthi, Nagel), TVM,
Triton, FlashAttention, Darknet, Darknet/Hank.ai, CUTLASS, TensorRT, CUDA guide, Jetson data sheet.

**To look up and add** (these are the gaps a reader/examiner will notice):
1. NVIDIA Jetson Orin Nano Super developer kit specification page (cite for 8 SMs, 102 GB/s, 67 TOPS, power modes).
2. NVIDIA Ampere GA10x architecture description (tensor core rates, SM structure).
3. CUDA C++ Best Practices Guide (coalescing, memory hierarchy) and the CUDA Graphs section of the Programming Guide.
4. `nvpmodel` / Jetson power management documentation (JetPack 6 / L4T R36 developer guide).
5. INA3221 data sheet (Texas Instruments) for the measurement section.
6. The original Darknet YOLOv3-tiny model/weights provenance (pjreddie.com/darknet/yolo).
7. For quantisation: pick one tutorial-quality reference you actually read (e.g. the Nagel white paper, already in).
8. Optional, for the outlook: persistent-kernel / megakernel papers (see `reports/LLM megakernels and kernel generation.md`
   for leads; verify every citation yourself before using it).

## 7. Suggested order of writing and length

2.1 convolution + YOLO (4 p, mostly done by Figs. 2.1–2.3) → 2.2 GPU (3–4 p) → 2.3 Jetson (1–2 p) → 2.4 runtimes
(2 p) → 2.5 energy (1 p) → 2.6 quantisation (1–2 p). Cut anything chapters 3–5 do not use.
