# Chapter 3 fact sheet: the engine (`poglavja/03_pogon.tex`)

Working material, not thesis text. Everything here is checkable: a commit, a function, or a measurement
file. All speed/power numbers are from the **final 10-repeat ladder run**
(`bench/results/ladder-20261215-224506/`: `stats.md` has sd, 95 % CI, p-values and latency percentiles; the
LaTeX tables are in `thesis/tabele/`). 15 W mode, idle floor 4.868 W.
Line numbers are for the working tree at the time of writing; function names are stable.
Slovene terms in (brackets) on first use.

**Budget:** about 15–20 pages. Suggested split: design 2, correctness 1, baseline 1, optimisations 10–12,
INT8 2, tooling 1. Write the optimisation sections first (they are the thesis).

---

## 0. The story in one paragraph (for the chapter intro)

`lithium` is a YOLOv3-tiny inference engine written from scratch in C++23 and CUDA (about 3 600 lines in
`src/`, of which `gpu_backend.cu` ≈ 1 000, `cutlass_conv.cu` ≈ 320, `network.cpp` ≈ 420). It started as the
textbook design (im2col + cuBLAS SGEMM, FP32, one kernel per operation) at **43.1 fps** and ended at
**418.4 fps** (9.7×) through sixteen individually committed and individually measured steps. Two steps
account for most of the speed: CUTLASS implicit GEMM (1.70×) and getting off managed memory (1.68×); the
rest are 3–23 % each. At 30 fps the board draws 8.69 W → 5.31 W (idle floor 4.87 W), i.e. the engine's own
share fell from 3.83 W to 0.44 W (−89 %).

## 1. Design (`§3.1`)

| Fact | Where |
|---|---|
| One abstract `Backend` (conv, maxpool, conv_maxpool, upsample, concat, upsample_concat, yolo, download, sync, run, stage); a CPU and a GPU implementation behind it | `src/backend.hpp`, `cpu_backend.cpp`, `gpu_backend.cu` |
| `forward()` walks the 24 layers and asks the backend to fuse where the graph allows (`fuses_maxpool`, `fuses_upsample_route`) | `network.cpp: run_layers`, `forward` |
| All layer outputs live in **one** allocation (`Storage`), each tensor offset aligned to 64 elements. Reason: CUTLASS needs 16-byte aligned rows; the 255-channel tensors broke it before (misaligned-address crash) | `network.cpp: aligned`, `Storage` |
| A route with a single source is an **alias** (no copy); `build_network` gives it the source's pointer | `network.cpp: aliases_source` |
| Build-time switches (CMake): `LITHIUM_CUDA`, `LITHIUM_FP32`, `LITHIUM_CUTLASS`, `LITHIUM_GRAPHS`, `LITHIUM_INT8`. The benchmark ladder builds old commits with the same switches | `CMakeLists.txt`, `bench/engines.py` |
| Data types: `act_t` is `float`, `__half` or `int8_t`; helpers `ld()` / `st()` convert to/from `float` so kernels always accumulate in FP32 (INT8: `int`) | `tensor.hpp`, `gpu_backend.cu` top |

Figure candidates: component diagram (parser → build_network → forward → backend); the YOLOv3-tiny figure
is done (`slike/slika_yolov3tiny.pdf`, Fig. 2.2 in chapter 2).

## 2. Correctness (`§3.2`): the reason every number below can be trusted

* `test/test_reference.cpp` compares **every layer's output** with Darknet dumps (`reference/`) for one image.
  Metric: `max|Δ| / max|x|` per layer. Tolerance 1e-5 (FP32).
* FP32 result: all 24 layers pass unfused and all 18 compared layers pass fused (6 layers are fused away); worst ≈ 5e-6 (layer 0: 4.7e-7).
* FP16 deviates by ~6e-4 … 7e-3 relative. That is expected rounding, so the test reports "FAIL" against the
  FP32 tolerance by design. State this explicitly so a reader does not misread the log.
* The test runs each mode three times and zeroes all outputs before the last pass, so it also verifies the
  CUDA-graph *replay*, not just the capture.
* End-to-end: COCO val, 4 800 images: lithium FP32/FP16 = Darknet = TensorRT (all 19.4 AP50 ±0.04),
  see §6 and `bench/results/accuracy-full-20261215-210853/`.

## 3. Baseline (`§3.3`): step 01, commit `4e9317d`

im2col kernel + `cublasGemmEx`, NCHW, FP32, separate kernels for batch-norm, activation, maxpool, route,
upsample, YOLO. **43.1 fps, 8.69 W @ 30 fps.** (The CPU backend is step 00: 0.26 fps.)
Figure candidate: convolution as sliding window → im2col matrix → GEMM (TODO, see §9).

## 4. The optimisation steps (`§3.4`), one block per step

Template for each section in the thesis: **problem → change → why it helps → evidence.**
Speed-ups are "× previous step" (final run; 95 % CIs and p-values in `stats.md`).

| # | commit | step | ×prev | why / what exactly |
|---|---|---|---:|---|
| 02 | `11f53ed` | TF32 GEMMs | 1.38 | cuBLAS TF32 math mode: tensor cores for FP32 inputs |
| 03 | `f9631d0` | FP16 GEMM inputs | 1.04 | halves GEMM input traffic; FP32 accumulate |
| 04 | `1a2fac8` | batch-norm folding | 1.02 | `w' = w·γ/√(σ²+ε)`, `b' = β − μγ/√(σ²+ε)` done once in `build_network`; removes the BN kernel (a bias add remains) |
| 05 | `a5c6794` | NHWC + KRSC weights | 1.11 | channels innermost ⇒ one thread's 3–16 channel values are contiguous, warps read contiguous sectors; prerequisite for tensor-core kernels. Figure: `slika_tenzor` |
| 06 | `a85800e` | FP16 end to end | 1.07 | activations stay `__half` between layers (not only GEMM inputs); no conversion passes |
| 07 | `c5f3245` | bias + leaky fused | 1.07 | one elementwise kernel instead of two |
| 08 | `ab2bc6c` | + maxpool fused | 1.07 | `bias_activate_maxpool`: take the max **first**, then bias + leaky (both monotone, so identical result, 4× fewer bias/leaky evaluations). Not applied to layer 8, whose output a route also reads (`fuses_maxpool` returns false) |
| 09 | `346ddb3` | CUTLASS implicit GEMM | **1.71** | convolution without the im2col matrix: A tiles are gathered on the fly. FP16 inputs, FP32 accumulate, `OpClassTensorOp`, `Sm80`, instruction 16×8×16 (`cutlass_conv.cu: ConvFor`) |
| 10 | `c0a77cc` | layer 0 on CUTLASS (3→8 channels, zero padded) + autotuner | 1.25 | CUTLASS needs channels % 8 == 0. Autotuner: at first call per layer, builds all feasible tile configs (7, plus 3 more with output alignment 1 for the 255-channel heads), times each (3 warm-up + 10 reps, 2 rounds, min), keeps the fastest (`cutlass_conv()`, `time_ms()`). **Side effect worth reporting:** the chosen configuration differs between process starts, which shows as run-to-run variance in steps 10–13 (step 12: sd 10 fps, CV 5 %, vs < 1 % for the other steps) |
| 11 | `420601e` | direct layer-0 kernel | **1.00** (p = 0.66) | hand-written 3×3×3 → 16 conv. **No gain on its own** — honest and useful: the kernel was not the bottleneck, memory traffic was |
| 12 | `f784e36` | layer 0 conv + maxpool fused | 1.12 [1.08, 1.17] | one thread per *pooled* output pixel: 4 conv positions × 16 filters = 64 accumulators in registers, running max, then bias + leaky, write 32 contiguous bytes. Removes the 416×416×16 intermediate (≈ 5.5 MB written and read back). Weights in `__constant__` memory; `cuobjdump -sass` shows 1 728 FFMA (= 4·16·27) all with `c[0x3][…]` operands. Profile: 0.57 ms vs ≈ 1.36 ms for padded CUTLASS + separate epilogue. Figure TODO |
| 13 | `a439c86` | device memory (+ constant memory) | **1.68** | see §5 |
| 14 | `a439c86` + `LITHIUM_GRAPHS` | CUDA graphs | 1.08 | see §5 |
| 15 | `38b7ad5` | bias + leaky in the CUTLASS epilogue | 1.04 | `LinearCombinationLeakyRelu`, `NoBetaScaling`; bias passed as tensor C with **stride 0** (every pixel reads the same row); removes 6 `bias_activate` launches. Leaky for linear layers via `leaky_alpha = 1` so one template covers both |
| 16 | `6a05cf6` | heads on CUTLASS, aliased route, upsample → route | 1.08 | the two 255-channel 1×1 convs now use a second CUTLASS variant with output alignment 1 (was im2col + cuBLAS + bias = 3 kernels each); route 17 is an alias; the upsample kernel writes straight into its slice of route 20 (`fuses_upsample_route`, `upsample(... out_stride)`) |

Final (step 16): **418.4 fps, 2.39 ms/frame (p99 2.42), 5.31 W @ 30 fps, 25.2 mJ/frame uncapped.** Graph: 23 nodes
(FP16) instead of 35 originally.

Remaining potential (say so in the outlook): ~25 kernels per frame; cross-layer fusion or a persistent kernel for
the 13×13 tail. A rough estimate puts the GPU at ~20 % of its theoretical FP16 peak, but that depends on the peak
rate assumed for the Orin: check it against NVIDIA's datasheet before printing any percentage.

## 5. Step 13 in detail: the central finding (`§3.4.7`)

*This is the strongest section; spend the pages here.*

1. **Symptom.** After CUTLASS, a frame took 5.7 ms but the profiler summed the kernels to 3.3 ms
   (`bench/results/profile-fp16_cutlass-20261112-*`). Nsight Compute only measures time *inside* kernels.
2. **Decomposition** (per frame, FP16 CUTLASS, 15 W):

   | | managed | device memory | device + graph |
   |---|---:|---:|---:|
   | wall (forward + sync) ms | 5.72 | 2.92 | 2.69 |
   | CPU time to enqueue 34 kernels ms | 1.17 | 0.36 | 0.026 |
   | GPU span ms | 4.80 | 2.87 | 2.65 |

   (measured with a throw-away program, not in the repo; reproduce with `bench/` if you want it as an
   appendix.)
3. **Microbenchmark** (34 launches of a trivial kernel + `sync` per iteration, 64 MB allocation):
   `cudaMalloc` 3.9 µs/launch (spin) / 6.5 µs (blocking sync); **managed 15.5 / 30.3 µs**. Launches *without*
   a sync in between stay at ≈ 4.4 µs regardless.
4. **Cause.** Every tensor was `cudaMallocManaged`. The Orin reports `concurrentManagedAccess = 0`: CPU and GPU
   may not touch managed memory concurrently, so the driver makes the memory coherent for the GPU again at
   each launch that follows a synchronisation. (The exact driver mechanism is NVIDIA's; state the measurements,
   not a guessed internal.)
5. **Why graphs seemed useless before:** the cost is per launch after a sync; one graph launch paid it once
   but it was still ≈ 0.8 ms.
6. **Fix.** `device_resource` (`cudaMalloc`, zero-filled) for activations, weights and biases;
   `pinned_resource` (`cudaMallocHost`) for the input image; `GPUBackend::stage()` uploads the input at the
   start of every pass; `device_copy()` caches one device copy per host weight pointer and kind
   (`allocator.cpp`, `gpu_backend.cu: stage, device_copy`). The upload is *inside* the measured frame.
7. **Result:** 205 → 343.5 fps in the ladder (1.68×, 95 % CI [1.62, 1.74]).

**Two sets of "before/after" numbers, do not mix them up:** the table above (5.72 → 2.92 ms) and Fig. 3.2 come from a
separate throw-away measurement program (sync with `cudaDeviceScheduleAuto`, no output download); the ladder run measures
the real runner (upload + download included) and gives **4.89 → 2.90 ms** from step 12 to 13 (204.7 → 343.5 fps). State
the source next to each number.

Constant memory for layer 0's 432 weights + 16 biases is in the same commit; separately worth ≈ 0.25 ms
(192 → 201 fps measured before the memory change).

Figure candidate (high value): timeline of one frame, managed vs device: kernel bars with gaps between them.

### Graphs (step 14)

* `GPUBackend::run(PassKey, pass)`: pass 1 runs normally (autotuning, weight upload), pass 2 is captured with
  `cudaStreamBeginCapture`, then every later frame is `cudaGraphLaunch`. Key = (network, input pointer, fuse flag).
* All launches, the CUTLASS runs and cuBLAS were moved to one dedicated stream; capture is impossible on the default
  stream.
* **Jetson-specific pitfall:** a memcpy between two managed buffers inside a graph fails at
  `cudaGraphInstantiate` ("invalid argument") on the Orin. Solved by making `apply_sigmoid` read from `in` and
  write to `out` instead of copying first (small program confirmed it).

## 6. INT8 (`§3.5`): **AI-assisted, must be labelled as such in the text**

* Scheme: symmetric, per tensor activation scales, per tensor weight scales; accumulate in INT32; requantise in
  the CUTLASS epilogue with `α = s_in·s_w / s_out` (`gpu_backend.cu: convolve`, `cutlass_conv.cu`).
* Calibration: `dump_outputs stats` on the FP32 build over 200 COCO images → `bench/int8/calibrate.py`
  (99.99th percentile per layer, mean over images, `/127`) → `reference/yolov3-tiny-letterbox.int8`.
* Routes concatenate raw INT8 values, so all conv outputs feeding one concat share a scale
  (layers 8 and 18 here); maxpool/upsample/route keep their source's scale.
* Layer 0 in integer arithmetic (`int` accumulator, constant memory weights); input scale 1/127.
* YOLO heads: INT8 cannot hold both raw w/h logits and probabilities with one scale, so the INT8 build outputs
  raw head values and the sigmoid is applied in the decoder.
* CUTLASS INT8 constraints met on the way: output alignment ≥ 8 elements (so the 255-channel heads are padded
  to 256 with a zero filter), warp tile N must be 64 (only 3 tile configs compile).
* Accuracy, COCO val2017 held-out 4 800 images: FP32 19.40 / 9.39, FP16 19.38 / 9.38, **INT8 18.81 / 8.43**
  (AP50 / AP50:95). Speed (10 repeats): **567.0 fps (+35 % vs FP16)**; TensorRT INT8 + graph 555.5 fps, i.e. lithium +2.1 %. At 30 fps
  lithium INT8 draws 0.25 W above idle (TensorRT 0.33 W); 16.2 vs 18.9 mJ/frame uncapped. TensorRT's INT8 plan is
  uncalibrated: speed-only, accuracy ≈ 0.1 %.
* Interesting result: INT8 loses 3 % relative AP50 but 10 % relative AP50:95. Quantisation hurts tight box
  localisation more than detection.

## 7. Tooling worth one short section (`§3.6`)

`bench/sweep.py` (INA3221 power at 50 Hz, per-frame latency log from every runner), `bench/ladder/` (each step is a
commit exported with `git archive`, built unchanged with a shared runner → identical unit of work),
`bench/stats.py`, `bench/int8/`, `bench/floor/`. The unit of work per frame, identical for lithium, Darknet and
TensorRT: upload input (pinned), inference **including** YOLO activation, download both heads. This matters:
without it TensorRT FP16 looked 6 % slower than lithium; with CUDA graphs on both sides TensorRT is 2.0 % faster
(427.9 vs 419.3 fps, CIs disjoint).

## 8. Claims: what you can and cannot say

**Can say (measured):**
* 9.7× from first GPU version to final (43.1 → 418.4 fps); −89 % engine power at 30 fps above idle (3.83 → 0.44 W).
* Throughput within 2 % of TensorRT FP16 at equal scope with CUDA graphs on both sides (419.3 vs 427.9 fps; TensorRT is
  faster), **but 6 % lower energy per frame** (25.1 vs 26.8 mJ) and less power at 30 fps (0.43 vs 0.51 W above idle).
* 5.6 % faster than TensorRT FP16 **without** graphs on TensorRT's side (419.3 vs 397.0 fps; state that precisely).
* Largest single step was a memory-allocation change, invisible to kernel profilers.
* lithium = Darknet = TensorRT FP in accuracy (±0.04 AP50 on 4 800 images).

**Do not say:**
* "Faster than TensorRT" without the graph qualification.
* That the 33 % AP50 published for YOLOv3-tiny was reproduced (it was not; Darknet itself gives 19.4 % on val2017 with
  these files; see `accuracy-full-*/summary.txt`). Report your own numbers and mention the discrepancy as a known issue.
* That step 11 helped (it did not; p = 0.66). Report it as a negative result.
* Anything about TensorRT INT8 accuracy (uncalibrated plan).

## 9. Figures: status

| Figure | Status | File |
|---|---|---|
| Image as tensor, NCHW vs NHWC | **done** | `slike/slika_tenzor.pdf` |
| YOLOv3-tiny architecture | **done** | `slike/slika_yolov3tiny.pdf` |
| Convolution → im2col → GEMM → implicit GEMM | **done** | `slike/slika_im2col.pdf` |
| Layer-0 fused kernel mapping (4×4×3 window → 2×2 positions → max → 16 channels, 1 thread) | **done** | `slike/slika_jedro0.pdf` |
| Managed vs device memory: frame time split + launch cost | **done** | `slike/slika_pomnilnik.pdf` |
| Fusion: memory traffic before/after (23.5 MB → 1.4 MB, derived from shapes) | **done** | `slike/slika_zlivanje.pdf` |
| CUDA graph: many launches → one | **done** | `slike/slika_graf.pdf` |
| INT8 pipeline with scales | **done** | `slike/slika_int8.pdf` |
| Ladder bar chart | generated by `bench/ladder/finish.sh` | `bench/results/ladder-*/figures/` |

Listings for `minted` (keep short, 15–30 lines each): `ConvFor` alias (`cutlass_conv.cu:30–55`);
core loop of `layer_0_conv_maxpool` (`gpu_backend.cu:231–298`); `GPUBackend::run` capture/launch
(`gpu_backend.cu:876–…`).

## 10. Slovene terms (check against the template's list and your mentor)

kernel → *jedro*; fusion → *zlivanje*; memory-bound → *omejeno s pomnilnikom*; throughput → *prepustnost*;
latency → *zakasnitev*; warp → *snop*; thread block → *blok niti*; register → *register*; shared memory → *deljeni
pomnilnik*; managed memory → *upravljani pomnilnik*; pinned memory → *pripet pomnilnik*; stream → *tok*;
epilogue → *epilog*; quantisation → *kvantizacija*; calibration → *umerjanje*; implicit GEMM → *implicitno množenje
matrik*; pooling → *združevanje*; upsampling → *povečava*; batch normalisation → *paketna normalizacija*;
anchor box → *sidrni okvir*; idle → *mirovanje*.
