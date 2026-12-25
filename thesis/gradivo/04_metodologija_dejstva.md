# Chapter 4 fact sheet: measurement methodology (`poglavja/04_metodologija.tex`)

Working material, not thesis text. This chapter is what turns "fast code" into a result a committee can trust, so be
exact. About 5–7 pages. Everything below is in the repo (file in brackets).

## 1. Hardware and software (`§4.1`): print this as a table

| Item | Value | Source |
|---|---|---|
| Board | NVIDIA Jetson Orin Nano (Super), 7.6 GB LPDDR5 shared by CPU and GPU | `free -m` |
| CPU | 6 × Cortex-A78AE, governor `schedutil` | `lscpu` |
| GPU | Ampere, 8 SMs, compute capability 8.7, **capped at 612 MHz in the 15 W mode** | `/sys/class/devfreq/17000000.gpu/max_freq` |
| OS | L4T R36.4.2 (JetPack 6), Ubuntu 22.04, Python 3.10.12 | `/etc/nv_tegra_release` |
| CUDA | 12.6 (nvcc 12.6.68), cuBLAS 12.6.1.4, cuDNN 9.3.0.75 | `dpkg -l`, CMake log |
| TensorRT | 10.3.0.30 | `dpkg -l` |
| CUTLASS | commit `0b55a2f` (2026-09-23), 4.x | `git -C ~/cutlass` |
| Darknet | Hank.ai fork, commit `f684e1d7` (2026-06-27); FP32 build with `CUDNN_HALF` and tensor-op math patched off, FP16 build unpatched | `~/darknet-bench`, `~/darknet-fp16` |
| Compiler | g++ 12.3.0, C++23, `-O3`, CMake Release | CMake logs |
| Power modes | 7W (id 1, needs reboot), 15W (id 0), MAXN (id 2) via `nvpmodel` | `/etc/nvpmodel.conf` |

Fan: stock; speed and GPU temperature are recorded per case (`fan_rpm`, `gpu_temp_start/end` in `results.csv`).
**Not recorded:** ambient temperature. Say so under limitations.

## 2. What is compared (`§4.2`)

* **lithium** (this work): variants by CMake switch. Final = `LITHIUM_CUDA + CUTLASS + GRAPHS`, FP16. INT8 = same plus
  `LITHIUM_INT8` (AI-assisted). Ladder steps = old commits (§6).
* **Darknet** FP32 and FP16 (cuDNN): the original framework the model comes from.
* **TensorRT 10.3**: plans built with `trtexec` from `yolov3-tiny.onnx`, which Darknet's own exporter wrote from the **same
  cfg and weights** (the ONNX metadata says so: "yolov3-tiny.cfg (80 classes, 24 layers) and yolov3-tiny.weights
  (33.8 MiB)"). Flags: FP32 default; `--fp16`; `--int8` **without calibration data** (speed only); "opt5" =
  `--builderOptimizationLevel=5`; "best" = `--best`. Each plan is also run with the whole frame in a CUDA graph
  (`TRT_GRAPH=1`, as `trtexec --useCudaGraph` does) because lithium's final build uses graphs.
* Detail worth one paragraph: the ONNX ends at the 255-channel head convolutions (no YOLO activation), so the TensorRT runner
  applies the same sigmoid rule on the GPU (all channels except w, h) to match the work lithium and Darknet do.

## 3. The unit of work (`§4.3`): the single most important design decision

**One frame = upload the input from pinned host memory → inference including the YOLO activation → download both head
outputs to pinned host memory → synchronise.** Preprocessing (decode, letterbox) and box decoding/NMS are excluded for
everyone. Every engine gets the **bit-identical input tensor** (lithium's preprocessing of `dog.jpg`, 416×416×3,
saved as `reference/dog/input_c3_h416_w416.bin` for Darknet/TensorRT).

Why it matters (tell this as a short story): the first TensorRT runner executed only the network on a buffer filled once, with no
upload, no activation, no download. Making the scope equal changed TensorRT's number by 7 % and lithium's by 2 %, and
turned a "tie" into "lithium 6 % ahead", which then reversed (TensorRT +2 %) once TensorRT also used CUDA graphs.
Results depend on this definition; a thesis must state it.

Where: `test/fps_runner.cpp` (lithium), `bench/ladder/runner.cpp` (ladder steps), `bench/runners/fps_runner_trt.cpp`,
`bench/runners/fps_runner_darknet.cpp`. All four print one JSON line per second and write each frame's start time and
duration to `$FRAME_LOG`.

## 4. Power measurement (`§4.4`)

* Sensor: **INA3221** on the carrier board, read through Linux hwmon (`in{1,2,3}_input` mV, `curr{1,2,3}_input` mA;
  `common.py: read_rails`). Rails: ch1 `VDD_IN` (**board input power, used for all headline numbers**), ch2
  `VDD_CPU_GPU_CV`, ch3 `VDD_SOC`. Power = V · I per sample.
* Sampling: a background thread at **50 Hz** (`common.Sampler`); GPU frequency and load are sampled with it.
* Per measured case (`sweep.py: run_case`): start runner → wait for its first report (runner warm-up: 20 frames, autotuner
  and graph capture included) → **5 s settle** → **15 s window** → stop; **3 s cooldown** before the next case.
  Window statistics use only samples inside the window.
* **Idle floor** = mean `VDD_IN` over 15 s with nothing running, measured at the start of every sweep
  (4.868 W in the final ladder run). "Marginal" quantities subtract it.
* **fps cap**: the runner sleeps until the next frame deadline (`sleep_until`); a frame is processed as soon as it is due.
  Caps used: uncapped, 60, 30, 15 fps. The sweep records whatever the runner achieved; the plots count a cap as "held" only if ≥ 95 % of it was reached.
* **Order**: repeats are the outer loop and engines/caps the inner ones (`for rep: for engine: for cap`), so slow drift
  (temperature, background activity) is spread over repeats instead of biasing one engine.

## 5. Metrics and statistics (`§4.5`)

| Quantity | Definition |
|---|---|
| throughput | frames / elapsed seconds in the window (mean of the 1-s reports) |
| frame time | per-frame duration from start of `forward()` to the end of the synchronise (all frames in the window, exact) |
| power | mean `VDD_IN` over the window |
| energy per frame | `P / fps` (J); **marginal** `(P − P_idle) / fps` |
| latency percentiles | p50, p95, p99, p99.9, max over all frames of the window (e.g. ≈ 6 300 frames at 420 fps) |

Statistics (`bench/stats.py`, standard library only):
* **n = 10 repeats** per engine and cap (CPU backend: 3, one 90 s window each). Reported: mean, sample sd, coefficient of
  variation, 95 % CI of the mean (Student t, `df = n−1`).
* Step-to-step and engine-to-engine **ratios**: ratio of means with a 95 % CI (delta method on the log ratio, Welch–Satterthwaite
  degrees of freedom) and a **Welch two-sample t-test** p-value. "Significant" below means p < 0.001 unless a value is given.
* Per-frame latency percentiles are first computed per repeat, then averaged over repeats; `max` is the worst frame of any
  repeat.
* **Replication across sessions** (a measured answer to "is it reproducible?"): the 15 W power-mode benchmark
  (`bench/results/modes-final/15W`, 5 repeats, next morning, same boot) re-measured the same engines as the ladder run
  (`ladder-20261215-224506`, 10 repeats, overnight). Throughput agrees within **0.1–0.7 %** (lithium FP16 −0.7 %, all
  others ≤ 0.3 %). Power at 30 fps is **+0.03 W** higher for every engine in the second run, and so is the idle floor
  (4.904 vs 4.868 W), i.e. a drift of the floor, not of the engines; quantities *above idle* are therefore the robust ones.
  Present idle-subtracted power next to total power.
* Not done (limitations): both sessions are within **one boot** (no between-boot variance; no ambient temperature);
  no correction for multiple comparisons (16 steps); CIs assume roughly normal repeat means.

## 6. The ladder (`§4.6`)

* Every optimisation is its own git commit (`bench/ladder/steps.tsv`: id, commit, API era, CMake flags, label). `build.sh` exports
  the commit with `git archive`, appends **one shared runner** as an extra CMake target and builds it on the Orin, so the engine
  sources are exactly as committed and only the runner is common.
* The runner has three API eras (`LADDER_API` 1–3) because the engine's own API changed (preprocess signature, memory
  resources). In eras 1–2 the input lives in managed memory, so the runner copies the pinned input into it every frame to keep
  the "upload" inside the measured frame.
* Step 00 (CPU backend, 0.26 fps) is measured separately: 90 s window, 3 repeats, uncapped only.
* Reproduce: `bench/ladder/build.sh && bench/ladder/run.sh && bench/ladder/finish.sh`.

## 7. Accuracy (`§4.7`)

* Data: COCO val2017, 5 000 images. **Calibration**: the first 200 images by id (INT8 only). **Evaluation**: the other 4 800.
* Detections: darknet's YOLO decode (x, y, objectness, class probabilities through a sigmoid, w/h through exp times anchor),
  score > 0.005, per-class NMS at IoU 0.45, ≤ 100 boxes per image, letterbox undone with the same integer arithmetic as
  `src/letterbox.cpp`. The same Python decoder (`bench/int8/evaluate.py`) scores lithium and TensorRT; Darknet is scored from
  its own detections (`darknet_eval`), as a cross-check. Metric: **pycocotools** `COCOeval`, bbox, mAP@0.5 and mAP@0.5:0.95.
* Validation of the evaluation itself (say this in the text): fed the identical tensor, Darknet, TensorRT and lithium agree to
  within 0.04 AP50 points; a synthetic detection decodes pixel-exact; swapping the two anchor masks drops AP50 to 0.01 %.
* Known issue to report openly: absolute AP50 is 19.4 % here, not the ≈ 33 % published for YOLOv3-tiny; Darknet itself gives
  the same 19.4 % with these files. Nothing in the pipeline explains the gap; it is stated as an open question, and all
  conclusions are relative comparisons.
* The first 500 images by id are an easier subset (AP50 24.3 %) than the full set (19.4 %); do not quote the 500-image numbers.

## 8. Profiling (`§4.8`)

* **Nsight Compute** (`bench/profile.sh`, needs sudo on the Orin): `gpu__time_duration` per kernel, two forward passes, the
  second kept (the first runs the CUTLASS autotuner), `--clock-control none` so the governor's clocks are used.
  Limitation: it only measures time *inside* kernels, and it replays kernels, so it cannot show launch or synchronisation
  costs. That is exactly why it missed the managed-memory problem (chapter 3).
* `cuobjdump -sass` to verify the layer-0 kernel's instruction mix; micro-benchmarks written for the launch-cost and
  latency-breakdown measurements (not in the repo; the numbers are in the Chapter 3 fact sheet).

## 9. Threats to validity (`§4.9` or end of chapter 5), ready to paste as a list

1. One model, one device, one input image for the speed/power runs (power depends somewhat on the data; accuracy runs use 4 800 images).
2. Board-level power includes fan and USB/peripherals; not separable.
3. Both sessions are within one boot and ambient temperature is not recorded (the replication run agrees within 0.7 % fps).
4. TensorRT INT8 plans are uncalibrated (speed only); lithium INT8 uses per-tensor scales.
5. TensorRT is the version JetPack 6 ships; Darknet is the Hank.ai fork built from source. Newer versions could differ.
6. The CUTLASS autotuner makes steps 10–12 vary from start to start (CV up to 5 %).
7. The absolute accuracy is below the published figure (§7).
