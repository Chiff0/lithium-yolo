# LLM Inference on Edge GPUs: Jetson Orin Nano Super 8 GB and Similar Devices (2024-2026)

Research date: 2026-11-18. Where a figure comes from a device other than the Orin Nano Super 8 GB, the device is named in **bold**. Numbers marked "(derived)" are my own arithmetic on cited inputs, not published measurements. Numbers marked "(unverified)" come only from search snippets or secondary sites I could not open or check against a primary source.

---

## Q1. Hardware facts relevant to LLM decode, and back-of-envelope decode limits

### Takeaway
The Orin Nano Super is a 1024-core Ampere iGPU (sm_87) with 32 tensor cores. It shares 8 GB of 128-bit LPDDR5 with the CPU at about 102 GB/s, so single-stream decode speed is roughly 102 GB/s divided by the bytes read per token. That ceiling is about 22 tok/s for a 7-8B INT4 model, about 50 tok/s for 3B INT4, and about 100-150 tok/s for 1B INT4. NVIDIA's launch figures show MLC already near that ceiling on 3-8B models. The "Super" upgrade itself is evidence that decode is bandwidth-bound: memory bandwidth rose 1.5x and LLM tok/s rose 1.28-1.63x.

### Cited Findings
- Launch spec table (NVIDIA blog, 17 Dec 2024), original Orin Nano vs Super:
  - GPU: Ampere, 1,024 CUDA cores and 32 tensor cores on both.
  - GPU clock: 635 MHz to 1,020 MHz.
  - INT8: 20 to 33 dense TOPS (40 to 67 sparse).
  - FP16: 10 to 17 TFLOPS.
  - CPU: 6-core Cortex-A78AE, 1.5 to 1.7 GHz.
  - Memory: 8 GB 128-bit LPDDR5, bandwidth 68 GB/s to **102 GB/s**.
  - Module power modes: 7/15 W to 7/15/25 W.
  - Price: $499 to $249.
  — [NVIDIA Technical Blog, "Jetson Orin Nano Developer Kit Gets a Super Boost", 2024-12-17](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/)
- The same post gives the original bandwidth as 65 GB/s in the body text but 68 GB/s in the spec table, so it is internally inconsistent. — [NVIDIA blog, 2024-12-17](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/)
- Super mode (MAXN / "MAXN_SUPER") needs JetPack 6.1+ and is enabled with `sudo nvpmodel -m 2`. Existing Orin Nano dev kits get it as a software upgrade. — [NVIDIA blog, 2024-12-17](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/)
- Community benchmarks usually also run `jetson_clocks`. — [hokwangchoi/jetson-orin-nano-benchmarks (GitHub, 2026)](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- Conflicting bandwidth claims in community sources:
  - The hokwangchoi benchmark repo describes its Super dev kit as "68 GB/s", which is the pre-Super figure. — [GitHub](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
  - A roadmap page cites "~50 GB/s" for the Orin Nano. — [ai-hpc roadmap guide](https://ai-hpc.github.io/ai-hardware-engineer-roadmap/Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/5.%20Application%20Development/5.%20ML%20and%20AI/llm-optimization-jetson/Guide/)
  - The Kennesaw State paper uses 102 GB/s. — [arXiv 2511.11624](https://arxiv.org/html/2511.11624v1)
  - The NVIDIA spec (102 GB/s) should be treated as authoritative.
- The GPU architecture is sm_87. TensorRT Edge-LLM engines are built for "Orin (sm_87)" vs "Thor (sm_110)". — [Jetson AI Lab, TensorRT Edge-LLM tutorial (2026)](https://www.jetson-ai-lab.com/tutorials/tensorrt-edge-llm)
- Unified memory: "both the CPU (Host) and the iGPU share SoC DRAM memory". — [NVIDIA CUDA for Tegra App Note](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html)
- Usable memory (community, NVIDIA forum, Apr-May 2026):
  - The stock Ubuntu image uses at least ~512 MB even after tuning, and about 256 MB after aggressive cleanup.
  - GNOME uses more than 600 MB.
  - A barebones Debian install uses about 100 MB.
  - Recommended steps: boot to `multi-user.target`, disable zram/swap and Docker, or use a minimal image.
  - Fit table: 1-2B Q8_0 at ~2-3 GB fits easily; 3-4B Q4_K_M at ~3-4 GB fits; 7-8B Q4_K_M at ~5-6 GB is flagged as needing NVMe swap.
  — [NVIDIA forum, "AI Models That Run on Jetson Orin Nano Super (8GB)", 2026-04-01](https://forums.developer.nvidia.com/t/ai-models-that-run-on-jetson-orin-nano-super-8gb-a-practical-guide/365412)
- `cudaMemGetInfo()` does not count swap, so it may underreport allocatable memory on Tegra. — [CUDA for Tegra App Note](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html)
- Contiguous-allocation limits are a real constraint on 8 GB:
  - JetPack 6.2.1 had a tighter NvMap contiguous-allocation ceiling that blocked vLLM and TRT Edge-LLM.
  - TRT Edge-LLM needed the `cma=950M` kernel parameter and an ONNX rewrite to avoid a 1 GiB Myelin tactic-scratch request.
  — [hokwangchoi benchmarks (2026)](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- On Orin Nano, TRT Edge-LLM builds must use reduced limits (`--maxInputLen 512 --maxKVCacheCapacity 1024`, or 256/512 on OOM) and `--externalize-weights int4_ffn` to cut peak build memory. — [Jetson AI Lab TRT Edge-LLM tutorial](https://www.jetson-ai-lab.com/tutorials/tensorrt-edge-llm)
- Power mode strongly affects decode on Orin-family parts. On **Jetson AGX Orin** (llama.cpp, Llama 3.1 8B Q4_K_M, short prompt / 1024-token generation), decode was 3.81 tok/s at 15 W, 5.70 at 30 W, 14.50 at 50 W and 21.58 in MAX. Q8_0 decode was 3.87 / 6.12 / 12.70 / 16.14 tok/s. — [Yu & Tang, "Performance Bottleneck Evaluation of llama.cpp on Jetson and H100", Chalmers MSc thesis, 2026, Table 4.5](https://odr.chalmers.se/bitstreams/206b6310-8f25-4b83-a853-6526778c8518/download)

### Inferences
- **Decode ceiling (derived)**: tok/s_max ≈ 102.4 GB/s divided by (weight bytes + KV bytes + lm_head/embedding bytes read per token). With ~4.5 bits per weight including scales:
  - Llama 3.1 8B INT4 (~4.5 GB): ≈ 22-23 tok/s.
  - Qwen2.5 7B INT4 (~4.3 GB): ≈ 24 tok/s.
  - Llama 3.2 3B INT4 (~1.8-1.9 GB, including the 128k-vocab tied embedding of ~0.39B params): ≈ 54 tok/s.
  - A 1B INT4 model (~0.7 GB): ≈ 145 tok/s.
  - A 1B FP16 model (~2.5 GB): ≈ 41 tok/s.
  - Real kernels reach perhaps 60-90% of the theoretical LPDDR5 peak.
- **Achieved bandwidth implied by published numbers (derived, approximate)**: tok/s × estimated model bytes.
  - MLC INT4, Llama 3.1 8B at 19.14 tok/s: ≈ 86 GB/s (≈84% of 102).
  - MLC INT4, Qwen2.5 7B at 21.75 tok/s: ≈ 93 GB/s (~90%).
  - MLC INT4, Llama 3.2 3B at 43.07 tok/s: ≈ 78 GB/s (~76%).
  - llama.cpp, Nemotron 3 Nano 4B Q4_K_M (2.69 GiB) at 15.6 tok/s: only ≈ 45 GB/s (~44%).
  - TRT Edge-LLM, Qwen3-1.7B INT4 AWQ at 36.3 tok/s, with ~1.3 GB if the tied 151k-vocab lm_head stays FP16: ≈ 47 GB/s (~46%). Smaller models are further from the roofline, which suggests fixed per-token overheads (kernel launches, small GEMVs, sampling, CPU) dominate below ~2B parameters.
- **Super speedup vs bandwidth**: bandwidth rose 1.5x (68 to 102) and the GPU clock 1.6x, while LLM speedups were 1.28-1.63x. The largest model (Gemma 2 9B, ~5.2 GB INT4) gained least (1.28x) and reached only ~48 GB/s effective. That is consistent with memory pressure or swap on 8 GB rather than pure bandwidth limits. This is my inference; NVIDIA gives no explanation.
- **KV cache cost (derived from public model configs)**:
  - Llama 3.2 3B (28 layers, 8 KV heads × 128 dims, FP16): 2×28×8×128×2 B ≈ 112 KiB/token, so a 4k context is ≈ 0.46 GB, read in full on every decode step at long context.
  - Llama 3.1 8B (32 layers): ≈ 128 KiB/token, so 8k context ≈ 1 GB.
  - On an 8 GB shared device, the KV cache quickly competes with weights for both capacity and bandwidth. That is why KV quantisation (e.g. llama.cpp q8_0 KV) matters.
- Lower power modes probably cap EMC (memory) clock as well as GPU clock, so decode drops far more than the TOPS figure would suggest. The AGX Orin thesis data shows this pattern, but I found no published per-mode EMC clock table for the Orin Nano Super (see Gaps).

### Gaps
- No primary source gives measured STREAM-style bandwidth on the Orin Nano Super (achieved vs the 102.4 GB/s peak).
- I found no per-power-mode EMC/GPU clock table for the Orin Nano Super (7 W / 15 W / 25 W / MAXN_SUPER) in this session. This needs checking in the Jetson Linux developer guide's nvpmodel tables.
- L2 cache size and SM count are not given in the launch post. From background knowledge, it has 8 SMs (1024/128) and a 4 MB L2 (unverified here).

---

## Q2. Frameworks on Jetson and reported performance

### Takeaway
Through 2025, MLC-LLM INT4 was NVIDIA's reference path and is the most bandwidth-efficient on published numbers. llama.cpp (GGUF) is the community default and the simplest route. TensorRT Edge-LLM (C++ runtime, INT4 AWQ) became NVIDIA's official Orin path in 2026, on JetPack 7.2. vLLM runs via NVIDIA containers or community sm_87 wheels but fights the 8 GB limit. Head-to-head on the same model (Cosmos-Reason2-2B), TRT Edge-LLM (60 tok/s) ≈ vLLM-AWQ (56) > llama.cpp Q4_K_M (38).

### Cited Findings
**NVIDIA launch figures (MLC, INT4, decode tok/s, original Orin Nano vs Super; 2024-12-17)** — [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/); the same table is on [Jetson AI Lab archived benchmarks page](https://www.jetson-ai-lab.com/archive/benchmarks.html) (marked "deprecated and no longer maintained"; no input/output lengths or prefill numbers given):

| Model | Original | Super | Gain |
|---|---|---|---|
| Llama 3.1 8B | 14 | 19.14 | 1.37x |
| Llama 3.2 3B | 27.7 | 43.07 | 1.55x |
| Qwen2.5 7B | 14.2 | 21.75 | 1.53x |
| Gemma 2 2B | 21.5 | 34.97 | 1.63x |
| Gemma 2 9B | 7.2 | 9.21 | 1.28x |
| Phi 3.5 3B | 24.7 | 38.1 | 1.54x |
| SmolLM2 (1.7B, size not stated) | 41 | 64.5 | 1.57x |

- VLMs on the Super (same post):
  - VILA 1.5 3B: 1.06, LLaVA 1.6 7B: 0.57 (MLC INT4). The units for these look like requests/s or frames/s rather than tokens/s; the source labels them "tokens/sec", so treat them with caution.
  - PaliGemma2 3B: 21.6, SmolVLM 2B: 12.9 (HF Transformers "FP4").
  — [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/)

**TensorRT Edge-LLM v0.8.0 (JetPack 7.2, BS=1; docs last updated 2026-07-02)** — [TensorRT Edge-LLM Performance Benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/0.9.0/user_guide/performance/performance-benchmarks.html)
- Orin Nano 8 GB results. The power mode is not stated, and the docs warn that v0.8.0 "has a uniform performance regression" fixed in v0.9.0, so these numbers likely understate the runtime.
  - Qwen3-0.6B INT4 AWQ: prefill 3,904 tok/s (94.7 ms for ~370 tokens), decode **69.4 tok/s**, 1,999 MB.
  - Qwen3-1.7B INT4 AWQ: prefill 1,598 tok/s, decode **36.3 tok/s**, 3,286 MB.
  - Qwen3.5-0.8B VLM INT4 AWQ/FP16: prefill 1,175 tok/s, decode **54.4 tok/s**.
- Other devices for comparison:
  - **Orin NX 16 GB**: Qwen3-0.6B 110.8 tok/s; Qwen3-8B 18.6 tok/s.
  - **AGX Orin 64 GB**: Qwen3-0.6B 177.2; Qwen3-8B 32.1; Qwen3.5-9B 27.9 tok/s.
  - **AGX Thor**: Qwen3-8B NVFP4 42.3 tok/s, prefill 8,640 tok/s.
- On Orin, TRT Edge-LLM runtime precisions are FP16, INT8 and INT4. FP8 needs SM89+ and NVFP4 needs SM100+. — [TRT Edge-LLM perf docs](https://nvidia.github.io/TensorRT-Edge-LLM/0.9.0/user_guide/performance/performance-benchmarks.html); [Jetson AI Lab TRT Edge-LLM tutorial](https://www.jetson-ai-lab.com/tutorials/tensorrt-edge-llm)
- The Orin Nano 8 GB walkthrough uses Qwen3-4B-Instruct INT4 AWQ (~2 GB of weights). Qwen3.5-4B INT4 AWQ and InternVL3 1B/2B are stated to fit. Requirements: JetPack 7.2 / L4T R39.2 / CUDA 13.2. Export must run on x86 or Thor; engines are built on the device. — [Jetson AI Lab tutorial (2026)](https://www.jetson-ai-lab.com/tutorials/tensorrt-edge-llm)
- Forum context (Apr 2026): Orin support in TRT Edge-LLM was "experimental/maturing" (JetPack 6.2 support added in v0.5.0, latest v0.6.0 in March 2026). One user said TensorRT-based inference was slower than expected (no figures). — [NVIDIA forum thread](https://forums.developer.nvidia.com/t/ai-models-that-run-on-jetson-orin-nano-super-8gb-a-practical-guide/365412)

**Three-runtime head-to-head on Orin Nano Super** (Cosmos-Reason2-2B, a Qwen3-VL-2B derivative, MAXN_SUPER + jetson_clocks, JetPack 6.2.2, median of 5 runs, 128 output tokens; community, 2026) — [hokwangchoi/jetson-orin-nano-benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks):

| Runtime | Quant | TTFT (text) | TPOT | Decode tok/s | Peak mem |
|---|---|---|---|---|---|
| llama.cpp | Q4_K_M | 33 ms | 26 ms | 38 | n/r |
| vLLM (Embedl port) | W4A16 AWQ | 61 ms | 17 ms | 56 | 6.9 GB |
| TRT Edge-LLM | W4A16 AWQ | 29 ms | 17 ms | 60 | 4.3 GB |

- In the same repo, image TTFT was 114 ms (llama.cpp), 75 ms (vLLM) and 420 ms (TRT Edge-LLM, which adds a ~208 ms fixed visual-engine cost). The vLLM and llama.cpp vision encoders are not CUDA-graph-captured, so first-request warmup takes 0.5-3 s. — [GitHub](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)

**llama.cpp on Orin Nano Super** (llama.cpp b8304, CUDA 12.6, FA on, KV q8_0, ctx 4096, MAXN_SUPER; antwon.dev, 2026-03-24) — [Benchmarking Nemotron 3 Nano 4B on the Jetson Orin Nano Super](https://antwon-dev.pages.dev/blog/nemotron-nano-4b-benchmarks-jetson-orin-nano-super)
- Nemotron 3 Nano 4B across 15 GGUF quants:
  - Decode ranges from **20.2 tok/s** (UD-IQ2_XXS, 2.03 GiB) to **15.4-15.6 tok/s** (Q4_K_M 2.69 GiB; Q5_K_S 2.89 GiB).
  - Q4_0 gives 18.4 and Q4_K_M (NVIDIA build) 15.9.
  - Prefill is flat at **~298-328 tok/s**.
  - Decode barely changes between the 4k, 8k and 16k "tiers".
- **Kennesaw State (arXiv 2511.11624, Nov 2025)**: llama.cpp via llama_cpp_python, Q4_K_M, Orin Nano 8 GB at 102 GB/s / 1020 MHz (so Super clocks, but the power mode is not stated). Reported "tokens/s" were ~492 (Llama 3.2 1B), 179 (Phi-3 Mini), 546 (TinyLlama) and 247 (Gemma 2 2B) on HellaSwag. These are evaluation-style throughputs, mostly prompt processing, not decode. — [arXiv 2511.11624](https://arxiv.org/html/2511.11624v1)
- Community (unverified, secondary aggregator; original Reddit post not located, and the aggregator page now returns 404):
  - Eight tiny LLMs across four power modes.
  - SmolLM2-135M at 165 tok/s and 22.6 tok/J in 25 W mode.
  - LFM2.5-1.2B best in the ~1B class at 54.1 tok/s.
  — [signal-ia aggregator (404 at time of check)](https://signal-ia-rouge.vercel.app/en/article/tiny-llm-benchmark-jetson-orin-nano-super-8gb-four-power-modes-eight-models-76f0b9)
- A low-authority review site claims 12-14 tok/s for a "7B-class" Q4_K_M model on llama.cpp CUDA at MAXN_SUPER. It labels some of its table values as estimates; unverified. — [specpicks](https://specpicks.com/reviews/jetson-orin-nano-super-local-llm-tokens-per-second-2026)
- The NVIDIA forum practical guide (Apr 2026) recommends llama.cpp with Q4_K GGUF as the default Orin Nano path and points to a prebuilt Jetson container. — [NVIDIA forum](https://forums.developer.nvidia.com/t/ai-models-that-run-on-jetson-orin-nano-super-8gb-a-practical-guide/365412)

**vLLM**
- Jetson AI Lab: the vLLM container is `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin`. On the Orin Nano Super, only Cosmos-Reason2 **2B** runs under vLLM, because of memory. — [Jetson AI Lab Cosmos Reason2 tutorial](https://www.jetson-ai-lab.com/tutorials/cosmos-reason2-vlm)
- The Embedl Edge-Inference-Benchmarks space uses "NVIDIA AI IoT vLLM 0.14.0 tegra" on the Orin Nano Super (256 generated tokens, 10 warm-ups, 25 runs). I did not retrieve its figures. — [HF space config](https://huggingface.co/spaces/embedl/Edge-Inference-Benchmarks/blob/refs%2Fpr%2F4/config.json)
- A community vLLM 0.17.0 wheel for SM 8.7 claims 31.4 vs 22.5 tok/s against a baseline. The model and device were not visible; unverified. — [HF thehighnotes/vllm-jetson-orin](https://huggingface.co/thehighnotes/vllm-jetson-orin)
- A vLLM forum thread reports that FP8 and GPTQ quantised Qwen3-0.6B in vLLM on Jetson Orin gave "no speedup". — [discuss.vllm.ai](https://discuss.vllm.ai/t/jetson-orin-vllm-qwen3-0-6b-quantized-models-gpu-active-but-no-speedup-need-optimization-tips/2578)
- A forum user reports llama.cpp was slower than native transformers for Qwen3-VL 2B on the Orin Nano Super (anecdotal). — [NVIDIA forum](https://forums.developer.nvidia.com/t/performance-inquiry-optimizing-qwen3-vl-2b-inference-for-2-qps-target-on-orin-nano-super/359639)
- Another forum user's Orin Nano Super results looked like pre-Super numbers, likely a power-mode or setup issue. — [NVIDIA forum](https://forums.developer.nvidia.com/t/jetson-orin-nano-super-performance-test-issue/331700)

### Inferences
- **Framework ranking for single-stream decode on the Nano Super, as of 2026**: MLC-LLM (INT4) and TRT Edge-LLM (INT4 AWQ) come out at the top, vLLM (AWQ) close behind, and llama.cpp (k-quants) roughly 30-50% slower at small model sizes. llama.cpp wins on ease of use, model coverage and memory flexibility.
- The flat llama.cpp prefill (~300 tok/s for a 4B model) is roughly 10x below TRT Edge-LLM prefill on similar-size models (1.6k tok/s for 1.7B; derived comparison across different models, so only indicative). This suggests llama.cpp's quantised-matmul (MMQ) path on sm_87 is far from the ~17 FP16 TFLOPS / 33 INT8 TOPS ceiling.
- Decode in llama.cpp barely changes with quant size (2.03 to 2.89 GiB gives 20.2 to 15.6 tok/s, i.e. ~44 GB/s at both ends). A pure bandwidth model would predict a 1.42x difference; the observed one is 1.29x. That points to non-bandwidth overheads: kernel launches, the hybrid Mamba/SSM layers in Nemotron 3 Nano (an assumption about the architecture), and dequant cost of IQ formats.
- ExLlama (v2/v3), NanoLLM and ollama: I found no 2024-2026 Orin Nano Super numbers in primary sources. NanoLLM's role as the MLC-based NVIDIA demo stack appears superseded by the vLLM, llama.cpp and TRT Edge-LLM containers on Jetson AI Lab (inferred from what the current tutorials point to).

### Gaps
- No official Jetson AI Lab table (2025-2026) of llama.cpp or vLLM decode tok/s per model for the Orin Nano Super was found. The 2024 MLC table is now archived.
- TRT Edge-LLM v0.9/v0.10 numbers for Orin Nano (after the v0.8.0 regression fix) were not retrieved.
- MLC-LLM figures give no input/output lengths, prefill speeds or power measurements.
- No published ExLlamaV2/V3 or ollama benchmarks on the Orin Nano Super were found.
- An Electronic Design article claims a new "Orin Nano 2"/next Nano module doubles the Super's tok/s. I could not verify this against NVIDIA materials. — [Electronic Design](https://www.electronicdesign.com/technologies/embedded/product/55401539/electronic-design-nvidias-new-nano-jetson-brings-llms-to-robotics)

---

## Q3. Quantisation schemes and kernels that matter on sm_87

### Takeaway
On Ampere sm_87 the useful formats are INT4 weight-only (AWQ/GPTQ via MLC, TRT Edge-LLM, Marlin-class kernels), GGUF k-quants and i-quants (llama.cpp), INT8, FP16 and BF16. FP8 (needs SM89+) and NVFP4 / MXFP4 (needs SM100+) do not run natively. Marlin's floor is SM80, so sm_87 is supported in principle, but official vLLM wheels reportedly skip sm_87 and fall back to slower kernels unless built from source. KV-cache quantisation (q8_0) is commonly used to save both capacity and bandwidth.

### Cited Findings
- TRT Edge-LLM precision support (2026):

  | Precision | Orin (sm_87) | Thor (sm_110) |
  |---|---|---|
  | FP16 | yes | yes |
  | FP8 | **not available** | yes |
  | INT4 AWQ | yes | yes |
  | NVFP4 | **not available** | yes |

  The docs state "FP8 needs SM89+; NVFP4 needs SM100+". — [Jetson AI Lab TRT Edge-LLM tutorial](https://www.jetson-ai-lab.com/tutorials/tensorrt-edge-llm); [TRT Edge-LLM perf docs](https://nvidia.github.io/TensorRT-Edge-LLM/0.9.0/user_guide/performance/performance-benchmarks.html)
- An NVIDIA forum thread asks whether NVFP4 on the Orin Nano is "planned or architecturally excluded". FP4 tensor-core support is a Blackwell feature (thread title only; content not retrieved). — [NVIDIA forum](https://forums.developer.nvidia.com/t/fp4-nvfp4-support-on-jetson-orin-nano-is-it-planned-or-architecturally-excluded/374530)
- On TRT Edge-LLM AGX Thor, INT4 AWQ and NVFP4 give similar decode for Qwen3-8B (43.7 vs 42.3 tok/s), but NVFP4 prefill is 4.7x faster (8,640 vs 1,847 tok/s). Weight-only INT4 helps decode but not compute-bound prefill. — [TRT Edge-LLM perf docs](https://nvidia.github.io/TensorRT-Edge-LLM/0.9.0/user_guide/performance/performance-benchmarks.html)
- Marlin requires compute capability ≥ 8.0: `marlin_utils` returns no supported quant types below capability 80. — [RedHatAI/quantization marlin_utils.py](https://huggingface.co/RedHatAI/quantization/blame/165b25c99c22949715b2410bef59c1447ef30d9c/ext-torch/utils/marlin_utils.py)
- The GPTQ-Marlin kernel build config lists "8.0, 8.6, 8.7, 8.9, 9.0, 9.0a". — [RedHatAI commit](https://huggingface.co/RedHatAI/quantization/commit/c31b5ceadab349d3ecd5c5818fec6f0ab384eadd)
- Community reports say official vLLM wheels ship Marlin for SM 8.0/8.6/8.9/9.0 but not 8.7, so `gptq_marlin` falls back to generic kernels on Orin. One user reports Marlin being selected on sm_87 in their own build. These are conflicting, unverified community claims. — [HF vllm-jetson-orin wheel](https://huggingface.co/thehighnotes/vllm-jetson-orin); [NVIDIA forum guide (Cosmos Reason2 on AGX Orin, FP8/SM 8.7 fix)](https://forums.developer.nvidia.com/t/guide-running-cosmos-reason2-on-agx-orin-jetpack-6-2-2-from-ubuntu-24-fp8-sm-8-7-fix-included/364471.md)
- vLLM FP8 and GPTQ on Jetson Orin "do not always provide speedup", because the kernels are tuned for server GPUs. — [discuss.vllm.ai](https://discuss.vllm.ai/t/jetson-orin-vllm-qwen3-0-6b-quantized-models-gpu-active-but-no-speedup-need-optimization-tips/2578)
- GGUF on the Orin Nano Super (Nemotron 3 Nano 4B, llama.cpp, KV q8_0 for both K and V):
  - The smallest i-quant/k-quant files decode fastest: UD-IQ2_XXS 20.2 tok/s vs Q4_K_M 15.6 tok/s.
  - Q4_0 and Q4_1 (simple formats) beat Q4_K_S/Q4_K_M (18.4-18.8 vs 15.6-16.1), despite similar or larger file sizes.
  — [antwon.dev (2026-03-24)](https://antwon-dev.pages.dev/blog/nemotron-nano-4b-benchmarks-jetson-orin-nano-super)
- Precision ranking flips with power mode on **AGX Orin** (llama.cpp, Llama 3.1 8B):
  - At 15/30 W, Q8_0 decodes faster than Q4_K_M (e.g. 6.12 vs 5.70 tok/s at 30 W).
  - At 50 W/MAX, Q4_K_M wins (21.58 vs 16.14 at MAX).
  - Q4_K_M had lower J/token in all decode cases.
  - BF16 is best for long prefill (860.8 tok/s at MAX vs 794.0 for Q4_K_M).
  — [Chalmers thesis 2026](https://odr.chalmers.se/bitstreams/206b6310-8f25-4b83-a853-6526778c8518/download)

### Inferences
- The Q4_0 > Q4_K_M result at equal size and the Q8_0 > Q4_K_M result at low clocks both suggest that on a small, low-clocked GPU, **dequantisation ALU cost** in llama.cpp's MMVQ kernels is non-trivial. Decode is not purely bandwidth-bound once clocks drop. This makes room for simpler, layout-optimised INT4 formats (Marlin-style interleaving or MLC-style formats).
- Kernels by sm_87 availability (from background knowledge; not verified against source code in this session):
  - **Available, Ampere-native**: llama.cpp MMVQ (dp4a INT8 dot products) and MMQ (int8 `mma` on Turing+); Marlin and AWQ GEMM; TensorRT INT4 weight-only plugins; MLC/TVM-generated kernels.
  - **Should build but unconfirmed on Jetson**: ExLlamaV2 (sm_80+ kernels). QServe W4A8 targets INT8 tensor cores, so it could in principle run on Ampere, but I found no Jetson evidence.
  - **Not natively supported**: FP8 and FP4 formats.

### Gaps
- No Jetson-specific benchmarks of Marlin vs AWQ-GEMM vs llama.cpp MMVQ GEMV kernels were found.
- No QServe/W4A8 or ExLlamaV2 runs on Orin were found.
- No published accuracy/speed trade-off for KV-cache quantisation (q8_0/q4_0 KV) on the Orin Nano Super was found.

---

## Q4. Energy and power measurements (tokens per joule)

### Takeaway
Few rigorous energy numbers exist for the Orin Nano Super. The best is a Kennesaw State paper using an external power analyser: ~11-14 W during llama.cpp GPU inference, about 0.02-0.06 J/token on throughput-style benchmarks, and about 13x more efficient than CPU-only on the same board. AGX Orin work shows single-stream decode costs about 1.2 J/token while batched serving costs about 0.08-0.11 J/token. Batching, not kernels, is the biggest energy lever, and 50 W beats MAX on J/token.

### Cited Findings
- **Islam et al., Kennesaw State, arXiv 2511.11624 (Nov 2025)**
  - Setup:
    - Raspberry Pi 5, Jetson Nano and Jetson Orin Nano 8 GB (102 GB/s; power mode not stated).
    - llama.cpp Q4_K_M; Llama 3.2 1B, Phi-3 Mini, TinyLlama, Gemma 2 2B.
    - Otii Ace Pro analyser at 100 Hz.
  - Orin Nano GPU results:
    - HellaSwag: 150,647 tokens/Wh (Llama 3.2 1B), 70,954 (Phi-3 Mini), 175,690 (TinyLlama), 75,286 (Gemma 2), i.e. ≈ 0.024 / 0.051 / 0.020 / 0.048 J/token (derived as 3600 / tokens per Wh).
    - Implied power ≈ 10.8-13.6 W (derived from the paper's Wh/s column).
  - Orin Nano CPU-only, Llama 3.2: 30 tok/s and 11,210 tokens/Wh (≈ 0.32 J/token), so the GPU is ~13x more energy-efficient.
  - Conclusion: "Jetson Orin Nano with GPU acceleration achieves the highest energy-to-performance ratio".
  - Caveat: these tokens are mostly prompt-processing tokens in evaluation, not autoregressive decode.
  — [arXiv 2511.11624](https://arxiv.org/html/2511.11624v1)
- **Yu & Tang, Chalmers MSc thesis (2026), Jetson AGX Orin, llama.cpp, Llama 3.1 8B Q4_K_M, tegrastats power**:

  | Case | Throughput (tok/s) | Median TTFT | Power | J/token |
  |---|---|---|---|---|
  | 50 W, single stream (npl1) | 13.96 | 0.42 s | 16.8 W | **1.21** |
  | 50 W, npl64 | 143.7 | — | 12.5 W | 0.087 |
  | 50 W, npl128 | 154.0 | — | 12.3 W | **0.080** |
  | MAX, npl128 | 234.6 | — | 24.4 W | 0.104 |
  | 15 W, npl64 | 29.9 | 74.75 s | 4.86 W | 0.159 |

  "50W provides better J/token" than MAX. — [Chalmers thesis](https://odr.chalmers.se/bitstreams/206b6310-8f25-4b83-a853-6526778c8518/download)
- **EdgeReasoning (arXiv 2511.01866)**: on **Jetson AGX Orin 64 GB**, a 1.5B reasoning model gives about 7x better energy per token than a 14B model (from the search snippet; full paper not read). — [arXiv 2511.01866](https://arxiv.org/pdf/2511.01866)
- **Hydra (arXiv 2608.25053)**: a phase-aware characterisation across Jetson generations, including AGX Orin, with open per-prompt traces. It reports that lower-bit formats often reduce energy per token, but power and thermal behaviour depend on the quantisation implementation (from the snippet; not read). — [alphaXiv 2608.25053](https://www.alphaxiv.org/abs/2608.25053.md)
- Other energy studies found but not read:
  - "Seeing at the Edge" (arXiv 2610.20136): VLM energy, includes the Orin Nano in MAXN SUPER. — [arXiv 2610.20136](https://arxiv.org/pdf/2610.20136)
  - "Cloud to Edge" (arXiv 2604.24785, Apr/Aug 2026): four SBC/accelerator configurations, energy in MJ/Mtok. The abstract does not name the boards. — [arXiv 2604.24785](https://arxiv.org/abs/2604.24785)
  - ELANA, an energy/latency analyser for LLMs. — [arXiv 2512.09946](https://arxiv.org/html/2512.09946v1)
- Community, unverified: SmolLM2-135M at 22.6 tok/J in 25 W mode on the Orin Nano Super. — [signal-ia aggregator (404)](https://signal-ia-rouge.vercel.app/en/article/tiny-llm-benchmark-jetson-orin-nano-super-8gb-four-power-modes-eight-models-76f0b9)

### Inferences
- Rough single-stream decode energy on the Nano Super (derived; assumes ~10-15 W module draw at MAXN_SUPER, which I have not verified):
  - 3B INT4 at ~43 tok/s: ≈ 0.25-0.35 J/token.
  - 8B INT4 at ~19 tok/s: ≈ 0.5-0.8 J/token.
  - The AGX Orin thesis npl1 point (1.2 J/token at 14 tok/s for 8B) is consistent with this.
- Single-stream decode wastes most of the GPU's compute. Batching 64-128 streams cut J/token about 14x on AGX Orin. For a single-user edge device, speculative decoding is the analogous lever, since it puts more tokens through each weight read.

### Gaps
- No rigorous (external-meter) decode-only J/token measurement for the Orin Nano Super at each power mode was found.
- No energy comparison across frameworks (MLC vs llama.cpp vs TRT Edge-LLM) on the same Nano Super was found.
- The tok/J figures from the community tiny-LLM benchmark could not be traced to their original post.

---

## Q5. Gaps and open problems where a from-scratch engine or custom kernels could add value

### Takeaway
The clearest openings on the Orin Nano Super are:
- Small models (0.5-2B) run at only ~35-50% of bandwidth roofline, which looks like launch and overhead limits rather than DRAM limits. That is where CUDA graphs, kernel fusion and persistent megakernels should pay off most.
- llama.cpp's GGUF path is well below MLC and TRT on the same hardware, in both decode (~45% vs ~85% of bandwidth) and prefill.
- Speculative decoding (EAGLE/MTP) gives about 1.6-1.8x on larger Orins but is unmeasured on the Nano.
- Unified-memory allocation choices (cudaMalloc vs pinned vs managed, and CMA/NvMap limits) are poorly documented pitfalls on 8 GB.

### Cited Findings
- **CUDA graphs**:
  - A cross-GPU study found CUDA graphs improve decode latency 1.259x on H100 but only 1.028x on L4. A more bandwidth-limited GPU gains less, at least for a large model. — [arXiv 2605.30571](https://www.emergentmind.com/papers/2605.30571)
  - A roadmap lecture claims a "~30-50%" CUDA-graph win on the Orin Nano with no supporting data (unverified). — [ai-hpc Lecture 3: Decode Optimization for Qwen3-4B on Jetson Orin Nano](https://ai-hpc.github.io/ai-hardware-engineer-roadmap/Phase%205%20-%20Advanced%20Topics%20and%20Specialization/3.%20Edge%20AI/Qwen%20Inference%20Optimization/Lecture-03/)
  - TRT Edge-LLM's C++ integration includes a "capture CUDA graphs" step. — [Jetson AI Lab TRT Edge-LLM tutorial](https://www.jetson-ai-lab.com/tutorials/tensorrt-edge-llm)
  - The vLLM and llama.cpp vision encoders on the Nano are not graph-captured, which causes 0.5-3 s first-request latency. — [hokwangchoi benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- **Speculative decoding**:
  - TRT Edge-LLM v0.8.0 with EAGLE (Qwen3-8B INT4 AWQ, BS=1): **AGX Orin 64 GB** 57.8 tok/s vs 32.1 baseline (1.8x, acceptance 4.18); **Orin NX 16 GB** 29.7 vs 18.6 (1.6x, acceptance 4.14).
  - TRT Edge-LLM with MTP on Qwen3.5-0.8B: 138.9 tok/s on **AGX Orin** (acceptance 2.19).
  - None of these results are for the Orin Nano.
  — [TRT Edge-LLM perf docs](https://nvidia.github.io/TensorRT-Edge-LLM/0.9.0/user_guide/performance/performance-benchmarks.html)
  - Seeed documents llama.cpp MTP on **AGX Orin** with Qwen3.5-4B (not read in detail). — [Seeed wiki](https://wiki.seeedstudio.com/ja/jetson/accelerate_llm_inference_mtp/)
  - On consumer GPUs (not Jetson), llama.cpp speculative decoding lost on a fast 7B (0.27x) but won on a 14B (1.4x), which the author attributes to per-cycle overhead. — [InventiveHQ](https://inventivehq.com/blog/llama-cpp-speculative-decoding-consumer-gpu)
- **Unified memory on Tegra** (all from the CUDA for Tegra App Note):
  - `cudaMalloc` memory is iGPU-cached. Pinned `cudaMallocHost` memory is **not** cached on the iGPU; it is CPU-cached on CC ≥ 7.2 through one-way I/O coherence, so cache maintenance is still needed.
  - `cudaMallocManaged` with `concurrentManagedAccess=0` (the Orin case) is cached on both sides, but needs coherency maintenance at kernel launch, sync and prefetch.
  - `cudaMemPrefetchAsync()` is unsupported when `concurrentManagedAccess=0`.
  - Full sysmem coherence arrives only with Thor.
  - Guidance: use device memory for GPU-only buffers such as weights and intermediates, and pinned memory for small CPU-GPU shared buffers.
  - Compile for `sm_87` to avoid costly JIT.
  — [NVIDIA CUDA for Tegra App Note](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html)
- **Allocation ceilings**: the JetPack 6.2.1 NvMap contiguous-allocation ceiling blocked vLLM and TRT Edge-LLM, and `cma=950M` was needed. — [hokwangchoi benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- **Phase and power-mode aware tuning**: Orin "is not simply a slower version of H100". The best precision differs between prefill and decode and between power modes. — [Chalmers thesis](https://odr.chalmers.se/bitstreams/206b6310-8f25-4b83-a853-6526778c8518/download)

### Inferences (candidate student-project directions)
1. **Small-model decode megakernel on 8 SMs**: for 0.5-2B models, the derived ~35-50% bandwidth utilisation (TRT Edge-LLM Qwen3-0.6B/1.7B; llama.cpp 4B) leaves an estimated 1.5-2.5x headroom. With only 8 SMs, a persistent kernel that streams INT4 weights layer by layer with fused dequant, RMSNorm, RoPE, attention and the residual add could remove launch gaps. With ~28 layers × ~10 kernels, a 1B model can need several hundred launches per token; at ~3-5 µs each, that is a large fraction of a ~10 ms token budget (rough estimate, not measured on Jetson).
2. **lm_head / embedding quantisation**: for 150k-vocab models (Qwen3), a FP16 tied lm_head can be ~40-50% of bytes per token for sub-1B models. Quantising it to INT4/INT8 could raise decode speed noticeably (derived).
3. **INT4 GEMV tuned for sm_87 and LPDDR5**: Marlin-style weight interleaving with low dequant ALU cost. This targets the observed Q4_K < Q4_0 and Q8 > Q4 at low clocks effects in llama.cpp.
4. **Prefill**: llama.cpp prefill (~300 tok/s for 4B) is far below TRT (~1.6k tok/s for 1.7B). An INT8 tensor-core (W4A8/W8A8) GEMM path for prefill on sm_87 is underexplored on Jetson.
5. **Speculative decoding on the Nano**: there are no published EAGLE/MTP numbers for the Orin Nano. The 8 GB limit makes draft-head memory and KV cost the key question.
6. **Energy per token across power modes and kernels**: there is no rigorous decode-only J/token study on the Nano Super. A project could measure it externally (INA/Otii) vs tegrastats.
7. **Unified-memory engineering**: a zero-copy weight loader (mmap into device-visible memory without a duplicate copy) and an analysis of cudaMalloc vs managed vs pinned for KV and weights on Orin are poorly documented.

### Gaps
- No published megakernel or persistent-kernel LLM implementation targeting Jetson/Orin was found.
- No measured kernel-launch overhead or CUDA-graph benefit on the Orin Nano Super was found.
- No published bandwidth-utilisation profile (Nsight) of llama.cpp or MLC decode on the Nano Super was found. The Chalmers thesis profiles **AGX Orin** at the tegrastats level, not kernel bandwidth.
- Whether llama.cpp's CUDA-graph path is enabled by default on Jetson builds, and how much it helps, was not established.
