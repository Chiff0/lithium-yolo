# Megakernels and Persistent Kernels for LLM Inference (2024-2026)

Research date: 2026-11-18. Every result is dated by the publication date of its source. "As reported" means the number comes from the authors and was not independently reproduced. Some details came from search-result snippets or WebFetch summaries of primary pages; where a claim rests only on a snippet, it is flagged.

## 1. Hazy Research (Stanford) megakernels: Llama-1B low-latency, Llama-70B throughput, ThunderMLA, and the 2026 follow-up

### Takeaway
Hazy Research built a hand-written, ThunderKittens-based "on-GPU interpreter". Each SM runs a sequence of fused "instructions". Shared memory is paged so the next instruction's weights stream in while the current one finishes. Dependencies are tracked with integer counters in global memory. Results: a Llama-3.2-1B batch-1 forward pass under 1 ms on H100 (about 2.5x vLLM, over 1.5x SGLang; May 2025), and a tensor-parallel Llama-70B throughput megakernel on 8xH100 about 22% faster than SGLang (Sep 2025). In Aug 2026 the group said megakernels still cannot be one-shotted by AI agents, but that they had written an MoE megakernel with agents instead of their abstraction layer.

### Cited Findings
**ThunderMLA (4 Mar 2025): the precursor "megakernel" for attention decode**
- ThunderMLA is a fully fused decode "megakernel" for DeepSeek-style MLA, built with ThunderKittens. Authors: Spector, Singhal, Fu, Ré. — [Hazy blog, ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla)
- Design: SMs read work from a runtime "instruction tensor", and a global tensor acts as a semaphore for dependencies between instructions. It is implemented as an interpreter template in ThunderKittens; the MLA version is about 250 lines of device code that combine the "partial" and "reduction" kernels. — [ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla)
- Scheduling: a static scheduler uses a heap-based priority queue over a k-way reduction tree. A "makespan backwards" scheduler works back from the final reduction using heuristic rollouts and cuts about 10% more time. Schedules take 1-2 ms to generate on the CPU and are reused across layers. — [ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla)
- Results on an H100 SXM, as reported: 20-35% faster than DeepSeek FlashMLA on diverse workloads. Headline case (batch 4, mixed lengths up to 45k): 41 µs vs 52 µs (1520 vs 1199 GB/s). B64/seq512/Q2: 28.6 vs 39.0 µs (+36%). B132/seq4k/Q4: 210 vs 226 µs (only +7.6%). — [ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla)
- Code: [ThunderKittens mla branch, template_mla_decode.cu](https://github.com/HazyResearch/ThunderKittens/blob/mla/kernels/attn/demo/mla_decode/template_mla_decode.cu)

**"Look Ma, No Bubbles!": Llama-1B low-latency megakernel (27 May 2025)**
- Authors: Spector, Juravsky, Sul, Dugan, Lim, Fu, Arora, Ré. Workload: Llama-3.2-1B, bf16, batch size 1, 32-token prompt, 128 generated tokens, no speculative decoding. Hardware: H100 and B200 (GPUs provided by Together AI). — [Hazy blog, No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Motivation measurements: a normal forward pass is about 100 small kernels. On H100 a dummy kernel costs about 2.1 µs to launch on a stream and about 1.3 µs under CUDA Graphs. The authors also list stragglers/tail effects (e.g. 512 blocks on 148 SMs leaves 80 SMs idle at the end) and load latency at kernel start. Programmatic Dependent Launch (PDL) synchronises too coarsely (`cudaGridDependencySynchronize`), so attention waits for all of Q/K/V instead of one head. — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Bound on H100: about 1,350 forward passes/s from bandwidth alone (3.35 TB/s ÷ 2.48 GB). With 7 kernels/layer × 16 layers and about 5 µs of stall per kernel, this drops to about 770/s. vLLM and SGLang reach at most 50% of bandwidth. — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Instruction set: seven fused instruction types:
  1. RMSNorm + QKV + RoPE
  2. attention
  3. attention reduction (ThunderGQA)
  4. O-proj + residual
  5. RMSNorm + up/gate + SiLU
  6. down-proj + residual
  7. RMSNorm + LM head

  Each SM's instruction sequence is built ahead of time in Python and reused across hundreds of forward passes, so scheduling is static. The interpreter extends the ThunderMLA infrastructure. — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Overlapping weight loads: the first 213 kB of H100 shared memory is split into 13 pages of 16 KiB. Instructions explicitly request and release pages. A released page goes to the next instruction, which starts loading its weights while the previous instruction is still storing results. — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Synchronisation: an array of integer counters in global memory, zeroed before launch. A finishing instruction increments its counter, and a dependent instruction spins until the counter reaches a target. In the MLP, the hidden state is produced and consumed in 4 chunks with separate counters, so the down-projection waits only for its own chunk. — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Results (as reported; baselines use CUDA Graphs + torch.compile):
  - H100: under 1 ms per forward pass and 78% of memory bandwidth; about 2.5x faster than vLLM and over 1.5x faster than SGLang.
  - B200: under 680 µs; over 3.5x faster than vLLM and over 1.5x faster than SGLang.

  — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- B200 time breakdown, from a total quoted as about 600 µs in the same post (this does not match the "<680 µs" headline):
  - about 250 µs on activation store/load/consistency waits (each instruction pays 2 loads + 2 stores at about 500 ns each)
  - about 200 µs on RMSNorm + matvec
  - about 30 µs waiting on weights (about 40% of that in the LM head)
  - about 40 µs on warp-level sync (CUDA async barriers cost about 60 ns each, even when already passed)
  - about 80 µs on setup and other overhead

  Global-memory atomics are suspected to cost about 50 µs. — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Code: [github.com/HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels)

**Throughput megakernel: tensor-parallel Llama-70B (28 Sep 2025)**
- Scope: 8xH100, 16-bit, Llama-70B, arbitrary batch sizes, mixed prefill + decode, paged KV cache, compute overlapped with inter-GPU communication. — [Hazy blog, TP Llama intro](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro); [Hazy blog, TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- Scheduling changed to dynamic. A global work queue lets SMs claim instructions by atomically incrementing a global instruction counter.
  - Compared with static round-robin: +14.2% at batch 8,192, but -1.9% at batch 1,024.
  - Fused instructions: RMSNorm + all-gather, QKV + RoPE, attention + distributed transpose, O-proj + residual, gate/SiLU, up, down + reduce-scatter + residual, LM head.

  — [TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- Synchronisation:
  - Dependencies are tracked per token, at a granularity of 128 output rows or one attention head per token. Completion is signalled by atomically incrementing a global-memory flag.
  - Within an SM, a controller manages semaphores and shared-memory pages, with separate loader, consumer and storer thread groups.

  — [TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- Communication:
  - NCCL is gone. Storer threads do inter-GPU loads/stores over NVSwitch inside the kernel, using ThunderKittens' Parallel Global Layout (PGL).
  - A "distributed transpose" replaces the post-attention reduce-scatter. O-proj weights are replicated and run data-parallel, cutting network traffic 8x. The cost is about 9 GB extra per GPU and about 15% lower maximum batch size.

  — [TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- Overlap gains, as reported:
  - Inter-instruction pipelining within an SM: +2-6%.
  - Interleaving different op types across SMs: +0.1% at batch 1,024, rising to +6.4% at 8,192.

  — [TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- End-to-end result (65,536 ShareGPT prompts, integrated into the Tokasaurus engine): 23,468 vs 19,170 total tok/s for SGLang, about +22%. Input 14,425 vs 11,783 tok/s; output 9,043 vs 7,387 tok/s. SGLang is the only baseline. — [TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- Code: `throughput` branch of HazyResearch/Megakernels. The authors call it unsupported research code that is "sensitive to compiler versions, GPU setup". — [TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)

**"Retire the Abstractions" (5 Aug 2026, Sul & Ré)**
- Even with the megakernel abstraction layer, the 2025 work took "a couple months" of fighting race conditions and deadlocks. In 2026 the group built an MoE megakernel by "deleting the abstraction" and having agents write target-specific code directly. The post says megakernels are not yet automated, and predicts that CUDA DSLs, ThunderKittens included, are "next on the retirement list". It gives no benchmark numbers. — [Hazy blog, Retire the Abstractions](https://hazyresearch.stanford.edu/blog/2026-08-05-retire-the-abstractions)

### Inferences
- The Hazy design moved from a static, precomputed per-SM schedule (Llama-1B, batch 1) to a dynamic global work queue (Llama-70B, large batch). Their own ablation, where the queue loses at batch 1,024 and wins at 8,192, suggests static schedules suit low-latency decode and dynamic queues suit large, irregular batches.
- At batch 1, the main remaining costs are no longer launches. They are activation round-trips through global memory and the cost of synchronisation primitives (atomics, async barriers).

### Gaps
- The "Retire the Abstractions" post gives no performance numbers for the agent-written MoE megakernel, and I found no separate post describing it.
- I did not verify whether the Llama-70B megakernel or the 2026 MoE megakernel was ever published with numbers on B200, or tested against vLLM.
- The B200 figures in the No Bubbles post are internally inconsistent: "<680 µs" in the headline versus a "~600 µs" breakdown.

## 2. Mirage Persistent Kernel (MPK) and the Mirage superoptimizer (CMU, Zhihao Jia's group)

### Takeaway
MPK, first released in June 2025, was published on arXiv in Dec 2025 and at OSDI 2026. It is a compiler plus in-kernel runtime that automatically turns single- or multi-GPU inference into one persistent megakernel. The compiler lowers operators into an SM-level task graph with "events", generates per-task CUDA (via the Mirage superoptimizer), and runs it with decentralised worker/scheduler roles. It is open source and reports 1.0-1.7x lower latency than SGLang/vLLM on A100, H100 and B200.

### Cited Findings
**Mirage superoptimizer (arXiv May 2024; OSDI 2025)**
- Mirage, "A Multi-Level Superoptimizer for Tensor Programs" (Wu, Cheng, Jia et al.), represents programs as hierarchical "µGraphs" that span kernel, thread-block and thread levels. This lets it search algebraic and schedule transformations together. Candidates are checked with a probabilistic equivalence verifier (random tests over finite fields), and the search is pruned using abstract expressions. — [arXiv 2405.05751](https://arxiv.org/abs/2405.05751v3); OSDI'25 listing via [papers.cool](https://papers.cool/venue/wu-mengdi@osdi25@USENIX)
- Reported results: up to 3.3x over existing approaches. The search automatically rediscovers FlashAttention and FlashDecoding. — [arXiv 2405.05751](https://arxiv.org/abs/2405.05751v3)

**MPK (released 2025-06 per repo; arXiv 22 Dec 2025; OSDI '26, July 2026, pp. 1909-1926)**
- Title (OSDI): "MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs" (arXiv v1 title: "Mirage Persistent Kernel: …"). Authors: Xinhao Cheng, Zhihao Zhang, …, Tianqi Chen, Zhihao Jia, from CMU, Tsinghua, NVIDIA, Michigan and Purdue. — [USENIX OSDI '26 page](https://www.usenix.org/conference/osdi26/presentation/cheng); [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- The authors describe it as the "first compiler and runtime to automatically turn multi-GPU model inference into a single persistent mega-kernel". — [OSDI '26](https://www.usenix.org/conference/osdi26/presentation/cheng)
- Compilation to an SM-level task graph ("ttGraph"):
  1. Each operator's output is split into tasks covering disjoint output tiles; by default the task count scales with the SM count.
  2. An event is created for each producer/consumer pair whose regions overlap.
  3. Event fusion merges events that have identical successor or predecessor sets.
  4. Normalisation inserts dummy tasks so that each task has at most one dependent event and one triggering event (under 1% overhead).
  5. BFS linearisation makes each event's fan-out a contiguous range of task indices, stored as a first/last pair.
  6. Per-task device code comes from the Mirage superoptimizer.

  — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Runtime:
  - Most SMs are workers, each with a FIFO task queue. Scheduler warps (4 per SM) poll event queues and dispatch ready tasks; the paper calls this decentralised scheduling.
  - A task becomes ready when its dependent event activates, and notifies its triggering event when it completes.
  - Configurations: A100 has 108 SMs (104 workers, 16 scheduler warps); H100 has 132 (128 + 16); B200 has 148 (144 + 16).
  - Launch is hybrid: just-in-time for data-dependent operators such as attention, and ahead-of-time round-robin pre-enqueueing for the rest.

  — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Overlap:
  - Shared memory is paged into 32 KB pages: 5, 7 and 7 pages per SM on A100, H100 and B200.
  - Each task is split into a pre-load phase and a compute phase, so the next task's loads overlap the current task's compute.
  - On the final linear layer of Qwen3-8B on B200 this gives a 1.2-1.3x runtime reduction, which the paper says beats cuBLAS kernels.

  — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Multi-GPU:
  - Tensor parallelism uses NVSHMEM, with AllReduce compiled into inter-GPU transfer tasks plus local reduction tasks.
  - 8xH100: 1.1-1.4x over SGLang/vLLM.
  - Compute-communication overlap gives 1.1x lower per-iteration latency for Qwen3-1.7B on 4xH100.

  — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Results (as reported):
  - Five LLMs, dense and MoE, among them Qwen3-1.7B, Qwen3-8B and Qwen3-30B-A3B (Qwen3 0.6B-30B-A3B per secondary summary), on A100, H100 and B200.
  - Batch sizes 1-16, 64-token prompt, 1,024 decoded tokens.
  - 1.0-1.7x over SGLang/vLLM, with the largest gains for smaller models on newer GPUs.
  - Qwen3-8B on A100: 14.5 → 12.5 ms per token (theoretical bound about 10 ms).
  - Over 10x versus native PyTorch in some settings.
  - MoE: a fused gather-GEMM removes a gather that takes up to 11% of SGLang's MoE time at batch 1.

  — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1); [OSDI '26](https://www.usenix.org/conference/osdi26/presentation/cheng)
- Usable as a PyTorch kernel backend. Code: [github.com/mirage-project/mirage](https://github.com/mirage-project/mirage) — [arXiv abs](https://arxiv.org/abs/2512.22219v1)
- Limitations stated in the paper:
  - The evaluation is offline and batched, not live request arrival.
  - A separate ttGraph is generated for each power-of-two batch size.
  - The evaluation is LLM-only, although the authors say the system is model-agnostic.
  - Centralised vs decentralised scheduling trade-offs are left to future work.

  — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)

### Inferences
- The two lines of work differ mainly in how dependencies are built. Hazy hand-writes the instruction set and dependency counters. MPK derives the dependencies automatically from the overlap between tile regions, compresses them into events, and generates the task code. Both use paged shared memory to prefetch the next operation's weights.
- MPK's gains over SGLang/vLLM (up to 1.7x) are smaller than Hazy's Llama-1B batch-1 gains (2.5-3.5x over vLLM). The workloads differ (larger models, batches up to 16), so the two sets of numbers are not directly comparable.

### Gaps
- Figure 9 (MPK latency per model and per batch size) was not in the extracted text, so I have no complete per-model numbers. Two of the five models are unnamed in what I read.
- I could not find an official June 2025 MPK blog post with headline numbers. The 2025-06 release date comes from the repo README via search snippet.

## 3. Other related systems: compilers, persistent and fused kernels, vendor and edge/consumer work

### Takeaway
By 2026 megakernels had spread well beyond Stanford and CMU:
- Compilers: Event Tensor (MLSys 2026), Luminal (Jan 2026), Ada-MK (May 2026).
- Agent-generated megakernels: ForgeMegakernel (Sep 2026), AutoMegaKernel (Jun 2026).
- Chiplet-aware megakernels on AMD: Fleet (Apr 2026), and an AMD ROCm blog (Oct 2026) reporting 2-3.6x single-request decode on MI355X.
- Production MoE megakernels: Cohere (Sep 2026), MonoMoE (Aug 2026).
- Multi-node megakernel communication: Perseus (May 2026).
- Hobbyist consumer-GPU kernels, e.g. RTX 5080.

Earlier intra-device overlap work, POD-Attention (ASPLOS 2025) and NanoFlow (OSDI 2025), is a precursor that co-schedules work inside one device without building a whole-model megakernel.

### Cited Findings
**Compilers and abstractions**
- **Event Tensor / ETC** (Jin, Hou, Wang, Lai et al.; arXiv 14 Apr 2026; MLSys 2026):
  - Encodes dependencies between tiled tasks as tensors of synchronisation events, which gives first-class support for shape-dynamic and data-dependent work. Earlier megakernels "struggle to handle dynamic shapes and data-dependent computation".
  - Has both static scheduling (per-SM queues, dependencies lowered to semaphores) and dynamic scheduling (SMs pop ready tasks), expressed as rewriting passes.
  - Reported, per secondary summaries:
    - up to 1.40x on tensor-parallel workloads
    - on MoE at batch 1024, +8.1% over an unfused megakernel and +4.0% over the static scheduler
    - static scheduling beats dynamic on a dense TP transformer at all batch sizes
    - lower warm-up overhead

  — [arXiv 2604.13327](https://arxiv.org/html/2604.13327v1); [MLSys 2026 proceedings](https://proceedings.mlsys.org/paper_files/paper/2026/hash/53d3f45797970d323bd8a0d379c525aa-Abstract-Conference.html). The 1.40x and 8.1%/4.0% figures come from search snippets of review sites (themoonlight.io / emergentmind), not checked against the PDF: **UNVERIFIED**.
- **Luminal** (Samost & Fioti, 9 Jan 2026):
  - The compiler rewrites ops into block ops partitioned over SMs, deriving strides with CuTe-like layout algebra inside an egglog e-graph, then derives barrier strides.
  - It uses one global instruction queue that SMs pop from, which absorbs jitter at the cost of a global-memory round trip per fetch.
  - Barriers are "in-flight producer" counters: incremented at launch, decremented at completion, with consumers waiting for zero.
  - The queue is symbolic, so dynamic dimensions such as sequence length need no rebuild.
  - Open source in the Luminal repo. No benchmark numbers given.

  — [Luminal blog](https://blog.luminal.com/p/compiling-models-to-megakernels)
- **Ada-MK** (Dong et al., Baidu-style ad system; arXiv 12 May 2026):
  - Uses an MLIR-based offline DAG search to fix the execution path at compile time and avoid runtime branching, plus a K-split shared-memory model that halves peak shared-memory use.
  - Runs as a megakernel plugin inside TensorRT-LLM for decode, with TRT-LLM doing prefill.
  - Hardware: NVIDIA L20 (Ada).
  - Reported: up to +23.6% single-batch throughput over TRT-LLM and +50.2% over vLLM. The paper cites kernel-launch overhead as up to 14.6% of end-to-end time, and claims the first industrial megakernel deployment (online advertising).
  - No code release found.

  — [arXiv 2605.11581](https://arxiv.org/abs/2605.11581). A search snippet adds about 30% decode speedup over the original Stanford megakernel (from the HTML, not verified by me).
- **ForgeMegakernel** (Li et al., Tsinghua-affiliated names; arXiv 11 Sep 2026):
  - Coding agents generate a decode megakernel for each model. They are guided by a knowledge base of 10 "milestones" (a per-SM instruction stream, dependency counters instead of global sync, a shared-memory buffer pool) and checked by a mid-state test oracle.
  - Coverage: 14 decode workloads across 8 model families from 0.6B to 13B.
  - Reported: 50.5-85.9% MBU, and geometric-mean speedups of 1.21x over SGLang 0.5.18 and 1.54x over an unnamed "megakernel compiler".
  - Elsewhere the paper cites 280-448 kernel launches per decoded token on H100.

  — [arXiv 2609.12379](https://arxiv.org/abs/2609.12379); launch count from search snippet of the [PDF](https://arxiv.org/pdf/2609.12379)
- **AutoMegaKernel** (RightNow-AI; arXiv 2606.09682, Jun 2026): an agent harness that synthesises a statically checked, persistent cooperative CUDA megakernel for batch-1 decode. The largest model tested is TinyLlama-1.1B, and the comparison is W8A16 vs bf16 cuBLAS, so precision is asymmetric. Code: [GitHub](https://github.com/RightNow-AI/AutoMegaKernel). — Search snippet only; [arXiv 2606.09682](https://arxiv.org/pdf/2606.09682): **not fully verified**.

**Vendor and production megakernels**
- **AMD ROCm blog** (20 Oct 2026; Nandakumar, Chowdhary, Doshi, Sharma, Merolla):
  - Persistent megakernels on a single MI355X with one workgroup resident per CU.
  - Qwen3.8-27B and GPT-OSS-120B run as a single kernel. Qwen3.8-Flash-Next uses one kernel per layer with about 1.7 µs of grid sync between layers.
  - Synchronisation: producer→consumer handoffs write a value and its sequence tag in one 64-bit store, and per-chiplet release words keep polling in local cache.
  - Precision and kernels: MXFP4 weights, MXFP8 activations. Kernels are written in FlyDSL and HIP.
  - Reported batch-1 decode with speculative decoding:
    - Qwen3.8-27B: about 1,100 tok/s, 2.0x ATOM's regular path.
    - Flash-Next: about 750 tok/s, 3.3x.
    - GPT-OSS-120B: about 1,472 tok/s, 1.9x the best stock vLLM; 1.6x with the same drafter; 3.6x vs stock vLLM without speculation.
  - Caveats: precision, drafter and partition mode differ between sides; no TP or large batches yet; the GPT-OSS kernel shows a GSM8K accuracy anomaly under investigation.
  - Code in interim repos, e.g. [ATOM](https://github.com/proaditya/ATOM) and [fleet-chiplet-megakernel](https://github.com/sangeeta0201/fleet-chiplet-megakernel).

  — [ROCm blog](https://rocm.blogs.amd.com/software-tools-optimization/megakernel-intro/README.html)
- **Fleet** (Chowdhary et al., AMD; arXiv 15 Apr 2026):
  - A hierarchical task model with "Chiplet-tasks" bound to one chiplet's L2, run by a persistent runtime with per-chiplet scheduling and cooperative weight tiling.
  - Workload: Qwen3-8B decode on MI350.
  - Reported: 1.3-1.5x lower latency than vLLM at batch 1-8, and 1.27-1.30x over a chiplet-unaware megakernel at larger batches. L2 hit rate rises from 12% to 54% at batch 32, and HBM traffic falls by up to 37%.

  — [arXiv 2604.15379](https://arxiv.org/abs/2604.15379)
- **Cohere North Mini Code megakernel** (8 Sep 2026):
  - Model and hardware: 30B MoE with 3.3B active parameters, BF16, single H100.
  - One threadblock per SM. The host deals tiled tasks round-robin into per-SM lists; there are 16 opcodes, and every task uses one 12-warp layout (controller/producer/storer/consumer) with a 32-int32 descriptor.
  - Scheduling is mostly static, with local work-stealing for attention and MoE.
  - Dependencies are global-memory counters plus fences. Weights are prefetched before activation dependencies are met.
  - Reported vs vLLM v0.24:
    - 292 vs 185 tok/s at batch 1 (1.58x; 62% of the about 470 tok/s speed-of-light)
    - batch 8 / 8K context: 1.32x with real routing, 1.14x with uniform routing
    - end-to-end decode: 1.25-1.41x
  - Open source at cohere-ai/cohere-megakernel; licence not checked.

  — [Cohere blog](https://cohere.com/blog/megakernels)
- **MonoMoE** (arXiv 2609.04244, Aug 2026): a weight-major persistent megakernel for quantised MoE decode, integrated with vLLM. — [arXiv 2609.04244](https://arxiv.org/abs/2609.04244). Search snippet only; numbers not verified.
- **Perseus** (Oh & Singh; arXiv 1 May 2026):
  - Problem: multi-node MoE megakernels regress by up to 10x on 8 nodes because of hidden serialisation in proxy-based RDMA transports (IBRC).
  - Fix: decoupled signalling (8x fewer fences) and NIC-side ordering.
  - Reported: up to 10.3x end-to-end speedup, and up to 1.2x over GPU-direct IBGDA.

  — [arXiv 2605.00686](https://arxiv.org/abs/2605.00686)

**Intra-device overlap and communication-fused kernels (precursors and adjacent work)**
- **POD-Attention** (ASPLOS 2025; Kamath et al., Microsoft Research India): runs prefill and decode attention concurrently on the same SM with SM-aware software CTA scheduling. Reported up to 59% faster (mean 28%) than separate FlashAttention/FlashInfer prefill and decode kernels. — [arXiv 2410.18038](https://arxiv.org/abs/2410.18038); [MSR page](https://www.microsoft.com/en-us/research/?p=1133945)
- **NanoFlow** (OSDI 2025): exploits intra-device parallelism by co-scheduling operations to overlap compute, memory and network within one GPU. — [NanoFlow PDF](https://homes.cs.washington.edu/~arvind/papers/nanoflow.pdf); [arXiv 2408.12757](https://export.arxiv.org/pdf/2408.12757)
- **Triton-distributed** (ByteDance Seed et al.; arXiv Apr 2025): a Triton extension with OpenSHMEM-style primitives that fuses and overlaps communication with compute inside kernels, using tile-level signals and tile swizzling, scaled up to 64 devices. The underlying tile-centric design is the MLSys 2025 TileLink paper. A May 2026 follow-up, Ditron, lowers collectives to tile-level semantics. — [arXiv 2504.19442](https://arxiv.org/abs/2504.19442); [Triton-distributed docs](https://triton-distributed.readthedocs.io/en/latest/python-api/triton-dist.semantics.html); [arXiv 2605.02953](https://arxiv.org/html/2605.02953)

**Consumer and edge GPUs**
- **SamuelReeder/megakernels** (GitHub, hobbyist; RTX 50-series sm_120a, CUDA 12.8+): whole-model decode as one persistent kernel. Reported Qwen3.5-0.8B on RTX 5080 at 955 tok/s int8 (about 2.1x llama.cpp), 1,205 tok/s with MTP speculative decoding, and about 94% of achievable bandwidth. — [GitHub](https://github.com/SamuelReeder/megakernels). Search snippet only; not independently verified.
- Ada-MK targets the NVIDIA L20, which it frames as resource-constrained. — [arXiv 2605.11581](https://arxiv.org/abs/2605.11581)

### Inferences
- In 2026 the field split three ways: (a) compilers that automate dependency extraction (MPK, Event Tensor, Luminal); (b) hand-written or agent-written megakernels for each model (Hazy 2026, ForgeMegakernel, AutoMegaKernel, Cohere, AMD); (c) hardware-topology awareness (chiplets/L2 in Fleet and AMD; NIC ordering in Perseus).
- Every 2026 production deployment found (Cohere, AMD, Ada-MK) uses the megakernel for decode only. Prefill stays on conventional kernels or engines such as TRT-LLM.

### Gaps
- **Not verified in this session:**
  - FlashInfer's persistent-kernel or "POD" integration (search returned nothing primary)
  - FlashDecoding++
  - Tilus
  - a TileLang megakernel or persistent mode
  - Stream-K applied to LLM decode
  - generic cooperative-groups grid-sync megakernels

  These are known topics but I did not fetch primary sources, so the report should not make claims about them from these notes.
- **Jetson/Orin/edge:** I found no megakernel work on Jetson-class devices. The closest results are the consumer RTX 5080 hobby project and the datacentre-but-modest L20 (Ada-MK).
- The "Qwen3.8" and "Qwen3.5" model names in the AMD blog and the hobby repo are reported as the sources give them; I did not cross-check them.

## 4. Why megakernels help for LLM decode, and when they don't

### Takeaway
At small batch, decode is memory-bandwidth bound and is split into hundreds of tiny kernels per token, so fixed per-kernel costs dominate:
- launch latency, about 1.3-2.1 µs each on H100
- tail/straggler effects
- pipeline restart: no weight prefetch across kernel boundaries
- coarse inter-kernel synchronisation

Megakernels remove the boundaries, prefetch the next operation's weights during the current one, and use fine-grained dataflow dependencies. The gains shrink as batch size grows and work becomes compute-bound. Megakernels do not make any individual operation faster, and every deployment found leaves prefill to ordinary kernels.

### Cited Findings
- On H100, launch costs about 2.1 µs on a stream and about 1.3 µs under CUDA Graphs. At about 5 µs of stall per kernel and 112 kernels, Llama-1B drops from about 1,350 to about 770 forward passes/s. — [Hazy No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- One H100 decode step involves 280-448 kernel launches per token (snippet). — [ForgeMegakernel PDF](https://arxiv.org/pdf/2609.12379)
- Kernel-launch overhead is up to 14.6% of end-to-end inference time in Ada-MK's ad-serving setting. — [arXiv 2605.11581](https://arxiv.org/abs/2605.11581)
- PDL and CUDA Graphs reduce launch cost but still synchronise at whole-grid granularity. — [Hazy No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles); [Luminal blog](https://blog.luminal.com/p/compiling-models-to-megakernels)
- MPK's gains are largest for smaller models and newer GPUs, and range from 1.0x (no gain) to 1.7x. — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Cohere: "gains shrink as batch size grows because pipeline bubbles make up a smaller share of each step". The megakernel "does not speed up a slow operation", prefill runs as ordinary PyTorch kernels and pauses decode, and maximum batch is 8. Batch 1 gives 1.58x; batch 8 gives 1.14-1.32x. — [Cohere blog](https://cohere.com/blog/megakernels)
- In ThunderMLA, the speedup over FlashMLA falls from 20-36% on small or ragged decode batches to 7.6% at B132/seq4k. — [ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla)
- At large batch, megakernels can still help through communication overlap and op interleaving rather than launch removal: Llama-70B TP gains +22% over SGLang at batch up to 8,192. The individual overlap techniques contribute only about 0.1-6.4%. — [Hazy TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- Fleet still gains 1.27-1.30x at larger batches from L2/chiplet locality, not from launch removal. — [arXiv 2604.15379](https://arxiv.org/abs/2604.15379)
- Megakernel costs: a megakernel replicating O-proj weights cut maximum batch about 15%. A dynamic queue was 1.9% slower than static at batch 1,024. — [Hazy TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)

### Inferences
- The benefit is largest when step time is short relative to fixed overheads: small models, batch 1-8, fast HBM (B200 and MI355X gains exceed A100). For compute-bound prefill or large batch, a well-tuned GEMM-per-kernel pipeline already keeps SMs busy. The remaining wins there come from communication overlap and cache locality, and are typically 1.1-1.3x.
- For a non-LLM workload like a single-image CNN/YOLO forward pass (relevant to this repo), the analogous regime would be batch-1 latency with many small layers. This is an inference from the LLM evidence, not a sourced claim.

### Gaps
- I found no systematic study that sweeps batch size and sequence length to find a crossover point where megakernels stop helping. The evidence is scattered ablations (Cohere, Hazy, MPK 1-16).

## 5. Open problems stated by the authors

### Takeaway
The authors repeatedly name four problems:
- **Programmability:** megakernels are hand-written and race- and deadlock-prone.
- **Compilation:** dynamic shapes, data-dependent ops, scheduling heuristics, and a separate graph for each batch size.
- **Correctness/debugging:** wrong barrier counts lead to deadlocks, and correctness needs oracles.
- **Portability:** code is tied to compiler versions, GPU generations and chiplet topologies.

The 2026 trend is to answer these with compilers (MPK, ETC, Luminal) or with AI agents plus test oracles (ForgeMegakernel, AutoMegaKernel, Hazy 2026).

### Cited Findings
- Hazy, 2026: even with an abstraction layer, building a megakernel took "a couple months" of race conditions and deadlocks. Megakernels are not yet automatable by agents. Retiring abstractions requires oracles (reference implementations, numerics tolerances, expected profiler traces). — [Retire the Abstractions](https://hazyresearch.stanford.edu/blog/2026-08-05-retire-the-abstractions)
- Hazy, 2025:
  - The throughput code is "sensitive to compiler versions, GPU setup".
  - Stated future work: better scheduling heuristics, hiding synchronisation stalls, fixing register spills, a more general instruction set with scheduling moved to the host, and megakernels for training.

  — [TP Llama main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- Hazy, 2025: activation load/store latency, global atomics and async barriers (about 60 ns each) are the remaining overheads; Blackwell tensor-core use is future work. — [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- MPK: scheduling design trade-offs (centralised vs decentralised) are open. The evaluation is offline only, and a separate ttGraph is needed for each power-of-two batch size. — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Event Tensor: earlier megakernels "struggle to handle dynamic shapes and data-dependent computation", and the best static/dynamic scheduling choice depends on the workload. — [arXiv 2604.13327](https://arxiv.org/html/2604.13327v1)
- Ada-MK: hand-tuned megakernels are hard to port, and runtime dynamic scheduling adds branching latency. — [arXiv 2605.11581](https://arxiv.org/abs/2605.11581)
- Cohere: porting is hardest at the barrier step, because wrong arrival counts deadlock. — [Cohere blog](https://cohere.com/blog/megakernels)
- Luminal: "still early days for megakernels… a lot of abstractions have yet to be built". Readiness checks must be very fine-grained once later operations can run before earlier ones finish. — [Luminal blog](https://blog.luminal.com/p/compiling-models-to-megakernels)
- Portability across topology: chiplet-unaware megakernels lose 1.27-1.30x on MI350 (Fleet), and multi-node megakernels hit hidden serialisation in RDMA proxies (Perseus). — [arXiv 2604.15379](https://arxiv.org/abs/2604.15379); [arXiv 2605.00686](https://arxiv.org/abs/2605.00686)
- AMD: early results with interim repositories, no TP or large batch, and an unexplained accuracy drop on one GSM8K setup. These are correctness and validation concerns. — [ROCm blog](https://rocm.blogs.amd.com/software-tools-optimization/megakernel-intro/README.html)

### Inferences
- Correctness and debugging appear to be the binding constraint: deadlocks, races, and accuracy anomalies with no obvious cause. This explains why the 2026 agent-based approaches (ForgeMegakernel's mid-state oracle, AutoMegaKernel's static checks) put verification harnesses ahead of generation.

### Gaps
- None of the sources describe a dedicated debugger or race detector for megakernels. Hazy's TP post mentions in-kernel profiling at 0.39% average overhead, but not correctness tooling.
