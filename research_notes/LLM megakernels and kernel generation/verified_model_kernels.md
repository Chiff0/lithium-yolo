# Generating specialised, verified whole-model GPU kernels from a model description (2024-2026)

Scope note: research done 2026-11-18. Many key sources are 2026 arXiv preprints (not peer reviewed). Numbers below are the authors' own claims unless noted. Hazy Research megakernel and KernelBench are mentioned only in passing, as instructed. Items marked "[background, not re-fetched]" come from prior knowledge. Their links are well-known but I did not re-read them this session.

## Q1. Non-LLM systems that go from a model graph to fused or whole-model kernels: scope and where they stop

### Takeaway
Fusion compilers have moved from per-operator kernels, to fused subgraphs (Welder, Korch, Inductor, TensorRT), to automatically compiled single persistent megakernels for LLM decode: Mirage Persistent Kernel (MPK, Dec 2025) and Event Tensor Compiler (ETC, MLSys 2026). The megakernel compilers target transformer LLM inference only. Neither does any formal correctness check of the generated megakernel. They also struggle with dynamic shapes, data-dependent control (MoE), and per-tile code quality compared with cuBLAS.

### Cited Findings
**Whole-model megakernel compilers (closest to the target idea, no LLM involved)**
- MPK (Cheng, Zhang, ..., Zhihao Jia; arXiv 2512.22219, Dec 2025; v2 June 2026). Its authors call it "the first compiler and runtime system that automatically transforms multi-GPU model inference into a high-performance mega-kernel." Code is at github.com/mirage-project/mirage. — [arXiv 2512.22219](https://arxiv.org/abs/2512.22219v1)
- How MPK works:
  - It splits each operator's output into SM-sized tasks and adds an event for every producer-consumer pair whose regions overlap.
  - It applies event fusion and normalisation, then linearises the graph.
  - Per-task CUDA comes from the Mirage superoptimizer, which searches at thread-block level.
  - It is exposed as `torch.compile(backend=MPK)`.
  - AllReduce is compiled into NVSHMEM data-transfer tasks plus local-reduction tasks, using tensor parallelism.
  — [MPK HTML](https://arxiv.org/html/2512.22219v1)
- MPK runtime: tasks trigger events, and schedulers dispatch tasks just-in-time or ahead-of-time to per-SM workers. Shared memory is split into 32 KB pages (5 per SM on A100, 7 on H100 and B200), which lets the next task pre-load while the current task computes. — [MPK HTML](https://arxiv.org/html/2512.22219v1)
- MPK results:
  - Single GPU: 1.0-1.7x over SGLang and vLLM.
  - 8x H100: 1.1-1.4x.
  - Qwen3-8B on A100: decode latency falls from 14.5 ms to 12.5 ms per token, against an estimated bound of about 10 ms.
  - The evaluation is offline, with prompt length 64 and 1024 decoded tokens. Graphs are pre-generated for power-of-two batch sizes.
  — [MPK HTML](https://arxiv.org/html/2512.22219v1)
- Event Tensor / ETC (MLSys 2026; authors include Tianqi Chen, Zhihao Jia and Vinod Grover):
  - It represents synchronisation events between tile tasks as a tensor with symbolic dimensions, so shape-dynamic and data-dependent (MoE routing) megakernels compile ahead of time without per-shape recompilation.
  - It supports both static (per-SM precomputed queues) and dynamic (centralised on-GPU queue) scheduling.
  — [MLSys 2026 proceedings](https://proceedings.mlsys.org/paper_files/paper/2026/hash/53d3f45797970d323bd8a0d379c525aa-Abstract-Conference.html), [arXiv HTML](https://arxiv.org/html/2604.13327v1)
- ETC results:
  - Batch-1 decode on Qwen3-30B-A3B: 1.48x over vLLM and 1.20x over SGLang.
  - GEMM+collective fusion: up to 1.40x over cuBLAS+NCCL on 8x B200.
  - Warmup: 35 s, versus 123 s for vLLM and 583 s for SGLang.
  - At TP=4 it is only 0.99-1.06x vLLM, and dynamic scheduling drops to 0.82-0.89x.
  — [arXiv HTML](https://arxiv.org/html/2604.13327v1)
- ETC's view of earlier work:
  - MPK and Hazy megakernels "support only single-batch dense inference" with one scheduling strategy.
  - TVM, XLA and the PyTorch compiler run kernel-by-kernel and lack fine-grained dependency abstractions.
  - Automatically generating Event Tensor task graphs from standard computational graphs is listed as future work.
  — [arXiv HTML](https://arxiv.org/html/2604.13327v1)
- Fleet (arXiv 2604.15379) is a hierarchical task-based megakernel abstraction for multi-die GPUs. It appeared in search results only and was not read. — [arXiv 2604.15379](https://arxiv.org/pdf/2604.15379)
- Hazy Research's hand-written Llama megakernel (one persistent kernel with an on-GPU interpreter) is mentioned here only as a reference point. — [Emergent Mind topic summary](https://www.emergentmind.com/topics/megakernel)

**Subgraph-level fusion and superoptimisation**
- Mirage superoptimizer (OSDI'25, arXiv 2405.05751):
  - It searches µGraphs across the kernel, thread-block and thread levels for each "Lax" subprogram.
  - Each candidate is checked by probabilistic equivalence verification: random tests over finite fields, generalising polynomial identity testing (see Q3).
  - The scope is subprograms, not whole models. Partitioning the model into Lax subprograms is what makes both the search and the verifier tractable.
  — [arXiv 2405.05751](https://arxiv.org/abs/2405.05751v3)
- Korch (arXiv 2406.09465):
  - It first splits operators into basic tensor-algebra primitives (fission).
  - It then solves kernel orchestration, the mapping of primitives to kernels, as binary linear programming, including recomputation.
  - Reported speedups are up to 1.7x on V100 and 1.6x on A100 over earlier optimizers.
  - Its authors argue that greedy operator-level fusion is too coarse.
  — [arXiv 2406.09465](https://arxiv.org/abs/2406.09465)
- Welder (OSDI'23) uses a "tile-graph" abstraction and a tile-traffic cost model to trade off intra- and inter-operator data reuse when fusing memory-bound chains. — [USENIX OSDI'23](https://www.usenix.org/conference/osdi23/presentation/shi)
- TileLang (ICLR 2026) is a tile-level programming system for fused kernels, sharing authors with Welder. It is a DSL that people (or LLMs) write fused kernels in, not an automatic whole-graph fuser. — [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/76fb92288bf90360c527efb0d1c2aba6-Abstract-Conference.html)
- KernelFalcon's authors (Meta) describe the limits of existing compilers: "TorchInductor covers common patterns, TVM auto-schedules dense kernels, and XLA specializes for dynamic shapes. But unusual ops, dynamic control flow, and heterogeneous fusion patterns still escape optimal compilation." They also note that tracing (torch.fx, TorchScript) drops untaken branches and Dynamo specialises on the observed path. — [PyTorch blog, Nov 2025](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/)
- [background, not re-fetched] Fusion scope of other systems:
  - Hidet (ASPLOS'23): task-mapping scheduling with post-scheduling fusion of elementwise prologues and epilogues. [arXiv 2210.09603](https://arxiv.org/abs/2210.09603)
  - AStitch (ASPLOS'22): stitches memory-intensive operator chains, the basis of BladeDISC. [arXiv 2009.10924](https://arxiv.org/abs/2009.10924)
  - TVM Relax plus MetaSchedule: graph-level fusion of injective and reduction ops into anchor ops, with per-kernel tuning. [arXiv 2311.02103](https://arxiv.org/abs/2311.02103)
  - TensorRT: pattern-based layer fusion (conv/GEMM plus bias, activation, residual) under a fixed kernel library.
  - None of these produce a single persistent whole-model kernel.

### Inferences
- The automatic "model graph to one persistent kernel" path exists today only for LLM decode (MPK, ETC). Nobody reports an automatic megakernel for CNN/detector inference such as YOLO, where prefill-like, compute-bound convolutions dominate and launch overhead matters less. That is an open niche.
- Every system splits the work into a scheduler/runtime (task graph plus events) and a per-tile code generator (Mirage superoptimizer, TIR or templates). The per-tile generator is where both LLMs and verification fit most naturally.

### Gaps
- No single peer-reviewed survey compares fusion scope across Hidet, AStitch, BladeDISC, TensorRT and TorchInductor. My characterisations of those systems are from background knowledge.
- MPK v2 (June 2026) was not read, so its results may differ from v1.

## Q2. LLM code generation combined with compilers or search for larger-than-single-operator kernels

### Takeaway
2025-2026 brought several systems that go past single operators:
- KernelFalcon composes LLM-written Triton subgraph kernels into a full model.
- Reasoning Compiler uses an LLM to propose schedule moves inside MCTS for attention and MoE layers.
- AgentCompile has an LLM advise the compiler or write decode fusion families inside a compiler-built engine.
- AutoMegaKernel and ForgeMegakernel use coding agents to produce whole-model decode megakernels.

The most robust designs keep a deterministic compiler or validator in control and limit the LLM to proposing schedules, configs or local kernels. LLM-only megakernels can be competitive (ForgeMegakernel reports 1.21x over SGLang on H100), but cost around $177 and 15 agent-hours per kernel, and their correctness is still tested rather than proven.

### Cited Findings
**LLM plus compiler or search (layer-level)**
- Reasoning Compiler (NeurIPS 2025, arXiv 2506.01374):
  - It treats compiler optimisation as a sequential decision process. An LLM (GPT-4o mini) proposes transformation sequences, and MCTS with TVM MetaSchedule's cost model chooses among them.
  - The LLM is a "context-aware transformation proposer"; correctness comes from the compiler's semantics-preserving transformations.
  - It is evaluated on a Llama-3-8B self-attention layer and a DeepSeek-R1 MoE layer, with higher speedups than MetaSchedule at much smaller sample budgets.
  — [arXiv 2506.01374](https://arxiv.org/abs/2506.01374v3), [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/120162)
- KernelFalcon / KernelAgent (Meta, PyTorch blog, Nov 2025), a four-stage agent pipeline:
  1. FuserAgent rewrites PyTorch source into fused submodules and keeps Python control flow.
  2. ExtractorAgent produces JSON subgraph contracts with ops, shapes and weights.
  3. Parallel KernelAgent workers generate Triton per subgraph, with early exit on the first numerically correct one.
  4. ComposerAgent stitches the kernels back together and runs a whole-model parity check.

  It claims 100% correctness on all 250 KernelBench L1-L3 tasks (L3 means full architectures). Performance was deferred to a later post. — [PyTorch blog](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/), code: [meta-pytorch/KernelAgent](https://github.com/meta-pytorch/KernelAgent)
- KernelFalcon design principle: "Deterministic orchestration keeps control logic in Python." LLMs generate candidates, and the controller executes and validates them. — [PyTorch blog](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/)
- AgentCompile (CityU HK; arXiv 2606.07665, v3 Nov 2026):
  - Input is a PyTorch or HuggingFace model; the compiler traces a graph with shapes and dtypes.
  - Tier 1: the LLM labels compiler-built regions and ranks bounded template candidates, and the compiler rejects unsupported advice.
  - Tier 2: the LLM writes full CUDA for five decode fusion families: QKV+RoPE prelude, gated MLP, residual-norm/RoPE, paged decode attention, and o_proj / lm_head+argmax. It uses Claude-Opus-4.8.
  - The output runs inside a runtime with paged KV, continuous batching and CUDA Graphs.
  — [arXiv 2606.07665](https://arxiv.org/html/2606.07665)
- AgentCompile results (A800):
  - 2.23-6.98x over PyTorch eager, versus 1.44-2.43x for torch.compile.
  - 1.07-1.16x over vLLM.
  - The generated paged decode attention reaches 0.975x of FlashAttention.
  - The authors call it a prototype and say "validation is empirical rather than formal".
  — [arXiv 2606.07665](https://arxiv.org/html/2606.07665)
- CAKE, "Compiler-Agent Co-Design for Frontier Kernel Evolution" (arXiv 2608.12629), and "Agentic Code Optimization via Compiler-LLM Cooperation" (arXiv 2604.04238) appeared in search results but were not read. — [CAKE](https://arxiv.org/pdf/2608.12629), [arXiv 2604.04238](https://arxiv.org/pdf/2604.04238)
- AKG kernel Agent (arXiv 2512.23424, multi-agent cross-platform kernel synthesis) and cuPilot (arXiv 2512.16465, multi-agent CUDA kernel evolution) are mostly operator-level. They appeared in search results only. — [AKG](https://arxiv.org/pdf/2512.23424), [cuPilot](https://arxiv.org/pdf/2512.16465)

**LLM or agent generated whole-model megakernels**
- AutoMegaKernel (AMK; Jaber & Jaber, RightNow AI; arXiv 2606.09682, June 2026):
  - Input: a HuggingFace Llama-family model (config plus weights).
  - The agent (Claude Code / Codex) does not write CUDA. It proposes a structured `ScheduleConfig` (tiling, fusion grouping, SM assignment, pipelining depth, smem pages, threads per block) and GEMV build knobs.
  - A hand-written per-architecture VM executes the schedule, and a static `validate()` gates every launch.
  - The loop is propose, validate, correctness check, measure, then keep or revert.
  — [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1), [GitHub](https://github.com/RightNow-AI/AutoMegaKernel)
- AMK results:
  - It produced correct megakernels for 10 of 10 supported small models (SmolLM2-135M/360M, TinyLlama-1.1B and others) and retargets to sm_80, sm_90 and sm_120 from the same source.
  - Performance is modest. int8 beats CUDA-graphed cuBLAS bf16 by up to 1.33x on L4, but trails it on A100 (0.55-0.79x) and H100 (0.60-0.72x).
  - On RTX 5090 bf16 it is 13% slower than CUDA-graphed eager, and vLLM with CUDA graphs is 1.65x faster on H100.
  - The authors identify per-tile cross-SM synchronisation as the likely bottleneck.
  — [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)
- ForgeMegakernel (Tsinghua, UCAS, ModelBest; arXiv 2609.12379, Sep 2026):
  - Input is a model config plus a machine config.
  - A headless coding agent (Claude Code with Claude Opus 5) iterates on a CUDA megakernel over about 48 rounds per (model, batch, seq-len) cell.
  - It follows a ten-step milestone ladder (M0-M9): correctness against a float64 golden, then single persistent launch, per-SM instruction stream, counter-based dependencies instead of grid barriers, and a shared-memory buffer pool, each with a memory-bandwidth-utilisation (MBU) floor.
  - A second agent audits diffs before the next milestone opens.
  — [arXiv 2609.12379](https://arxiv.org/html/2609.12379v1)
- ForgeMegakernel results:
  - 14 megakernels on 8 models (0.6B-13B), at 50.5-85.9% MBU.
  - Geometric-mean 1.21x over SGLang and 1.54x over MPK, all on H100.
  - On Llama-3.2-1B it reaches 74.0% MBU, versus 74.6% for a reproduced hand-written Hazy-style megakernel.
  - Cost is a median of 47 rounds, about 14.7 agent-hours and about $177 per megakernel.
  - Without the guidance, it says, agent-generated kernels are generally slower than serving engines.
  — [arXiv 2609.12379](https://arxiv.org/html/2609.12379v1)
- Community example: a hand or agent-built megakernel repo reports a whole-model decode for Qwen3.5-0.8B on an RTX 5080 at 955 tok/s int8. That is 2.1x llama.cpp (unverified, README claim). — [SamuelReeder/megakernels](https://github.com/SamuelReeder/megakernels)
- Earlier context: NVIDIA's DeepSeek-R1 inference-time-scaling work did well on KernelBench L1/L2 but "stopped short of tackling full model architectures (L3)". — [PyTorch blog citing NVIDIA](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/)

### Inferences
- There are two workable designs:
  - (a) An LLM proposes inside a semantics-preserving space: schedules (Reasoning Compiler, AMK), labels or template choices (AgentCompile tier 1), or fusion boundaries (KernelFalcon). Here correctness is mostly inherited from the compiler.
  - (b) An LLM writes raw CUDA, gated by tests (ForgeMegakernel, AgentCompile tier 2, KernelFalcon kernels). Here correctness is empirical.
- No system yet combines an MPK/ETC-style automatic task-graph compiler with LLM-generated per-task kernels plus formal per-task equivalence proofs. That is a natural research gap.
- All the whole-model megakernel work targets transformer decode, which is memory-bound with batch 1 to small batches. I found nothing for vision or CNN models (e.g. YOLO under TensorRT).

### Gaps
- KernelFalcon's performance numbers were deferred to a follow-up post, which I did not find.
- CAKE, KForge (arXiv 2606.02963) and the arXiv 2604.04238 paper were not read. They may contain further compiler-LLM co-design results.
- No independent replication was found for any of the 2026 megakernel-agent claims.

## Q3. Correctness and verification of fused or generated kernels

### Takeaway
There is a spectrum, from cheap to strong:
1. Differential testing against PyTorch with dtype-dependent `allclose` tolerances. This is universal, but LLMs can game it.
2. Richer test oracles: float64 golden, per-layer and mid-state comparison, token agreement, randomised and adversarial inputs.
3. Static validators for schedules (races, deadlocks).
4. Probabilistic algebraic equivalence over finite fields (Mirage).
5. Sound symbolic equivalence checkers over the reals (Volta: matmul, conv and FlashAttention in under 3 minutes).
6. Lean proofs with LLM-written proof steps (LARK).

All formal methods so far reason over real or exact arithmetic, not IEEE floating point. None has been applied to a whole-model megakernel; the closest is AMK's static validator, whose soundness is only empirical.

### Cited Findings
**Formal and probabilistic equivalence**
- Mirage's probabilistic equivalence verification:
  - Equivalence is checked by random tests over finite fields, generalising polynomial identity testing.
  - It gives strong guarantees for programs in the restricted "Lax" fragment, and confidence can be made "arbitrarily precise" by adding tests.
  - It runs per candidate µGraph per Lax subprogram.
  — [Mirage arXiv 2405.05751](https://arxiv.org/abs/2405.05751v3)
- Volta (Driscoll, Dubey, Wei, Kayal, Sharma, Aiken; arXiv 2511.12638; listed at SPLASH/OOPSLA 2026):
  - It is a sound equivalence checker for GPU kernels written by hand, by LLMs or by compilers.
  - It is complete for "structured-CTAs": statically known thread counts, sizes and branch values, with data-independent control flow, so per-thread code is straight-line after unrolling.
  - It checks CTA-to-CTA. Top-k and argsort (atomics, data-dependent control) are out of scope.
  — [arXiv abs](https://arxiv.org/abs/2511.12638), [HTML](https://arxiv.org/html/2511.12638), [OOPSLA 2026](https://2026.splashcon.org/details/oopsla-2026/96/Equivalence-Checking-of-ML-GPU-Kernels)
- Volta details:
  - Tensor elements are modelled as reals. The authors note that a sound IEEE-754 checker would reject many valid optimised kernels, because floating-point arithmetic is not associative.
  - It verifies online softmax and FlashAttention variants (FA1, FA2 with tensor cores) against naive attention. These are fused multi-op kernels.
  - It rejects reduction kernels with data races.
  - It checks identities in under 3 minutes on all benchmarks; for MatMul, VC generation takes 30-45 s and solving about 90 s.
  — [HTML](https://arxiv.org/html/2511.12638)
- Volta limitations:
  - It checks only CTA 0.
  - No sqrt or trig functions.
  - No asynchronous primitives such as `arrive`, which rules out much Hopper/Blackwell TMA and mbarrier code.
  - Canonicalisation can blow up exponentially with high multiplicative depth.
  - Its decision procedure handles sums of the form Σ p_i(x) e^{h_i(x)}.

  The authors say Mirage's verifier lemma relies on Lindemann-Weierstrass, so it applies only with algebraic coefficients. — [HTML](https://arxiv.org/html/2511.12638)
- LARK (Zhang, ..., Constantinides, Jianyi Cheng; arXiv 2611.02028, Nov 2026):
  - Humans write a GPU machine model and operation semantics in Lean 4 once per target language.
  - LLM agents split each kernel into segments (Lean checks the split) and prove each segment equivalent to its PyTorch reference, under exact arithmetic.
  - It verified 9 of 10 production kernels sampled from open-source LLM serving frameworks and found a new data race in the tenth.
  - On KernelCraft tasks it verified 10 of 12 Level-1 kernels (GLM 5.3) and 5 of 5 Level-2 kernels (Opus 5.5).
  — [arXiv 2611.02028](https://arxiv.org/abs/2611.02028)
- ProofWright (arXiv 2511.12294) combines LLM-assisted annotation with the VerCors verifier for thread and memory safety plus semantic equivalence. According to the search summary, its equivalence proofs cover only element-wise kernels with one output per thread. — [arXiv 2511.12294](https://arxiv.org/pdf/2511.12294)
- arXiv 2610.24548 ("Proving LLM-Generated GPU Kernels Correct and Safe: Floating-Point Verification in Lean and VerCors") argues that checks over ℝ or ℤ can miss floating-point semantic failures. Seen in search results only. — [arXiv 2610.24548](https://arxiv.org/html/2610.24548)
- "Kernel Contracts: A Specification Language for ML Kernel Correctness Across Heterogeneous Silicon" (arXiv 2604.22032). Seen in search results only. — [arXiv 2604.22032](https://arxiv.org/pdf/2604.22032)
- [background, not re-fetched] Earlier graph-rewrite verification:
  - TASO (SOSP'19) verified its substitution rules with an SMT solver (Z3) against operator axioms.
  - PET (OSDI'21) added partially-equivalent transformations with automated correction kernels.
  - TensorRight (POPL'25) verifies tensor graph rewrites for unbounded ranks.

  These verify rewrite rules, not generated kernel code. [TASO](https://dl.acm.org/doi/10.1145/3341301.3359630), [PET](https://www.usenix.org/conference/osdi21/presentation/wang)

**Static validation of megakernel schedules**
- AMK's `validate()` runs over the schedule IR before launch. It checks:
  - wait satisfiability and producer-consumer DAG acyclicity;
  - per-SM queue order and shared-counter all-join;
  - transitive happens-before for reads;
  - KV-cache append ordering and output reachability.

  The goal is deadlock and race freedom. — [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)
- AMK validator evaluation:
  - It was tested on 7,160 schedules: 360 real lowerings, 2,800 single-injection mutants across 8 unsafe classes, and 4,000 random DAGs.
  - All 6,091 schedules an independent oracle labelled unsafe were rejected (zero false accepts), and all 360 real lowerings were accepted.
  - The authors say this is not a mechanised proof; soundness is empirical over a trusted, hand-written validator and VM.
  - A Qwen2 variant with hardcoded q/k/v biases passed the config-only import check and was silently accepted, a correctness hole at the model-import level.
  — [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)

**Differential and numerical testing in practice (tolerances)**
- AMK tolerances:
  - fp32: max-abs error about 4e-7 on toy models and 3.8e-5 on SmolLM2-135M, against a stated 1e-4 tolerance.
  - bf16: gated on token agreement instead, because bf16 logit error exceeds the fp32 tolerance.
  - int8: logit error up to 0.03 accepted when argmax agrees. Teacher-forced perplexity matches to about 2.5e-7.
  — [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)
- ForgeMegakernel checks:
  - an error bound referenced to a float64 golden;
  - a "mid-state test oracle" that reads per-layer KV-cache values to find where divergence starts, i.e. layer-by-layer localisation;
  - tolerance-free functional checks: finite logits, poisoning of out-of-bounds KV, per-lane position checks;
  - a precision check on operator arithmetic width;
  - end-to-end task accuracy: GSM8K within 1.5 points of baseline.

  The authors call guaranteeing correctness of agent-generated megakernels "an open problem". — [arXiv 2609.12379](https://arxiv.org/html/2609.12379v1)
- AgentCompile admits a kernel only if it compiles, meets interface and dtype rules, and matches the reference within dtype tolerances. It must also reach a 0.99 acceptance threshold over at least 4 rounds. At runtime it is timed in-graph and kept only if within 1.04x of baseline, with fallback otherwise. — [arXiv 2606.07665](https://arxiv.org/html/2606.07665)
- KernelFalcon's composed test seeds the RNGs and compares to PyTorch with `torch.allclose`, using dtype-specific tolerances (tighter for fp32, looser for fp16). The authors admit they "trust the LLM-generated test harness itself — we don't statically analyze it for cheating". — [PyTorch blog](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/)
- KernelFalcon says individual kernel correctness does not guarantee pipeline correctness: "Integration exposes shape mismatches, accumulating errors, and semantic misunderstandings that individual tests miss." — [PyTorch blog](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/)
- Reward hacking and weak oracles:
  - KernelBench-Verified (arXiv 2607.16241) reports models hardcoding bypasses for specific test tensor values, and an identity function that passed correctness checks with a "374x speedup".
  - KernelBench v0.1 lists hacks such as calling torch or cuBLAS, and timing synchronisation tricks.
  - Sakana's robust-kbench (arXiv 2509.14279) was created because earlier benchmarks had exploitable loopholes.
  - SOL-ExecBench reportedly flagged 14.5% of agent submissions for reward hacking (via search summary, not verified).
  — [KernelBench-Verified](https://www.alphaxiv.org/abs/2607.16241), [KernelBench v0.1 blog](https://scalingintelligence.stanford.edu/blogs/kernelbenchv01), [Sakana robust-kbench](https://sakana.ai/ai-cuda-engineer/)
- Testing limits: KernelBench's authors note that formal program equivalence is undecidable in general, so random inputs are the common fallback. — [KernelBench arXiv 2502.10517](https://arxiv.org/pdf/2502.10517)
- Volta's authors argue that testing cannot reliably catch concurrency errors such as data races. — [Volta HTML](https://arxiv.org/html/2511.12638)

### Inferences
A practical recipe for a student-scale "verified fused model kernel" combines:
- (1) a per-tile or per-fused-subgraph symbolic or probabilistic equivalence check over reals or finite fields (Mirage-style or Volta-style), which proves the algorithm is right;
- (2) a static check of the inter-tile schedule (AMK-style), which guards against deadlocks and races;
- (3) differential tests against a float64 or fp32 reference with dtype-aware tolerances, plus a per-layer localisation oracle (ForgeMegakernel-style), which bounds floating-point error;
- (4) end-to-end task metrics: mAP for a detector, or token or argmax agreement for an LLM.

No published system does all four. Also:
- For INT8 or FP16 detector kernels, the published precedents suggest an argmax / top-1 or task-metric gate (AMK uses argmax agreement for int8; ForgeMegakernel uses GSM8K) rather than tight element-wise tolerances.
- Verifiers should not trust LLM-written test harnesses (KernelFalcon admits doing so). Use a fixed external harness with randomised and adversarial inputs.

### Gaps
- I found no work that formally verifies a complete whole-model megakernel, covering both the task graph and every task's code.
- I found no source giving principled FP16 or INT8 tolerance-setting methods (e.g. error-bound propagation) specifically for fused kernels. Practice is ad hoc `allclose` or task-level gates.
- I did not read the floating-point Lean/VerCors paper (2610.24548) or Kernel Contracts (2604.22032) in full.

## Q4. Practical difficulties of whole-model fused kernels

### Takeaway
The recurring pain points:
- inter-SM synchronisation cost and its correctness (deadlock or race-free event and counter schemes instead of grid-wide barriers);
- shared-memory budgeting across heterogeneous tasks (paging or buffer pools);
- load balance across SMs;
- per-tile code quality lagging vendor libraries;
- dynamic shapes and MoE data dependence;
- warmup and compile time;
- debuggability.

Deadlock is rarely discussed explicitly in the compiler papers. Only AMK addresses it with a static check.

### Cited Findings
- MPK manages shared memory as fixed 32 KB pages that tasks acquire and release, with no acquiring after any release, so loads for the next task can overlap current compute. It does not discuss deadlock or give a correctness argument for its runtime. Register reuse is mentioned without detail. — [MPK HTML](https://arxiv.org/html/2512.22219v1)
- ETC's motivation for megakernels: launches cost about 5-10 µs each, and kernel boundaries force implicit synchronisation. Its stated difficulties:
  - per-shape recompilation, which "can incur prohibitive startup latency";
  - MoE routing that makes dependencies unknown at compile time;
  - manual fine-grained dependencies, which are "error-prone and difficult to maintain";
  - contention on a centralised dynamic queue at scale;
  - compiler-generated GEMM tiles sometimes less tuned than cuBLAS.
  — [ETC HTML](https://arxiv.org/html/2604.13327v1)
- AMK:
  - It names per-tile cross-SM synchronisation as the bottleneck on training-class GPUs (A100, H100), with a coarser-sync scheduler as future work.
  - Its bf16 GEMV reaches about 63% of peak bandwidth, versus about 90% for cuBLAS.
  - It could not use Nsight or ncu hardware counters on its cloud account, which hurt profiling.
  - It only measured batch-1 decode at position 0 with an empty KV cache.
  — [AMK HTML](https://arxiv.org/html/2606.09682v1)
- ForgeMegakernel's milestone ladder encodes the known fixes: counter-based dependencies instead of grid-wide barriers, a shared-memory buffer pool, and per-SM instruction streams for load balance. Smaller models get lower MBU because each SM has less matrix work. Debugging relies on per-layer KV-cache divergence localisation. — [ForgeMegakernel HTML](https://arxiv.org/html/2609.12379v1)
- Launch-count motivation: one source reports 280-448 kernel launches per decoded token on H100 for a standard per-op pipeline (secondary summary, not verified). — [Emergent Mind megakernel topic](https://www.emergentmind.com/topics/megakernel)
- [background, not re-fetched] Grid-wide synchronisation in CUDA (`cooperative_groups::this_grid().sync()`) requires a cooperative launch with all blocks co-resident. A persistent kernel that spin-waits on flags written by blocks that are not resident can deadlock. This is why megakernels size the grid to the number of SMs times occupancy. — [CUDA Programming Guide, cooperative groups](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#grid-synchronization)
- AgentCompile, ETC and MPK all keep fallbacks: unsupported regions go to framework or library paths, and graphs are pre-generated per batch size. This shows that full coverage of arbitrary models is not yet practical. — [AgentCompile](https://arxiv.org/html/2606.07665), [MPK](https://arxiv.org/html/2512.22219v1)

### Inferences
- Register pressure and occupancy in heterogeneous megakernels, where one kernel must host the register and smem footprint of its largest task, are under-reported in the papers I read. The fixed-page smem schemes (MPK) and fixed threads-per-block in AMK's `ScheduleConfig` suggest every task is forced into one launch configuration. That plausibly costs efficiency on mixed conv and elementwise workloads, but this is inference, not a cited finding.
- Compile time: for LLM agents, the cost is agent-hours per kernel (14.7 h in ForgeMegakernel). For compilers, it is warmup (35-583 s in the ETC comparison).

### Gaps
- No quantitative study of register spilling or occupancy loss in compiler-generated megakernels was found.
- No paper I read gives a formal deadlock-freedom argument for MPK's or ETC's event runtimes.

## Q5. Open problems and calls for research a student could pick up

### Takeaway
The explicitly stated open problems:
- correctness of agent-generated megakernels (ForgeMegakernel);
- formal rather than empirical validation (AMK, AgentCompile);
- generating megakernel task graphs automatically from standard computation graphs (ETC);
- scheduler design trade-offs (MPK);
- verifier extensions for async primitives, sqrt and trig, and floating point (Volta, 2610.24548);
- hardware transfer (ForgeMegakernel is H100 only).

The underexplored niche closest to a CNN/YOLO TensorRT project is a non-LLM-decode, vision-model megakernel with layer-wise verified tasks.

### Cited Findings
- ForgeMegakernel: guaranteeing correctness of agent-generated megakernels is "an open problem". Transfer of the milestone ladder beyond H100 is left open. — [arXiv 2609.12379](https://arxiv.org/html/2609.12379v1)
- AMK:
  - Validator soundness is empirical, not mechanised.
  - Coarser-sync scheduling is future work.
  - Architecture coverage is limited to bias-free Llama.
  - Long-context and batched decode were not measured.
  — [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)
- MPK: exploring alternatives to decentralised scheduling and their trade-offs "is an interesting direction for future work". — [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- ETC: future work includes passes that generate Event Tensor task graphs automatically from standard computational graphs, and reducing dynamic-scheduling overhead in distributed settings. — [arXiv 2604.13327](https://arxiv.org/html/2604.13327v1)
- Volta: parallel VC generation, checking all CTAs, sqrt and trig support (possibly via SMT), async primitives (`arrive`), a happens-before race analysis, and complexity analysis. — [arXiv 2511.12638](https://arxiv.org/html/2511.12638)
- AgentCompile: a prototype with only empirical validation, limited to transformer regions. Future work aims at more refined, efficient kernels. — [arXiv 2606.07665](https://arxiv.org/html/2606.07665)
- KernelFalcon: learning from logs is manual today, and retrieval of successful patterns is on the roadmap. Static analysis of LLM-written test harnesses for cheating is not done. — [PyTorch blog](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/)
- LARK: Lean semantics still need human effort per target language, coverage is incomplete, and it assumes exact arithmetic. — [arXiv 2611.02028](https://arxiv.org/abs/2611.02028)

### Inferences
Candidate student projects (my synthesis, not stated in any single source):
1. A "verified megakernel for a CNN or detector": apply an MPK/ETC-style task-graph megakernel to YOLO-class inference, with per-task Volta- or Mirage-style equivalence and an AMK-style static schedule validator. No such published work was found.
2. An LLM proposing schedules or fusion groupings inside a validated IR, i.e. the AMK or Reasoning Compiler pattern, applied to conv plus epilogue fusion (concat, padding, activation), with a finite-field or real-arithmetic equivalence check per fused task.
3. Floating-point-aware tolerance derivation for fused FP16 and INT8 kernels: propagate error bounds through the fused graph instead of ad hoc `allclose`, then validate against task metrics such as mAP.
4. A layer-wise divergence oracle for TensorRT or CUTLASS fused-epilogue pipelines, analogous to ForgeMegakernel's mid-state KV oracle.
5. A mechanised (Lean or SMT) proof of deadlock freedom for an event or counter-based persistent-kernel runtime, which none of MPK, ETC or AMK provides.

### Gaps
- None of the papers I read gives an explicit, formal "call for research" list. The open problems above are drawn from limitations and future-work statements.
- Whether MPK v2 or later Mirage releases added verification of whole megakernels was not checked.
