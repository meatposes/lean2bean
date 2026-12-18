# Sources

Every source consumed by this project. Access dates in UTC. All fetched/accessed 2026-12-15.

## Seed (user-provided)
| Source | Access date | Notes |
|--------|-------------|-------|
| https://dev.to/shrsv/lean-for-developers-turn-program-requirements-into-theorems-1npg | 2026-12-15 | Lean theorem workflow: requirement → mathematical contract → machine-checked theorem. Hoare triple {P} C {Q}; state invariants; start with one invariant; proofs in CI. Boundaries matter: Lean Nat ≠ machine ints; a verified implementation can satisfy an incorrect spec perfectly; human judgment decides spec correctness. |
| https://aws.amazon.com/blogs/opensource/lean-into-verified-software-development/ | 2026-12-15 | Cedar verification-guided development: executable Lean model per core component + machine-checked proofs + differential random testing of model vs production Rust code; no release until model/proofs/tests are current. Termination checker forces well-founded recursive defs (workaround: custom data types with separate theorems). Totals: 1,673 model LOC + 5,714 proof LOC vs 24,915 production Rust LOC; model ≈ 1/10 of impl LOC. Lean ~5µs per differential input. |

## Lean on existing codebases
| Source | Access date | Notes |
|--------|-------------|-------|
| https://arxiv.org/html/2407.01688v1 | 2026-12-15 | "How We Built Cedar" (FSE'24 Industry): full VGD detail — 7 proven properties, Table 1 LOC split (prod 15,693 + tests 20,458 + other 31,391), 21 bugs via DRT/PBT, Appendix A anti-trophies, daily ECS fuzz config (4 vCPU/8 GB/6 h). |
| https://github.com/cedar-policy/cedar-spec | 2026-12-15 | Cedar repo structure: cedar-lean (formalization+proofs), cedar-drt (cargo-fuzz DRT/PBT), cedar-policy-generators; build/run instructions. |
| https://lean-lang.org/use-cases/aeneas/ | 2026-12-15 | Aeneas: Rust→Lean functional translation (Charon/LLBC); borrow-checker-as-semantic-input; verify-code-as-is; Microsoft SymCrypt application. |
| https://arxiv.org/html/2605.30106v1 | 2026-12-15 | Rust-to-Lean + AI provers experience report (Runtime Verification, May 2026): Charon/Aeneas/Hax + ArkLib/CompPoly + Aristotle/Aleph on Plonky3/RISC Zero; Aleph closed 2 sorry bounds theorems; AI-prover capability taxonomy; toolchain drift + extraction gaps documented. |
| https://www.amazon.science/blog/custom-policy-checks-help-democratize-automated-reasoning | 2026-12-15 | Zelkova SMT-based IAM policy analysis (CheckNoNewAccess/CheckAccessNotGranted); automated reasoning as a service pattern (SMT, not Lean — Amazon's production reasoning-at-scale datapoint). |
| https://www.anthropic.com/research/formal-verification | 2026-12-15 | Anthropic/Theorem: fuzz-test→spec→Rocq proofs at RISC-V binary level: 239 entry points/123 OSS-Fuzz libs/~180M proof LOC/~600k typical; seL4 2 vs 20 person-years; proof reuse saves 17% tokens; limitations (spec-vs-reality, trusted components). |
| https://arxiv.org/abs/2612.05654 | 2026-12-15 | TensorLean (Dec 2026): Lean 4 verification of production GPU kernels (FlashAttention-2/3/4, DeepGEMM, Liger PTX); happens-before graph, data-race-freedom + termination first, functional correctness over reals via SMT, round-off bounds; 1,180/2,078 proven, 66 new bugs. |
| https://arxiv.org/pdf/2611.04447v1 | 2026-12-15 | "Formalizing PTX in Lean" (SF Tensor): conservative Lean 4 PTX memory model (acquire-release, WGMMA, TMA/mbarriers, shuffles, multi-kernel); WGMMA GEMM/FlashAttention/MoE proofs; 34,034 proof LOC / 454 instructions (~75/instr); floats as exact reals (semantic-only correctness). |
| https://arxiv.org/abs/2405.14333 | 2026-12-15 | DeepSeek-Prover: 7B model fine-tuned on 8M synthetic Lean 4 statements+proofs; 46.3%/52% miniF2F; 5/148 FIMO — open-weight AI prover datapoint. |
| https://arxiv.org/abs/2306.15626 | 2026-12-15 | LeanDojo (NeurIPS'23): open toolkits/data/benchmark (98,734 Mathlib theorems); ReProver retrieval-augmented prover; premise selection as bottleneck. |
| https://github.com/mit-plv/bedrock2 | 2026-12-15 | bedrock2 (Coq, MIT): verified C-like language + RISC-V compiler + Kami processor end-to-end theorem; establish/preserve/use invariant pattern; deliberate non-features (no recursion/function pointers) for stack-space proofs. |

### Flagged, not fetched (snippet-level only; no load-bearing claims)
| Source | Access date | Notes |
|--------|-------------|-------|
| ACM 10.1145/3785652 "Lessons from Formally Verified Deployed Software Systems" | 2026-12-15 | Snippet only: seL4 verification cost ≈ $362/LOC. Not used for load-bearing claims. |
| CertiKOS OSDI'16 (usenix.org) | 2026-12-15 | Snippet only: compositional verified concurrent OS kernels; abstraction-layer methodology. No numbers used. |
| https://cakeml.org | 2026-12-15 | Fetch failed (SSL). Only snippet datum: RealCake proof scripts ≈8.5k LOC. Not used for load-bearing claims. |

## GPU performance models
| Source | Access date | Notes |
|--------|-------------|-------|
| https://users.cs.duke.edu/~lkw34/papers/roofline-cacm2008.pdf | 2026-12-15 | Original Roofline (Williams/Waterman/Patterson, CACM 2009): min(peak, BW×OI) bound, ridge point, ceilings, runtime-oriented variant. |
| https://faculty.cc.gatech.edu/~hyesoon/hong_isca09.pdf | 2026-12-15 | Hong & Kim (ISCA 2009): MWP/CWP analytical model; occupancy-insufficient demonstration (SVM 24× at equal occupancy); 5.4%/13.3% model error. |
| https://johnwickerson.github.io/papers/gpuverify_toplas.pdf | 2026-12-15 | GPUVerify (Betts et al., TOPLAS 2014): SDV semantics, two-thread reduction + soundness proof, 162 kernels, 69% auto-verify, Isabelle mechanization. |
| https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-143.pdf | 2026-12-15 | Volkov, "Understanding Latency Hiding on GPUs" (UCB PhD thesis 2016): prior models off ≤1.7×; throughput- vs latency-bound modes; Little's-law subtleties; evaluation of five prior models. (Abstract + TOC; PDF extraction capped.) |
| https://arxiv.org/html/2511.12294v1 | 2026-12-15 | ProofWright: agentic VerCors+Rocq verification of LLM CUDA; 74% safety / 14% semantic equivalence on KernelBench L1; 17% SMT instability quantified. |
| https://research.cs.wisc.edu/multifacet/papers/ieeecomputer08_amdahl_multicore.pdf | 2026-12-15 | Hill & Marty, "Amdahl's Law in the Multicore Era" (IEEE Computer 2008): Amdahl/Gustafson statements + BCE resource-cap corollary (symmetric/asymmetric/dynamic). |
| https://arxiv.org/pdf/2009.05257 | 2026-12-15 | Hierarchical Roofline for deep learning (Yang et al., NERSC): ERT empirical ceilings, full memory hierarchy, Tensor Cores; V100 naive-FP16 trap (15.4 vs 29.2 TFLOP/s tuned). |
| https://escholarship.org/content/qt0cg446n2/qt0cg446n2_noSplash_4b776998d90a6d8039c70e3f900258d9.pdf | 2026-12-15 | Instruction Roofline (Ding/Awan/Williams, LBNL): instruction/transaction roofs, 489.6 GIPS V100 ceiling, predication/bank-conflict visibility; Intel Advisor IntOP roofline description. |
| https://link.springer.com/chapter/10.1007/978-3-030-71500-7_2 | 2026-12-15 | Certified Abstract Cost Analysis (FASE 2021): QAE + cost invariants; deductive certification of abstract cost bounds; cites resource-bound/cost-equation/amortized-RA toolbox. |
| https://arxiv.org/pdf/2304.04276 | 2026-12-15 | Fridman et al.: OpenMP offloading portability/scalability — wrong paper for the intended Intel PVC roofline ask; kept only as PVC-vs-A100 context. |
| https://www.computer.org/csdl/proceedings-article/hipcw/2025/453800a241/2fmcmHp1cBO | 2026-12-15 | Gehlaut & Hegde (HiPCW 2025): applies Volkov's model to predict optimal occupancy on Turing/Hopper/Ampere. (Abstract.) |
| https://modal.com/gpu-glossary/perf/littles-law | 2026-12-15 | Modal GPU Glossary: Little's law (concurrency = latency × throughput); 400-in-flight example; quotes Volkov §4.3 (30 vs 24 warps). Secondary source quoting primary. |
| https://arxiv.org/abs/2509.00300 | 2026-12-15 | ShadowScope: side-channel golden-model validation of GPU kernel execution — evidence that hardware behavior checking is empirical, not proven. (Abstract.) |
| https://link.springer.com/chapter/10.1007/978-3-031-43943-8_3 | 2026-12-15 | Masola et al. (JSSPP 2023): memory-aware latency model for concurrent kernels on partitionable GPUs; memory interference between co-running kernels. (Abstract + refs.) |
| https://arxiv.org/abs/2604.10187 | 2026-12-15 | WaveTune: wave-aware bilinear latency model for GEMM auto-tuning; wave quantization handled analytically (up to 1.83× speedup). (Abstract.) |
| https://www.sciencedirect.com/science/article/abs/pii/S0743731583710877 | 2026-12-15 | "Scalable Problems and Memory-Bounded Speedup" (JPDC 1983): fixed-size (=Amdahl)/fixed-time (=Gustafson)/memory-bounded speedup; memory-bounded contains both as special cases. (Abstract.) |
| https://www.sciencedirect.com/science/article/pii/S0743731517301247 | 2026-12-15 | Konstantinidis & Cotronis (JPDC 2017): quantitative black-box GPU roofline; microbenchmark peaks, overhead-adjusted, quadrant visualization. (Abstract + highlights.) |
| https://arxiv.org/abs/2609.12923 | 2026-12-15 | Siavashi et al. (2026): GPU utilization dissection for LLM inference on Hopper; occupancy-denominator confound (~5×), fragment fill, wave quantization. (Abstract.) |
| https://xnvme.io/aisio/experiments/pcie_saturation.html | 2026-12-15 | xNVMe PCIe saturation measurements: Gen5 x16 64 GB/s line rate, 53.3 GB/s practical H2D ceiling (~83%), 1.28× framing overhead, IOPS- vs bandwidth-bound regimes. |

Flagged, not fetched directly: Kojima & Igarashi TOCL, Lustig et al. PTX memory-model papers, Volta, Faial, Coq scheduling-rewrite paper — one PDF fetch rate-limited; characterized via the fetched citing papers above (arXiv 2611.04447, 2612.05654), snippet-level where noted.

## Intel Arc / SYCL / XMX
| Source | Access date | Notes |
|--------|-------------|-------|
| https://cdrdv2-public.intel.com/758302/introduction-to-the-xe-hpg-architecture-white-paper.pdf | 2026-12-15 | Intel Xe-HPG white paper: XVE/XMX counts (512/512 at full config), per-clock throughput table, 560 GB/s GDDR6, 16 MB L2, PCIe Gen4 x16 32 GB/s, 137.6/275.2 TOPs XMX peaks. |
| https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md | 2026-12-15 | llama.cpp SYCL backend doc: env-var knob catalog (XMX gather shapes, dynamic precision, ESIMD, graphs), +21–87% MUL_MAT Q4_0 history, known issues (>4 GiB allocs, SYCL_CACHE_PERSISTENT, AOT). |
| https://github.com/ggml-org/llama.cpp/discussions/23313 | 2026-12-15 | Community perf tables: B580/A770/B70 pp512/tg128 numbers; ~300 GB/s effective vs 420 peak on B580; IQ-quant under-saturation (<200 GB/s); Xe driver > i915; FP16 vs FP32 build tradeoffs. |
| https://man.archlinux.org/man/extra/intel-gpu-tools/intel_gpu_top.1.en | 2026-12-15 | intel_gpu_top man page: PMU/i915 scope, JSON/CSV output, engine filtering, perf_event_paranoid, and the "Xe driver not supported — use gputop" limitation. |
| https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/programming-intel-xmx-using-sycl-joint-matrix.html | 2026-12-15 | Intel oneAPI GPU Optimization Guide (2025.0): joint_matrix XMX programming, matrix_combinations query (DG2 8x8x32 / PVC shapes), GEMM blocking guidance (256x256x32 blocks, 64x32x32 per sub-group), -ze-opt-large-register-file. |
| https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2023-0/gpu-analysis-with-vtunetm-profiler.html | 2026-12-15 | VTune GPU Offload + GPU Compute/Media Hotspots: GPU-bound vs CPU-bound workflow, EU Array Stalled/Idle, GPU L3 Bandwidth Bound %, FPU Utilization metrics. |
| https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-1/advisor-roofline-analysis.html | 2026-12-15 | Intel Advisor GPU Roofline (2024.1 edition): per-kernel arithmetic-intensity vs per-level roofs (GTI/L2/SLM/register), cache-line utilization, memory-path bottleneck methodology. Related: https://www.intel.com/content/www/us/en/docs/advisor/user-guide/2024-2/analyze-gpu-roofline.html fetched too but returned only navigation/TOC — no substantive content (kept for provenance). |
| https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/considerations-for-selecting-work-group-size.html | 2026-12-15 | Work-group size selection guidance (occupancy vs SLM vs registers) + OpenMP offload OMP_THREAD_LIMIT/OMP_NUM_TEAMS tuning example. |
| https://dev-discuss.pytorch.org/t/intel-gpu-cpu-enabling-status-and-feature-plan-2026-h1-update/3320 | 2026-12-15 | PyTorch 2026 H1 Intel GPU/XPU status: quant stack (FP8/INT4 WOQ), SYCL-TLA, XPUGraphTree, Triton FlexAttention/vLLM roadmap. |
| https://github.com/intel/intel-xpu-backend-for-triton/blob/main/docs/ARCHITECTURE.md | 2026-12-15 | Intel XPU Triton backend architecture: TritonGPU dialect lowering, GenX dialect, invoke_simd, matrix-core/XMX lowering path, Level Zero launch. |
| https://huggingface.co/blog/danf/intel-xpu-kernels-skill | 2026-12-15 | Xe-Forge/XPU kernel skill: 1.26× geomean vs eager on Arc Pro B70 KernelBench L2; optimization-stage taxonomy (fusion→dtype→memory→block ptrs→XPU tuning→autotune). |
