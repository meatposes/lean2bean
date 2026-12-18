# Intel Arc / Xe-HPG, SYCL/oneAPI, and Profiling: Where the Math Says the Levers Are

Research pass for leantobean — Arc GPU architecture, SYCL/oneAPI on Arc, measurement tooling, Intel's published optimization guidance, and OSS codebases targeting Arc/SYCL. All numbers below are from sources actually fetched (see Sources). Access date for all sources: 2026-12-15.

## Approach

- Fetched Intel's official Xe-HPG architecture white paper (ACM-G10/G11) for first-party architecture numbers: XVE/XMX counts, per-clock throughput, memory, PCIe.
- Fetched Intel's oneAPI GPU Optimization Guide (2025.0/2024.1 editions) for the official tuning levers: work-group size, SLM, registers, XMX/joint_matrix, roofline.
- Fetched llama.cpp's SYCL backend doc + the community performance discussion #23313 for documented optimization levers and measured results on real Arc SKUs (A770, B580, Arc Pro B70).
- Fetched PyTorch's 2026 H1 Intel GPU/XPU status post and the Intel XPU Triton backend architecture doc for the compiler-stack levers.
- Fetched intel_gpu_top(1) man page for the kernel-side measurement story (i915 vs Xe driver).

The core argument the sources support: on Arc, most LLM/GEMM-style workloads are **memory-bandwidth or fabric-bound, not compute-bound**, so the highest-leverage work is (1) keeping XMX/DPAS fed at full rate (blocking, SLM, register file), (2) eliminating host↔device transfers and PCIe exposure, and (3) measuring engine-level saturation rather than assuming compute limits. The arithmetic below comes from the official tables.

## Key findings

### 1. Xe-HPG architecture (official numbers, white paper)

Config: up to 8 render slices × 4 Xe-cores × 16 XVEs = **512 vector engines** (vs 96 EUs on Xe-LP), 16 XMX engines per Xe-core (**512 XMX total** at full config), 16 MB L2, up to 2.1 GHz.

Per-Xe-core (16 XVE + 16 XMX) from white paper Table 1 (per XVE per clock):
- FP32 MAD: 16 ops → per-GPU at 512 XVE: 512×16×2×2.1GHz ≈ **34.4 TFLOP/s FP32** (paper quotes up to 17.2 TFLOPs at fmax for ACM-G10 — i.e. ~256 XVE config; the "17 Teraflop" headline).
- FP16 MAD: 32 ops/XVE/clk; INT8 DP4A: 64 ops/XVE/clk.
- **XMX (DPAS)**: FP16/BF16 128 ops/XVE/clk, INT8 256, INT4/INT2 512. Paper headline: **137.6 TOPs FP16, 275.2 TOPs INT8** at XMX peak.
- XVE thread count: 8 (up from 7 on Xe-LP); register file 32 KB per XVE (up from 28 KB) — more latency tolerance and more GRF per thread for large-tile kernels.
- DP4A exists on both Xe-LP and Xe-HPG; DPAS is Xe-HPG-only and is the systolic-array path (sycl_ext_oneapi joint_matrix / ESMD `dpas`).

Memory/fabric (ACM-G10):
- GDDR6 17.5 GT/s, 256-bit, **560 GB/s** peak; 4–16 GB frame buffer (A770 = 16 GB).
- **PCIe 4.0 x16: 32 GB/s per direction** — ~17.5× less than VRAM. Anything that forces host round-trips pays that penalty immediately.
- Unified lossless compression + L2 16 MB reduce effective bandwidth pressure.

Saturation math: at INT8 275 TOPs, arithmetic intensity needed to saturate XMX against 560 GB/s is ~275e12/560e9 ≈ **490 ops/byte** — no LLM inference kernel reaches that; decode is firmly bandwidth-bound, prefill approaches compute-bound at large batch. This is why llama.cpp's biggest wins come from dequant-in-kernel (avoid VRAM reads of fp16 weights) rather than raw FLOPs.

### 2. SYCL/oneAPI on Arc

- DPC++/icx-icpx compile to SPIR-V for Level Zero (Intel GPU), JIT at runtime; AOT possible via `-compile-l`-style flags (llama.cpp notes AOT trades 2–3× binary size for startup).
- **Joint matrix extension** (`sycl_ext_oneapi_joint_matrix`) unifies XMX (GPU), AMX (CPU), NVIDIA tensor cores. Queried via `matrix_combinations` device info: DG2/Arc = 8x8x32 int8 / bf16 8x16x16; PVC = 16-wide nsize variants. Official GEMM tuning guidance: block i,j via global range (e.g. 256x256), block k inside kernel; one sub-group doing multiple DPAS ops (e.g. 64x32x32 tiles per sub-group); `-ze-opt-large-register-file` for large-register GRF mode.
- Work-group size guidance: Intel's optimization guide explicitly says choose LWS to balance occupancy vs SLM capacity and register pressure; measure per kernel (roofline per-kernel dots). OpenMP offload can pin LWS/GWS via `OMP_THREAD_LIMIT`/`OMP_NUM_TEAMS` env.
- SLM = shared local memory per Xe-core (part of the I$/L1$+SLM unit, 32KB GRF/XVE context); guide stresses using SLM for reuse when L2 misses, and 64-byte cache-line alignment to avoid pulling 63 wasted bytes/line.
- Buffer vs USM: USM device allocations avoid explicit copies; llama.cpp uses USM + Level Zero relaxed allocation limits (>4 GiB needs `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`).
- oneDNN is the default GEMM/conv library in llama.cpp SYCL (since 2024.8) for compat with new Intel GPUs; ESIMD/`joint_matrix` custom kernels are used where oneDNN can't fuse dequant.
- Codeplay/syclcompat: llama.cpp used syclcompat (oneAPI 2025.0+) to gain perf on some platforms; Codeplay's plugin path for non-Intel GPUs was dropped by llama.cpp in 2026.02 (upstream plugin channels gone).

### 3. Measurement/profiling

- **intel_gpu_top**: PMU-based, i915 driver (also RAPL power, Uncore IMC memory bandwidth). Options: `-J` JSON, `-c` CSV, `-s ms` period, per-engine (`Render/Compute/Blitter`), `-p` physical engines. **Limitation (fetched):** Xe kernel driver devices (Battlemage/B580+, Arc Pro) are NOT supported by intel_gpu_top — the man page says use the `gputop` tool instead. This matters: Battlemage-era measurement tooling moved.
- Non-root perf counter access gated by `perf_event_paranoid` sysctl.
- **VTune Profiler**: two GPU analysis types — `gpu-offload` (GPU-bound vs CPU-bound, queue/engine utilization timeline, transfer-time recommendations) and `gpu-hotspots` (per-kernel: EU Array Stalled/Idle %, GPU L3 Bandwidth Bound %, FPU Utilization %, memory-bandwidth metrics by hierarchy level). Example output from Intel's own doc shows the exact saturation vocabulary: "GPU L3 Bandwidth Bound: 65.2% — L3 bandwidth was high when VEs were stalled or idle. Consider improving cache reuse."
- Intel Advisor **GPU Roofline Insights**: per-kernel arithmetic-intensity dot vs per-level roofs (GTI/memory, L2, L1/SLM, registers); reports cache-line utilization and per-stage bottleneck. This is the tool that mathematically separates compute-bound vs memory-bound kernels on Arc.
- Level Zero: low-level API; metrics/interception via Level Zero tools + Intel Intercept Layer; llama.cpp talks L0 directly (`GGML_SYCL_USE_LEVEL_ZERO_API=1`) including L0 relaxed alloc limits.

### 4. Intel's published optimization guidance (Arc-relevant)

- Occupancy: more work-groups than Xe-cores×threads-per-XVE to hide latency; Xe-HPG gives 8 threads/XVE and 32KB GRF.
- Bandwidth saturation: roofline per memory level; align accesses to 64B lines; use SLM for reuse; avoid host↔device round trips (GPU-bound workloads should keep data resident; PCIe Gen4 x16 = 32 GB/s/dir).
- Arithmetic intensity: Intel's own roofline doc frames the compute-vs-memory threshold per kernel — kernel dots left of the memory roof = optimize data movement; right = optimize FLOPs.
- VRAM: A770 16 GB / 560 GB/s. llama.cpp notes iGPU <80 EUs = not practical; discrete dGPU needs ~4 GB shared-memory headroom for a 7B Q4_0.
- Register mode: large-register-file flag for high-pressure/XMX kernels; finding spills is a documented VTune/Advisor workflow.

### 5. OSS codebases targeting Arc/SYCL — documented levers

**llama.cpp SYCL backend** (most mature Arc story):
- 2025.02 MUL_MAT Q4_0 optimization: +21–87% across GPUs (PVC 1550 39→73 t/s +87%; A770 42→55 +30%; Flex 170 +28%).
- Documented env knobs (from SYCL.md): `GGML_SYCL_F16` (FP16 build = biggest prefill impact), `GGML_SYCL_XMX_GATHER_TYPES` / `GGML_SYCL_XMX_GATHER_SHAPES` (which quant types route to XMX joint_matrix/dpas dequant-GEMM paths), `GGML_SYCL_DYNAMIC_PRECISION` (F16/BF16/TF32/F32 XMX operand type), `GGML_SYCL_XMX_MAX_COLS` (max batch columns for ESIMD XMX kernels, default 80), `GGML_SYCL_ENABLE_XMX_ESIMD` (dequantize weights directly into dpas register operands, no SLM image), fused MoE kernels (2026.04), Flash-Attention support (2026.03), `GGML_SYCL_ENABLE_GRAPH` (SYCL graph capture, single-GPU), `GGML_SYCL_HOST_PINNED_MEM_2G`, `GGML_SYCL_USM_SYSTEM` (experimental).
- Community data (discussion #23313): B580 Llama-2-7B Q4_0 pp512 ~2083–2464 t/s, tg128 ~77–84 t/s; Arc A770 pp512 ~894–937, tg ~55–67 t/s. Measured finding: **effective memory bandwidth ~300 GB/s on B580 vs 420 GB/s memtest-vulkan** — i.e. llama.cpp achieves ~70% of peak; OC (+5% clocks) moves little, confirming bandwidth/kernel-bound, not clock-bound. IQ3 quants use <200 GB/s of VRAM BW (under-saturated — dequant overhead). Xe driver > i915 driver substantially; `--split-mode tensor` helps prefill on 2×A770; FP16 build helps prefill, sometimes hurts TG.

**PyTorch XPU** (2026 H1 status post):
- Full FP8/FP16/BF16/INT8/INT4(WOQ) quant stack; FlexAttention/SDPA/FlashAttention (SYCL-TLA based); torch.compile production-ready incl. Windows (AOT Inductor, Kineto).
- Forward levers: SYCL-TLA as alternative kernel backend to oneDNN/Triton for GEMM/SDPA; XPUGraphTree in Inductor; Triton FlexAttention fwd/bwd optimization for vLLM serving; MXFP4/MXFP8 quant-dequant and GEMM kernels; XCCL distributed backend; vLLM/SGLang production support is the stated 2026 goal.

**Intel XPU Triton backend** (intel-xpu-backend-for-triton):
- Out-of-tree Triton backend: Triton GPU dialect → Intel-specific lowering (GenX dialect, `intel::ext` invoke_simd, matrix layouts) → Level Zero launch; supports XMX via matrix-core lowering; used by Inductor on XPU.
- HuggingFace blog (Xe-Forge/XPU kernel skill, Jun 2026): LLM-driven Triton kernel optimization on Arc Pro B70 = **1.26× geomean vs PyTorch eager over KernelBench Level-2 (69% win rate)**; stages: fusion, dtype fixes, memory access, block pointers, XPU-specific tuning, autotuning.

## Pitfalls

- **Xe driver breaks intel_gpu_top**: Battlemage+ (B580, Arc Pro) uses the Xe DRM driver; intel_gpu_top doesn't support it — use `gputop`. Any monitoring harness must branch on driver.
- **PCIe is the silent killer**: 32 GB/s/dir vs 560 GB/s VRAM (~17.5×). Buffer-in-loop patterns, per-step host round trips, or CPU fallback tensors destroy saturation. USM device allocation + resident weights is mandatory.
- **SYCL_CACHE_PERSISTENT=1** is recommended by AI chatbots and explicitly discouraged by llama.cpp SYCL: stale JIT cache mixes old/new kernels → crashes. Only speeds startup, not runtime.
- **>4 GiB allocations** need Level Zero relaxed limits (`GGML_SYCL_USE_LEVEL_ZERO_API=1` default, or `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` for the UR path), otherwise silent OOM on 16 GB cards.
- **IQ3 and below quants under-saturate** (measured <200 GB/s of ~420 peak on B580) — dequant compute eats the bandwidth headroom; XMX ESIMD dequant-GEMM paths exist precisely to fix this and are gated behind `GGML_SYCL_XMX_*` env knobs with a default max-cols of 80.
- **oneAPI version churn**: llama.cpp reports oneAPI 2026.1 gave 3.1× build-time improvement on B570 prompt processing (1331 vs 434 t/s — build perf, but toolchain currency also matters for runtime); oneDNN was removed from Deep Learning Essentials in 2026.0 (packaging trap).
- **AOT builds** multiply binary size 2–3× and only help startup; default JIT is correct for most.
- **Non-root perf counters** need `perf_event_paranoid` adjustment or intel_gpu_top shows nothing.
- **Occupancy ≠ performance**: Intel's own examples show LWS tuning has a sweet spot (their reduction kernel: LWS 1024/GWS 30720 beat GWS 122880); always roofline per kernel.

## Sources

All accessed 2026-12-15.

- https://cdrdv2-public.intel.com/758302/introduction-to-the-xe-hpg-architecture-white-paper.pdf — Intel Xe-HPG white paper: XVE/XMX counts, per-clock throughput table (Table 1), 560 GB/s GDDR6, 16 MB L2, PCIe Gen4 x16 32 GB/s, 137.6/275.2 TOPs XMX peaks.
- https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md — llama.cpp SYCL backend doc: env-var knob catalog (XMX gather shapes, dynamic precision, ESIMD, graphs), +21–87% MUL_MAT Q4_0 history, known issues (>4 GiB allocs, SYCL_CACHE_PERSISTENT, AOT).
- https://github.com/ggml-org/llama.cpp/discussions/23313 — Community perf tables: B580/A770/B70 pp512/tg128 numbers; measured ~300 GB/s effective vs 420 peak on B580; IQ-quant under-saturation; Xe driver > i915; FP16 vs FP32 build tradeoffs.
- https://man.archlinux.org/man/extra/intel-gpu-tools/intel_gpu_top.1.en — intel_gpu_top man page: PMU/i915 scope, JSON/CSV output, engine filtering, perf_event_paranoid, and the explicit "Xe driver not supported — use gputop" limitation.
- https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/programming-intel-xmx-using-sycl-joint-matrix.html — Intel oneAPI GPU Optimization Guide (2025.0): joint_matrix XMX programming, matrix_combinations query (DG2 8x8x32 / PVC shapes), GEMM blocking guidance (256x256x32 blocks, 64x32x32 per sub-group), `-ze-opt-large-register-file`.
- https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2023-0/gpu-analysis-with-vtunetm-profiler.html — VTune GPU Offload + GPU Compute/Media Hotspots: gpu-bound vs CPU-bound workflow, EU Array Stalled/Idle, GPU L3 Bandwidth Bound %, FPU Utilization metrics.
- https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-1/advisor-roofline-analysis.html — Intel Advisor GPU Roofline: per-kernel arithmetic-intensity vs per-level roofs (GTI/L2/SLM/register), cache-line utilization analysis, memory-path bottleneck methodology.
- https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/considerations-for-selecting-work-group-size.html — Work-group size selection guidance + OpenMP offload OMP_THREAD_LIMIT/OMP_NUM_TEAMS tuning example.
- https://dev-discuss.pytorch.org/t/intel-gpu-cpu-enabling-status-and-feature-plan-2026-h1-update/3320 — PyTorch 2026 H1 Intel GPU/XPU status: quant stack (FP8/INT4 WOQ), SYCL-TLA, XPUGraphTree, Triton FlexAttention/vLLM roadmap.
- https://github.com/intel/intel-xpu-backend-for-triton/blob/main/docs/ARCHITECTURE.md — Intel XPU Triton backend architecture: TritonGPU dialect lowering, GenX dialect, invoke_simd, matrix-core/XMX lowering path, Level Zero launch.
- https://huggingface.co/blog/danf/intel-xpu-kernels-skill — Xe-Forge/XPU kernel skill: 1.26× geomean vs eager on Arc Pro B70 KernelBench L2, optimization-stage taxonomy (fusion→dtype→memory→block ptrs→XPU tuning→autotune).

## Dead ends

- intel_gpu_top "sysfs gt_* counters": no dedicated Intel doc page fetched describing gt_* sysfs nodes on Arc; the man page only covers PMU-based counters and points Xe-driver users to gputop. The gt_* sysfs interface itself remains undocumented in what I fetched.
- oneAPI ComputeShader on Arc: searched only implicitly through the optimization-guide TOC; no fetched page covers ComputeShader-specific Arc guidance, so nothing usable recorded here.
- Codeplay-specific Arc performance writeups: no fetched source; llama.cpp's doc only notes the non-Intel plugin path was dropped (2026.02) and that syclcompat was used for some platforms.