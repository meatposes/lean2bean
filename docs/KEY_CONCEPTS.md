# Key concepts

Concepts that drive the approach. Seeded from the two articles; extended by the three research artifacts (lean-existing-codebases, gpu-performance-models, arc-sycl-xmx).

## From the seed articles (2026-12-15)
- **Spec vs implementation**: a specification describes the obligation; an implementation supplies the mechanism. Same spec can be satisfied by different impls.
- **Tests check examples; theorems cover the domain**: property-based testing samples executions; a Lean theorem covers every input of the declared domain.
- **Hoare triple** `{P} C {Q}`: precondition/command/postcondition; a complete spec must cover all cases, not just the happy path.
- **Kernel-checked proofs**: tactics construct proof terms; the Lean kernel (small trusted base) checks them. Automation is not the authority on correctness.
- **Termination checker**: all recursive definitions must be well-founded; embedded invariants can make standard data structures non-well-founded (Cedar workaround: custom sets/maps with separate theorems).
- **Differential random testing**: model vs production code on millions of random inputs; release gate.
- **Model boundaries**: a proof about a mathematical function does not prove machine-level behavior (32-bit wrap/trap), database atomicity, or external-system behavior. State assumptions and boundaries explicitly.
- **Two review questions**: "Are we implementing the right requirement?" (spec correctness — human judgment) vs "Does the implementation satisfy that requirement?" (proof — machine-checked).
- **Start with one invariant**: isolate a pure function or state transition, model it, prove the invariant, wire the proof into CI. Invariant violations become build failures.
- **LOC economics**: Cedar = 1,673 model LOC + 5,714 proof LOC to verify 24,915 production LOC.

## Lean on existing codebases
- **Verification-Guided Development (VGD)**: Cedar process — executable Lean model per core component + proofs + differential random testing; release gate (no release until model/proofs/DRT current). Parser deliberately left unmodeled → PBT covers it. VGD explicitly chooses which components earn a model.
- **Mechanical translation**: Aeneas (Rust MIR → LLBC → pure functional Lean 4, `Result α` monad; borrow-checker guarantees as semantic input); Hax (THIR-based, Lean/F*/Rocq backends). "Verify code as-is"; stay in the pure, bounded-loop fragment; unsafe Rust not covered.
- **Test-as-spec at binary level**: Anthropic/Theorem — existing fuzz tests become specs over formal RISC-V + Linux semantics in Rocq; LLM writes proof, Rocq kernel checks. For code that cannot be translated.
- **PTX semantics in Lean**: formalize the compiled artifact, not the source language. PTX-in-Lean (conservative superset of executions; exact reals → semantic-only correctness) and TensorLean (happens-before graph; data-race-freedom + termination first, then functional correctness via SMT, then round-off bounds). Pattern: race-freedom/termination → functional correctness → numeric bounds.
- **Differential testing is the load-bearing bridge, with documented blind spots**: type-directed generators beat naive ones; coverage-guided fuzzing alone misses well-typed inputs; generators emit only valid ASTs (miss malformed-input bugs); DRT never replaces proofs; minimized corpora promoted to CI.
- **AI provers**: reliably close structural/control-flow lemmas, mild linear arithmetic, simp-boilerplate (Aleph closed 2 sorry bounds theorems in ~1 day each); cannot discover loop invariants, choose domain-lemma paths, or decide axiomatization. Kernel re-checks everything → AI output can't compromise soundness.
- **Proof economics**: ~3–10× proof LOC vs model LOC; ~75 proof LOC per low-level instruction at ISA level; one hard proof (soundness/termination) costs ~2–4× a typical proof; seL4 = 2 person-years impl vs 20 PY verify.
- **Provable vs not in Lean**: provable — capacity/bound invariants, round-off bounds, race-freedom/determinism, recursion-depth/stack bounds, termination. Not provable without a hardware model — timing, throughput, bandwidth saturation, XMX utilization, PCIe contention. Model the decision logic (thresholds, budget arithmetic, work distribution); treat hardware as an unverified interface with conservative assumptions.

## GPU performance models
- **Roofline**: `Attainable = Min(Peak compute, Peak BW × Operational intensity)`; ridge point = AI needed to reach peak; ordered ceilings expose which optimization to do next. The cleanest Lean-formalizable artifact (two-line theorem); constants must be measured (ERT), not taken from spec sheets.
- **Occupancy is a means, not the goal**: what hides latency is in-flight work. Little's law: `concurrency = latency × throughput` (× latency); occupancy (warps) and ILP buy the same in-flight count. Memory- vs arithmetic-latency warp needs are similar (30 vs 24) because of the bandwidth gap.
- **Occupancy ≠ performance**: Hong & Kim showed 24.36× at identical occupancy; prior models miss by up to 1.7×; achieved-occupancy denominators differ ~5×; SM-utilization % collapses mechanisms.
- **Wave quantization**: ⌈blocks/wave-capacity⌉+ε waves pays a full extra wave for ε blocks (WaveTune: up to 1.83× from wave-aware config).
- **Instruction roofline**: FLOP-centric roofline is blind to integer-heavy/issue-bound kernels; instruction (GIPS) and transaction (32 B/128 B) roofs expose predication, bank conflicts, stride.
- **Speedup laws**: Amdahl (fixed-size) → Gustafson (fixed-time/scaled) → memory-bounded speedup (contains both as special cases; the right frame when problem size grows with hardware). No citable "universal speedup law" exists. Hill & Marty BCE corollary: fixed transistor/power budget split between more-but-weaker vs fewer-but-faster units.
- **PCIe accounting**: payload ≠ link traffic (~1.28× framing overhead); practical ceiling ~83% of line rate; distinguish IOPS-bound from bandwidth-bound regimes. Gen5 x16 measured: 64 GB/s line, 53.3 GB/s practical H2D.
- **Certified cost analysis**: certify bounds for abstract (schematic) programs via QAE + cost invariants + deductive certification; relational properties ("transformation lowers cost") need proven precision. Template for certifying optimizations.
- **Timing is not provable in a prover without a cycle-accurate hardware model**: prove the bound structure over abstracted parameters; discharge parameters by measurement (ERT, Volkov latency-vs-throughput curves); keep the two layers separated.

## Intel Arc / SYCL / XMX

> **Caution (2026-12-15):** the Xe-HPG figures below (512 XVE, 560 GB/s, 16 MB L2, PCIe 4.0 x16, XMX per-clock rates, ~490 ops/byte) are **Alchemist A770**. The rig is Arc Pro B70/B50 (Xe2) behind a **Gen3** PLX switch. Rig facts are in the skill's `references/rig-example.md`.
- **Arc is mostly bandwidth-bound, not compute-bound**: XMX INT8 275 TOPs vs 560 GB/s VRAM → saturation needs ~490 ops/byte; no LLM inference kernel reaches that; decode is firmly bandwidth-bound. Highest-leverage work: feed XMX at full rate, eliminate host↔device transfers, measure engine saturation.
- **Xe-HPG structure**: 512 XVE (16/Xe-core) + 512 XMX engines (16/Xe-core), 8 threads/XVE, 32 KB GRF/XVE, 16 MB L2; XMX per-XVE/clk: FP16/BF16 128, INT8 256, INT4/INT2 512 ops.
- **PCIe 4.0 x16 = 32 GB/s/dir vs 560 GB/s VRAM (~17.5×)**: any host round-trip pattern destroys saturation; USM device allocation + resident weights is mandatory.
- **joint_matrix (`sycl_ext_oneapi_joint_matrix`)**: unifies XMX/AMX/NVIDIA tensor cores; `matrix_combinations` device query (DG2 8x8x32 int8, bf16 8x16x16); GEMM blocking: global i,j (e.g. 256×256), k inside kernel, one sub-group does multiple DPAS ops (64x32x32), `-ze-opt-large-register-file` for large-register GRF mode.
- **Work-group size (LWS)**: balance occupancy vs SLM capacity vs register pressure per kernel (roofline per-kernel dots); LWS tuning has a sweet spot (Intel reduction example: LWS 1024/GWS 30720 beat GWS 122880).
- **SLM + cache-line alignment**: use SLM for reuse when L2 misses; 64-byte alignment avoids pulling 63 wasted bytes/line.
- **Dequant-in-kernel is the dominant Arc lever**: reading fp16 weights from VRAM wastes bandwidth; ESIMD XMX dequant-GEMM paths (dequantize directly into dpas register operands) fix under-saturated IQ quants (<200 GB/s of ~420 peak on B580).
- **Measurement tooling split by driver**: intel_gpu_top = PMU/i915 only; Xe-driver devices (Battlemage/B580+, Arc Pro) need `gputop`. VTune: gpu-offload (GPU- vs CPU-bound) + gpu-hotspots (EU Array Stalled/Idle, GPU L3 Bandwidth Bound %). Advisor GPU Roofline: per-kernel AI dots vs per-level roofs.
- **llama.cpp achieves ~70% of peak on B580** (~300 GB/s effective vs 420 memtest); OC (+5% clocks) moves little → bandwidth/kernel-bound, not clock-bound. Xe driver substantially > i915.
- **Operational gotchas**: SYCL_CACHE_PERSISTENT=1 discouraged (stale JIT cache → crashes); >4 GiB allocs need Level Zero relaxed limits; AOT trades 2–3× binary size for startup only; non-root PMU access needs perf_event_paranoid; oneDNN removed from Deep Learning Essentials 2026.0.
