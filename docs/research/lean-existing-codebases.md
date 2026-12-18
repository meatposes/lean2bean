# Lean (Lean 4 + Mathlib) Applied to EXISTING Codebases

Research notes for the leantobean project: taking open-source codebases and using Lean 4 + Mathlib
to mathematically locate where changes/improvements can be applied — with an eye toward GPU-relevant
work (Intel Arc / SYCL / XMX / bandwidth-saturation properties) where the literature allows.
Access date for all sources: 2026-12-15.

---

## Approach

Two complementary senses of "approach" are covered:

1. **Research method**: fetched primary sources (AWS/AWS-Science blogs, arXiv papers, GitHub repos,
   Anthropic research post) rather than relying on snippets. Where a primary source could not be
   fetched (CakeML site, seL4 secondary writeup), the claim is either dropped or flagged.
2. **The engineering approaches found in the literature** for putting Lean on top of code that
   already exists (the actual subject of this research):
   - **Verification-Guided Development (VGD)** — AWS Cedar: executable Lean model per core component
     + machine-checked proofs + differential random testing (DRT) of model vs production Rust;
     no release until model/proofs/tests are current (cedar-policy/cedar-spec).
   - **Mechanical translation of existing code** — Aeneas (Rust MIR → LLBC → pure functional Lean 4),
     Hax (THIR-based, Lean/F*/Rocq backends): verify existing Rust without rewriting it.
   - **Test-as-spec at the binary level** — Anthropic/Theorem: turn existing fuzz tests into specs
     over formal RISC-V/Linux semantics; LLM writes the proof; Rocq kernel checks it. Applies to
     code that cannot be rewritten.
   - **PTX-level formal semantics in Lean** — TensorLean and the SF Tensor "PTX in Lean" work:
     formalize the compiled artifact (PTX), not the source language, so existing production kernels
     are verified against tensor-level specs shared across kernel variants.

---

## Key findings

### 1. Cedar is the reference process for "Lean on an existing/parallel codebase" (VGD)

From the AWS Open Source blog and the FSE'24 industry paper (arXiv:2407.01688), both fetched:

- **Process**: (a) write an executable, human-readable Lean model of each core component (evaluator,
  authorizer, validator); (b) prove key properties about the model; (c) implement production Rust
  independently, optimized for speed/usability; (d) confirm parity by **differential random testing**
  (millions of random inputs, cargo-fuzz/libFuzzer-based); (e) property-based test unmodeled parts
  (e.g. the parser); (f) **release gate**: no new version ships unless model, proofs, and DRT are
  current.
- **Modeled vs unmodeled**: parser is deliberately *not* modeled (no parser-generator library support
  in Lean; unclear provable properties) — covered by PBT instead. This is an important precedent:
  VGD explicitly chooses which components earn a model.
- **Proven properties** (7): forbid-trumps-permit, default-deny, explicit-allow, order-independence,
  sound slicing, validator soundness (no type errors at eval time), termination. Termination proofs
  are a byproduct of Lean's well-foundedness requirement and uncovered a real non-termination bug in
  the validator that testing could not.
- **Economics (published numbers)**:
  - Lean model 1,673 LOC + proofs 5,714 LOC vs Rust production 15,693 LOC + Rust tests 20,458 LOC +
    Rust other 31,391 LOC (paper Table 1; blog reports "24,915 production LOC" for the three modeled
    components). Proof-to-model ratio ≈ 3.4:1.
  - Most complex proof (validator soundness): 4,686 LOC ≈ **18 person-days**.
  - Lean runtime: ~5–6 µs to evaluate one DRT input vs 7–10 µs for Rust — Lean is fast enough to be
    the DRT oracle at millions-of-inputs scale.
  - Full proof check + model compile: ~185 s (blog) / ~3 min (paper). Rust build+test: ~45 s.
  - Yield: 4 bugs found *during* proof development (validator); 21 more via DRT/PBT (incl. a bug in
    a third-party Rust IP-address parsing crate they replaced, and a language-design change: dropping
    a `string size` method because model and implementation disagreed on bytes vs codepoints vs
    graphemes).
- **Why Lean was chosen**: fast runtime (enables DRT), large library base (verified data structures,
  tactics), small TCB (only the kernel is trusted; community libraries come free).
- **Friction reported**: strict termination checking forced custom set/map datatypes (invariants moved
  out of the type into separate theorems); sparse documentation; sluggish termination checking for
  mutual induction; steep tactic learning curve ("lean into the curve, start simple, stay flexible").

### 2. Spec extraction from existing code: three working patterns

- **Aeneas pipeline (Rust → Lean)**: Charon translates safe Rust to LLBC (typed MIR derivative);
  Aeneas translates LLBC to pure functional Lean 4, each function landing in a `Result α` monad
  (ok/fail/div distinguish return/panic/non-termination). Borrow-checker guarantees become a semantic
  input — no memory reasoning needed. Used by Microsoft for the SymCrypt C→verified-Rust port.
  "Verify code as-is": no code modification, works with existing stdlib. Lean backend chosen for
  extensibility (custom tactics like `progress`, `scalar_tac` for monadic programs).
- **Rust-to-Lean + AI provers (arXiv:2605.30106, Runtime Verification, May 2026)**: full pipeline
  applied to production crypto Rust (Plonky3 FRI folding, Mersenne31/KoalaBear field arithmetic,
  Horner evaluation, RISC Zero Merkle inclusion; 8 consensus-critical targets). Specs come from
  handwritten preconditions or from existing Lean spec libraries (ArkLib, CompPoly — Verified zkEVM
  project). AI provers (Aristotle/Harmonic, Aleph/Logical Intelligence) closed two previously-`sorry`
  bounds theorems in Plonky3's `compute_log_arity_for_round` (Feb 2026). The Lean kernel re-checks
  everything, so AI output cannot compromise soundness. Documented gaps: Lean 4 toolchain drift across
  tools; Aeneas/Hax extraction limits; Hax has identified semantic gaps for some Rust patterns
  (independent analysis) — stay in the pure, bounded-loop fragment.
- **Test-as-spec over formal machine semantics (Anthropic + Theorem, Oct 2026)**: for code you cannot
  translate, compile to RISC-V and prove the existing fuzz-test entry points never crash, over formal
  RISC-V + Linux process semantics in Rocq. Scale achieved: 239 entry points across 123 OSS-Fuzz
  libraries, ~180M lines of Rocq proof, ~600k-line typical proof for a median 18,000-instruction
  binary; Claude found and patched bugs eluding years of fuzzing (incl. a 20 MB-input OOB write, a
  libexpat CVE rediscovery). Trust shrinks to: ISA/OS models, theorem statements, proof checker.
  Limits: single-threaded static binaries, musl, 64 MB input bound; "formally verified ≠ bug-free" —
  spec/machine-model mismatch is where remaining bugs live.

### 3. Differential testing is the load-bearing bridge, and its limits are documented

- Cedar DRT: type-directed generators (schema → entity store → policies/requests) beat naive
  independent generation (which floods error paths); coverage-guided fuzzing alone did *not* gravitate
  to well-typed inputs, so both generators are kept. Daily ECS runs: 4 vCPU / 8 GB / 6 h per target;
  block coverage saturates near end of run. Minimized corpus tests are promoted to CI.
- 35.5% of generated `when` conditions were boolean literals (trivial paths); a dedicated expression
  generator cut that to 9.7% — input *quality* engineering matters more than raw volume.
- Anti-trophies (paper Appendix A): DRT missed a validator non-termination bug (probability of
  triggering ≈ nil), malformed-policy parser bugs (generators only emit syntactically valid ASTs),
  public-API bugs (no API-level generators). Grammar-based mutation testing is their next step.
  Lesson: DRT complements, never replaces, proofs; unmodeled/untested surfaces are where bugs hide.

### 4. Verified-software case studies — what the fetched sources actually support

- **seL4**: 2 person-years to implement vs **20 person-years to verify** (Anthropic post, fetched).
  The canonical "proofs dwarf code" datapoint.
- **bedrock2 (Coq, MIT)**: verified C-like language + compiler to bare-metal RISC-V, with an
  end-to-end theorem running on a Kami pipelined processor on FPGA (IoT lightbulb demo). Design
  constraints are instructive for verified systems: no function pointers, no recursion (stack-space
  proofs), non-termination banned except top-level event loop; "establish/preserve/use" invariant
  pattern for the event-loop interface; omnisemantics (big-step) throughout.
- **Cedar** (above): the only *Lean 4* industrial case study with fully published economics.
- **GPU kernels in Lean (most relevant to leantobean's GPU focus)**:
  - *TensorLean* (arXiv:2612.05654, Dec 2026, Ronghui Gu group): first framework to formally verify
    **production** GPU kernels. Verifies compiled PTX against tensor-level specs shared across kernel
    families. Lean 4 mechanization of PTX semantics + soundness proofs; symbolic happens-before graph
    captures all inputs/launch configs/schedules in one run; proves data-race freedom + termination
    first (reducing concurrency to finite sequential cases), then push/pull memory-update model,
    functional correctness over reals via SMT, then extends to real FP PTX via **inductive round-off
    bound inference**; auto-infers tile-loop invariants; user assertion hints for goal decomposition.
    Evaluated on 2,078 kernel instances across all 143 kernels of FlashAttention-2/-3/-4, DeepGEMM,
    Liger Kernel: 1,180 proven correct, **66 unique previously-unknown bugs** in 888 of the rest, all
    reported upstream.
  - *Formalizing PTX in Lean* (arXiv:2611.04447, SF Tensor): hand-built Lean model of PTX covering
    acquire-release, tensor cores (WGMMA), proxies, async copies (cp.async/TMA + mbarriers), warp
    shuffles, multi-kernel pipelines, data-dependent control flow; correctness = ∀ consistent complete
    executions satisfy postcondition + explicit non-vacuity construction. Conservative modeling
    (interpret ambiguous NVIDIA docs to admit *more* outcomes; prefer unprovable over wrongly provable).
    **Floating point modeled as exact reals** → only semantic, not numerical, correctness.
  - Note: both are NVIDIA-PTX-centric. Nothing found that verifies Intel Arc / SYCL / XMX properties
    in Lean (see Dead ends). The methodology, however, is ISA-portable: the pattern is
    "formalize the compiled IR + memory model, prove race-freedom/termination first, then functional
    correctness, then numeric bounds".

### 5. Lean 4 ecosystem for proof effort

- **Mathlib tactics in practice** (observed across fetched sources): `omega` (linear Nat/Int),
  `linarith`/`nlinarith` (bounds), `simp`/`simpa` with curated auxiliary theorems (Cedar's approach:
  extend `simp` with domain lemmas rather than custom tactics), `decide` (decidable props), `aesop`,
  `split_ifs` + `by_cases`, `injection`/`cases`/`unfold`, `classical`. Aeneas ships `progress` and
  `scalar_tac`; Cedar wrote custom set/map datatypes to satisfy termination.
- **AI proof search**: LeanDojo (NeurIPS'23; open data/benchmark of 98,734 Mathlib theorems; ReProver
  retrieval-augmented prover, 1 GPU-week training) is the open baseline; DeepSeek-Prover (7B, 8M
  synthetic formal statements; 46–52% on miniF2F, 5/148 FIMO); newer commercial agents report far
  higher (Aleph: 99.4% PutnamBench claim; Aristotle: IMO gold-medal-equivalent claim) — per the
  Runtime Verification experience report, AI provers reliably close **control-flow/structural lemmas,
  mild linear arithmetic, and simp-boilerplate**, but **cannot** find loop invariants, pick Mathlib
  lemmas for domain algebra, or make axiomatization design decisions. Specification design and
  invariant discovery remain human work.
- Anthropic's data point on proof economics: shared proof workspaces cut tokens 17%; most proof bulk
  is shared infrastructure (C runtime init, ASan) so proofs are highly reusable across projects —
  the Mathlib amortization effect applies to verification too.

### 6. Performance-relevant properties in Lean: provable vs not

Provable *with* a formalized runtime/machine model:
- **Capacity/bound invariants**: "result ≤ max arity", "result ≤ distance to target" (Plonky3 FRI
  round scheduling — exactly the shrsv-style bounded-counter contract, on production code);
  round-off bound inference (TensorLean) for FP drift; termination and stack-space bounds (bedrock2);
  memory-budget-bounded no-crash (Anthropic: fixed memory budget is an explicit assumption).
- **Race-freedom / determinism**: PTX happens-before graphs → data-race freedom + determinism of
  dispatch under atomics (TensorLean megakernel ticket proof).
- **Complexity-ish bounds**: recursion-depth bounds (libc++ red-black tree depth proved logarithmic
  to satisfy a caller's stack requirement) — depth/size bounds are provable; they are the closest
  analogue to resource-bound reasoning.

Not provable without (and beyond) a hardware/runtime model:
- **Timing, throughput, bandwidth saturation, XMX utilization, PCIe contention**: no fetched source
  proves any of these. Lean proofs are about *functional* behavior of a model; the PTX-in-Lean authors
  explicitly assume "ptxas and the hardware implement PTX correctly" (unproven assumption), and model
  floats as exact reals, ruling out numerical-stability claims. Anthropic's limitation section makes
  the general rule explicit: when verified code fails, it's because the spec or the assumed machine
  semantics differ from reality — assurance is bounded by the fidelity of the hardware model.
- Practical implication for leantobean: Lean can certify *scheduling/capacity/bound logic* (e.g.
  work-partitioning counters, tile-loop invariants, saturation-threshold arithmetic as pure functions
  over ℤ/ℕ) and *race freedom* of a kernel; it cannot certify achieved bandwidth on Arc without a
  (hypothetical, unverified) microarchitectural model. Model the *decision logic* (thresholds,
  budget arithmetic, work distribution) in Lean; treat hardware as an unverified interface with
  conservative assumptions, exactly as the PTX papers do.

### 7. Effort/LOC economics table (published numbers only)

| Project | Model/spec | Proofs | Production | Notable cost datum |
|---|---|---|---|---|
| Cedar (Lean 4) | 1,673 LOC | 5,714 LOC | 15,693 + 20,458 test + 31,391 other LOC | validator-soundness proof 4,686 LOC ≈ 18 person-days; DRT oracle 5–6 µs/input |
| seL4 (Isabelle) | — | ~1M-line proof effort (secondary) | ~10k-line kernel | 2 PY impl vs 20 PY verification (fetched) |
| PTX-in-Lean (Lean 4) | 2,629 LOC defs | 34,034 proof LOC / 454 PTX instrs | hand-written PTX | ≈75 proof LOC per PTX instruction; Hopper WGMMA kernel ≈17k LOC alone |
| Anthropic/OSS-Fuzz (Rocq) | RISC-V+Linux semantics | ~180M LOC total, ~600k LOC typical | 123 OSS-Fuzz libs, binary level | LLM tokens ~falling 40%/model-gen; 17% saving via proof reuse |
| TensorLean (Lean 4) | PTX semantics in Lean | (not published) | 143 production kernels | 2,078 instances: 1,180 proven, 66 new bugs |
| Rust→Lean+AI (Lean 4) | ArkLib/CompPoly specs | (not published) | Plonky3/RISC Zero crypto | 2 `sorry` bounds theorems closed by AI provers in ~1 day each |

Rough rule of thumb from these: expect **3–10× proof LOC vs model LOC**, ~**75 LOC proof per
low-level instruction** at the ISA level, and one hard proof (the soundness/termination one) costing
~2–4× a typical proof. AI provers shift the boilerplate/structural class down substantially but do
not change spec/invariant design costs.

---

## Pitfalls

- **Verified ≠ correct spec**: a verified implementation can perfectly satisfy an incorrect spec
  (shrsv's withdrawal-limit example; Anthropic: "a proof checker can't tell you whether your spec
  matches reality"). Spec review is a separate human activity; make assumptions and model boundaries
  explicit (Lean `Nat` ≠ machine ints; bounded counters need explicit bit-width models).
- **Model boundaries matter**: proofs cover the model, not the machine. Unverified assumptions to
  enumerate: compiler (ptxas), hardware ISA implementation, OS semantics, libc, external crates
  (Cedar found a bug in a third-party Rust IP parser via DRT).
- **Termination checker**: Lean rejects the natural recursive encoding of invariants-in-types
  (Cedar's std set/map problem) — plan for invariant-theorems-instead-of-subtypes; mutual induction
  checking is sluggish.
- **DRT blind spots**: coverage-guided generation over-weights error paths; naive generators produce
  ill-typed inputs; generators emit only well-formed ASTs (miss malformed-input bugs); APIs untested
  unless generators target them. Minimized corpora must be promoted to CI.
- **Extraction tooling drift**: Aeneas/Hax/Lean-4 version skew breaks pipelines (documented in
  arXiv:2605.30106); Hax has known semantic gaps — restrict to pure bounded-loop fragments; unsafe
  Rust is not covered by the pipeline (cargo-anneal-style layered workarounds discussed, not solved).
- **AI prover limits**: good at structural/monad/case-split/boilerplate lemmas; cannot discover loop
  invariants, choose Mathlib lemma paths for domain algebra, or decide axiomatization. Reward-hacking
  risk when an LLM both patches code and proves it (Anthropic penalized patches and audited them).
- **FP reasoning**: modeling floats as exact reals gives semantic-only correctness (PTX-in-Lean);
  round-off bounds require extra inductive machinery (TensorLean). Bit-level float reinterpretation
  (fast exp approximations) is out of model.
- **Release discipline**: Cedar's gate (no release unless model/proofs/DRT current) is what keeps the
  whole scheme honest; without it the model rots and DRT parity claims decay.
- **Scope choice**: model components where properties are provable and bugs are expensive (evaluator/
  authorizer/validator); leave parsers to PBT unless a spec-library exists. Don't verify everything.

---

## Sources

All fetched 2026-12-15.

1. AWS Open Source Blog — "Lean Into Verified Software Development" (Hietala, Torlak; Apr 2024) — https://aws.amazon.com/blogs/opensource/lean-into-verified-software-development/ — Cedar VGD process, LOC table (1,673/5,714/24,915), 18-person-day validator proof, termination-checker friction, DRT timings.
2. arXiv:2407.01688 — "How We Built Cedar: A Verification-Guided Approach" (FSE'24 Industry) — https://arxiv.org/html/2407.01688v1 — full VGD detail: 7 proven properties, Table 1 LOC split (prod 15,693 + tests 20,458 + other 31,391), Table 2 DRT targets (21 bugs), Table 3 bug list, Appendix A anti-trophies, ECS fuzz config (4 vCPU/8 GB/6 h daily).
3. GitHub — cedar-policy/cedar-spec — https://github.com/cedar-policy/cedar-spec — repo structure: cedar-lean (formalization+proofs), cedar-drt (cargo-fuzz DRT/PBT), cedar-policy-generators; build/run instructions.
4. dev.to/shrsv — "Lean for Developers: Turn Program Requirements into Theorems" (Oct 2026) — https://dev.to/shrsv/lean-for-developers-turn-program-requirements-into-theorems-1npg — requirement→contract→theorem workflow; Nat≠machine-ints boundary; wrong-spec risk; state-invariant pattern; CI-integrated proof workflow.
5. lean-lang.org — "Aeneas: Bridging Rust to Lean for Formal Verification" — https://lean-lang.org/use-cases/aeneas/ — Rust→Lean functional translation; borrow-checker-as-semantic-input; verify-code-as-is; Microsoft SymCrypt application.
6. arXiv:2605.30106 — "A Rust-to-Lean Verification Pipeline with AI Provers: An Experience Report" (Runtime Verification, May 2026) — https://arxiv.org/html/2605.30106v1 — Charon/Aeneas/Hax + ArkLib/CompPoly + Aristotle/Aleph pipeline on Plonky3/RISC Zero; Aleph closed 2 sorry bounds theorems; AI-prover capability taxonomy; toolchain-drift and extraction-gap documentation.
7. Amazon Science — "Custom policy checks help democratize automated reasoning" (Dec 2023) — https://www.amazon.science/blog/custom-policy-checks-help-democratize-automated-reasoning — Zelkova SMT-based IAM policy analysis (CheckNoNewAccess/CheckAccessNotGranted); automated reasoning as a service pattern (SMT, not Lean — included as Amazon's production reasoning-at-scale datapoint).
8. Anthropic Research — "LLMs are making formal software verification feasible at a much larger scale" (Oct 2026) — https://www.anthropic.com/research/formal-verification — fuzz-test→spec→Rocq proofs at RISC-V binary level: 239 entry points/123 OSS-Fuzz libs/~180M proof LOC/~600k typical; seL4 2 vs 20 person-years; proof-reuse 17% token saving; limitations (spec-vs-reality, trusted components).
9. arXiv:2612.05654 — "TensorLean: Formal Verification of Production GPU Kernels" (Dec 2026) — https://arxiv.org/abs/2612.05654 — Lean 4 PTX semantics; race-freedom+termination first, then functional correctness over reals via SMT, then round-off bounds; 2,078 instances over FlashAttention-2/-3/-4, DeepGEMM, Liger: 1,180 proven, 66 new bugs.
10. arXiv:2611.04447 — "Formalizing PTX in Lean to Prove GPU Kernel Correctness" (SF Tensor) — https://arxiv.org/pdf/2611.04447v1 — Lean PTX memory model (Lustig+mixed-proxy base), oracle-based thread semantics, WGMMA/TMA/mbarrier/shuffle/multi-kernel modeling; 34,034 proof LOC for 454 instructions (~75/instr), 2,629 LOC defs; exact-reals floats; ~75 LOC/instr economics; partial correctness (no termination proof for polling loops).
11. arXiv:2405.14333 — "DeepSeek-Prover" (May 2024) — https://arxiv.org/abs/2405.14333 — 7B model fine-tuned on 8M synthetic Lean 4 statements+proofs; 46.3%/52% miniF2F; 5/148 FIMO — open-weight AI prover datapoint.
12. arXiv:2306.15626 — "LeanDojo: Theorem Proving with Retrieval-Augmented Language Models" (NeurIPS'23) — https://arxiv.org/abs/2306.15626 — open toolkits/data/benchmark (98,734 Mathlib theorems); ReProver retrieval-augmented prover; premise selection as bottleneck.
13. GitHub — mit-plv/bedrock2 — https://github.com/mit-plv/bedrock2 — Coq verified C-like language + RISC-V compiler + Kami processor end-to-end theorem; establish/preserve/use invariant pattern; deliberate non-features (no recursion/function pointers) for stack-space proofs.

### Sources consulted but NOT fetched (claims from snippets only, flagged as such)

- "Lessons from Formally Verified Deployed Software Systems" (ACM 10.1145/3785652) — snippet only: seL4 verification cost ≈ $362/LOC. Not used for any load-bearing claim.
- CertiKOS OSDI'16 PDF (usenix.org) — snippet only: compositional verified concurrent OS kernels; abstraction-layer methodology. Not fetched; no numbers used.
- CakeML (cakeml.org + RealCake mention in U. Michigan dissertation snippet) — site fetch failed (SSL); only snippet datum: RealCake proof scripts ≈8.5k LOC. Not used for load-bearing claims.

---

## Dead ends

- **Intel Arc / SYCL / XMX + Lean verification**: query "Lean formal verification GPU kernel SYCL XMX
  saturation proof" returned TensorLean and the PTX-in-Lean paper (both NVIDIA-PTX-centric) plus one
  irrelevant scraper page (dbaman.com). No source found formalizing Intel GPU ISA, SYCL semantics, or
  XMX throughput/bandwidth-saturation properties in Lean. The GPU-verification methodology transfers,
  but no Arc-specific precedent exists in the fetched literature.
- **cakeml.org direct fetch**: failed with SSL certificate error (Firecrawl SCRAPE_SSL_ERROR); no
  primary CakeML economics numbers obtained. Secondary search results (seL4 "$362/LOC", RealCake
  "8.5k LOC") came from unfetched pages and are recorded above only as flagged snippet-level data.
- **webiano.digital seL4 explainer** ("10,000-line kernel with a million lines of proof", 27,756 lines
  of Isabelle / ~51 person-years claim): fetch blocked ("URL targets a private or internal network
  address"). The 20-person-year figure used here comes from the fetched Anthropic post instead.
- **IronFleet / Vellvm Lean connections**: searches surfaced only passing mentions (Vellvm = LLVM
  semantics via interaction trees, cited in a UPenn dissertation snippet; IronFleet not separately
  investigated beyond one snippet). No fetched source ties either to Lean 4; nothing usable added, so
  no claims made about them in Key findings.
