---
name: lean-software-development-analysis
description: Use when changing performance-critical code under a correctness contract (bitwise-identical output, card-to-card or shared-memory protocols, bit encodings). Prove in Lean 4 that each change keeps the contract before building it, validate the hardware assumptions with microbenchmarks before building, then measure the speed with a registered prediction and an A/B. Lean bounds speed only where a bound rules a candidate out. Typical asks are "is this optimization safe / bitwise", "is this mailbox / flag protocol deadlock-free", "which optimization is worth trying", a GPU kernel or tensor-parallel crossing change. Covers Intel Arc / SYCL / OpenCL / XMX / PCIe, the reference B70/B50 rig, iais and the lean2bean project.
version: 2.1.0
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [lean, formal-verification, theorem-proving, gpu, sycl, opencl, bitwise, concurrency, performance]
    category: devops
    related_skills: []
---

# Lean Software Development Analysis

**Lean's job here is to make each optimization safe to try cheaply.** Before a change is built, prove that it keeps the output bit-identical (E-gate), that any card-to-card protocol it touches is safe (P-gate), and that the bit encodings it relies on are correct (B-gate). Validate hardware behaviour with microbenchmarks (G4). Then the only open question is speed, and that is settled by a registered prediction and an A/B.

**Lean does not find speed.** Speed depends on how the hardware behaves (throughput or latency bound, overlap, arrival time, link rate), and Lean cannot prove that. In T003 every wasted build failed on a hardware assumption, not a bug. Rankings are calibrated arithmetic. A Lean performance theorem is written only when it rules out a candidate over the target's own parameters.

Reference case study: `case-studies/iais/` in this repo (history: v1.x framed Lean as the way to locate speed-ups; T001–T003 showed it over-promised on speed and under-used Lean on correctness, see `case-studies/iais/tests/T003-SKILL-HANDOFF.md` and `T004-SKILL-HANDOFF.md`).

**Setup.** One project directory per target, laid out like `case-studies/iais/`: `PREDICTIONS.md`, `ASSUMPTIONS.md`, `DEAD_ENDS.md`, `calibration/`, `bench/`, `tests/`, and a Lean 4 + Mathlib project in `Lean/` (lib `Lean2Bean`, toolchain v4.37.0-rc2, Mathlib pinned in `Lean/lake-manifest.json`). Use one elan install and one `.lake` cache per project; if a second agent shares the project, it shares the toolchain too. Paths written as `<placeholder>` in the case study are site-specific.

## The split: which tool answers which question

| question | tool | gate |
|---|---|---|
| Does this change keep the bitwise contract (same fp operations in the same order)? | **Lean**: shallow embedding as an opaque-float expression tree, plus an equivalence proof | **E-gate**, before any build of a change claimed bitwise |
| Is this card-to-card protocol, or a change to it, safe (no lost or double-taken word, no reuse before empty, no stale stamp accepted, no deadlock under the stated dispatch assumption)? | **Lean**: transition system + invariants; `decide` on a small finite instance | **P-gate**, before any build touching a crossing, mailbox, counter or flag |
| Is an encoding, rounding or dequant routine correct for every input in its domain? | **Lean**: `BitVec` + `bv_decide` | **B-gate**, before relying on it in a new path; once for existing ones |
| Can a runtime guard go? | **Lean** invariant proof (P/B), then a normal candidate (G4, prediction, A/B) | optional |
| How does the hardware behave? | **Microbenchmark** + the assumption ledger | **G4**, before any build |
| What are the speed ceilings, and how do candidates rank? | Calibrated arithmetic (scripts are fine). A **Lean** bound only when it rules a candidate out over the target's own parameters | G1, G3 |

## Terms

- **Build**: a code change to the target for a candidate, plus its deploy. Instrumentation (stamps, counters, a diagnostic arm) is a *measurement*, but it is still limited by G5.
- **Contract**: what the target guarantees about its output and its protocols. For iais: bitwise-identical ids and logits for the same input, whatever the batch, M or TP split, plus the mailbox and wire protocols in `tp_mail.h` / `tp_wire.h`.
- **Bitwise-claimed change**: any change described as "bitwise", "same result", "same order" or "by construction". If unsure, it is one.
- **Assumption**: a claim about how the hardware, compiler or runtime behaves that a proof or a predicted delta depends on. It goes in `ASSUMPTIONS.md` and is validated by measurement.
- **Fitted parameter**: a value solved backwards from the measurement it is used to predict (T003's `wt`). It counts as an open assumption, never as calibration.
- **Headline theorem**: a theorem that a gate, a ranking or a prediction relies on. Everything else is a lemma.

## Procedure (in order; GATE = hard stop)

1. **Read state.** Read `PREDICTIONS.md`, `ASSUMPTIONS.md`, `calibration/`, `DEAD_ENDS.md` and the target's Lean modules (`Lean/Lean2Bean/<Target>/`). A `@[deprecated]` theorem is retired; do not use it.
2. **GATE G1, scope review.** Before picking what to optimize, model the served metric end to end, as arithmetic in the test write-up.
   - For speculative decoding (DFlash): `served tok/s = accepted ids per round ÷ (draft + verify + commit + gaps)`. Acceptance, rows per list and batch are components too.
   - For each component, give its share of the metric and its sensitivity. Pick the largest *reachable* share, and say in writing why larger ones were skipped.
3. **Classify the candidate change.** Write down which gates it triggers:
   - E if it is bitwise-claimed;
   - P if it touches a crossing, mailbox, flag, counter, stamp or the dispatch order a wait relies on;
   - B if it adds or changes an encoding, rounding or dequant;
   - G4 always: every build rests on hardware assumptions.

   A change can trigger all four. Do the cheap correctness gates first; they kill candidates fastest.
4. **GATE B-gate, bitvector routines.** Follow `references/lean-patterns.md` § B.
   - Model the routine over `BitVec` exactly as written: wraparound, shifts, the canonical-NaN substitution.
   - The specification must be **independent** of the code, for example IEEE round-to-nearest-even defined by cases. Never the same add-and-shift restated.
   - The domain is the code's **documented precondition**. `rne_bf16` says "NaN not expected": prove it for non-NaN inputs, and prove separately what happens on NaN (wrap or not), so a caller that can pass NaN is caught.
   - Prove with `bv_decide` when the problem is finite or preprocessing closes it.
     Variable-width `BitVec` division can make SAT search exponential even with
     a larger timeout; in that case use an independent Nat specification and
     bridge through `BitVec.toNat_mul`, `BitVec.toNat_add`, `BitVec.toNat_udiv`,
     and `BitVec.toNat_umod` with explicit no-wrap hypotheses. Check axioms under
     the B-gate policy below.
5. **GATE E-gate, bitwise equivalence.** Follow `references/lean-patterns.md` § E.
   1. **Check contraction first.** Floating-point contraction lets the compiler fuse `a*b+c` into an `fma`, and OpenCL C allows it by default. iais sets `#pragma OPENCL FP_CONTRACT OFF` only in some files, and in `gemm_sm.cl` only from line 703 on.
      - If the region under change has contraction ON, a source-level proof does not cover it. Either turn contraction off in that region (a change of its own), or write an assumption ("IGC contracts both variants identically"). Validate it with an ISA diff or an output hash on a sweep.
      - Write the contraction state into the theorem docstring.
   2. **Shallow-embed the reference and the change** as `FExpr` terms. `FExpr` is an opaque-float expression tree (`add`, `mul`, `fma`, `rne16`, `cvt`, leaves) with **no algebraic laws**: equal trees means the same operations in the same order.
      - Generate the terms from the code's loop structure as Lean functions (reduction order, split-K tree, slot order, passes, tiles), parameterized by the shape constants.
      - Every modelled step cites the source as `file:line`. The proof covers the model; the citation is how a reviewer checks that the model is the code.
   3. **Check the model against the code before proving.** `#eval` both terms under a `Float32` instance of `FOps` (`references/lean-patterns.md` § E) on one dumped input, and compare the bits with the kernel's output on the same input. A mismatch means the embedding is wrong. This catches it in minutes instead of at the post-build hash.
   4. **Prove reference = change** for every shape in range, quantified over every `FOps` (so no float law can be used). Use structural induction for the general case, and `decide` for concrete shapes as a smoke test. Pair it with a **mutant** theorem: a plausible wrong version (reordered, other partition, other tie-break) is provably *not* equal.
   5. **No proof, no build.** A failed proof is a finding: the change is not bitwise. Stop and ask the user whether "judged, not bitwise" is acceptable, as it was for bf16 mail. Log the answer.
   6. **Record** the theorem name in the prediction block. After the build, the output-hash check still runs: the proof covers the model, and the hash covers the gap between model and code. A hash mismatch after a passing proof means the embedding is wrong. Repair it under G6.
6. **GATE P-gate, protocol safety.** Follow `references/lean-patterns.md` § P.
   1. Model the protocol as a transition system:
      - per-card program counters;
      - box and flag words;
      - the **set of in-flight stores** (plain stores are not instantly visible to the peer);
      - the reader's load scope;
      - the call numbers and stamps;
      - the dispatch-order assumption.
   2. State the invariants:
      - every word is taken exactly once;
      - a box is empty before its next fill (the reuse rule);
      - no stale stamp or word is accepted;
      - progress: under the stated dispatch and residency assumption, every waiter is eventually released.
   3. Prove the invariants by induction over transitions. Prove progress (no deadlock) by `decide` over a small finite instance (2 cards, 2 tiles, 2 slots, 2 calls), plus a written argument for why larger instances behave the same. If that argument is weak, prove the general case.
   4. Every hardware or compiler fact the proof needs is an `ASSUMPTIONS.md` row validated by microbenchmark under G4. Examples:
      - "stores become visible to the peer no later than the kernel's end" (A-006, validated in T003);
      - "work-groups dispatch in linear id order";
      - "a system-scope relaxed load does not return a line older than X".
   5. No proof, no build.
7. **Calibrate.** Look up the calibration key (below). If no vector exists or a trigger fires, run `references/calibration.md` and write `calibration/<key>.json`.
8. **GATE G4, mechanism gate.** List every hardware or compiler assumption that the predicted delta *and* the E/P proofs depend on.
   - Each gets a row in `ASSUMPTIONS.md` (`references/assumption-ledger.md`), and appears in Lean as a named hypothesis `hA<NNN>` wherever a theorem uses it.
   - Validate each with the **cheapest measurement that could falsify it**: a microbenchmark, a stamp or a diagnostic arm, never the full build. A matching GB/s number is not validation. A regime claim needs a sweep.
   - A falsified assumption kills the candidate as modelled. Log it in `DEAD_ENDS.md`, no build.
   - Proceed only when all assumptions are validated, plus at most **one** `open-risk` named as the prediction's main falsifier. Two or more open risks need the user's recorded OK.
9. **Rank (G3, demoted).** Rank candidates by calibrated headroom and a sensitivity pass: which parameter must move (launches, bytes, serial-path length, crossings), whether a feasible change moves it, and what that predicts.
   - Plain arithmetic is the default; say so in the report.
   - Write a Lean performance theorem only if it **rules a candidate out over the target's own parameters**, like `split_saving_le` (AM-GM on cutting a sender into launches). Its docstring needs a `Rules out:` line.
   - A rearranged inequality (`min a b ≤ a`) is not a headline theorem. Never write wording that suggests the proofs found the speed-up.
10. **Register the prediction BEFORE measuring.** Append to `PREDICTIONS.md` (`references/prediction-ledger.md`):
    - metric, baseline, predicted value with an interval;
    - the E/P/B theorem names;
    - the assumption ids, with their status;
    - the calibration key.
11. **Build and measure A/B** on the same rig with the same key.
    - Pin the target card first: workload mask/selector → host GPUn → xmxmon device (`references/rig-example.md`).
    - Run ≥5 runs per arm after warm-up. Report median and spread.
    - Run the output-hash check on the change.
12. **Verdict.** HIT, or MISS. After a MISS, before any new prediction:
    - **G5, one discriminating measurement.** Write each competing hypothesis as a model variant, and derive the single measurement on which they disagree most. Check that it is valid by design: it must measure the mechanism, not something nearby. Run it before any build or a second diagnostic. If it costs as much as a build, ask the user. One-hypothesis-per-build diagnosis is not allowed.
    - **G6, repair.** In this order:
      1. Name the wrong term or assumption, and append its new status to `ASSUMPTIONS.md`.
      2. Fix the Lean model: add the term, or retire a falsified theorem with `@[deprecated "falsified by P-NNN: <reason>" (since := "<date>")]`.
      3. Rebuild. Recheck axioms. The build log must show no "has been deprecated" warnings from a headline theorem.
      4. Re-derive the ranking.
      5. Name the repair in the missed prediction's result block, and log the dead end in `DEAD_ENDS.md`.
    - An output-hash mismatch is also a MISS, of the E-gate model. Repair the embedding the same way.
13. **Report.** Include:
    - the gates each candidate passed, with theorem names;
    - the assumptions and their status;
    - predicted vs measured;
    - the candidates killed without a build, and what killed each (a proof failure, a falsified assumption, a ruling-out bound);
    - which rankings are arithmetic and which are proved;
    - the model boundary.

### Optional: guard trimming
After a P-gate or B-gate proof, list the runtime guards the proved invariant makes redundant:
- `spin_limit` timeouts that cannot fire under the invariant. Keep one as a hardware-fault guard unless the user says otherwise.
- `min(r, n - 1)` clamps.
- NaN canonicalization where the input is proved non-NaN.

Each removal is a normal candidate: G4, prediction, A/B.

### Branch comparison (no new build)
When asked to compare a target repo's branches, no measurement is implied; the deliverable is the coverage map:
- Map lineage first: `git merge-base` and branch containment (`git log <tip> ^<base>`, `git branch --contains`). A tuning branch can be an ancestor of a later branch's tip, so branch names do not imply independent lines; a branch whose work was merged back into main carries into every branch cut after the merge.
- Per branch: tip, base (merge-base with the mainline), unique commits, diff stat, and the claims its commit messages make.
- **Hunk coverage.** For each branch, list every diff hunk in the kernels and the hot path, and map it to a theorem, an `ASSUMPTIONS.md` row, or "out of scope: <reason>". Do not stop at the operation that is easiest to prove. Example: iais `df_candidate.cl` SG 32→16 changes the max reduce, the argmax index tie-break (`sub_group_reduce_min`), the per-sub-group top-k threshold `C/(WG/SG)` and the uint scans. A theorem about the max alone leaves three hunks uncovered.
- Map each claim to both halves: the measurement (ledger prediction + result, hash check) and the proof (theorem covering the structural hypothesis the change rests on — rowwise independence, tree invariance under partition or list restructuring, reduction-tree invariance under sub-group size). A commit message saying "bitwise" is certified only when both exist; a structural hypothesis with no theorem is a coverage gap to fill, not a certified claim.
- Report as a per-branch table: base, tip, delta, claim, theorem names, measured result, and a hunk-coverage count (covered / total).
- **Path or call-graph differences are not Lean work.** A `decide` over a hand-copied list of steps or file names restates the diff (`leancheck` fails a file made only of those). Lean adds value when the theorem ranges over what the code ranges over: every shape, input, partition or interleaving.

## Lean rules

- **Axioms, E/P gates and performance theorems:** `#print axioms` shows only `propext`, `Classical.choice`, `Quot.sound`. Reject `sorryAx`, `Lean.ofReduceBool` and any project `axiom`. No `native_decide`.
- **Axioms, B-gate:** `bv_decide` checks the SAT solver's LRAT certificate by compiled evaluation. When it needs the solver, `#print axioms` also shows `<thm>._native.bv_decide.ax_*`. Checked on v4.37.0-rc2: `put_nonzero` showed it; `roundtrip` was closed by preprocessing and showed none. That axiom is **allowed for B-gate theorems only**, and the report names it: it means trusting the Lean compiler as well as the kernel. Nothing else extra is allowed.
- Hardware and compiler facts are hypotheses `hA<NNN>` tied to ledger rows, never `axiom`s.
- `FExpr` has no laws. Never add commutativity, associativity or `fma = mul + add` lemmas to it: they would prove non-bitwise changes "equal".
- Retire falsified theorems with `@[deprecated]` (G6), and don't leave them standing.
- **Every headline theorem has parameters** the code varies (shape, M, SG, input words, schedule). Statements about literals transcribed from source, closed by `decide`/`rfl`, are smoke tests and never headlines.
- **Every headline theorem has a mutant** that the same model rejects (`references/lean-patterns.md`, "Mutants").
- **Abstract results need an instance bridge.** A theorem over a lattice, a ring or ℝ says nothing about kernel floats until a bridge lemma ties it to the actual operation, with NaN, signed zero and rounding as explicit hypotheses.
- **Validate with `scripts/leancheck.py`** (warnings, axioms, statement diff against the brief, `hA` binders, a quantified theorem). It runs as `lake env lean`; an unused-binder warning is a failure, not noise.
- Prefer kernel-checked tactics (`decide`, `omega`, `simp`, `induction`, `linarith`, `bv_decide` under its policy) over SMT oracles. In ProofWright's study, SMT checkers were unstable on 17% of cases.

## Success criteria (a run PASSES only if all hold)

1. Every bitwise-claimed change that was built had an E-gate proof first, with the contraction state stated.
2. Every protocol-touching change that was built had a P-gate proof first.
3. Every encoding or rounding a new path relies on has a B-gate proof over its documented domain.
4. Every hardware or compiler assumption a build or proof relied on was validated by microbenchmark first (G4), except at most one flagged open-risk.
5. Every speed claim was a registered prediction tested by A/B (≥5 runs per arm).
6. Misses, output-hash mismatches included, were followed by G5/G6 before the next prediction.
7. Every theorem cited in a gate, ledger or report passed `scripts/leancheck.py` and the lead's statement checks, whoever wrote it.

A run with no speed gain but proved-safe candidates and honest kills **passes**. A run that built an unproved "bitwise" change **fails**, whatever its speed. A proof with no measurement is not a speed result. A measurement with no registered prediction is not a result.

## First run under 2.0.0

Ordered by what de-risks the next optimization attempt most:

1. **B-gate on the mail word** (`tp_mail.h` `mail_put` / `mail_take`):
   - every sent word is non-zero;
   - `~word` round-trips every pattern except `0xFFFFFFFF`, which arrives as `0x7fc00000`.

   Then the bf16 pair packing (`MAIL_BF16`, `TP_WIRE_BF16`) with its NaN case, `rne_bf16` against an independent RNE spec on non-NaN inputs plus its NaN behaviour, and int4 `pair_bf16` (exactly q − 8 for all 16 nibbles).
2. **P-gate on `tp_mail.h`:**
   - emptiness;
   - single take;
   - the reuse rule ("the next call into the same box comes after another crossing that waited for the peer's words");
   - the alternating two-box case (`tp.cl` `tp_mail`).

   Model the facts the code documents: sender plain stores, reader system-scope relaxed loads, `box[a] = 0` written back with a plain store, and timeouts recorded in `state`. Then `tp_wire.h`: call numbers, stamps, the documented stale-stamp re-read.
3. **E-gate framework:** `FExpr` plus generators for "sum over slots in order" and "split-K tree of width S". First proofs:
   - the `EARLY_MAIL` gather equals the `q4_fin_mail_col` chain;
   - the `TP_PASSES` chunks equal the one-pass `gemm_sm` out_proj;
   - gemm_sm's Property R: a row's output is independent of M and of the other rows.

   The first two were built in T003 without proofs and checked by hash. The proofs show whether the framework would have certified or stopped them.

Source: upstream iais, https://github.com/urakozz/intel-arc-inference-server (the case study's `l2b-opt` branch holds local research commits that are not published). Files: `src/kernels/tp_mail.h`, `tp_wire.h`, `gemm_sm.cl`, `bf16.h`, `qwen4exp/q4_moe_union.cl` (the EM_* arms are research variants).

## Calibration policy & re-validation triggers

A calibration vector is a set of measured values, each with its ratio to the datasheet value, cached under `key = (machine_id, driver_version, toolchain_version, workload_class)`:
- `machine_id` = the **set** of cards as GPUn + BDF + SKU, plus PCIe topology (root port, switch, generation) and TP degree.
- `driver_version` = xe module + Level Zero / compute-runtime.
- `toolchain_version` = oneAPI / icpx / ocloc + framework build or image tag.
- `workload_class` = bandwidth / compute / latency / issue / interconnect.

Triggers:
1. A key change requires a new vector.
2. |predicted − measured| / measured > tolerance, which is 10% or 2× the run-to-run spread, whichever is larger. Recalibrate and split the class finer, but structural errors still go through G6.
3. TTL is 30 days, and the vector also expires after any BIOS, firmware or riser change.

Never reuse a vector across a key change. A fitted parameter never goes into a vector.

## Key formulas (for G1 and G3 arithmetic)

- Roofline: `attainable ≤ min(peak_compute, peak_bw × AI)`.
- Little's law: `in-flight = latency × throughput`.
- Decode ceiling: `tok/s ≤ BW_eff / bytes_read_per_token`.
- TP all-reduce (ring, N ranks, S bytes): `2(N−1)/N · S` per rank, bounded by the slowest link.
- Speculative decoding: `served tok/s = E[accepted per round] / (T_draft + T_verify + T_commit + gaps)`.
- Serial path (latency-bound): `T ≥ Σ over the dependent chain of (launch + latency + transfer)`.

## Rig facts (reference rig: 4× Arc Pro B70 behind a Gen3 PEX9781 switch; measured there, re-validate on yours)

- Data a kernel writes to peer memory reaches the peer only after the kernel ends: 13–30 µs after issue (T003 window M). In-kernel peer stores do not overlap compute. Re-validate after any driver change.
- At one request, decode is latency-bound: serial path, launches, crossings.
- A system-scope atomic store per word cost 62.3 µs, and plain stores plus a release fence 26.6 µs. Volatile loads read stale words. (`tp_mail.h`, measured by iais.)
- Use Level Zero metrics for GPU counters (the reference rig used xmxmon, a local Level Zero exporter), not `intel_gpu_top` (xe driver). Pin the card through `references/rig-example.md`.

## Pitfalls

- **Model ≠ code.** An embedding proof is only as good as its `file:line` citations. A reviewer checks them, and the output hash backs them up.
- **Contraction.** A source-order proof is void where `FP_CONTRACT` is on.
- **Circular specs.** A B-gate spec that restates the implementation proves nothing.
- **Domains.** Prove over the documented precondition and state what happens outside it; when `bv_decide` returns a counterexample, refine the precondition before increasing the timeout because the counterexample usually exposes a missing domain constraint.
- **Ceremony.** `#print axioms` passes trivial and vacuous theorems. The checks that catch them are the "rules out" test, the mutant, and `leancheck`'s unused-binder failure. Example from T008: `barrier_tree_invariance` concluded `fin ≠ fin'` from its own hypothesis `fin' k = fin k + lat`, with its two schedule hypotheses unused; the build was reported "clean" over the linter warnings.
- **Prose assumptions** decide outcomes unseen; ledger them (G4).
- **Stale model.** Explaining a miss is not repairing it (G6).
- **Diagnostic sprawl.** Use one discriminating measurement (G5), not seven one-hypothesis benches.
- **Enumeration.** Container `ZE_AFFINITY_MASK` renumbers from 0, and DRM cardN is offset from GPUn. Map everything through the rig table.
- **sysfs PCIe width per hop misleads.** Reason from the root port and the switch.
- **Real-number proofs ≠ floating-point behaviour.** Use `FExpr` for bitwise claims, and explicit round-off bounds otherwise.
- **Never promise timing proofs.**

## Delegation (proof author ↔ measurement agent)

The reference run used Claude Code as the proof author and a Hermes Agent instance on a local 35B-A3B model as the measurement agent.

- **Claude:**
  - E, P and B gate proofs;
  - embeddings and their citations;
  - the scope review;
  - assumption lists and discriminating-experiment design;
  - verdicts and repairs.
- **Hermes:** measurements and A/B runs from a fixed brief that names the ledger ids, plus builds, deploys and metric scraping.
- Steerable or long work goes to a visible gateway session. Small bounded steps (≤3 items, fixed file list) can go to Kanban.

### Delegated Lean authoring

Any agent or subagent may write Lean, whatever its model. Authorship confers no trust. A theorem counts (in a gate, a ledger row or a report) only after the **lead agent** has validated it. The report names who wrote each file and who validated it.

- **Statement-first briefs (preferred).** The lead writes each headline theorem's statement: signature, docstring with `file:line` citations and the `hA<NNN>` binders, body `sorry`. It also writes the mutant theorem (below). The delegate fills proofs and may add lemmas, but must not edit a headline statement. Kernel-checked proofs need no review. Statements are where vacuity gets in, so the lead keeps them.
- **Delegate-written statements** (exploration, or a lead without the context) are allowed. Treat them as proposals and run the statement checks below before relying on any of them.
- **Bound the brief:** one file, the named theorems, a time or call budget. A child cut off mid-run (for example by a repetition detector) leaves a partial file. It goes through the same validation.

**Validation, by the lead, on every file before any theorem in it is cited:**
Run `scripts/leancheck.py <file>[:<brief>]` for checks 1–3 and the binder half of 4; it exits non-zero on any failure. Then:
1. `lake env lean <file>` prints **no warnings**. An unused-variable warning on a theorem binder means that hypothesis, often an `hA<NNN>` or a schedule, is not doing any work. Also reject `sorry` and deprecation warnings.
2. `#print axioms` passes the Lean rules axiom policy for every theorem. Reject any project `axiom`, including opaque functions declared as axioms to stand in for code.
3. Headline statements match the brief exactly (diff them).
4. Each headline statement passes the statement checks:
   - **Relational:** an E-gate theorem equates the reference model and the change model, both generated from code. A property of one variant only (disjoint leaves, say) is a lemma.
   - **Quantified:** it ranges over a parameter the code varies (shape, M, SG, inputs, interleavings). A `decide`/`rfl` fact about literals transcribed from the code is at best a smoke test.
   - **Hypotheses used and ledgered:** every `hA<NNN>` the docstring names is a binder, and rule 1 shows it is used. If the conclusion follows from one hypothesis restated, the theorem is vacuous.
   - **Instance bridge:** a theorem stated over an abstract structure (lattice, ring, ℝ) is applied to the actual operation, with the conditions that make the instance valid (NaN, signed zero, rounding) stated as hypotheses.
   - **Mutant fails:** the paired mutant theorem proves that a plausible wrong version of the change (reordered, other tie-break, other partition) is *not* equal under the same model. If the model cannot tell the mutant from the change, the theorem certifies nothing.
5. **Failing file:** the lead either repairs it or discards it, then reruns 1–4 on the result. A proof the lead rewrote counts as lead-authored.

## Economics

Cedar: model + proof ≈ 0.3× production LOC (~1:3.4). A B-gate proof takes minutes, an E/P proof hours, a build plus a test window hours. T003 spent about ten builds on candidates that proofs and microbenchmarks could have stopped or certified first. Start each target with the B-gate, then P, then E.

## Artifacts

- `PREDICTIONS.md`: prediction ledger (append-only; P-001's block is never edited)
- `ASSUMPTIONS.md`: assumption ledger (append-only; a status change is a new line)
- `DEAD_ENDS.md`, `calibration/<key>.json`, `tests/T00N-*.md`
- `Lean/Lean2Bean/<Target>/`: `Bits*.lean` (B), `Proto*.lean` (P), `Equiv*.lean` (E), `Perf*.lean` (rule-outs only); the shared `FExpr` lives in `Lean/Lean2Bean/Core/FExpr.lean`
- `scripts/leancheck.py`: the lead's validation of a proof file
- References: `references/lean-patterns.md` (E/P/B skeletons, mutants, partition-invariant reductions), `references/assumption-ledger.md`, `references/prediction-ledger.md`, `references/calibration.md`, `references/rig-example.md`, `references/lean-toolchain-bootstrap.md`
