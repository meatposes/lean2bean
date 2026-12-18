# T004 skill handoff: re-centre lean-software-development-analysis on what Lean is strong at

This brief is for the session that owns the skill `lean-software-development-analysis` (now v1.2.0, at
`<skills>/lean-software-development-analysis/` on the rig, which is the Hermes profile's skill). Read this
brief, then `tests/T003-SKILL-HANDOFF.md` (the v1.2.0 changes), then the skill. Rework the skill and bump it to 2.0.0.
This is a change of purpose, not a patch.

## Why

The skill frames Lean as the way to "prove where this codebase can be improved" for GPU performance. After T001-T003
(lean2bean, iais on two B70s), the evidence says that framing over-promises on speed and under-uses Lean on
correctness.

- **Speed is decided by hardware behaviour, and Lean cannot prove it.** Every one of T003's wasted builds failed on a
  hardware assumption, not on a bug:
  - an out_proj GEMV assumed throughput-bound (it is latency-bound at 64 work-groups);
  - a peer payload assumed to overlap a kernel's reads (data written to peer memory leaves only at the kernel's end);
  - a mail assumed to arrive while its kernel still runs.

  Only microbenchmarks validate these. v1.2.0's G4 already makes that the gate.
- **The perf "theorems" were mostly ceremony.** Even after v1.2.0's repair, the Lean model holds two real theorems.
  The served-round and list-cost models that would decide candidates are still arithmetic.
- **iais's central contract is bitwise output, and Lean is strong exactly there.** Every optimization tried was
  supposed to be bitwise: union MoE, TP_PASSES, EARLY_MAIL, the flag-word gather. Each was checked only after a build,
  by an ids hash. "Bitwise by construction" was claimed by the agent (an LLM) and never proved. The card-to-card
  protocols (`tp_mail.h` mailboxes, `tp_wire.h` stamps and call numbers, the early-mail flag words) are concurrency
  protocols with deadlock and reuse hazards. They are standard targets for invariant proofs.
- The user's reference list of practical Lean workflows for software teams points the same way:
  - invariants on high-risk logic;
  - bitvector and low-level verification;
  - shallow embedding of target code to prove equivalence;
  - gating AI-written code with the kernel check;
  - trimming runtime guards once a property is proved.

## The new split (the core of 2.0.0)

| question | tool | gate |
|---|---|---|
| Does this change keep the bitwise contract (same fp operations in the same order)? | **Lean** (shallow embedding: an expression-tree / operation-sequence equivalence proof) | Before any build of a "bitwise" change. No build ships on "bitwise by construction". |
| Is this card-to-card protocol, or a change to it, safe (no lost or double-taken word, no reuse before empty, no deadlock under the stated dispatch assumption)? | **Lean** (a state-machine model plus invariants; bounded model checking via `decide` / `bv_decide` where the state is finite) | Before any build that touches a crossing, a mailbox, counters or flags. |
| Is an encoding, rounding or dequant routine correct for every input? | **Lean** `bv_decide` / `BitVec` | Before relying on it in a new path; once for existing ones. |
| Can a runtime guard go? | **Lean** invariant proof, then the guard is removed, then an A/B | Optional; small wins in hot paths. |
| How the hardware behaves (throughput or latency bound, overlap, arrival, link rate) | **Microbenchmark** (v1.2.0 G4, the assumption ledger) | Before any build. |
| Speed ceilings and rankings | Arithmetic over calibrated measurements; a **Lean** bound only when it rules a candidate out over the target's own parameters (v1.2.0 G2) | As v1.2.0. |

Make the skill's description and its "What Lean is for" section say this plainly. Lean's job here is to make each
optimization **safe to try cheaply**: proved equivalent and proved protocol-safe before building, so only the speed
question is left to measure. It does not find the speed.

## Concrete changes to the skill

### S1. Rewrite the purpose and description
Something like: "Use when changing performance-critical code under a correctness contract (bitwise output,
concurrency protocols): prove each change preserves the contract in Lean 4 before building, validate hardware
assumptions with microbenchmarks before building, then measure. Lean bounds speed only where a bound rules a
candidate out." Keep the trigger words for GPU optimization, but stop promising that proofs locate speed-ups.

### S2. New procedure section: the equivalence gate (E-gate)
For any change claimed to keep the output bit-identical:
1. **Shallow embedding of the reference and the change.** Model each kernel's arithmetic as a Lean term over an
   abstract `Float32` type with opaque operations (`fadd`, `fmul`, `fma`, `rne_bf16`, `cvt`) and **no** algebraic laws.
   Associativity and commutativity must not be assumed, so only the same tree in the same order is equal.
2. **Generate the terms from the code's loop structure as Lean functions** (the reduction order, the split-K tree,
   the slot order), parameterized by the shape constants: M, K slices, slots, tiles, passes.
3. **Prove the reference term = the changed term for all shape values in range,** by structural induction or `decide`
   over finite ranges.
4. **No proof, no build.** A proof failure is a finding: the change is not bitwise, and the user decides whether
   "judged, not bitwise" is acceptable (as bf16 mail was).
5. **Record:** the theorem name goes in the prediction's ledger block, and the build log cites it.

Worked targets for the first run, so the procedure has examples:
- `TP_PASSES` (T003, gemm_sm out_proj): each chunk's column sums equal the one-pass kernel's.
- The `EARLY_MAIL` gather: the tile's sum over slots in the gathering work-group equals `q4_fin_mail_col`'s chain.
- The union MoE: per pair, the same `tile_dot` chain as the per-row form (iais's own claim in `q4_moe_union.cl`).
- gemm_sm's Property R: a row's output is independent of M and of the other rows.

### S3. New procedure section: the protocol gate (P-gate)
For any change to a crossing or a shared-memory handshake:
1. Model the protocol as a transition system: per-card program counters, the box and flag words, the in-flight store
   set, the dispatch-order assumption.
2. State the invariants:
   - every word is taken exactly once;
   - a box is empty before its next fill;
   - no read of a stale stamp is accepted;
   - progress: under the stated dispatch and residency assumption, every waiter is eventually released.
3. Prove them by induction over transitions, or by `decide` over a small finite instance (2 cards, 2 tiles, 2 slots)
   plus a parametricity argument.
4. **Any hardware assumption the proof needs is a ledger row** that a microbenchmark must validate. Example: "stores
   become visible to the peer no later than the kernel's end". That is A-006 from T003, measured and true on the rig.
   Another: "work-groups dispatch in linear id order".

Worked targets:
- `tp_mail.h`: the mailbox's emptiness and single-take invariants, and the reuse rule ("the next call into the same
  box must come after another crossing that waited for the peer's words").
- `tp_wire.h`: call numbers, stamps and flags, including the "stale stamp re-read" case the code documents.
- The early-mail flag-word gather: deadlock-freedom given "the gathering work-group is dispatched last of its tile".

### S4. New procedure section: bitvector routines (B-gate)
`bv_decide` / `BitVec 32` proofs, once each, for the encodings and roundings the protocols and kernels rely on:
- the mail word: `~bits`, with 0 as empty and the NaN `0xFFFFFFFF` sent as canonical, round-trips for every
  non-0xFFFFFFFF pattern;
- the bf16 pair packing (`MAIL_BF16`, `TP_WIRE_BF16`) and its NaN case;
- `rne_bf16`, round-to-nearest-even: agreement with a reference specification for all 2^32 inputs;
- int4 `pair_bf16`: the exact bf16 integer q - 8 for all 16 nibbles.

### S5. Guard trimming (optional section)
After a P-gate or B-gate proof, list the runtime guards the proved invariant makes redundant:
- `spin_limit` timeouts that cannot fire under the invariant, kept only as a hardware-fault guard;
- `min(r, n - 1)` clamps;
- NaN canonicalization where the input is proved non-NaN.

Each removal is a normal candidate: assumption ledger, prediction, A/B.

### S6. Demote the performance-model sections
Keep v1.2.0's G1 (scope review), G4 (mechanism gate with the assumption ledger), G5 (discriminating measurement) and
G6 (repair). They are about measurement discipline and they work.

Reframe G2 / G3:
- A Lean performance theorem is optional, and is written only when it **rules a candidate out over the target's own
  parameters**. Example: `split_saving_le`, the AM-GM bound on cutting a sender into launches.
- Rankings and sensitivity may be plain calibrated arithmetic, scripts included. Say so honestly in the report.

Remove any wording that implies the proofs find speed.

### S7. Success criteria (rewrite)
A run passes if:
1. Every bitwise-claimed change that was built had an E-gate proof first.
2. Every protocol-touching change that was built had a P-gate proof first.
3. Every hardware assumption a build relied on was validated by a microbenchmark first (G4).
4. Every speed claim was a registered prediction tested by A/B (≥5 runs an arm).
5. Misses were followed by G5 / G6.

A run with no speed gain but proved-safe candidates and honest kills passes. A run that built an unproved "bitwise"
change fails, whatever its speed.

### S8. Delegation
Lean proofs (E, P, B gates) are Claude's. Hermes runs measurements from a fixed brief that names the ledger ids.
Hermes's primary model must not author the proofs; it loops and leaves `sorry`.

## First run under 2.0.0 (so the analysis session can start right away)

Ordered by what de-risks the next optimization attempt most:
1. **B-gate on the mail word encoding.** `bv_decide` over `BitVec 32`. Cheap, and it validates the toolchain path for
   bitvector work.
2. **P-gate on `tp_mail.h`**, the mailbox used by every MoE crossing: emptiness, single take, the reuse rule.
3. **E-gate framework:** an opaque-float expression type plus a generator for "sum over slots in order k" and
   "split-K tree of width S". First proofs:
   - the EARLY_MAIL gather equals `q4_fin_mail_col`;
   - `TP_PASSES` chunks equal the one-pass kernel.

   Both were built in T003 without proofs and checked by hash afterwards. The proofs show whether the framework
   would have certified them before the builds.

## Files and constraints

- **Project:** `<repo>/case-studies/iais` on the rig (Lean at `Lean/`, lib `Lean2Bean`, the toolchain as in
  the skill), with a copy on a second host.
- **iais source:** `<iais-src>` (branch `l2b-opt`, local commits only):
  - `src/kernels/tp_mail.h`, `tp_wire.h`, `gemm_sm.cl`;
  - `src/kernels/qwen4exp/q4_moe_union.cl` (the EM_* arms are research variants);
  - `src/kernels/bf16.h` (`rne_bf16`).
- **Ledgers:** `PREDICTIONS.md` and `ASSUMPTIONS.md` are append-only. P-001's block is never edited.
- **Rig rules:**
  - iais-serve on cards 0+1 must end every window serving;
  - do not stop xmxmon;
  - do not touch GPU2-4 or their containers;
  - no lab hostnames in public repos;
  - never print config values or secrets.
- **The user decides:** deploying `iais:1.9.1-l2b2`, and resetting `l2b-opt`.

## Status (2026-12-16)
The skill is now **v2.0.0** (S1–S8 applied; the backup is `SKILL.md.bak-v1.2.0-*`). New reference: `references/lean-patterns.md`, with compiled E/P/B skeletons. The prediction template gained Correctness-gates and Output-hash fields.

Additions beyond the brief, found while checking it:
- **`bv_decide` axiom.** On v4.37.0-rc2 it adds `<thm>._native.bv_decide.ax_*` (a compiled LRAT check) whenever the SAT solver is used. The skill allows it for B-gate theorems only, and the report must name it.
- **Contraction.** OpenCL allows FP contraction by default. iais turns it off (`FP_CONTRACT OFF`) only in some files, and in `gemm_sm.cl` only from line 703. The E-gate must state the contraction state of the region it covers; where contraction is on, it needs an assumption row and an ISA or hash check.
- **`rne_bf16` and NaN.** It documents "NaN not expected", so the B-gate proves it over non-NaN inputs, and separately what a NaN input produces. The spec is IEEE RNE defined by cases, not the same add-and-shift.
- **The hash check stays.** A proof covers the model and the output hash covers the gap to the code. A mismatch after a passing proof is a MISS of the embedding, handled by G6.
- **Citations.** Every modelled step cites the source `file:line`.
