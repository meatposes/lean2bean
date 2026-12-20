# T008 - iais branch comparison (2026-12-20)

Compared the five tuning branches in `<agent-data>/projects/iais/src` against their bases, and certified
the structural claims each branch's "bitwise" wording rests on, in
`Lean/Lean2Bean/Iais/BranchDiff.lean`.

## Lineage

```
main e419ba2d (1.9.1) ──> l2b-rel 62d78760 (side-by-side lists by default) ──> l2b-t006 34a2e514
tag v1.10.0 b069819d ──(merge)──> l2b-v110 02388c71   [production: iais:1.10.0-l2b8-sg16]
l2b-rel ──> l2b-opt feb9443b (research variants, not in the production line)
```

l2b-v110 contains 62d78760 and 8211fb3c (PAD default) but not 34a2e514 (DOWN1).

## Per-branch comparison

| branch | tip | base | delta | claim | theorem | measured (ledger) |
|---|---|---|---|---|---|---|
| tag v1.10.0 | b069819d | main | - | baseline (SG 32 in df_candidate.cl:8) | - | - |
| l2b-rel | 62d78760 | main e419ba2d | 24 files, +455/-36; side-by-side lists by default | bitwise | `rowwise_leaves`, `rowSlots_disjoint`, `rowwise_indep` (E-gate); `barrier_tree_invariance` (P-gate, schedule side) | P-024: decode -3.6%, 1-4 row verify -1.9..-3.6%; P-025: served c1 +1.4% vs prod l2b4; P-026 |
| l2b-t006 | 34a2e514 | l2b-rel 62d78760 | 3 files, +86/-4; PAD default + DOWN1 | bitwise ("each row's chain and tree are the same") | `rowwise_leaves` (per-row tree under both partitions: chain over the row's own operands), `rowSlots_disjoint` (DOWN1: grid (17,1) vs (17,2), rows' slots disjoint) | P-033..P-038: 8-row span -1.7%, served c1 +1.4%, hash matches |
| l2b-v110 | 02388c71 | tag v1.10.0 b069819d + l2b line | 19 files, +416/-23; SG 32->16 crash fix, drop prefill_tail | reduce result independent of tree shape | `sg_reduce_invariance` (hypothesis hA032: hardware max returns the non-NaN operand) | crash fix, not speed: kernel 7.0.0-48 / GuC 70.83 faults the card on SIMD32 (commit 02388c71) |
| l2b-opt | feb9443b | l2b-rel 62d78760 | 13 files, +737/-121; EARLY_MAIL W variants, probe pricing | research arms, no prod claim | P-010..P-017 measured; no theorem needed beyond the E/P-gate set | P-023: side-by-side opt-in, bitwise |

## Lean proof

Artifact: `Lean/Lean2Bean/Iais/BranchDiff.lean`. `lake build Lean2Bean` clean; `#print axioms` on
each theorem shows only propext, Classical.choice, Quot.sound - no sorryAx, no native_decide, no
project axiom.

| theorem | what it certifies |
|---|---|
| `chainOff_leaves` | a chain's tree references the seed (index 0) and exactly its operand slots |
| `rowwise_leaves` | a row's tree references the seed and exactly that row's operand slots |
| `rowSlots_disjoint` | two rows' operand intervals are disjoint (r != r', G > 0) |
| `rowwise_indep` | two rows' trees share only the seed - a row's output bits are a function of that row's input bits alone (Property R, E-gate) |
| `barrier_tree_invariance` | a schedule with a barrier between two instructions differs from one without by the barrier's latency; the tree is unchanged (Prog.eval is a function of the code) |
| `sg_reduce_invariance` | any two max trees over the same leaf set give the same result - the sub-group reduce result is independent of tree shape (SG 16 vs 32) |

Model: index 0 is the shared accumulation seed (q4_hc.cl:1032: `acc[m] = 0.0f`); row m's operand
slots are `Ico (m*G+1) ((m*G+1)+G)` (q4_hc.cl:966-968). The disjoint-writes half of the side-by-side
list rule (qwen4exp_capture.cc, P-023/P-025) is a protocol fact - reference PROTO-WIRE A-023, not
re-proved here.

## Assumptions

- A-030: the hc down kernel's per-row instruction sequence is the build's (per-row acc, no shared
  accumulator, no cross-row communication) - closed by code reading, q4_hc.cl:933, 935-937,
  945-947, 966-968, 1032, 1039-1042.
- A-031: the hardware work-group barrier has positive latency and no arithmetic content - the
  latency value is the A-026 window's measurement; the semantic half is open-risk.
- A-032: the hardware max instruction returns the non-NaN operand (maxps semantics;
  df_candidate.cl:2: "NaN never wins; ties choose the lower id") - open-risk; the bit-level NaN
  behavior is proved for rne_bf16 in Bits.lean, not for the hardware max instruction.

## Open-risk claims

- The hardware semantics behind `barrier_tree_invariance` (A-031) and `sg_reduce_invariance` (A-032):
  the algebra is proved (sup on a lattice is associative and commutative, Mathlib); the hardware
  instruction semantics are hypotheses, not measurements. Cheapest falsifiers are in the ASSUMPTIONS
  rows.
- No new speed claim: every measured number in the table is an existing ledger entry (P-024..P-026,
  P-033..P-038); this report certifies structure, it does not re-measure.
## Review (2026-12-20): what the proofs above do and do not certify

Reviewed under skill v2.1.0 (`scripts/leancheck.py` plus the lead's statement checks). The
"`lake build` clean" claim above was wrong: `lake env lean` prints three unused-variable warnings
(`hG` at 93:54, `hs` and `hs'` at 142). The verdicts below **replace** the "what it certifies"
column above.

| theorem | verdict |
|---|---|
| `chainOff_leaves`, `rowwise_leaves`, `rowSlots_disjoint` | true lemmas about one hand-built model. Not relational: nothing compares the l2b-rel list path with the plain path. |
| `rowwise_indep` | shows disjoint leaves, not independent values (no evaluation-congruence lemma), and does not compare branches. **Does not certify the l2b-rel / l2b-t006 "bitwise" claim.** Those rest on the hash checks P-024..P-026 and P-033..P-038 only. |
| `barrier_tree_invariance` | **vacuous**: `fin ≠ fin'` follows from `hbar` alone; `hs`/`hs'` are unused and no tree appears. Retired with `@[deprecated]`. |
| `sg_reduce_invariance` | max over an abstract lattice is shape-independent. True, but: floats are not a lattice; no bridge to the kernel; no `hA032` binder. The SG 32->16 diff also changes the argmax tie-break (`sub_group_reduce_min`, df_candidate.cl:37), the per-sub-group top-k threshold `C/(WG/SG)` (222-240) and the uint scans/counts (146, 169), none of them covered. **Does not certify l2b-v110.** That is a crash fix whose output equality rests on testing only. |

Hunk coverage, l2b-v110 `df_candidate.cl` SG change: 0 of 4 operations certified.

Theorems that would certify these claims (patterns in `references/lean-patterns.md`):
- l2b-rel / l2b-t006: relational Property R over every `FOps`, via `eval_congr`, with the list and
  plain generators parameterised by M, plus a mutant.
- l2b-v110: `amax_partition` plus a bridge lemma from the kernel's two-step reduce (A-032 as
  `hA032`), `uint_partition` for the scans, and a theorem or an explicit out-of-scope line for the
  `C/(WG/SG)` top-k threshold.
