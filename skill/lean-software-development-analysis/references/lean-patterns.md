# Lean patterns for the E, P and B gates

These skeletons compile on Lean v4.37.0-rc2 (checked 2026-12-16; the evaluation, partition and mutant sections 2026-12-20, with Mathlib, `lake env lean` in `case-studies/iais/Lean`). Copy them into `Lean/Lean2Bean/Core/` or `<Target>/`, then extend. Each headline theorem's docstring carries `Rules out:` (or `Bounds:`) and the `file:line` it models.

## § B: bitvector routines (`bv_decide`)

Model the routine exactly as written, including wraparound. Prove it against an **independent** spec, over the **documented domain**.

```lean
import Std.Tactic.BVDecide

/-- `src/kernels/tp_mail.h:14-18` mail_put, as written. -/
def mailPut (v : BitVec 32) : BitVec 32 := if ~~~v = 0 then ~~~0x7fc00000#32 else ~~~v

/-- Rules out: a sent word ever reading as "empty" (0). -/
theorem put_nonzero (v : BitVec 32) : mailPut v ≠ 0 := by unfold mailPut; bv_decide

theorem roundtrip (v : BitVec 32) (h : v ≠ 0xFFFFFFFF#32) : ~~~(mailPut v) = v := by
  unfold mailPut; bv_decide
```

Axioms: `put_nonzero` shows `put_nonzero._native.bv_decide.ax_1_5` beside the standard three. That is the compiled LRAT check, and it is allowed for B-gate theorems only (SKILL.md, Lean rules). `roundtrip` was closed by preprocessing, so it shows none.

For variable-width division, `bv_decide` can remain exponential even with a larger
timeout. Use an independent Nat specification and explicit no-wrap hypotheses,
then bridge with the `BitVec.toNat_*` lemmas; keep a concrete `decide` or
`bv_decide` counterexample for behavior outside that domain.

Targets and their traps:
- **`rne_bf16`** (`bf16.h:9-13`): `u + ((u>>16)&1) + 0x7FFF`, then `>> 16`.
  - The spec is IEEE RNE defined by cases: truncate, compare the dropped half with 0x8000, break ties to even. It is not the same add-and-shift.
  - Domain: non-NaN. Prove separately what a NaN input produces, so callers know.
- **int4 `pair_bf16`** (`gemm_sm.cl:320`, and a copy in `gemm_sm_wide.cl:136`): the result is the exact bf16 encoding of q − 8 for all 16 nibbles. That's a finite check: `decide` or `bv_decide`.
- **bf16 pair packing** (`MAIL_BF16`, `TP_WIRE_BF16`): round-trip, plus the NaN and empty-word cases.

## § E: bitwise equivalence (`FExpr`)

`FExpr` is an opaque-float expression tree, and it has **no algebraic laws**: tree equality means the same operations in the same order. Never add comm/assoc/fma-split lemmas to it.

```lean
inductive FExpr where
  | leaf  : Nat → FExpr                  -- operand i (a load; index encodes which)
  | add   : FExpr → FExpr → FExpr
  | mul   : FExpr → FExpr → FExpr
  | fma   : FExpr → FExpr → FExpr → FExpr
  | rne16 : FExpr → FExpr                -- rne_bf16
  | cvt   : FExpr → FExpr                -- bf16 → f32 widening (exact, but keep it explicit)
  deriving DecidableEq, Repr

/-- left fold `((acc + x_i0) + x_i1) + …` in the given order. -/
def chain : FExpr → List Nat → FExpr
  | acc, [] => acc
  | acc, i :: is => chain (.add acc (.leaf i)) is

/-- the general lemma most split/chunk proofs reduce to. -/
theorem chain_append (a : FExpr) (xs ys : List Nat) :
    chain a (xs ++ ys) = chain (chain a xs) ys := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih => simp [chain, ih]

-- smoke tests: the framework accepts same order and rejects a reorder
example : chain (.leaf 0) [1,2,3] = chain (chain (.leaf 0) [1]) [2,3] := by decide
example : chain (.leaf 0) [1,2] ≠ chain (.leaf 0) [2,1] := by decide
```

Method:
1. Write a generator for each variant as a Lean function of the shape constants (K slices, slots, tiles, passes, M). Put a comment on every step citing the `.cl` `file:line`.
2. State `ref shape = change shape` for every shape in range (`∀ K P, P ∣ K → …`), and prove it by induction using `chain_append`-style lemmas. Use `decide` on concrete shapes only as a smoke test.
3. Property R (a row is independent of M): make the generator take M and the row index, and prove that the row's term does not depend on M or on the other rows.
4. Contraction: record the `FP_CONTRACT` state of the modelled region in the docstring. If it is ON, the proof covers the source only (SKILL.md step 5.1).

### § E, continued: evaluation, congruence, the model-vs-code check

Give `FExpr` a meaning under **any** float semantics. Quantifying a theorem over every `FOps` is what keeps float laws out of it.

```lean
structure FOps (α : Type) where
  add : α → α → α
  mul : α → α → α
  fma : α → α → α → α
  rne16 : α → α
  cvt : α → α

def FExpr.eval {α : Type} (o : FOps α) (v : Nat → α) : FExpr → α
  | .leaf i => v i
  | .add a b => o.add (a.eval o v) (b.eval o v)
  | .mul a b => o.mul (a.eval o v) (b.eval o v)
  | .fma a b c => o.fma (a.eval o v) (b.eval o v) (c.eval o v)
  | .rne16 a => o.rne16 (a.eval o v)
  | .cvt a => o.cvt (a.eval o v)

def FExpr.leaves : FExpr → List Nat
  | .leaf i => [i]
  | .add a b | .mul a b => a.leaves ++ b.leaves
  | .fma a b c => a.leaves ++ b.leaves ++ c.leaves
  | .rne16 a | .cvt a => a.leaves

/-- The value depends only on the leaves the tree reads, under every float semantics.
This is the step that turns "disjoint leaves" into "independent values". -/
theorem eval_congr {α : Type} (o : FOps α) (e : FExpr) (v w : Nat → α)
    (h : ∀ i ∈ e.leaves, v i = w i) : e.eval o v = e.eval o w := by
  induction e with
  | leaf i => simp_all [FExpr.eval, FExpr.leaves]
  | add a b iha ihb | mul a b iha ihb =>
    simp only [FExpr.leaves, List.mem_append] at h
    simp only [FExpr.eval]
    rw [iha (fun i hi => h i (Or.inl hi)), ihb (fun i hi => h i (Or.inr hi))]
  | fma a b c iha ihb ihc =>
    simp only [FExpr.leaves, List.mem_append] at h
    simp only [FExpr.eval]
    rw [iha (fun i hi => h i (Or.inl (Or.inl hi))), ihb (fun i hi => h i (Or.inl (Or.inr hi))),
      ihc (fun i hi => h i (Or.inr hi))]
  | rne16 a ih | cvt a ih =>
    simp only [FExpr.leaves] at h
    simp only [FExpr.eval]
    rw [ih h]
```

**Property R, relational form.** The generator takes `M` and the row index. The headline is "row `m`'s value is the same for every `M`, `M'`, and whatever the other rows hold, under every `FOps`":

```lean
theorem propR {α : Type} (o : FOps α) (K M M' m : Nat) (v w : Nat → α)
    (hrow : ∀ i ∈ (rowTerm K M m).leaves, v i = w i) :
    (rowTerm K M m).eval o v = (rowTerm K M' m).eval o w
```

A lemma about a single variant (disjoint leaves) is not this theorem. The proof is `eval_congr` plus showing that the term for `M` equals the term for `M'`. That second step is where a real generator, with M-dependent tiling, does its work.

**Model-vs-code check (before proving).** Lean has `Float32` with `ofBits`/`toBits`. Instantiate `FOps Float32` (`add := (· + ·)`, `mul := (· * ·)`, `rne16` and `cvt` via `toBits`/`ofBits` and the B-gate routines), `#eval` both terms on one input dumped from the kernel, and compare the bits with the kernel's output. Lean has no `Float32.fma`. If the region uses `fma`, take the fma results from the kernel trace, or compute in `Float` (the product of two f32 values is exact in f64, but the add then rounds twice: say so when the check passes only up to that).

## § Reductions whose partition changes (sub-group size, split-K, chunking)

When a change re-partitions a reduction, the question is whether the combine is associative (and commutative, if the hardware's reduce order is unspecified) **for the actual operation**. Integers and max/argmax can be; float add is not: model those with `FExpr`.

```lean
/-- Partition invariance for any associative op. -/
theorem foldl_split {β : Type} (op : β → β → β) (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (a b : β) (l1 l2 : List β) :
    (l1 ++ b :: l2).foldl op a = op (l1.foldl op a) (l2.foldl op b) := by
  rw [List.foldl_append, List.foldl_cons]
  generalize l1.foldl op a = x
  induction l2 generalizing b x with
  | nil => rfl
  | cons c l ih => simp only [List.foldl_cons]; rw [hassoc]; exact ih (op b c) x

/-- Argmax with lowest-index tie-break = max on the key (value, index reversed).
iais `df_candidate.cl:36-37`: mx = reduce_max(x); mi = reduce_min(x == mx ? i : NO_IDX). -/
abbrev Key (α : Type) := α ×ₗ ℕᵒᵈ
def amax {α : Type} [LinearOrder α] (p q : Key α) : Key α := max p q
theorem amax_partition {α : Type} [LinearOrder α] (a b : Key α) (l1 l2 : List (Key α)) :
    (l1 ++ b :: l2).foldl amax a = amax (l1.foldl amax a) (l2.foldl amax b) :=
  foldl_split amax (fun a b c => max_assoc a b c) a b l1 l2

/-- uint counts and scans: BitVec add wraps and is associative, so any partition gives the same bits. -/
theorem uint_partition (a b : BitVec 32) (l1 l2 : List (BitVec 32)) :
    (l1 ++ b :: l2).foldl (· + ·) a = (l1.foldl (· + ·) a) + (l2.foldl (· + ·) b) :=
  foldl_split (· + ·) BitVec.add_assoc a b l1 l2
```

**Bridge obligation.** `amax_partition` is about an abstract linear order. To cover the kernel, prove that its two-step reduce (`reduce_max`, then `reduce_min` over the indices with `x == mx`) equals `amax` on keys. Do it under explicit hypotheses: no NaN reaches the reduce (`hA<NNN>`), and signed zeros compare equal (so the index is deterministic, though the returned zero's sign is not). Then list the remaining hunks of the change, for example a per-sub-group top-k threshold `C/(WG/SG)` that changes meaning with SG. Each needs its own theorem or an "out of scope" line.

## § Mutants (one per headline theorem)

A mutant is a plausible wrong version of the change, and a theorem that the **same model** rejects it. If the model cannot tell the mutant from the change, the headline certifies nothing. Name it `mutant_*` (`leancheck` notes files without one).

```lean
-- E: reordering is rejected (FExpr has no laws)
example : chain (.leaf 0) [1,2] ≠ chain (.leaf 0) [2,1] := by decide

-- argmax: "keep left on tie" is not commutative, so its result depends on the partition
def amaxLeft (p q : Nat × Nat) : Nat × Nat := if q.1 > p.1 then q else p
theorem mutant_tiebreak : amaxLeft (5, 1) (5, 2) ≠ amaxLeft (5, 2) (5, 1) := by decide

-- B: without the canonical-NaN substitution a sent word can read as empty
def mailPutNoSubst (v : BitVec 32) : BitVec 32 := ~~~v
theorem mutant_put_zero : ∃ v, mailPutNoSubst v = 0 := ⟨0xFFFFFFFF#32, by decide⟩

-- P: `send` without the reuse rule breaks the invariant from an Inv state (S, Inv: § P below)
inductive StepNoReuse : S → S → Prop
  | send (s : S) : StepNoReuse s { s with fly := true, sent := s.sent + 1 }
theorem mutant_breaks_inv : ∃ s t, Inv s ∧ StepNoReuse s t ∧ ¬ Inv t :=
  ⟨⟨0, true, 1, 0⟩, _, by simp [Inv], .send _, by simp [Inv]⟩
```

## § P: protocol safety (transition system + invariant)

Model per-card program counters, the words, the **in-flight store set** and the counters. Each fact about the hardware or compiler is a hypothesis tied to a ledger row.

```lean
/-- One mailbox word; `vis` = what the reader sees (0 = empty), `fly` = a plain store issued, not yet visible. -/
structure S where
  vis : Nat
  fly : Bool
  sent : Nat
  taken : Nat
  deriving DecidableEq, Repr

inductive Step : S → S → Prop
  | send (s : S) (h : s.sent = s.taken) (hf : s.fly = false) :   -- reuse rule
      Step s { s with fly := true, sent := s.sent + 1 }
  | land (s : S) (h : s.fly = true) : Step s { s with fly := false, vis := 1 }
  | take (s : S) (h : s.vis ≠ 0) : Step s { s with vis := 0, taken := s.taken + 1 }

def Inv (s : S) : Prop :=
  s.taken ≤ s.sent ∧ s.sent ≤ s.taken + 1 ∧
  ((s.vis ≠ 0 ∨ s.fly = true) ↔ s.sent = s.taken + 1) ∧ ¬ (s.vis ≠ 0 ∧ s.fly = true)

theorem inv_init : Inv ⟨0, false, 0, 0⟩ := by simp [Inv]

/-- Rules out: a word taken twice, or a fill landing on a full box, under the reuse rule. -/
theorem inv_step {s t : S} (hs : Inv s) (st : Step s t) : Inv t := by
  cases st <;> simp_all [Inv] <;> omega
```

This toy shows the shape only. The real `tp_mail.h` model needs more:
- **Two cards, and a word pair** (`mail_take2`).
- **The reader's `box[a] = 0` as a plain store**, which is itself in flight. Can the sender's next fill race it? That is exactly what the reuse rule exists for: model the intervening crossing, rather than assuming `h : s.sent = s.taken`.
- **The alternating two-box case.**
- **The timeout path**: `state` is set and zeros are returned.

Progress (no deadlock):
- Define the reachable states of a finite instance (2 cards × 2 boxes × 2 calls), and prove "every reachable state with a waiter has an enabled step that releases it" by `decide`. That needs `Fintype`/`DecidableEq` on the state and a bounded step function.
- Add a written argument for why larger instances behave the same, or prove the general case.

Hardware hypotheses typically needed (each is an `ASSUMPTIONS.md` row):
- stores are visible to the peer by the kernel's end (A-006);
- the dispatch order a wait depends on;
- system-scope relaxed loads eventually see a landed store.

## § Lemma tactics (Nat arithmetic, tree inductives)

- `omega` atomizes products: `r*G` and `(r+1)*G` are separate opaque atoms. Supply the product link
  as a hypothesis (`Nat.succ_mul r G : (r + 1) * G = r * G + G`, or `Nat.mul_le_mul_right`) before
  expecting an interval-membership contradiction to close.
- `induction` on an inductive with two recursive fields gives the node case four binders
  (`a b ha hb`); naming only one leaves the goal unsolved.
