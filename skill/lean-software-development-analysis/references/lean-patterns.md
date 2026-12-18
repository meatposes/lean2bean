# Lean patterns for the E, P and B gates

These skeletons compile on Lean v4.37.0-rc2 (checked 2026-12-16 with `lake env lean` in `case-studies/iais/Lean`). Copy them into `Lean/Lean2Bean/Core/` or `<Target>/`, then extend. Each headline theorem's docstring carries `Rules out:` (or `Bounds:`) and the `file:line` it models.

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
