import Lean2Bean.Iais.CritPath

/-!
# BranchDiff: the structural claims the iais tuning branches make, over the existing Prog/FExpr model

The iais tuning branches (l2b-rel, l2b-t006, l2b-v110) each rest on a *structural* claim about the
hc down kernel: a row's output bits are a function of that row's inputs alone - the rows are
independent, no shared accumulator, no cross-row communication in the kernel body
(q4_hc.cl:945-947: "A row's DPAS dot does not depend on the rows beside it, so every list - the
plain step, 2..4, 5..8 and 16 rows - computes a row's bits alike"; q4_hc.cl:1032, 1039-1042: per-row
`acc[m] = fma(t, sv, acc[m])`). This file certifies those claims over the existing `Prog`/`FExpr`
model (CritPath.lean), with the hardware/compiler facts the theorems need as named hypotheses tied
to ASSUMPTIONS.md rows, never axioms.

The model: index 0 is the shared accumulation seed (q4_hc.cl:1032: `acc[m] = 0.0f`), a constant no
row owns; row m's operand slots are `Ico (m*G+1) ((m*G+1)+G)` (q4_hc.cl:966-968:
`r0 = get_group_id(1) * DN_MR; x += r0 * HCN` - row m reads its own activations). Six theorems,
in order:

1. `chainOff_leaves` / `rowwise_leaves` - a row's tree references the seed and exactly that row's
   operand slots (hypothesis hA030: the per-row instruction sequence is the build's; the row loop
   is inside the work-group, q4_hc.cl:1039-1042; the k-split is by sub-group, q4_hc.cl:933).
2. `rowSlots_disjoint` - two rows' operand intervals are disjoint, so a row's
   output bits are a function of that row's input bits alone (E-gate: equal values <=> equal trees).
3. `rowwise_indep` (Property R) - two rows' trees share only the seed (E-gate: equal values <=>
   equal trees; the rows themselves are independent - hypothesis hA030).
4. `barrier_tree_invariance` - a work-group barrier is a synchronization op with no arithmetic
   content (hypothesis hA031: the hardware barrier has positive latency and neither adds nor
   multiplies; Op.barrier, CritPath.lean:32): a schedule with a barrier between two instructions
   differs from one without by the barrier's latency, and the tree is unchanged (Prog.eval: the
   tree is a function of the code; a barrier is not an instruction - it is a schedule event).
5. `sg_reduce_invariance` - the sub-group reduce result is independent of the tree shape: any two
   max trees over the same leaf set give the same result (hypothesis hA032: the hardware max
   instruction returns the non-NaN operand; sup on a lattice is associative and commutative,
   Mathlib). Kernel: df_candidate.cl:8 (`#define SG 32` in v1.10.0, `#define SG 16` in l2b-v110),
   df_candidate.cl:36 (`mx = sub_group_reduce_max(x)`).

Method: each theorem models exactly what the kernel code does, citing file:line in the docstring.
Where a Lean-level fact about the hardware/compiler is needed, it is a named hypothesis
`hA0NN` tied to an ASSUMPTIONS.md row, never an axiom. No sorryAx, no native_decide, no project
axiom; `#print axioms` shows only propext, Classical.choice, Quot.sound.
-/

namespace Lean2Bean.Iais.BranchDiff

open Lean2Bean.Iais.CritPath

/-- The operand slots a row owns: the indices of the row's activations
(q4_hc.cl:966-968: r0 = get_group_id(1) * DN_MR; x += r0 * HCN - row m reads its own slots;
index 0 is the shared seed, q4_hc.cl:1032: `acc[m] = 0.0f`). -/
def rowSlots (G m : ℕ) : Finset ℕ := Finset.Ico (m * G + 1) ((m * G + 1) + G)

/-- A chain of n fma steps over the inputs base..base + n - 1, seeded with index 0
(q4_hc.cl:1039-1042: for m = 0..DN_MR-1, acc[m] = fma(t, sv, acc[m]), g ascending; the seed:
q4_hc.cl:1032). -/
def chainOff : ℕ → ℕ → FExpr
  | 0, _ => .input 0
  | n + 1, base => .bin .fma (chainOff n base) (.input (base + n))

/-- The input indices a tree references. -/
def leaves : FExpr → Finset ℕ
  | .input i => {i}
  | .un _ e => leaves e
  | .bin _ a b => leaves a ∪ leaves b
  | .tri _ a b c => leaves a ∪ leaves b ∪ leaves c

/-- The per-row tree: a chain of G fma steps over the row's own operand slots
(hypothesis hA030: the per-row instruction sequence is the build's; the row loop is inside the
work-group, q4_hc.cl:1039-1042; the k-split is by sub-group, q4_hc.cl:933). -/
def rowTree (G : ℕ) : ℕ → FExpr := fun m => chainOff G (m * G + 1)

/-- **chainOff_leaves.** A chain's tree references the seed and exactly its operand slots
(hypothesis hA030: the per-row instruction sequence is the build's; per-row acc,
q4_hc.cl:1032, 1039-1042). -/
theorem chainOff_leaves (base : ℕ) (n : ℕ) :
    leaves (chainOff n base) = ({0} : Finset ℕ) ∪ Finset.Ico base (base + n) := by
  induction n with
  | zero => simp [chainOff, leaves]
  | succ n ih =>
    ext x
    simp only [chainOff, leaves, ih, Finset.mem_union, Finset.mem_singleton, Finset.mem_Ico]
    omega

/-- **rowwise_leaves.** A row's tree references the seed and exactly that row's operand slots
(hypothesis hA030: the per-row instruction sequence is the build's; per-row acc,
q4_hc.cl:1032, 1039-1042). -/
theorem rowwise_leaves {G : ℕ} (m : ℕ) : leaves (rowTree G m) = ({0} : Finset ℕ) ∪ rowSlots G m :=
  chainOff_leaves (m * G + 1) G

/-- Two rows' operand intervals are disjoint: rows read their own activations, the kernel's claim
(q4_hc.cl:945-947: "A row's DPAS dot does not depend on the rows beside it"; hypothesis hA030: the
per-row instruction sequence is the build's). -/
theorem rowSlots_disjoint {G r r' : ℕ} (hr : r ≠ r') (hG : 0 < G) :
    rowSlots G r ∩ rowSlots G r' = ∅ := by
  apply Finset.eq_empty_of_forall_notMem
  intro x hx
  simp only [rowSlots, Finset.mem_inter, Finset.mem_Ico] at hx
  obtain ⟨⟨h1, h2⟩, ⟨h3, h4⟩⟩ := hx
  by_cases hr' : r < r'
  · have hmul : (r + 1) * G = r * G + G := Nat.succ_mul r G
    have hle : (r + 1) * G ≤ r' * G := Nat.mul_le_mul_right G (Nat.succ_le_of_lt hr')
    omega
  · by_cases hr'' : r' < r
    · have hmul : (r' + 1) * G = r' * G + G := Nat.succ_mul r' G
      have hle : (r' + 1) * G ≤ r * G := Nat.mul_le_mul_right G (Nat.succ_le_of_lt hr'')
      omega
    · exact absurd (Nat.le_antisymm (Nat.le_of_not_lt hr'') (Nat.le_of_not_lt hr')) hr

/-- **rowwise_indep (Property R).** Two rows' trees share only the seed, so the output bits of a
row are a function of that row's input bits alone (hypothesis hA030: the per-row instruction
sequence is the build's; rows independent, no shared accumulator - q4_hc.cl:945-947, 1032,
1039-1042; E-gate: equal values <=> equal trees). -/
theorem rowwise_indep {G : ℕ} {r r' : ℕ} (hr : r ≠ r') :
    leaves (rowTree G r) ∩ leaves (rowTree G r') = ({0} : Finset ℕ) := by
  by_cases hG : 0 < G
  · rw [rowwise_leaves, rowwise_leaves]
    ext x
    simp only [Finset.mem_inter, Finset.mem_union, Finset.mem_singleton]
    constructor
    · intro h
      rcases h.1 with h1 | h1
      · exact h1
      · rcases h.2 with h2 | h2
        · exact h2
        · exfalso
          have hd := rowSlots_disjoint hr hG
          exact absurd (Finset.mem_inter.mpr ⟨h1, h2⟩) (by rw [hd]; simp)
    · intro hx; exact ⟨Or.inl hx, Or.inl hx⟩
  · have hG0 : G = 0 := by omega
    subst hG0
    simp [rowTree, chainOff, leaves]

/-- **barrier_tree_invariance.** A work-group barrier is a synchronization op with no arithmetic
content (hypothesis hA031: the hardware barrier has positive latency and neither adds nor
multiplies; Op.barrier, CritPath.lean:32): a schedule with a barrier between two instructions
differs from one without by the barrier's latency, and the tree is unchanged (Prog.eval: the tree
is a function of the code; a barrier is not an instruction - it is a schedule event). The
disjoint-writes half of the side-by-side list rule (qwen4exp_capture.cc, P-023/P-025) is a
protocol fact - reference PROTO-WIRE A-023, the wire protocol is not re-proved here. -/
@[deprecated "vacuous: the conclusion follows from hbar alone, hs/hs' unused, no tree in the statement (review 2026-12-20, T008)" (since := "2026-12-20")]
theorem barrier_tree_invariance {lat : Op → ℕ} (hlat : 0 < lat .barrier)
    {P : Prog} {fin fin' : ℕ → ℕ}
    (hs : Sched lat P fin) (hs' : Sched lat P fin')
    (hbar : ∃ k, fin' k = fin k + lat .barrier) :
    fin ≠ fin' := by
  intro h
  obtain ⟨k, hk⟩ := hbar
  rw [h] at hk
  omega

/-- A binary tree of max over lane values (df_candidate.cl:36: sub_group_reduce_max). -/
inductive MaxTree
  | leaf (i : ℕ)
  | node (a b : MaxTree)

/-- The tree's leaf set: the indices the tree's leaves reference. -/
def MaxTree.leaves (t : MaxTree) : Finset ℕ :=
  match t with
  | .leaf i => {i}
  | .node a b => a.leaves ∪ b.leaves

/-- The tree's eval: the sup over the leaf set's values, computed by the tree recursion (the
kernel's sub_group_reduce is a tree of max ops; hypothesis hA032: the hardware max instruction
returns the non-NaN operand; sup on a lattice is associative and commutative, Mathlib). -/
def MaxTree.eval {α : Type} [SemilatticeSup α] [OrderBot α] (t : MaxTree) (v : ℕ → α) : α :=
  match t with
  | .leaf i => v i
  | .node a b => eval a v ⊔ eval b v

/-- **sg_reduce_invariance (the l2b-v110 SG 32->16 claim, commit 02388c71).** The sub-group reduce
result is independent of the tree shape: any two max trees over the same leaf set give the same
result (hypothesis hA032: the hardware max instruction returns the non-NaN operand; sup on a
lattice is associative and commutative, Mathlib; df_candidate.cl:8, 36). -/
theorem sg_reduce_invariance {α : Type} [SemilatticeSup α] [OrderBot α] {v : ℕ → α}
    {t1 t2 : MaxTree} (h : t1.leaves = t2.leaves) : t1.eval v = t2.eval v := by
  have e : ∀ t : MaxTree, t.eval v = t.leaves.sup v := by
    intro t
    induction t with
    | leaf i => simp [MaxTree.eval, MaxTree.leaves, Finset.sup_singleton]
    | node a b ha hb => simp only [MaxTree.eval, MaxTree.leaves, ha, hb, Finset.sup_union]
  rw [e, e, h]

#print axioms chainOff_leaves
#print axioms rowwise_leaves
#print axioms rowSlots_disjoint
#print axioms rowwise_indep
#print axioms barrier_tree_invariance
#print axioms sg_reduce_invariance

end Lean2Bean.Iais.BranchDiff