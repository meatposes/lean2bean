import Mathlib

/-!
# T006: the kernel floor map - a lower bound on any bitwise-equal kernel's time

iais promises bitwise results, and floating-point addition and multiplication obey no algebraic laws: a reordered
sum is a different value. So every output value of a kernel is one fixed expression tree over its inputs (the
E-gate's opaque-float `FExpr`). Any implementation that produces the same bits must evaluate that tree, and a tree
cannot be evaluated faster than its longest chain of dependent operations.

* `Prog`: any straight-line program - a list of instructions, each an input load or an operation on earlier
  instructions' results (SSA). Every kernel, fused or split, on any number of lanes, is one of these once its
  control flow is fixed by the launch's shapes.
* `Sched`: any timing of that program in which an instruction starts no earlier than its operands finish, plus the
  operation's latency. Unbounded parallelism: as many lanes as you like.
* `finish_ge_wdepth` (headline): **whatever the program and the schedule, if instruction `o` evaluates to the tree
  `e`, it finishes no earlier than `wdepth lat e`**, the tree's latency-weighted depth.
* `rounds_ge`: work-groups held by `S` slots, one after another on each slot: total work <= `S` x the makespan.

Assumptions (ASSUMPTIONS.md): A-026, an operation's result is available no sooner than `lat op` after its last
operand (the latencies come from bench/t005_lat.cc, G4). A-027: a work-group holds its slot for its whole life
(no preemption), the `rounds_ge` model.
-/

namespace Lean2Bean.Iais.CritPath

/-- Operations on the chain. Latency classes, not every opcode: what the microbench measures. -/
inductive Op
  | load      -- a global load (L2 or VRAM)
  | add | mul | fma
  | shuffle   -- a sub-group shuffle / reduction step
  | barrier   -- a work-group barrier with its SLM round trip
  | special   -- rsqrt, exp, division, sigmoid
  | round     -- a conversion (fp32 -> bf16 rne and the like)
  | dpas      -- one bf16 DPAS (intel_sub_group_bf16_bf16_matrix_mad_k16), accumulator to accumulator
  deriving DecidableEq, Repr

/-- An opaque-float expression: no algebraic law holds, so equal values mean equal trees. -/
inductive FExpr
  | input (i : ℕ)
  | un (op : Op) (a : FExpr)
  | bin (op : Op) (a b : FExpr)
  | tri (op : Op) (a b c : FExpr)
  deriving DecidableEq, Repr

/-- Latency-weighted depth: the longest chain of dependent operations, each costing its latency. An input costs a
load. -/
def wdepth (lat : Op → ℕ) : FExpr → ℕ
  | .input _ => lat .load
  | .un op a => lat op + wdepth lat a
  | .bin op a b => lat op + max (wdepth lat a) (wdepth lat b)
  | .tri op a b c => lat op + max (wdepth lat a) (max (wdepth lat b) (wdepth lat c))

/-! ## 1. Any program, any schedule -/

/-- One instruction of a straight-line program: operands are indices of EARLIER instructions. -/
inductive Instr
  | input (i : ℕ)
  | un (op : Op) (a : ℕ)
  | bin (op : Op) (a b : ℕ)
  | tri (op : Op) (a b c : ℕ)

def Instr.op : Instr → Op
  | .input _ => .load
  | .un op _ => op
  | .bin op _ _ => op
  | .tri op _ _ _ => op

def Instr.args : Instr → List ℕ
  | .input _ => []
  | .un _ a => [a]
  | .bin _ a b => [a, b]
  | .tri _ a b c => [a, b, c]

/-- A program: instruction k's operands are all < k. -/
structure Prog where
  code : List Instr
  wf : ∀ k (h : k < code.length), ∀ a ∈ (code.get ⟨k, h⟩).args, a < k

/-- What instruction k computes, as a tree. -/
def Prog.eval (P : Prog) : (k : ℕ) → FExpr
  | k =>
    if h : k < P.code.length then
      match hc : P.code.get ⟨k, h⟩ with
      | .input i => .input i
      | .un op a =>
          have : a < k := P.wf k h a (by rw [hc]; simp [Instr.args])
          .un op (P.eval a)
      | .bin op a b =>
          have : a < k := P.wf k h a (by rw [hc]; simp [Instr.args])
          have : b < k := P.wf k h b (by rw [hc]; simp [Instr.args])
          .bin op (P.eval a) (P.eval b)
      | .tri op a b c =>
          have : a < k := P.wf k h a (by rw [hc]; simp [Instr.args])
          have : b < k := P.wf k h b (by rw [hc]; simp [Instr.args])
          have : c < k := P.wf k h c (by rw [hc]; simp [Instr.args])
          .tri op (P.eval a) (P.eval b) (P.eval c)
    else .input 0
  termination_by k => k

/-- A schedule: `fin k`, when instruction k's result is ready. It is ready no sooner than its operation's latency
after the last of its operands (A-026); an input is ready no sooner than a load's latency. Any number of lanes. -/
def Sched (lat : Op → ℕ) (P : Prog) (fin : ℕ → ℕ) : Prop :=
  ∀ k (h : k < P.code.length),
    (∀ a ∈ (P.code.get ⟨k, h⟩).args, fin a + lat (P.code.get ⟨k, h⟩).op ≤ fin k) ∧
    lat (P.code.get ⟨k, h⟩).op ≤ fin k

/-- **Bounds: any bitwise-equal kernel's time from below.** Whatever the program and whatever its schedule, the
instruction that computes the tree `e` finishes no earlier than `e`'s latency-weighted depth. -/
theorem finish_ge_wdepth (lat : Op → ℕ) (P : Prog) (fin : ℕ → ℕ) (hs : Sched lat P fin) :
    ∀ k, k < P.code.length → wdepth lat (P.eval k) ≤ fin k := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    obtain ⟨hargs, hlat⟩ := hs k hk
    rw [Prog.eval]
    simp only [hk, dite_true]
    split
    · rename_i i hc
      simp only [hc, Instr.op] at hlat
      simp only [wdepth]; exact hlat
    · rename_i op a hc
      have ha : a < k := P.wf k hk a (by rw [hc]; simp [Instr.args])
      have h1 := hargs a (by rw [hc]; simp [Instr.args])
      simp only [hc, Instr.op] at h1
      have := ih a ha (lt_trans ha hk)
      simp only [wdepth]; omega
    · rename_i op a b hc
      have ha : a < k := P.wf k hk a (by rw [hc]; simp [Instr.args])
      have hb : b < k := P.wf k hk b (by rw [hc]; simp [Instr.args])
      have h1 := hargs a (by rw [hc]; simp [Instr.args])
      have h2 := hargs b (by rw [hc]; simp [Instr.args])
      simp only [hc, Instr.op] at h1 h2
      have := ih a ha (lt_trans ha hk)
      have := ih b hb (lt_trans hb hk)
      simp only [wdepth]; omega
    · rename_i op a b c hc
      have ha : a < k := P.wf k hk a (by rw [hc]; simp [Instr.args])
      have hb : b < k := P.wf k hk b (by rw [hc]; simp [Instr.args])
      have hc' : c < k := P.wf k hk c (by rw [hc]; simp [Instr.args])
      have h1 := hargs a (by rw [hc]; simp [Instr.args])
      have h2 := hargs b (by rw [hc]; simp [Instr.args])
      have h3 := hargs c (by rw [hc]; simp [Instr.args])
      simp only [hc, Instr.op] at h1 h2 h3
      have := ih a ha (lt_trans ha hk)
      have := ih b hb (lt_trans hb hk)
      have := ih c hc' (lt_trans hc' hk)
      simp only [wdepth]; omega

/-! ## 2. The trees iais's kernels evaluate -/

/-- A left-to-right chain: `x0 op x1 op ... op x(n)`, n + 1 inputs (an accumulation loop over j ascending). -/
def chain (op : Op) : ℕ → FExpr
  | 0 => .input 0
  | n + 1 => .bin op (chain op n) (.input (n + 1))

/-- An fma accumulation: `acc = fma(a_j, b_j, acc)` for j = 0 .. n - 1, from the input 0. -/
def fmaChain : ℕ → FExpr
  | 0 => .input 0
  | n + 1 => .tri .fma (.input (2 * n + 1)) (.input (2 * n + 2)) (fmaChain n)

/-- A pairwise tree over 2^k leaves (the SLM trees: strides 2^(k-1) .. 1). -/
def tree (op : Op) (leaf : ℕ → FExpr) : ℕ → ℕ → FExpr
  | 0, i => leaf i
  | k + 1, i => .bin op (tree op leaf k (2 * i)) (tree op leaf k (2 * i + 1))

theorem wdepth_chain (lat : Op → ℕ) (op : Op) (n : ℕ) :
    wdepth lat (chain op n) = lat .load + n * lat op := by
  induction n with
  | zero => simp [chain, wdepth]
  | succ n ih =>
    simp only [chain, wdepth, ih]
    rw [max_eq_left (by nlinarith [Nat.zero_le (n * lat op)])]
    ring

theorem wdepth_fmaChain (lat : Op → ℕ) (n : ℕ) :
    wdepth lat (fmaChain n) = lat .load + n * lat .fma := by
  induction n with
  | zero => simp [fmaChain, wdepth]
  | succ n ih =>
    simp only [fmaChain, wdepth, ih]
    rw [max_eq_right (le_max_of_le_right (by omega)), max_eq_right (by omega)]
    ring

/-- A tree over 2^k leaves of depth d each has depth d + k x latency. -/
theorem wdepth_tree (lat : Op → ℕ) (op : Op) (leaf : ℕ → FExpr) (d : ℕ)
    (hl : ∀ i, wdepth lat (leaf i) = d) : ∀ k i, wdepth lat (tree op leaf k i) = d + k * lat op := by
  intro k
  induction k with
  | zero => intro i; simp [tree, hl]
  | succ k ih => intro i; simp only [tree, wdepth, ih, max_self]; ring

/-! ## 3. Rounds: work-groups on slots -/

/-- **Bounds: the work-round floor.** `n` work-groups, each `c` long, on `S` slots, each slot running its
work-groups one after another (A-027): the makespan `T` satisfies `n c <= S T`. -/
theorem rounds_ge {n S : ℕ} (slot : Fin n → Fin S) (c T : ℕ)
    (hT : ∀ s : Fin S, (Finset.univ.filter (fun j => slot j = s)).card * c ≤ T) :
    n * c ≤ S * T := by
  classical
  have hsum : ∑ s : Fin S, (Finset.univ.filter (fun j => slot j = s)).card = n := by
    rw [← Finset.card_eq_sum_card_fiberwise (fun j _ => Finset.mem_univ (slot j))]
    simp
  calc n * c = ∑ s : Fin S, (Finset.univ.filter (fun j => slot j = s)).card * c := by
        rw [← Finset.sum_mul, hsum]
    _ ≤ ∑ _s : Fin S, T := Finset.sum_le_sum (fun s _ => hT s)
    _ = S * T := by simp

/-! ## 4. Vacuity -/

/-- A schedule exists that meets the bound exactly (the bound is tight, not vacuous): x0 + x1 with load 3, add 2. -/
example : ∃ (P : Prog) (fin : ℕ → ℕ), Sched (fun o => if o = .load then 3 else 2) P fin ∧
    P.eval 2 = .bin .add (.input 0) (.input 1) ∧ fin 2 = 5 := by
  refine ⟨⟨[.input 0, .input 1, .bin .add 0 1], ?_⟩, fun k => if k = 2 then 5 else 3, ?_, ?_, rfl⟩
  · intro k hk a ha
    simp only [List.length_cons, List.length_nil] at hk
    interval_cases k <;> (simp_all [Instr.args]; try omega)
  · intro k hk
    simp only [List.length_cons, List.length_nil] at hk
    interval_cases k <;> simp [Instr.args, Instr.op]
  · simp [Prog.eval]

end Lean2Bean.Iais.CritPath
