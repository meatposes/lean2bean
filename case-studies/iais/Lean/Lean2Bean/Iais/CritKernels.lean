import Lean2Bean.Iais.CritPath

/-!
# T006: the trees of the verify list's top kernels, and their proved chain floors

Each kernel below is written as the opaque-float tree of ONE of its outputs, read from the kernel source
(research/t005/kernel_chains.md, rows 2, 5, 7, 14, 22). Two forms a kernel:

* `…Arith`: the arithmetic alone. Any bitwise-equal implementation must evaluate exactly these operations in this
  order (floating-point laws do not hold), so by `finish_ge_wdepth` it cannot produce that output sooner than
  `wdepth latB70 …Arith`. This is the **forced** floor: no rewrite of the kernel can beat it.
* `…Struct`: the same tree with the kernel's present cross-lane traffic on the path (SLM round trips with their
  barriers, sub-group shuffles). This is the floor of the **present structure**: the kernel cannot beat it without
  changing how its lanes exchange values. The gap Struct - Arith is what restructuring the exchanges could win; the
  gap measured - Struct is scheduling, occupancy, dispatch and bytes.

Latencies (`latB70`) are in units of 10 ps (so 294 = 2.94 ns), measured on a B70 (PREDICTIONS P-027, P-028):
fma/add/mul/round 2.94 ns (add, mul and round take the fma's figure, A-026), shuffle 4.93 (shuffle+add 7.87 less an
add), special 7.80 (rsqrt+add 10.74 less an add), barrier with its SLM round trip 87 ns, a load from L2 85 ns, a
dependent bf16 DPAS 10.67 ns.
-/

namespace Lean2Bean.Iais.CritKernels
open Lean2Bean.Iais.CritPath

/-- B70 latencies, in units of 10 ps (P-027, P-028). -/
def latB70 : Op → ℕ
  | .load => 8500
  | .add => 294
  | .mul => 294
  | .fma => 294
  | .round => 294
  | .shuffle => 493
  | .special => 780
  | .barrier => 8700
  | .dpas => 1067

/-- A binary step with a fresh input as its other operand (a weight, a constant, a scale). -/
def withIn (op : Op) (e : FExpr) : FExpr := .bin op e (.input 0)

/-- `acc_{j+1} = op(leaf, input, acc_j)`, n steps from an input: an accumulation loop (fma over j ascending). -/
def accum (op : Op) (leaf : FExpr) : ℕ → FExpr
  | 0 => .input 0
  | n + 1 => .tri op leaf (.input 1) (accum op leaf n)

/-- A pairwise tree whose every level's second operand arrives through `via` (a shuffle or an SLM round trip). -/
def treeVia (op via : Op) (leaf : FExpr) : ℕ → FExpr
  | 0 => leaf
  | k + 1 => .bin op (treeVia op via leaf k) (.un via (treeVia op via leaf k))

/-- A plain pairwise tree over identical leaves (registers: no exchange). -/
def treeReg (op : Op) (leaf : FExpr) : ℕ → FExpr
  | 0 => leaf
  | k + 1 => .bin op (treeReg op leaf k) (treeReg op leaf k)


/-! ## Closed forms (no evaluation of the expanded trees: they duplicate shared values, exponentially) -/

theorem wdepth_treeReg (lat : Op → ℕ) (op : Op) (e : FExpr) (k : ℕ) :
    wdepth lat (treeReg op e k) = wdepth lat e + k * lat op := by
  induction k with
  | zero => simp [treeReg]
  | succ k ih => simp only [treeReg, wdepth, ih, max_self]; ring

theorem wdepth_treeVia (lat : Op → ℕ) (op via : Op) (e : FExpr) (k : ℕ) :
    wdepth lat (treeVia op via e k) = wdepth lat e + k * (lat op + lat via) := by
  induction k with
  | zero => simp [treeVia]
  | succ k ih =>
    simp only [treeVia, wdepth, ih]
    rw [max_eq_right (by omega)]; ring

theorem wdepth_accum (lat : Op → ℕ) (op : Op) (leaf : FExpr) (n : ℕ) (hl : lat .load ≤ wdepth lat leaf)
    (hn : 0 < n) : wdepth lat (accum op leaf n) = wdepth lat leaf + n * lat op := by
  induction n with
  | zero => omega
  | succ n ih =>
    rcases Nat.eq_zero_or_pos n with h0 | hp
    · subst h0; simp only [accum, wdepth]; rw [max_self, max_eq_left hl]; ring
    · simp only [accum, wdepth, ih hp]
      rw [max_eq_right (show lat .load ≤ wdepth lat leaf + n * lat op by omega), max_eq_right (by omega)]; ring

/-! ## hc_combine_norm (row 2, q4_hc.cl:340-381), one output `o[k]` -/

/-- `hv = rne(bf16(h) + rf(y * w_inj))` (:343-345) -/
def cmbHv : FExpr := .un .round (withIn .add (.un .round (withIn .mul (.input 0))))
/-- `rs = 1 / sqrt(t / HIDDEN + 1e-6)` (:365): a scaling, an add, a sqrt, a division -/
def cmbRs (t : FExpr) : FExpr := .un .special (.un .special (withIn .add (withIn .mul t)))
/-- `o = rne(hv * rstd * wv)` (:378-381) -/
def cmbOut (rs : FExpr) : FExpr := .un .round (withIn .mul (.bin .mul cmbHv rs))

/-- Forced: 8 fmas a lane (j ascending), the 256 lanes' sums by a fixed 8-level tree, rs, the output. -/
theorem cmbHv_d : wdepth latB70 cmbHv = 9676 := by decide

theorem acc_cmb : wdepth latB70 (accum .fma cmbHv 8) = 12028 := by
  rw [wdepth_accum _ _ _ _ (by simp [cmbHv_d, latB70]) (by norm_num)] <;> simp [cmbHv_d, latB70]

def combineArith : FExpr := cmbOut (cmbRs (treeReg .add (accum .fma cmbHv 8) 8))
/-- Present: the lane sums through SLM (barrier), 4 register levels, 4 shuffle levels, rs back through SLM. -/
def combineStruct : FExpr :=
  cmbOut (.un .barrier (cmbRs (treeVia .add .shuffle (treeReg .add (.un .barrier (accum .fma cmbHv 8)) 4) 4)))

theorem combineArith_floor : wdepth latB70 combineArith = 17410 := by
  simp only [combineArith, cmbOut, cmbRs, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_cmb, cmbHv_d, latB70] <;> decide
theorem combineStruct_floor : wdepth latB70 combineStruct = 36782 := by
  simp only [combineStruct, cmbOut, cmbRs, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_cmb, cmbHv_d, latB70] <;> decide

/-! ## hc_down_i8 (row 5, q4_hc.cl:978-1057), one output -/

/-- one group's term: int8 -> bf16 (3 conversions) of a loaded tile, two chained DPAS (:980-993) -/
def dnT : FExpr := .bin .dpas (.bin .dpas (.un .round (.un .round (.un .round (.input 0)))) (.input 1)) (.input 2)
/-- the activation: silu, x / (1 + exp(-x)): an exp, an add, a division; then rne (:1053-1057) -/
def dnAct (x : FExpr) : FExpr := .un .round (.bin .special x (withIn .add (.un .special x)))

/-- Forced: `av = fma(t_g, sv, av)` over 8 groups, the 32 k-split sums by a 5-level tree, the activation. -/
theorem dnT_d : wdepth latB70 dnT = 11516 := by decide

theorem acc_dn : wdepth latB70 (accum .fma dnT 8) = 13868 := by
  rw [wdepth_accum _ _ _ _ (by simp [dnT_d, latB70]) (by norm_num)] <;> simp [dnT_d, latB70]

def downArith : FExpr := dnAct (treeReg .add (accum .fma dnT 8) 5)
/-- Present: the 5 tree levels each through SLM and a barrier (strides 16..1, :1046-1052). -/
def downStruct : FExpr := dnAct (treeVia .add .barrier (accum .fma dnT 8) 5)

theorem downArith_floor : wdepth latB70 downArith = 17486 := by
  simp only [downArith, dnAct, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_dn, latB70] <;> decide
theorem downStruct_floor : wdepth latB70 downStruct = 60986 := by
  simp only [downStruct, dnAct, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_dn, latB70] <;> decide

/-! ## hc_up_mix _KR8_A (rows 7-8, q4_hc.cl:791-818), one output -/

/-- one k-group: 32 chained fmas fed by broadcasts (:792-798) -/
def upK : FExpr := accum .fma (.un .shuffle (.input 0)) 32
/-- the 8 k-groups' partials: an 8-fma chain (:808-809), then `gv = rf(sigmoid(rf(acc)))`, `p = rf(gv * xv)` -/
def upGate (acc : FExpr) : FExpr :=
  .un .round (withIn .mul (.un .round (.bin .special (.input 0) (withIn .add (.un .special (.un .round acc))))))
/-- the mean over 4: `((p0 + p1) + p2) + p3` and an exact /4 (:815-818) -/
def upMean (p : FExpr) : FExpr := withIn .mul (.bin .add (.bin .add (.bin .add p p) p) p)

theorem upK_d : wdepth latB70 upK = 18401 := by
  rw [upK, wdepth_accum _ _ _ _ (by simp [wdepth, latB70]) (by norm_num)] <;> simp [wdepth, latB70]

theorem acc_up : wdepth latB70 (accum .fma upK 8) = 20753 := by
  rw [wdepth_accum _ _ _ _ (by simp [upK_d, latB70]) (by norm_num)] <;> simp [upK_d, latB70]
theorem acc_upB : wdepth latB70 (accum .fma (.un .barrier upK) 8) = 29453 := by
  rw [wdepth_accum _ _ _ _ (by simp [wdepth, upK_d, latB70]) (by norm_num)] <;> simp [wdepth, upK_d, latB70]

def upMixArith : FExpr := upMean (upGate (accum .fma upK 8))
/-- Present: the k-group partials through SLM (:804), the p's through SLM (:814). -/
def upMixStruct : FExpr := upMean (.un .barrier (upGate (accum .fma (.un .barrier upK) 8)))

theorem upMixArith_floor : wdepth latB70 upMixArith = 24959 := by
  simp only [upMixArith, upMean, upGate, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_up, latB70] <;> decide
theorem upMixStruct_floor : wdepth latB70 upMixStruct = 42359 := by
  simp only [upMixStruct, upMean, upGate, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_upB, latB70] <;> decide

/-! ## gdn_step_defer (row 14, gdn_step.cl:539-621): the recurrence across rows -/

/-- One row of the delta rule on one state column: `dl = (x - kv) * beta`, `S = fma(k, dl, S)`, `S *= dec`,
then the next row's `kv`: an 8-fma dot over the band and a 4-level band tree (:545-562, :609). -/
def gdnRow (kv : FExpr) : FExpr :=
  treeReg .add (accum .fma (withIn .mul (.tri .fma (.input 0) (withIn .mul (withIn .add kv)) (.input 1))) 8) 4

/-- the l2-normalised key that starts the chain: a 16-fma sum of squares, 7 levels, sqrt, division, scaling -/
def gdnK0 : FExpr := withIn .mul (.un .special (.un .special (treeReg .add (accum .fma (.input 0) 16) 7)))

theorem acc_k0 : wdepth latB70 (accum .fma (.input 0) 16) = 13204 := by
  rw [wdepth_accum _ _ _ _ (by simp [wdepth, latB70]) (by norm_num)] <;> simp [wdepth, latB70]

/-- `n` rows in order (8 verify rows + the replayed pending rows): row r + 1 needs row r's state. -/
def gdnChain : ℕ → FExpr
  | 0 => gdnK0
  | n + 1 => gdnRow (gdnChain n)

theorem gdn_row_cost (kv : FExpr) (h : latB70 .load ≤ wdepth latB70 kv) :
    wdepth latB70 (gdnRow kv) = wdepth latB70 kv + 4704 := by
  simp only [latB70] at h
  have hL : wdepth latB70 (withIn .mul (.tri .fma (.input 0) (withIn .mul (withIn .add kv)) (.input 1))) =
      wdepth latB70 kv + 1176 := by
    simp only [withIn, wdepth, latB70, Nat.max_def]; split_ifs <;> omega
  rw [gdnRow, wdepth_treeReg, wdepth_accum _ _ _ _ (by rw [hL]; simp only [latB70]; omega) (by norm_num), hL]
  simp only [latB70] <;> omega

theorem gdnK0_floor : wdepth latB70 gdnK0 = 17116 := by
  simp only [gdnK0, withIn, wdepth, wdepth_treeReg, acc_k0, latB70] <;> decide

/-- Forced: n rows of the recurrence cost the first key plus 47.04 ns a row, whatever the implementation. -/
theorem gdnChain_floor (n : ℕ) : wdepth latB70 (gdnChain n) = 17116 + n * 4704 := by
  induction n with
  | zero => simp [gdnChain, gdnK0_floor]
  | succ n ih =>
    rw [gdnChain, gdn_row_cost _ (by rw [ih]; simp only [latB70]; omega), ih]; ring

/-! ## moe gate_up (row 22, q4_moe_union.cl:359-384, 802-816), one output -/

/-- one k-group: 4 chained DPAS from 0 -/
def guS : FExpr := .bin .dpas (.bin .dpas (.bin .dpas (.bin .dpas (.input 0) (.input 1)) (.input 1)) (.input 1)) (.input 1)
theorem guS_d : wdepth latB70 guS = 12768 := by decide

theorem acc_gu : wdepth latB70 (accum .fma guS 8) = 15120 := by
  rw [wdepth_accum _ _ _ _ (by simp [guS_d, latB70]) (by norm_num)] <;> simp [guS_d, latB70]

/-- Forced: `c0 += s0 * scale` over 8 groups, the UP_KS 4 partials by a 2-level tree, silu, rne. -/
def gateUpArith : FExpr := dnAct (treeReg .add (accum .fma guS 8) 2)
/-- Present: the 2 tree levels through SLM and barriers (:802-819). -/
def gateUpStruct : FExpr := dnAct (treeVia .add .barrier (accum .fma guS 8) 2)

theorem gateUpArith_floor : wdepth latB70 gateUpArith = 17856 := by
  simp only [gateUpArith, dnAct, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_gu, latB70] <;> decide
theorem gateUpStruct_floor : wdepth latB70 gateUpStruct = 35256 := by
  simp only [gateUpStruct, dnAct, withIn, wdepth, wdepth_treeReg, wdepth_treeVia, acc_gu, latB70] <;> decide

/-! ## The bound, applied: no schedule of any program computing these outputs beats the floors -/

theorem combine_any (P : Prog) (fin : ℕ → ℕ) (hs : Sched latB70 P fin) (k : ℕ) (hk : k < P.code.length)
    (he : P.eval k = combineArith) : 17410 ≤ fin k := by
  have := finish_ge_wdepth latB70 P fin hs k hk; rwa [he, combineArith_floor] at this

theorem gdn_any (n : ℕ) (P : Prog) (fin : ℕ → ℕ) (hs : Sched latB70 P fin) (k : ℕ) (hk : k < P.code.length)
    (he : P.eval k = gdnChain n) : 17116 + n * 4704 ≤ fin k := by
  have := finish_ge_wdepth latB70 P fin hs k hk; rwa [he, gdnChain_floor] at this

end Lean2Bean.Iais.CritKernels
