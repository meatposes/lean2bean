import Mathlib

/-!
# T001: tensor-parallel decode step of Qwen4-35B-A3B on iais (two B70s)

A decode step is a sum of kernel families. One family's device time on one card is
`T = L + b / B`:
* `L ≥ 0` is its latency/launch part (does not depend on the bytes it reads),
* `b` is the bytes it reads,
* `B` is the bandwidth it achieves, with `0 < B ≤ Bmax`, the roof measured through a launch.

Under tensor parallelism each card runs the same launches and reads `r · b` bytes, with `0 ≤ r ≤ 1`
(`r = 1/2` for weights split over the cards, `r = 1` for replicated ones). `L` and `B` carry over
unchanged: that is the modelling assumption, and the model boundary.

Neither `L` nor `B` is measured per family. The theorems bound the TP time using only what was
measured on one card: `T`, `b`, `r` and `Bmax`.
-/

namespace Lean2Bean.Iais.TpDecode

/-- One kernel family's cost model. -/
structure Family where
  L : ℝ      -- latency / launch part, seconds
  b : ℝ      -- bytes read per step on one card
  B : ℝ      -- achieved bandwidth, bytes / second
  r : ℝ      -- TP byte ratio: bytes per card under tp / bytes on one card
  hL : 0 ≤ L
  hb : 0 ≤ b
  hB : 0 < B
  hr0 : 0 ≤ r
  hr1 : r ≤ 1

/-- One-card step time of a family. -/
noncomputable def Family.T (f : Family) : ℝ := f.L + f.b / f.B

/-- Per-card time of the family under tensor parallelism (same launches, `r · b` bytes). -/
noncomputable def Family.Ttp (f : Family) : ℝ := f.L + f.r * f.b / f.B

/-- The TP time is the one-card time minus the bytes that were split off. -/
theorem Ttp_eq (f : Family) : f.Ttp = f.T - (1 - f.r) * (f.b / f.B) := by
  unfold Family.Ttp Family.T; ring

/-- Lower bound: no family runs faster under TP than its fully-scaled time `r · T`. -/
theorem Ttp_ge (f : Family) : f.r * f.T ≤ f.Ttp := by
  unfold Family.Ttp Family.T
  have h1 : 0 ≤ (1 - f.r) * f.L := mul_nonneg (by linarith [f.hr1]) f.hL
  have : f.r * (f.L + f.b / f.B) = f.L + f.r * f.b / f.B - (1 - f.r) * f.L := by ring
  rw [this]; linarith

/-- Upper bound: with `B ≤ Bmax`, the split bytes save at least `(1 - r) · b / Bmax`. -/
theorem Ttp_le (f : Family) (Bmax : ℝ) (hBmax : f.B ≤ Bmax) :
    f.Ttp ≤ f.T - (1 - f.r) * (f.b / Bmax) := by
  rw [Ttp_eq]
  have hpos : 0 < Bmax := lt_of_lt_of_le f.hB hBmax
  have : f.b / Bmax ≤ f.b / f.B := div_le_div_of_nonneg_left f.hb f.hB hBmax
  have h1r : 0 ≤ 1 - f.r := by linarith [f.hr1]
  nlinarith [mul_le_mul_of_nonneg_left this h1r]

/-- A replicated family (`r = 1`) costs exactly what it costs on one card. -/
theorem Ttp_replicated (f : Family) (h : f.r = 1) : f.Ttp = f.T := by
  rw [Ttp_eq, h]; ring

/-- The TP step: the families' per-card time, plus `n` crossings at cost `c` each, plus a dispatch gap `g`. -/
noncomputable def stepTp {ι : Type*} (s : Finset ι) (F : ι → Family) (n c g : ℝ) : ℝ :=
  (∑ i ∈ s, (F i).Ttp) + n * c + g

/-- Interval for the whole TP step from one-card data only. -/
theorem stepTp_bounds {ι : Type*} (s : Finset ι) (F : ι → Family) (Bmax n c g : ℝ)
    (hB : ∀ i ∈ s, (F i).B ≤ Bmax) :
    (∑ i ∈ s, (F i).r * (F i).T) + n * c + g ≤ stepTp s F n c g ∧
    stepTp s F n c g ≤ (∑ i ∈ s, ((F i).T - (1 - (F i).r) * ((F i).b / Bmax))) + n * c + g := by
  unfold stepTp
  constructor
  · have := Finset.sum_le_sum (fun i (_ : i ∈ s) => Ttp_ge (F i)); linarith
  · have := Finset.sum_le_sum (fun i hi => Ttp_le (F i) Bmax (hB i hi)); linarith

/-- Ruling options out: however fast the split kernels get, the TP step never drops below the replicated
families plus the crossings. With `R` the replicated set, any lever that only speeds up split kernels is
capped by this floor. -/
theorem stepTp_floor {ι : Type*} (s R : Finset ι) (F : ι → Family) (n c g : ℝ)
    (hR : R ⊆ s) (hrep : ∀ i ∈ R, (F i).r = 1) :
    (∑ i ∈ R, (F i).T) + n * c + g ≤ stepTp s F n c g := by
  unfold stepTp
  have hnn : ∀ i ∈ s, 0 ≤ (F i).Ttp := fun i _ => by
    unfold Family.Ttp
    exact add_nonneg (F i).hL (div_nonneg (mul_nonneg (F i).hr0 (F i).hb) (le_of_lt (F i).hB))
  have hsub : ∑ i ∈ R, (F i).Ttp ≤ ∑ i ∈ s, (F i).Ttp := Finset.sum_le_sum_of_subset_of_nonneg hR
    (fun i hi _ => hnn i hi)
  have heq : ∑ i ∈ R, (F i).Ttp = ∑ i ∈ R, (F i).T :=
    Finset.sum_congr rfl (fun i hi => Ttp_replicated (F i) (hrep i hi))
  linarith

/-- Speedup ceiling: one-card step `t1` over the TP floor. -/
theorem speedup_le {ι : Type*} (s R : Finset ι) (F : ι → Family) (n c g t1 : ℝ)
    (hR : R ⊆ s) (hrep : ∀ i ∈ R, (F i).r = 1) (ht1 : 0 ≤ t1)
    (hfloor : 0 < (∑ i ∈ R, (F i).T) + n * c + g) :
    t1 / stepTp s F n c g ≤ t1 / ((∑ i ∈ R, (F i).T) + n * c + g) :=
  div_le_div_of_nonneg_left ht1 hfloor (stepTp_floor s R F n c g hR hrep)

end Lean2Bean.Iais.TpDecode
