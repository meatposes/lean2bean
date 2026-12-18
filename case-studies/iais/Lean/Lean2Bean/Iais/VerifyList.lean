import Mathlib

/-!
# T003: the 8-row DFlash verify list of Qwen4-35B-A3B under tensor parallelism (two B70s)

The served shape at one request is a DFlash round: a draft pass, then an 8-row verify list (K 7) on both cards.
The list is a sequence of launches on each card. Its device span is the launches' times plus the gaps between them.
Launches group into kernel families (the HC down, the MoE gate||up, the out_proj with its peer send, ...).

The model has two rig parameters, both measured:
* `B`: the read roof through a launch (bytes/s),
* `ℓ`: the device floor of one launch (s).

**Model boundary (the assumption the theorems rest on):** a form of a family that reads `b` bytes in `n` launches
takes at least `max (n ℓ) (b / B)`. Each launch costs at least `ℓ`, and the bytes stream at most at `B`. The model
ignores compute and the serial paths a bitwise contract imposes. Those only raise the true floor, so every ceiling
below stays a ceiling.

Proofs give the structure; the calibrated numbers (bench/t003_predict.py) give the values.
-/

namespace Lean2Bean.Iais.VerifyList

/-- The rig: the read roof `B` and the launch floor `ℓ`. -/
structure Rig where
  B : ℝ
  ℓ : ℝ
  hB : 0 < B
  hℓ : 0 ≤ ℓ

/-- One kernel family on one card: `n` launches reading `b` bytes, measured device time `T`. -/
structure Fam where
  n : ℕ
  b : ℝ
  T : ℝ
  hb : 0 ≤ b

/-- The floor of a family that reads `b` bytes in `n` launches. -/
noncomputable def floor (r : Rig) (n : ℕ) (b : ℝ) : ℝ := max (n * r.ℓ) (b / r.B)

/-- A form taking `T` is admissible on the rig when it does not beat the floor (the model boundary). -/
def Admissible (r : Rig) (n : ℕ) (b T : ℝ) : Prop := floor r n b ≤ T

/-- Headroom: the measured time above the floor. -/
noncomputable def headroom (r : Rig) (f : Fam) : ℝ := f.T - floor r f.n f.b

-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem floor_nonneg (r : Rig) (n : ℕ) (b : ℝ) (hb : 0 ≤ b) : 0 ≤ floor r n b :=
  le_trans (div_nonneg hb (le_of_lt r.hB)) (le_max_right _ _)

/-- The floor only rises with more launches or more bytes. -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem floor_mono (r : Rig) {n n' : ℕ} {b b' : ℝ} (hn : n ≤ n') (hb : b ≤ b') :
    floor r n b ≤ floor r n' b' := by
  unfold floor
  apply max_le_max
  · exact mul_le_mul_of_nonneg_right (by exact_mod_cast hn) r.hℓ
  · exact div_le_div_of_nonneg_right hb (le_of_lt r.hB)

/-- **Ruling out (one family).** A rewrite of the family with `n'` launches reading `b'` bytes saves at most
`T - floor n' b'`. -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem saving_le (r : Rig) (f : Fam) {n' : ℕ} {b' T' : ℝ} (h : Admissible r n' b' T') :
    f.T - T' ≤ f.T - floor r n' b' := by
  unfold Admissible at h; linarith

-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem saving_le_headroom (r : Rig) (f : Fam) {T' : ℝ} (h : Admissible r f.n f.b T') :
    f.T - T' ≤ headroom r f := by
  unfold headroom; exact saving_le r f h

/-- The list on one card: its families' times plus the gaps `G` between launches. -/
noncomputable def span {ι : Type*} (s : Finset ι) (F : ι → Fam) (G : ℝ) : ℝ := (∑ i ∈ s, (F i).T) + G

/-- **Ruling out (the list).** Rewriting any set `C` of families, each keeping its bytes and launches, and leaving
the gaps, cannot bring the span below the measured span minus the summed headroom of `C`. -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem span_ge {ι : Type*} [DecidableEq ι] (r : Rig) (s C : Finset ι) (F : ι → Fam) (T' : ι → ℝ) (G : ℝ)
    (hC : C ⊆ s) (hadm : ∀ i ∈ C, Admissible r (F i).n (F i).b (T' i)) :
    span s F G - ∑ i ∈ C, headroom r (F i) ≤
      (∑ i ∈ s \ C, (F i).T) + (∑ i ∈ C, T' i) + G := by
  unfold span
  have hsplit : ∑ i ∈ s, (F i).T = ∑ i ∈ s \ C, (F i).T + ∑ i ∈ C, (F i).T :=
    (Finset.sum_sdiff hC).symm
  have hle : ∀ i ∈ C, (F i).T - headroom r (F i) ≤ T' i := by
    intro i hi
    have := hadm i hi
    unfold headroom Admissible at *
    linarith
  have hsum : ∑ i ∈ C, ((F i).T - headroom r (F i)) ≤ ∑ i ∈ C, T' i := Finset.sum_le_sum hle
  rw [Finset.sum_sub_distrib] at hsum
  linarith

/-- **Fusion.** Merging families into one form with `n'` launches and the same bytes removes
`(∑ n) - n'` gaps of at most `γ` each. The span saves at most the families' time plus those gaps minus the merged
floor. -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem fusion_saving_le (r : Rig) (T b γ T' : ℝ) (nsum n' : ℕ) (_hn : n' ≤ nsum)
    (hadm : Admissible r n' b T') :
    (T + (nsum - n') * γ) - T' ≤ T + (nsum - n') * γ - floor r n' b := by
  unfold Admissible at hadm; linarith

/-! ## The MoE: distinct experts of an M-row list -/

/-- The experts an M-row list reads in one layer: the union of its rows' routes. Each row routes to `k` experts
of `E`. The union holds at least one row's `k` and at most `min (M k) E`, whatever the routing. -/
theorem union_card_bounds {M E k : ℕ} (route : Fin M → Finset (Fin E)) (hk : ∀ i, (route i).card = k)
    (i₀ : Fin M) :
    k ≤ (Finset.univ.biUnion route).card ∧ (Finset.univ.biUnion route).card ≤ min (M * k) E := by
  refine ⟨?_, le_min ?_ ?_⟩
  · rw [← hk i₀]
    exact Finset.card_le_card (Finset.subset_biUnion_of_mem route (Finset.mem_univ i₀))
  · calc (Finset.univ.biUnion route).card ≤ ∑ i, (route i).card := Finset.card_biUnion_le
      _ = ∑ _i : Fin M, k := by simp [hk]
      _ = M * k := by simp
  · simpa using Finset.card_le_univ (Finset.univ.biUnion route)

/-- The MoE weight bytes a card reads in a list: `L` layers, `U` distinct routed experts a layer at `e` bytes
each (a card's half), and the shared expert's `sh`. -/
noncomputable def moeBytes (L U e sh : ℝ) : ℝ := L * (U * e + sh)

-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem moeBytes_mono (L e sh : ℝ) (hL : 0 ≤ L) (he : 0 ≤ e) {U U' : ℝ} (h : U ≤ U') :
    moeBytes L U e sh ≤ moeBytes L U' e sh := by
  unfold moeBytes
  have : U * e ≤ U' * e := mul_le_mul_of_nonneg_right h he
  nlinarith

/-! ## Splitting a replicated family across the two cards -/

/-- The hyper-connections run whole on both cards (replicated). Splitting one between the cards halves its bytes
but adds a crossing at each of its `n` points, at cost `c` each. Its floor does not drop when
`c ≥ b / (2 B n)`. -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem split_no_gain (B b c : ℝ) (n : ℕ) (hB : 0 < B) (hn : 0 < n) (hc : b / (2 * B * n) ≤ c) :
    b / B ≤ b / (2 * B) + n * c := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h2 : b / (2 * B * n) * n = b / (2 * B) := by field_simp
  have : b / (2 * B) ≤ n * c := by
    calc b / (2 * B) = b / (2 * B * n) * n := h2.symm
      _ ≤ c * n := mul_le_mul_of_nonneg_right hc (le_of_lt hn')
      _ = n * c := by ring
  have hsplit : b / B = b / (2 * B) + b / (2 * B) := by field_simp; ring
  linarith

/-! ## The crossings' payload (P-010, P-011)

A family that sends `p` bytes to the peer at link rate `β` after reading for `R` takes `R + p / β` when the send is
serial (measured: the out_proj and the MoE finish both are). Any form that overlaps the two still takes at least the
longer of them, so overlap saves at most the shorter. -/

@[deprecated "falsified by P-014..P-017: a peer payload sent from inside a kernel leaves only at the kernel's end (A-006), so it never overlaps that kernel's reads; use split_saving_le" (since := "2026-12-15")]
theorem overlap_saving_le (R P T' : ℝ) (hT' : max R P ≤ T') :
    (R + P) - T' ≤ min R P := by
  rcases le_total R P with h | h
  · rw [min_eq_left h]; rw [max_eq_right h] at hT'; linarith
  · rw [min_eq_right h]; rw [max_eq_left h] at hT'; linarith

/-- Fewer bytes on the link: with the reads unchanged and the send serial, cutting the payload from `p` to `p'`
saves exactly `(p - p') / β`. -/
@[deprecated "falsified by P-012 for the finish that waits on the peer (half the payload saved 0.056 of 0.196 ms): holds for a lone send only (P-011)" (since := "2026-12-15")]
theorem payload_cut (R p p' β : ℝ) (hβ : 0 < β) :
    (R + p / β) - (R + p' / β) = (p - p') / β := by
  field_simp; ring

/-! ## The MoE crossing sent by the down (EARLY_MAIL, P-014)

One layer, per card. Today: the down `Td`, then the finish: its own sums `o`, its send `D` (serial, P-011) and the
wait on the peer `wt`. The early-mail form: the down in its order `Tr`, the work-groups' election (fence + counter)
`F`, the tiles' sums and stores `X`, the payload left after the reads `De`, then the finish's sums `o` and its wait
`we`. A tile's mail leaves only after its last work-group, so with the tiles completing in `w` waves the last wave's
share `D / w` cannot overlap any read: `D / w ≤ De`. Boundary: `F` and `X` are the same in either order (the same code
on the same work-groups). -/

/-- What a win needs: the election, the tiles' sums and the last wave's payload together must fit under what the
finish's send and wait cost today, plus what the order saves. -/
@[deprecated "superseded by the kernel-end term (A-006): its De >= D / w overlap model is falsified (P-015..P-017); use split_saving_le" (since := "2026-12-15")]
theorem early_mail_needs (Td Tr F X De o we D wt w : ℝ) (hDe : D / w ≤ De) (hwe : 0 ≤ we)
    (hwin : Tr + F + X + De + o + we < Td + o + D + wt) :
    F + X + D / w < (Td - Tr) + D + wt := by
  linarith

/-- Calibrating `F + X` from the arm with the down's own order (`Tr = Td`): its down `Tc` holds them and at most the
whole payload, so `F + X ≥ Tc - Td - D`. -/
@[deprecated "superseded with early_mail_needs (P-015..P-017)" (since := "2026-12-15")]
theorem early_mail_calibrate (Td Tc F X Dc D : ℝ) (hc : Tc = Td + F + X + Dc) (hDc : Dc ≤ D) :
    Tc - Td - D ≤ F + X := by
  linarith

/-- **No-go.** If the calibrated election cost already reaches the budget, no dispatch order wins (any `w > 0`). -/
@[deprecated "superseded with early_mail_needs (P-015..P-017); the redesign's ceiling is early_mail_flush_ceiling / split_saving_le" (since := "2026-12-15")]
theorem early_mail_no_go (Td Tr Tc F X Dc De o we D wt w : ℝ) (hw : 0 < w) (hD : 0 ≤ D)
    (hc : Tc = Td + F + X + Dc) (hDc : Dc ≤ D) (hDe : D / w ≤ De) (hwe : 0 ≤ we)
    (hbudget : (Td - Tr) + D + wt ≤ Tc - Td - D) :
    Td + o + D + wt ≤ Tr + F + X + De + o + we := by
  have h1 := early_mail_calibrate Td Tc F X Dc D hc hDc
  have h2 : 0 ≤ D / w := div_nonneg hD (le_of_lt hw)
  by_contra hcon
  push Not at hcon
  have := early_mail_needs Td Tr F X De o we D wt w hDe hwe hcon
  linarith

/-- **The kernel-end term (windows M, stamps).** Mail sent from inside a kernel reaches the peer no sooner than `Tf`
after that kernel ends, whenever it was issued. Then any form that mails from the down finishes the crossing no
sooner than its down `Tdn` plus `Tf`, so it beats today's down + finish `B` only if `Tdn + Tf < B`. The ceiling of
any such form is `B - (Td + Tf)`, with `Td` the down in its fastest known form (`Td ≤ Tdn`). -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem early_mail_flush_floor (Tdn Tf arrival fin : ℝ) (harr : Tdn + Tf ≤ arrival) (hfin : arrival ≤ fin) :
    Tdn + Tf ≤ fin := le_trans harr hfin

-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem early_mail_flush_ceiling (B Td Tdn Tf fin : ℝ) (hTd : Td ≤ Tdn) (hfin : Tdn + Tf ≤ fin) :
    B - fin ≤ B - (Td + Tf) := by linarith

/-! ## Kernel boundaries move a peer payload: the repaired crossing model (T003, G6 after P-012..P-017)

Mechanism terms (ASSUMPTIONS.md):
* A-006 (validated, window M stamps): data a kernel writes to peer memory leaves at that kernel's end and reaches the
  peer a fixed `τ` plus its drain later, whenever it was issued inside the kernel.
* A-007 (open): a launch's payload drains beside the next launch's reads at the link's rate.
* A-008 (open): each extra launch costs `g` (its launch, gap, ramp and tail), the same for every split.

A sender (the MoE down, the out_proj) is cut into `s ≥ 1` launches, each taking an equal share of its reads `R` and
of its payload `D` (the payload's drain time at the link's rate). Each share drains after its launch, beside the later
launches (A-007), so the crossing ends with the last share: `R + (s - 1) g + τ + D / s`, against `R + τ + D` in one
launch. -/

/-- The crossing's end when the sender is cut into `s` launches. -/
noncomputable def splitEnd (R D g τ s : ℝ) : ℝ := R + (s - 1) * g + τ + D / s

-- Lemma: the saving of `s` launches against one.
theorem split_saving_eq (R D g τ s : ℝ) (hs : 0 < s) :
    splitEnd R D g τ 1 - splitEnd R D g τ s = D - D / s - (s - 1) * g := by
  unfold splitEnd
  field_simp
  ring

/-- **Bounds: every split of a sender into launches, at any count** (headline, G2).
Whatever the number of launches `s`, cutting a sender saves at most `(√D - √g)²`. The best count is `√(D / g)` (AM-GM).
On the MoE down, D = 9.8 µs a layer (128 KB at 13.4 GB/s), this gives:
- g = 1 µs: at most 4.5 µs a layer, 0.18 ms a list, c1 ≤ +1.8%;
- g = 2 µs: at most 2.9 µs a layer.
On the out_proj, D = 4.9 µs, this gives:
- g = 1 µs: at most 1.5 µs a layer, 0.06 ms a list.
Bounds: the kernel-split candidate for both crossings, before any build. -/
theorem split_saving_le (R D g τ s : ℝ) (hD : 0 ≤ D) (hg : 0 ≤ g) (hs : 0 < s) :
    splitEnd R D g τ 1 - splitEnd R D g τ s ≤ (Real.sqrt D - Real.sqrt g) ^ 2 := by
  rw [split_saving_eq R D g τ s hs]
  have hDs : Real.sqrt (D / s) ^ 2 = D / s := Real.sq_sqrt (div_nonneg hD hs.le)
  have hsg : Real.sqrt (s * g) ^ 2 = s * g := Real.sq_sqrt (mul_nonneg hs.le hg)
  have hprod : Real.sqrt (D / s) * Real.sqrt (s * g) = Real.sqrt D * Real.sqrt g := by
    rw [← Real.sqrt_mul (div_nonneg hD hs.le), ← Real.sqrt_mul hD]
    congr 1
    field_simp
  have h1 : 0 ≤ (Real.sqrt (D / s) - Real.sqrt (s * g)) ^ 2 := sq_nonneg _
  rw [sub_sq, hDs, hsg] at h1
  have key : 2 * (Real.sqrt D * Real.sqrt g) ≤ D / s + s * g := by
    have : 2 * Real.sqrt (D / s) * Real.sqrt (s * g) = 2 * (Real.sqrt D * Real.sqrt g) := by
      rw [mul_assoc, hprod]
    linarith
  have hsq : (Real.sqrt D - Real.sqrt g) ^ 2 = D - 2 * (Real.sqrt D * Real.sqrt g) + g := by
    rw [sub_sq, Real.sq_sqrt hD, Real.sq_sqrt hg]
    ring
  rw [hsq]
  nlinarith [key]

/-- **Rules out: cutting a sender whose extra launch costs at least its payload** (headline, G2). If `g ≥ D`, no count
of launches `s ≥ 1` saves anything. On the out_proj, D = 4.9 µs: an extra launch of 4.9 µs or more rules its split
out. -/
theorem split_no_gain_if (R D g τ s : ℝ) (hD : 0 ≤ D) (hgD : D ≤ g) (hs : 1 ≤ s) :
    splitEnd R D g τ 1 - splitEnd R D g τ s ≤ 0 := by
  rw [split_saving_eq R D g τ s (by linarith)]
  have h1 : D / s ≤ D := div_le_self hD hs
  have h2 : 0 ≤ s - 1 := by linarith
  have h3 : D - D / s ≤ (s - 1) * D := by
    have : D - D / s = (s - 1) * (D / s) := by field_simp
    rw [this]
    exact mul_le_mul_of_nonneg_left h1 h2
  nlinarith [mul_le_mul_of_nonneg_left hgD h2]

/-! ## From the list to the served rate (one request) -/

/-- One request's DFlash round takes `D` (draft + verify + commit) and yields `a` ids on average. Saving `s` in
the verify list raises the rate by exactly `s / (D - s)`. -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem served_gain (a D s : ℝ) (ha : 0 < a) (hs : 0 ≤ s) (hsD : s < D) :
    (a / (D - s)) / (a / D) - 1 = s / (D - s) := by
  have hD : 0 < D := lt_of_le_of_lt hs hsD
  have hDs : 0 < D - s := by linarith
  field_simp
  ring

/-- The gain is monotone in the saving: a ceiling `S` on the saving is a ceiling `S / (D - S)` on the gain. -/
-- Lemma (fails G2 (c)/(d): the conclusion follows by substituting numbers into its hypotheses; not a headline theorem).
theorem served_gain_le (D s S : ℝ) (hs : 0 ≤ s) (hS : s ≤ S) (hSD : S < D) :
    s / (D - s) ≤ S / (D - S) := by
  have h1 : 0 < D - S := by linarith
  have h2 : 0 < D - s := by linarith
  rw [div_le_div_iff₀ h2 h1]
  nlinarith

end Lean2Bean.Iais.VerifyList
