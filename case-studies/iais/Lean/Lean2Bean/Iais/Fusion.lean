import Mathlib

/-!
# T005 step 2: which launches of a verify-list layer can merge without a grid-wide barrier

The 5-row and 8-row verify lists run 787 launches a card in one in-order list (A-017): 24 GDN layers of 18 launches,
11 QSA layers of 23, 5 drafter-tap layers of 19 (a GDN layer plus `tap_mean` after the first `q4_hc_up_mix`), and a
7-launch embed/head part (`research/t005/launch_skeleton.json`, `bench/runs/q4probe-t003a-base-r1.log`). Each launch
boundary costs a gap of about 1 us plus ramp and tail. The question: how many boundaries can go, and which.

A boundary can go in three ways:
* **barrier-free fusion** (this file): the two launches become one, and the only synchronisation inside a launch is
  the work-group barrier. So every consumer work-group must sit in the same fused work-group as every producer
  work-group it reads from (`Valid`).
* **grid-barrier fusion**: a software grid barrier (device-scope fence and atomics) inside a persistent kernel.
  Its price is an open measurement (T005 step 3), not a structural question.
* **recompute**: a consumer redoes the producer work it needs. Not covered here.

Facts come from `research/t005/access_classes.md` (Hermes's extraction, spot-checked: 10 of 10 facts right). Each
boundary below cites the rows it uses. Grid shapes are the capture's, at 8 rows unless `M` is a parameter.

## Assumptions
* A-021 (validated, device query + spec): a work-group runs on one Xe core (its SLM lives there), and a B70 has
  32 Xe cores (`clinfo`: 8 slices x 4 sub-slices, 256 EUs). `cores := 32`.
* A-022 (open): data a kernel stores to the peer reaches the peer while that kernel still runs, if the kernel then
  waits for the peer. Needed only by the out_proj + tp_sum candidate (`out_tpsum_retiled`). A-006 says the down's
  mail leaves only at its kernel's end; `q4_moe_finish_mail` sends and waits inside one kernel and completes, so
  A-006 as written is too broad, and the line between the two cases is unknown.

## What it settles
* `width_le_of_hub`: any barrier-free fusion of a boundary whose consumer groups each read one common producer
  work-group has at most `card K` fused work-groups, whatever the assignment.
* Every dependent boundary on the layers' longest chains caps the fused launch below the cores the pair uses today
  (`Keeps`): most at 1 work-group, the rest at 2, 5, 8 (= rows), or 16.
* `gdn_stages`, `qsa_stages`: so a fused GDN layer keeps at least 16 launches of 18 (17 without A-022), a QSA layer
  at least 19 of 23 (20 without A-022, 21 if `q4_qsa_cand` cannot join `q4_qsa_score`), and a tap layer at least
  16 of 19. The removable ones are named: independent launches run side by side, plus the two conditional ones.
-/

namespace Lean2Bean.Iais.Fusion

open Finset

/-! ## 1. Two launches, one fused launch -/

section General
variable {P C K α : Type}

/-- A barrier-free, recompute-free fusion of a producer launch (work-groups `P`) and the next launch (work-groups
`C`): every work-group goes to one fused work-group `f x`. A consumer work-group and every producer work-group it
reads from share a fused work-group, because the only synchronisation inside one launch is the work-group barrier. -/
def Valid (needs : C → P → Prop) (f : P ⊕ C → α) : Prop :=
  ∀ c p, needs c p → f (.inr c) = f (.inl p)

/-- The fused launch keeps the cores the pair uses today: at least `min (max nP nC) cores` work-groups. A work-group
runs on one Xe core (A-021), so fewer fused work-groups leave cores idle that one of the two launches fills today. -/
def Keeps (w nP nC cores : ℕ) : Prop := min (max nP nC) cores ≤ w

/-- B70: 32 Xe cores (A-021). -/
def cores : ℕ := 32

/-- **Bounds: the work-groups of any barrier-free fusion.** Consumers grouped by `kC`; each group reads one common
producer work-group (`pick k`); every producer work-group is read by some consumer. Then every barrier-free fusion,
whatever its assignment, has at most `card K` fused work-groups. -/
theorem width_le_of_hub [Fintype P] [Fintype C] [Fintype K] [DecidableEq α]
    (needs : C → P → Prop) (kC : C → K) (pick : K → P)
    (hpick : ∀ c, needs c (pick (kC c))) (cover : ∀ p, ∃ c, needs c p)
    (f : P ⊕ C → α) (hf : Valid needs f) :
    (univ.image f).card ≤ Fintype.card K := by
  have hc : ∀ c, f (.inr c) = f (.inl (pick (kC c))) := fun c => hf c _ (hpick c)
  have sub : univ.image f ⊆ univ.image (fun k => f (.inl (pick k))) := by
    intro y hy
    simp only [mem_image, mem_univ, true_and] at hy ⊢
    obtain ⟨x, rfl⟩ := hy
    rcases x with p | c
    · obtain ⟨c, hcp⟩ := cover p
      exact ⟨kC c, by rw [← hc c, hf c p hcp]⟩
    · exact ⟨kC c, (hc c).symm⟩
  calc (univ.image f).card ≤ (univ.image (fun k => f (.inl (pick k)))).card := card_le_card sub
    _ ≤ (univ : Finset K).card := card_image_le
    _ = Fintype.card K := card_univ

/-- Keyed boundaries: consumer `c` reads producer `p` exactly when their keys agree (a row, a head, a fold group).
With a producer and a consumer for every key, any barrier-free fusion has at most `card K` work-groups... -/
theorem width_le_keyed [Fintype P] [Fintype C] [Fintype K] [DecidableEq α]
    (kP : P → K) (kC : C → K) (rP : K → P) (hrP : ∀ k, kP (rP k) = k) (rC : K → C) (hrC : ∀ k, kC (rC k) = k)
    (f : P ⊕ C → α) (hf : Valid (fun c p => kP p = kC c) f) :
    (univ.image f).card ≤ Fintype.card K :=
  width_le_of_hub _ kC rP (fun _ => hrP _) (fun p => ⟨rC (kP p), (hrC _).symm⟩) f hf

/-- ...and exactly `card K` is reached: grouping by the key is itself a valid fusion. -/
theorem keyed_reached [Fintype P] [Fintype C] [Fintype K] [DecidableEq K]
    (kP : P → K) (kC : C → K) (rC : K → C) (hrC : ∀ k, kC (rC k) = k) :
    Valid (fun c p => kP p = kC c) (Sum.elim kP kC) ∧
      (univ.image (Sum.elim kP kC)).card = Fintype.card K := by
  refine ⟨fun c p h => h.symm, ?_⟩
  rw [← card_univ]
  congr 1
  ext k
  simp only [mem_image, mem_univ, true_and, iff_true]
  exact ⟨.inr (rC k), hrC k⟩

/-- A consumer that reads every producer work-group (a whole row of a column-tiled producer that holds every row,
or a single-work-group producer or consumer): any barrier-free fusion is one work-group. -/
theorem width_le_one_of_complete [Fintype P] [Fintype C] [Nonempty P] [Nonempty C] [DecidableEq α]
    (needs : C → P → Prop) (h : ∀ c p, needs c p) (f : P ⊕ C → α) (hf : Valid needs f) :
    (univ.image f).card ≤ 1 := by
  have := width_le_of_hub needs (fun _ => ()) (fun _ => Classical.arbitrary P) (fun c => h _ _)
    (fun p => ⟨Classical.arbitrary C, h _ _⟩) f hf
  simpa using this

/-- Fan-in: every consumer reads some producer, every producer is read. Then at most `card P` fused work-groups. -/
theorem width_le_producers [Fintype P] [Fintype C] [DecidableEq α]
    (needs : C → P → Prop) (h : ∀ c, ∃ p, needs c p) (cover : ∀ p, ∃ c, needs c p)
    (f : P ⊕ C → α) (hf : Valid needs f) :
    (univ.image f).card ≤ Fintype.card P := by
  classical
  exact width_le_of_hub needs (fun c => (h c).choose) id (fun c => (h c).choose_spec) cover f hf

theorem not_keeps {w k nP nC cores : ℕ} (hw : w ≤ k) (hk : k < min (max nP nC) cores) :
    ¬ Keeps w nP nC cores := by
  unfold Keeps; omega

/-- Two launches with no data between them (neither reads what the other writes) merge freely: any assignment is
valid, including one fused work-group per original work-group. -/
theorem independent_valid (f : P ⊕ C → α) : Valid (fun (_ : C) (_ : P) => False) f :=
  fun _ _ h => h.elim

end General

/-! ## 2. The boundaries on the layers' longest chains

Each theorem: the boundary's reads, as a `needs` relation; the bound on any barrier-free fusion; and that the bound
is below the cores the pair uses today (`¬ Keeps`). `M` = the list's rows (5 or 8; the wide lists' kernels are built
for 5-8 rows). Work-groups are named by their grid coordinates. -/

section Boundaries
variable {α : Type} [DecidableEq α]

/-- Row block of 4 (8 rows). -/
def blk4 (m : Fin 8) : Fin 2 := ⟨m.val / 4, by have := m.isLt; omega⟩
/-- out_proj tile (32 columns) -> tp_sum fold group (128 columns). -/
def div4 (t : Fin 64) : Fin 16 := ⟨t.val / 4, by have := t.isLt; omega⟩
/-- idx gemv tile (16 columns) -> indexer head (128 columns). -/
def div8 (t : Fin 40) : Fin 5 := ⟨t.val / 8, by have := t.isLt; omega⟩
/-- moe down tile (16 columns) -> finish tile (256 columns). -/
def div16 (n : Fin 128) : Fin 8 := ⟨n.val / 16, by have := n.isLt; omega⟩

/-- **Rules out: barrier-free fusion of a whole-row reader with a column-tiled producer that holds every row.**
Producer: column tiles, each over all `M` rows (`q4_hc_up_mix` (128), the `gemm_sm` linears (192, 288 = 144 x 2,
64), `gemv_bf16` (17, 40, 2), `q4_hc_down_i8` at 5 rows (17); access_classes rows 7, 9, 10, 12, 13, 19, 27, 5).
Consumer: reads whole rows, all K (rows 5, 7, 9, 10, 12, 13, 19, 20, 27: `row`/`all`). Covers, on the chains:
down -> up_mix, up_mix -> qkvz / qkvg / idx gemv / router gemv, prep_gated_head -> out_proj, q4_qsa_reduce ->
o_proj, out_proj -> q4_hc_combine_norm (`_S1` reads the whole partials row), router gemv -> q4_route. Also the
single-work-group ends: q4_route -> q4_moe_plan (one work-group reads every route row, row 21) and q4_moe_plan ->
q4_moe_gate_up (every set reads the plan, row 22). One fused work-group. -/
theorem complete_boundary {nP nC : ℕ} (hP : 0 < nP) (hC : 0 < nC) (hk : 1 < min (max nP nC) cores)
    (f : Fin nP ⊕ Fin nC → α) (hf : Valid (fun _ _ => True) f) :
    ¬ Keeps (univ.image f).card nP nC cores :=
  haveI : Nonempty (Fin nP) := ⟨⟨0, hP⟩⟩
  haveI : Nonempty (Fin nC) := ⟨⟨0, hC⟩⟩
  not_keeps (width_le_one_of_complete _ (fun _ _ => trivial) f hf) hk

/-- **Rules out: q4_hc_combine_norm -> q4_hc_down_i8 without a barrier (8 rows).** combine (s, m), grid (4, 8), writes
xn (s, m) (row 2/3: `q4_hc.cl:184`, `s` `:214/313`, `m` `:192/314`); down (n, r), grid (17, 2), reads xn rows
[4r, 4r + 4), all K = 4 x 2048 (row 5: `q4_hc.cl:966`, DN_MR 4 at 8 rows, `qwen4exp_kernels.h:278`). At most 2 fused
work-groups, against 34 down work-groups today. (At 5 rows the down holds every row: `complete_boundary`.) -/
theorem combine_down_8 (f : (Fin 4 × Fin 8) ⊕ (Fin 17 × Fin 2) → α)
    (hf : Valid (fun c p => blk4 p.2 = c.2) f) :
    (univ.image f).card ≤ 2 ∧ ¬ Keeps (univ.image f).card 32 34 cores := by
  have h := width_le_keyed (fun p : Fin 4 × Fin 8 => blk4 p.2)
    (fun c : Fin 17 × Fin 2 => c.2) (fun k => (0, ⟨4 * k.val, by have := k.isLt; omega⟩)) (by decide)
    (fun k => (0, k)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  exact ⟨h, not_keeps h (by decide)⟩

/-- **Rules out: the qkvz projection -> gdn_step without a barrier.** gdn_step (h, c), grid (16, 2):
every work-item holds one whole state column, all 128 k rows (`gdn_step.cl:383-390`), so both column chunks of
head h read the head's whole q and k columns (row 14). The qkv tiles of the `gemm_sm` (32 columns, every row,
row 9) are read by some head. The column offsets per head are UNKNOWN 6 and do not matter: `cols` is any relation
with these two properties. At most 16 fused work-groups (one a head), against 32 gdn_step work-groups. -/
theorem qkvz_gdn {nT : ℕ} (cols : Fin 16 → Fin nT → Prop) (hsome : ∀ h, ∃ t, cols h t)
    (cover : ∀ t, ∃ h, cols h t) (f : Fin nT ⊕ (Fin 16 × Fin 2) → α)
    (hf : Valid (fun c t => cols c.1 t) f) :
    (univ.image f).card ≤ 16 ∧ ¬ Keeps (univ.image f).card nT 32 cores := by
  classical
  have h := width_le_of_hub (fun c t => cols c.1 t) (fun c => c.1) (fun h => (hsome h).choose)
    (fun c => (hsome c.1).choose_spec) (fun t => ⟨((cover t).choose, 0), (cover t).choose_spec⟩) f hf
  simp only [Fintype.card_fin] at h
  refine ⟨h, not_keeps h ?_⟩
  unfold cores; omega

/-- **Rules out: gdn_step -> prep_gated_head without a barrier, at the cores.** prep (h, m), grid (16, M), reads
head h's whole 128-wide output row m (row 15: `prep.cl:473-474`; the variance runs over the head), written by
gdn_step (h, 0) and (h, 1) (row 14: `h` `gdn_step.cl:727`). One fused work-group a head is valid and is the best:
16, against 32 gdn_step work-groups. -/
theorem gdn_prep (M : ℕ) [NeZero M] (f : (Fin 16 × Fin 2) ⊕ (Fin 16 × Fin M) → α)
    (hf : Valid (fun c p => p.1 = c.1) f) :
    (univ.image f).card ≤ 16 ∧ ¬ Keeps (univ.image f).card 32 (16 * M) cores := by
  have h := width_le_keyed (fun p : Fin 16 × Fin 2 => p.1) (fun c : Fin 16 × Fin M => c.1)
    (fun h => (h, 0)) (fun _ => rfl) (fun h => (h, 0)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  refine ⟨h, not_keeps h ?_⟩
  have : 1 ≤ M := Nat.one_le_iff_ne_zero.mpr (NeZero.ne M)
  unfold cores; omega

/-- **Rules out: out_proj -> tp_sum without a barrier, as tiled today.** tp_sum (g, m), grid (16, M), folds its own
card's partials columns [128g, 128g + 128) of row m (row 16: `tp.cl:420-421`); out_proj tile t, grid 64, writes
columns [32t, 32t + 32) of every row (row 12). At most 16 fused work-groups, against 64 + 16M today. -/
theorem out_tpsum (M : ℕ) [NeZero M] (f : Fin 64 ⊕ (Fin 16 × Fin M) → α)
    (hf : Valid (fun c (t : Fin 64) => div4 t = c.1) f) :
    (univ.image f).card ≤ 16 ∧ ¬ Keeps (univ.image f).card 64 (16 * M) cores := by
  have h := width_le_keyed (fun t : Fin 64 => div4 t) (fun c : Fin 16 × Fin M => c.1)
    (fun g => ⟨4 * g.val, by have := g.isLt; omega⟩)
    (fun g => Fin.ext (show (4 * g.val) / 4 = g.val by omega)) (fun g => (g, 0)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  exact ⟨h, not_keeps h (by unfold cores; omega)⟩

/-- **Bounds: the one dependent boundary that can keep the cores - out_proj + tp_sum, re-tiled.** tp_sum is
column-wise: a column's sum is its own partial plus the peer's, in rank order (row 16: `tp.cl:458-464`), so its
fold can use out_proj's tiles: fold unit t = columns [32t, 32t + 32), every row. Then one fused work-group per
out_proj tile is valid: 64 work-groups, the cores kept. The cross-card wait then sits inside the sending kernel,
which needs A-022 (open). -/
theorem out_tpsum_retiled :
    Valid (fun (c : Fin 64) (t : Fin 64) => t = c) (Sum.elim id id : Fin 64 ⊕ Fin 64 → Fin 64) ∧
      (univ.image (Sum.elim id id : Fin 64 ⊕ Fin 64 → Fin 64)).card = 64 ∧
      Keeps 64 64 64 cores := by
  obtain ⟨h1, h2⟩ := keyed_reached (P := Fin 64) (C := Fin 64) id id id (fun _ => rfl)
  exact ⟨h1, by simpa using h2, by unfold Keeps cores; decide⟩

/-- **Rules out: tp_sum -> q4_hc_combine_norm (`_S1`) without a barrier.** combine (s, m) norms over the stream's
2048 and so reads the whole folded row m (row 3); tp_sum (g, m) writes 128 columns of row m (row 16). At most M
fused work-groups (one a row), against 16M + 4M today. -/
theorem tpsum_combine (M : ℕ) [NeZero M] (hM : M < 32) (f : (Fin 16 × Fin M) ⊕ (Fin 4 × Fin M) → α)
    (hf : Valid (fun c p => p.2 = c.2) f) :
    (univ.image f).card ≤ M ∧ ¬ Keeps (univ.image f).card (16 * M) (4 * M) cores := by
  have h := width_le_keyed (fun p : Fin 16 × Fin M => p.2) (fun c : Fin 4 × Fin M => c.2)
    (fun m => (0, m)) (fun _ => rfl) (fun m => (0, m)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  refine ⟨h, not_keeps h ?_⟩
  have : 1 ≤ M := Nat.one_le_iff_ne_zero.mpr (NeZero.ne M)
  unfold cores; omega

/-- **Rules out: q4_moe_gate_up -> q4_moe_down without a barrier.** gate_up (x, y), grid (72, M): set = 9y + x/8
(`q4_moe_union.cl:770`); down (n, y), grid (128, M) (M8: (64 + 9)/9 = 8; M5: 5): its 9 sub-groups are sets 9y..9y+8
(`:833`), each reading its set's whole hidden row, all 8 gate_up blocks (row 23). So down (n, y) reads exactly the
gate_up work-groups of the same y. At most M fused work-groups, against 72M + 128M today. -/
theorem gateup_down (M : ℕ) [NeZero M] (hM : M < 32) (f : (Fin 72 × Fin M) ⊕ (Fin 128 × Fin M) → α)
    (hf : Valid (fun c p => p.2 = c.2) f) :
    (univ.image f).card ≤ M ∧ ¬ Keeps (univ.image f).card (72 * M) (128 * M) cores := by
  have h := width_le_keyed (fun p : Fin 72 × Fin M => p.2) (fun c : Fin 128 × Fin M => c.2)
    (fun m => (0, m)) (fun _ => rfl) (fun m => (0, m)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  refine ⟨h, not_keeps h ?_⟩
  have : 1 ≤ M := Nat.one_le_iff_ne_zero.mpr (NeZero.ne M)
  unfold cores; omega

/-- **Rules out: q4_moe_down -> q4_moe_finish_mail without a barrier.** finish (c, m), grid (8, M), sums columns
[256c, 256c + 256) of row m's slot partials (row 24); down (n, y) writes columns [16n, 16n + 16) of its sets' pair
rows (row 23). A fused launch is fixed before the routing, and row m's experts can sit in any set; the shared
expert is set 0 (y = 0) for every row. So finish (c, m) reads down (n, y) whenever n / 16 = c. At most 8 fused
work-groups, against 128M + 8M today. -/
theorem down_finish (M : ℕ) [NeZero M] (f : (Fin 128 × Fin M) ⊕ (Fin 8 × Fin M) → α)
    (hf : Valid (fun c p => div16 p.1 = c.1) f) :
    (univ.image f).card ≤ 8 ∧ ¬ Keeps (univ.image f).card (128 * M) (8 * M) cores := by
  have h := width_le_keyed (fun p : Fin 128 × Fin M => div16 p.1)
    (fun c : Fin 8 × Fin M => c.1) (fun c => (⟨16 * c.val, by have := c.isLt; omega⟩, 0))
    (fun c => Fin.ext (show (16 * c.val) / 16 = c.val by omega))
    (fun c => (c, 0)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  refine ⟨h, not_keeps h ?_⟩
  have : 1 ≤ M := Nat.one_le_iff_ne_zero.mpr (NeZero.ne M)
  unfold cores; omega

/-- **Rules out: the indexer gemv -> q4_qsa_prep without a barrier.** qsa_prep (h, m), grid (5, M), reads head h's
128 columns of the 640-wide idx row (row 26: `q4_qsa.cl:296-297`); the gemv tile t, grid 40, writes columns
[16t, 16t + 16) of every row (row 27). At most 5 fused work-groups, against 40 + 5M. -/
theorem idx_qsaprep (M : ℕ) [NeZero M] (f : Fin 40 ⊕ (Fin 5 × Fin M) → α)
    (hf : Valid (fun c (t : Fin 40) => div8 t = c.1) f) :
    (univ.image f).card ≤ 5 ∧ ¬ Keeps (univ.image f).card 40 (5 * M) cores := by
  have h := width_le_keyed (fun t : Fin 40 => div8 t) (fun c : Fin 5 × Fin M => c.1)
    (fun h => ⟨8 * h.val, by have := h.isLt; omega⟩)
    (fun h => Fin.ext (show (8 * h.val) / 8 = h.val by omega)) (fun h => (h, 0)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  exact ⟨h, not_keeps h (by unfold cores; omega)⟩

/-- **Rules out: q4_qsa_prep -> q4_qsa_score without a barrier (8 rows).** score (g, r), grid (G, 2), scores rows
[4r, 4r + 4) and reads their int4 queries from all 4 query heads (row 28: `q4_qsa.cl:397, 405-413`); the query
heads are qsa_prep (h, m), h < 4 (row 26). Whatever else score reads (the h = 4 work-group's keys, UNKNOWN 2) only
adds reads. At most 2 fused work-groups carry the score and the query preps, against 2G + 32. -/
theorem qsaprep_score (G : ℕ) [NeZero G] (extra : Fin G × Fin 2 → Fin 4 × Fin 8 → Prop)
    (f : (Fin 4 × Fin 8) ⊕ (Fin G × Fin 2) → α)
    (hf : Valid (fun c p => blk4 p.2 = c.2 ∨ extra c p) f) :
    (univ.image f).card ≤ 2 ∧ ¬ Keeps (univ.image f).card 32 (2 * G) cores := by
  have h := width_le_of_hub (fun c p => blk4 p.2 = c.2 ∨ extra c p) (fun c => c.2)
    (fun r => (0, ⟨4 * r.val, by have := r.isLt; omega⟩))
    (fun c => .inl (Fin.ext (show (4 * c.2.val) / 4 = c.2.val by omega))) (fun p => ⟨(0, blk4 p.2), .inl rfl⟩) f hf
  simp only [Fintype.card_fin] at h
  exact ⟨h, not_keeps h (by unfold cores; omega)⟩

/-- **Rules out: q4_qsa_score -> q4_qsa_select_cand without a barrier (8 rows).** select (m), grid (1, M), reads
row m's whole score row (row 30); score (g, r) writes rows [4r, 4r + 4) (row 28). At most 2 fused work-groups. -/
theorem score_select (G : ℕ) [NeZero G] (f : (Fin G × Fin 2) ⊕ Fin 8 → α)
    (hf : Valid (fun (c : Fin 8) p => p.2 = blk4 c) f) :
    (univ.image f).card ≤ 2 ∧ ¬ Keeps (univ.image f).card (2 * G) 8 cores := by
  have h := width_le_of_hub (fun (c : Fin 8) (p : Fin G × Fin 2) => p.2 = blk4 c)
    (fun c => blk4 c) (fun r => (0, r)) (fun _ => rfl)
    (fun p => ⟨⟨4 * p.2.val, by have := p.2.isLt; omega⟩,
      Fin.ext (show p.2.val = (4 * p.2.val) / 4 by omega)⟩) f hf
  simp only [Fintype.card_fin] at h
  exact ⟨h, not_keeps h (by unfold cores; omega)⟩

/-- **Rules out: q4_qsa_select_cand -> q4_qsa_attn without a barrier.** attn (blk, m), grid (1, 32, M) (one kv head
a card), reads row m's selected list (row 31: `q4_qsa_attn.cl:262-265`); select (m) writes it (row 30). At most M
fused work-groups, against 32M. -/
theorem select_attn (M : ℕ) [NeZero M] (hM : M < 32) (f : Fin M ⊕ (Fin 32 × Fin M) → α)
    (hf : Valid (fun c (p : Fin M) => p = c.2) f) :
    (univ.image f).card ≤ M ∧ ¬ Keeps (univ.image f).card M (32 * M) cores := by
  have h := width_le_keyed (fun p : Fin M => p) (fun c : Fin 32 × Fin M => c.2)
    id (fun _ => rfl) (fun m => (0, m)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  refine ⟨h, not_keeps h ?_⟩
  have : 1 ≤ M := Nat.one_le_iff_ne_zero.mpr (NeZero.ne M)
  unfold cores; omega

/-- **Rules out: q4_qsa_attn -> q4_qsa_reduce without a barrier.** reduce (h, m), grid (8, M), merges all 32 slices
of row m (row 32: `q4_qsa_attn.cl:751-753`); attn (blk, m) writes slice blk of row m for all 8 q heads of the card's
one kv head (row 31). At most M fused work-groups, against 32M + 8M. -/
theorem attn_reduce (M : ℕ) [NeZero M] (hM : M < 32) (f : (Fin 32 × Fin M) ⊕ (Fin 8 × Fin M) → α)
    (hf : Valid (fun c p => p.2 = c.2) f) :
    (univ.image f).card ≤ M ∧ ¬ Keeps (univ.image f).card (32 * M) (8 * M) cores := by
  have h := width_le_keyed (fun p : Fin 32 × Fin M => p.2) (fun c : Fin 8 × Fin M => c.2)
    (fun m => (0, m)) (fun _ => rfl) (fun m => (0, m)) (fun _ => rfl) f hf
  simp only [Fintype.card_fin] at h
  refine ⟨h, not_keeps h ?_⟩
  have : 1 ≤ M := Nat.one_le_iff_ne_zero.mpr (NeZero.ne M)
  unfold cores; omega

end Boundaries

/-! ## 3. A layer: stages

A fused list gives each launch of the layer a stage (the fused launch it runs in). A barrier boundary (one of §2:
no fusion keeps the cores) forces a later stage; launches with no data between them may share one. The number of
stages is the number of launches the fused layer keeps. -/

/-- `s` respects the barrier edges `E`. -/
def Sched {n : ℕ} (E : List (Fin n × Fin n)) (s : Fin n → ℕ) : Prop := ∀ e ∈ E, s e.1 < s e.2

instance {n : ℕ} (E : List (Fin n × Fin n)) (s : Fin n → ℕ) : Decidable (Sched E s) := by
  unfold Sched; infer_instance

/-- A chain of barrier edges forces a distinct stage per launch on it. -/
theorem stages_ge {n : ℕ} (E : List (Fin n × Fin n)) (s : Fin n → ℕ) (hs : Sched E s) (l : List (Fin n))
    (hl : l.IsChain (fun a b => (a, b) ∈ E)) : l.length ≤ (univ.image s).card := by
  have h1 : (l.map s).IsChain (· < ·) :=
    (List.isChain_map s).2 (List.IsChain.imp (fun a b hab => hs (a, b) hab) hl)
  have h2 : (l.map s).Nodup :=
    (List.isChain_iff_pairwise.1 h1).imp (fun hab => ne_of_lt hab)
  have h3 : (l.map s).toFinset ⊆ univ.image s := by
    intro y hy
    simp only [List.mem_toFinset, List.mem_map] at hy
    obtain ⟨a, -, rfl⟩ := hy
    exact mem_image_of_mem s (mem_univ a)
  calc l.length = (l.map s).length := (List.length_map _).symm
    _ = (l.map s).toFinset.card := (List.toFinset_card_of_nodup h2).symm
    _ ≤ (univ.image s).card := card_le_card h3

/-- The GDN layer's 18 launches (skeleton L10): 0 combine `_Y`, 1 down, 2 up_mix, 3 qkvz gemm, 4 a‖b gemv, 5 gdn_step,
6 prep_gated_head, 7 out_proj (sends), 8 tp_sum, 9 combine `_S1`, 10 down, 11 up_mix, 12 router gemv, 13 route,
14 plan, 15 gate_up, 16 moe down, 17 finish_mail. Barrier edges with their §2 theorem: 0-1 `combine_down_8`,
1-2 / 2-3 / 6-7 / 7-9 / 10-11 / 11-12 / 12-13 / 13-14 / 14-15 `complete_boundary`, 3-5 `qkvz_gdn`, 5-6 `gdn_prep`,
9-10 `combine_down_8`, 15-16 `gateup_down`, 16-17 `down_finish`. Not barriers: 3 and 4 share no data (both read
up_mix's x, row 13); 7-8 and 8-9 are left out here (A-022). -/
def gdnBarriers : List (Fin 18 × Fin 18) :=
  [(0, 1), (1, 2), (2, 3), (3, 5), (5, 6), (6, 7), (7, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14),
   (14, 15), (15, 16), (16, 17)]

/-- ...with tp_sum on the chain: 7-8 `out_tpsum` (as tiled today), 8-9 `tpsum_combine`. -/
def gdnBarriersTp : List (Fin 18 × Fin 18) := gdnBarriers ++ [(7, 8), (8, 9)]

/-- **Bounds: a GDN layer fused without grid barriers keeps at least 16 of its 18 launches, at least 17 unless
out_proj and tp_sum merge (re-tiled, under A-022).** The removable ones: the a‖b gemv beside the qkvz gemm, and
tp_sum into out_proj. -/
theorem gdn_stages (s : Fin 18 → ℕ) (hs : Sched gdnBarriers s) : 16 ≤ (univ.image s).card :=
  stages_ge gdnBarriers s hs [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17] (by decide)

theorem gdn_stages_tp (s : Fin 18 → ℕ) (hs : Sched gdnBarriersTp s) : 17 ≤ (univ.image s).card :=
  stages_ge gdnBarriersTp s hs [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] (by decide)

/-- Every data edge of the GDN layer (access_classes rows 2-24): reached schedules must keep producers no later. -/
def gdnDeps : List (Fin 18 × Fin 18) :=
  gdnBarriersTp ++ [(2, 4), (4, 5), (3, 6), (11, 15), (14, 16), (13, 17)]

set_option maxRecDepth 20000 in
/-- The bounds are reached: 17 stages with only the a‖b gemv moved beside the qkvz gemm, every data edge forward. -/
example : ∃ s : Fin 18 → ℕ, Sched gdnBarriersTp s ∧ (∀ e ∈ gdnDeps, s e.1 ≤ s e.2) ∧
    (univ.image s).card = 17 :=
  ⟨![0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], by decide, by decide, by decide⟩

/-- The QSA layer's 23 launches (skeleton L11): 0 combine, 1 down, 2 up_mix, 3 qkvg gemm, 4 idx gemv, 5 attn_prep,
6 qsa_prep, 7 score, 8 cand, 9 select_cand, 10 attn, 11 reduce, 12 o_proj (sends), 13 tp_sum, 14 combine `_S1`,
15 down, 16 up_mix, 17 router gemv, 18 route, 19 plan, 20 gate_up, 21 moe down, 22 finish_mail. Barrier edges:
0-1 / 14-15 `combine_down_8`; 1-2, 2-4, 11-12, 12-14, 15-16, 16-17, 17-18, 18-19, 19-20 `complete_boundary`;
4-6 `idx_qsaprep`; 6-7 `qsaprep_score`; 7-9 `score_select`; 9-10 `select_attn`; 10-11 `attn_reduce`;
20-21 `gateup_down`; 21-22 `down_finish`. Not barriers: 3 and 4 share no data; 5 reads only 3's output (row 25)
and 6 only 4's (row 26); 7-8 is UNKNOWN 3; 12-13 / 13-14 need A-022. -/
def qsaBarriers : List (Fin 23 × Fin 23) :=
  [(0, 1), (1, 2), (2, 4), (4, 6), (6, 7), (7, 9), (9, 10), (10, 11), (11, 12), (12, 14), (14, 15), (15, 16),
   (16, 17), (17, 18), (18, 19), (19, 20), (20, 21), (21, 22)]

/-- **Bounds: a QSA layer fused without grid barriers keeps at least 19 of its 23 launches.** The removable ones:
the idx gemv beside the qkvg gemm, attn_prep beside qsa_prep (or any stage up to select_cand), cand into score
(if UNKNOWN 3 allows), tp_sum into o_proj (A-022). -/
theorem qsa_stages (s : Fin 23 → ℕ) (hs : Sched qsaBarriers s) : 19 ≤ (univ.image s).card :=
  stages_ge qsaBarriers s hs [0, 1, 2, 4, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22] (by decide)

/-- With tp_sum and cand as barriers too: at least 21. -/
theorem qsa_stages_all (s : Fin 23 → ℕ) (hs : Sched (qsaBarriers ++ [(7, 8), (8, 9), (12, 13), (13, 14)]) s) :
    21 ≤ (univ.image s).card :=
  stages_ge _ s hs [0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (by decide)

def qsaDeps : List (Fin 23 × Fin 23) :=
  qsaBarriers ++ [(7, 8), (8, 9), (12, 13), (13, 14), (2, 3), (3, 5), (5, 10), (16, 20), (19, 21), (18, 22)]

set_option maxRecDepth 20000 in
/-- Reached: 21 stages, the idx gemv beside the qkvg gemm and attn_prep beside qsa_prep. -/
example : ∃ s : Fin 23 → ℕ,
    Sched (qsaBarriers ++ [(7, 8), (8, 9), (12, 13), (13, 14)]) s ∧ (∀ e ∈ qsaDeps, s e.1 ≤ s e.2) ∧
    (univ.image s).card = 21 :=
  ⟨![0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], by decide, by decide,
    by decide⟩

/-! ## 4. Vacuity -/

/-- The hub bound is not vacuous: the 8-row combine -> down fusion by row block is valid and has exactly 2. -/
example : (univ.image (Sum.elim (fun p : Fin 4 × Fin 8 => blk4 p.2)
    (fun c : Fin 17 × Fin 2 => c.2))).card = 2 := by
  rw [(keyed_reached (fun p : Fin 4 × Fin 8 => blk4 p.2) (fun c : Fin 17 × Fin 2 => c.2) (fun k => (0, k))
    (fun _ => rfl)).2]
  simp

/-- A reader that does not read every producer is not forced into one work-group: two independent launches keep
every work-group apart. -/
example : Valid (fun (_ : Fin 2) (_ : Fin 2) => False) (id : Fin 2 ⊕ Fin 2 → Fin 2 ⊕ Fin 2) ∧
    (univ.image (id : Fin 2 ⊕ Fin 2 → Fin 2 ⊕ Fin 2)).card = 4 :=
  ⟨independent_valid _, by decide⟩

end Lean2Bean.Iais.Fusion
