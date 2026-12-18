/-!
# P-gate: the tensor-parallel mailbox (`tp_mail.h`), one word (skill v2.0.0 § P), T005

The MoE crossing of the wide lists (`q4_moe_union.cl:1058-1059` sender, `:1078` reader, `tp_mail.h`): card A
stores each value into card B's box as one word that is its own flag; B waits (bounded) until the word is non-zero,
takes it and writes 0 back. Each word of a box behaves alike and independently (`mail_take2` only waits for two of
them together), so the model is one word, A -> B; the B -> A direction is the mirror image.

Events, each as the code issues it:
* `fill`    - A's `mail_put` (`tp_mail.h:14-17`): a plain store, issued; not yet performed in B's memory (`fly`).
* `land`    - that store performs in B's memory.
* `take`    - B's `mail_take2` (`tp_mail.h:23-36`) sees the word non-zero, takes it, issues `box[a] = 0u` (`:33-34`),
  a plain store of its own (`zfly`).
* `timeout` - B's spin limit runs out on an empty word: `tp_record` sets `state`, zeros are returned, and
  `box[a] = 0u` is still issued (`:31-34`); the engine marks the session broken (`qwen4exp_tp_engine.cc:520-525`).
* `zland`   - B's zero store performs.
* `endB`    - B's finish kernel ends.
* `reset`   - `reset()` zeroes every landing (`zero_own`, `qwen4exp_tp_engine.cc:472`).

Assumptions (ASSUMPTIONS.md), as guards on the events:
* A-017: a kernel's stores are performed before its in-order list's next kernel starts (`endB` needs `zfly = false`;
  A's next `fill` needs its previous one landed, `fly = false`).
* A-018: the reuse rule (`tp_mail.h:5-8`): A fills call k + 1 only after its mixer crossing waited for words B sent
  after B's finish of call k ended (`fill` needs `fills = ended`). To be discharged by the `tp_wire.h` P-gate.
* A-019: after a recorded failure, `reset()` runs only once both cards' lists have completed (`reset` needs every
  store performed: `fly = false`, `zfly = false`, `ended = takes`).

Model boundary: one word; values abstracted to the call they belong to (`vis = k + 1` holds call k's value). The
encoding itself is the B-gate's (`Bits.put_nonzero`: a sent word is never 0, which the `land` event relies on).
-/

namespace Lean2Bean.Iais.ProtoMail

structure S where
  fills : Nat      -- calls A has filled (call k is the (k+1)-th)
  fly : Bool       -- A's latest fill issued, not yet performed in B's memory
  vis : Nat        -- the word in B's memory: 0 empty, k + 1 = call k's value
  takes : Nat      -- calls B has taken or timed out on
  zfly : Bool      -- B's `box[a] = 0` issued, not yet performed
  ended : Nat      -- B's finish kernels ended
  broken : Bool    -- a failure recorded; the engine refuses every step until reset
  deriving DecidableEq, Repr

inductive Step : S → S → Prop
  | fill (s : S) (h1 : s.fills = s.ended) (h2 : s.fly = false) (h3 : s.broken = false) :
      Step s { s with fills := s.fills + 1, fly := true }
  | land (s : S) (h : s.fly = true) : Step s { s with fly := false, vis := s.fills }
  | take (s : S) (h1 : s.vis ≠ 0) (h2 : s.takes = s.ended) (h3 : s.takes < s.fills) (h4 : s.zfly = false)
      (h5 : s.broken = false) : Step s { s with takes := s.takes + 1, zfly := true }
  | timeout (s : S) (h1 : s.vis = 0) (h2 : s.takes = s.ended) (h3 : s.takes < s.fills) (h4 : s.zfly = false) :
      Step s { s with takes := s.takes + 1, zfly := true, broken := true }
  | zland (s : S) (h : s.zfly = true) : Step s { s with zfly := false, vis := 0 }
  | endB (s : S) (h1 : s.zfly = false) (h2 : s.ended < s.takes) : Step s { s with ended := s.ended + 1 }
  | reset (s : S) (h1 : s.broken = true) (h2 : s.fly = false) (h3 : s.zfly = false) (h4 : s.ended = s.takes) :
      Step s { s with vis := 0, broken := false, fills := s.takes }

def init : S := ⟨0, false, 0, 0, false, 0, false⟩

/-- The reachable shapes while nothing has failed: idle, filled in flight, landed, taken (zero in flight),
zeroed (kernel about to end). -/
def Normal (s : S) : Prop :=
  s.broken = false ∧
  ((s.fills = s.ended ∧ s.takes = s.ended ∧ s.fly = false ∧ s.vis = 0 ∧ s.zfly = false) ∨
   (s.fills = s.ended + 1 ∧ s.takes = s.ended ∧ s.fly = true ∧ s.vis = 0 ∧ s.zfly = false) ∨
   (s.fills = s.ended + 1 ∧ s.takes = s.ended ∧ s.fly = false ∧ s.vis = s.fills ∧ s.zfly = false) ∨
   (s.fills = s.ended + 1 ∧ s.takes = s.fills ∧ s.fly = false ∧ s.vis = s.fills ∧ s.zfly = true) ∨
   (s.fills = s.ended + 1 ∧ s.takes = s.fills ∧ s.fly = false ∧ s.vis = 0 ∧ s.zfly = false))

/-- After a timeout: the late fill may still land (before or after the zero), so the word may hold a stale value,
but no take or fill runs until reset. -/
def Broken (s : S) : Prop :=
  s.broken = true ∧ s.fills = s.takes ∧
  (s.takes = s.ended + 1 ∨ (s.takes = s.ended ∧ s.zfly = false)) ∧
  (s.vis = 0 ∨ s.vis = s.fills) ∧ (s.fly = true → s.vis = 0) ∧ (s.zfly = true → s.takes = s.ended + 1)

def Inv (s : S) : Prop := Normal s ∨ Broken s

theorem inv_init : Inv init := by
  left; simp [Normal, init]

theorem inv_step {s t : S} (hs : Inv s) (st : Step s t) : Inv t := by
  obtain ⟨f, fl, v, tk, z, e, b⟩ := s
  cases st <;> cases fl <;> cases z <;> cases b <;> simp_all [Inv, Normal, Broken] <;> omega

/-- **Rules out: B taking a stale or foreign value.** Whenever B takes (the word non-zero, B in call `takes`, nothing
failed), the word holds exactly call `takes`'s value - never the previous call's, never the next one's. -/
theorem take_reads_own_call (s : S) (hs : Inv s) (h1 : s.vis ≠ 0) (h2 : s.takes = s.ended)
    (h3 : s.takes < s.fills) (h5 : s.broken = false) : s.vis = s.takes + 1 := by
  obtain ⟨f, fl, v, tk, z, e, b⟩ := s
  cases fl <;> cases z <;> cases b <;> simp_all [Inv, Normal, Broken] <;> omega

/-- **Rules out: a fill landing on a full word** (an untaken value overwritten). -/
theorem no_overwrite (s : S) (hs : Inv s) (h : s.fly = true) : s.vis = 0 := by
  obtain ⟨f, fl, v, tk, z, e, b⟩ := s
  cases fl <;> cases z <;> cases b <;> simp_all [Inv, Normal, Broken] <;> omega

/-- **Rules out: B's zero erasing a value it has not taken** (a lost value: the next take would time out). While
nothing failed, a pending zero only ever clears the value B already took. -/
theorem zero_clears_only_taken (s : S) (hs : Inv s) (h : s.zfly = true) (hb : s.broken = false) :
    s.vis = 0 ∨ s.vis = s.takes := by
  obtain ⟨f, fl, v, tk, z, e, b⟩ := s
  cases fl <;> cases z <;> cases b <;> simp_all [Inv, Normal, Broken] <;> omega

/-- **Rules out: a stale word surviving into the next session.** After a failure, the first event that lets a fill
or a take run again is `reset`, and it leaves the word empty with nothing in flight. -/
theorem reset_clean (s t : S) (hs : Inv s) (st : Step s t) (hb : s.broken = true) (ht : t.broken = false) :
    t.vis = 0 ∧ t.fly = false ∧ t.zfly = false ∧ Normal t := by
  obtain ⟨f, fl, v, tk, z, e, b⟩ := s
  cases st <;> cases fl <;> cases z <;> cases b <;> simp_all [Inv, Normal, Broken] <;> omega

/-- **Rules out: deadlock.** Every invariant state has an enabled event, so the pair never stalls with a waiter
that nothing can release (under A-017..A-019 and fair performance of issued stores). -/
theorem no_deadlock (s : S) (hs : Inv s) : ∃ t, Step s t := by
  unfold Inv Normal Broken at hs
  rcases hs with ⟨hb, h | h | h | h | h⟩ | ⟨hb, hft, hte, hv, hfly, hz⟩
  · exact ⟨_, Step.fill s h.1 h.2.2.1 hb⟩
  · exact ⟨_, Step.land s h.2.2.1⟩
  · exact ⟨_, Step.take s (by omega) h.2.1 (by omega) h.2.2.2.2 hb⟩
  · exact ⟨_, Step.zland s h.2.2.2.2⟩
  · exact ⟨_, Step.endB s h.2.2.2.2 (by omega)⟩
  · cases hf : s.fly
    · cases hzf : s.zfly
      · by_cases he : s.ended < s.takes
        · exact ⟨_, Step.endB s hzf he⟩
        · exact ⟨_, Step.reset s hb hf hzf (by omega)⟩
      · exact ⟨_, Step.zland s hzf⟩
    · exact ⟨_, Step.land s hf⟩

/-! ## Vacuity checks -/

/-- The guards do not make the model unreachable: two whole calls run (fill, land, take, zero, end; again). -/
example : ∃ s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 : S,
    Step init s1 ∧ Step s1 s2 ∧ Step s2 s3 ∧ Step s3 s4 ∧ Step s4 s5 ∧
    Step s5 s6 ∧ Step s6 s7 ∧ Step s7 s8 ∧ Step s8 s9 ∧ Step s9 s10 ∧ s10.ended = 2 := by
  refine ⟨_, _, _, _, _, _, _, _, _, _, Step.fill init rfl rfl rfl, Step.land _ rfl,
    Step.take _ (by decide) rfl (by decide) rfl rfl, Step.zland _ rfl, Step.endB _ rfl (by decide),
    Step.fill _ rfl rfl rfl, Step.land _ rfl, Step.take _ (by decide) rfl (by decide) rfl rfl,
    Step.zland _ rfl, Step.endB _ rfl (by decide), rfl⟩

/-- ...and the failure path reaches a clean reset: fill, timeout on the empty word, the late fill lands after the
zero (a stale word), the kernel ends, reset empties it. -/
example : ∃ s1 s2 s3 s4 s5 s6 : S,
    Step init s1 ∧ Step s1 s2 ∧ Step s2 s3 ∧ Step s3 s4 ∧ Step s4 s5 ∧ Step s5 s6 ∧
    s4.vis = 1 ∧ s4.broken = true ∧ s6.vis = 0 ∧ s6.broken = false := by
  refine ⟨_, _, _, _, _, _, Step.fill init rfl rfl rfl, Step.timeout _ rfl rfl (by decide) rfl,
    Step.zland _ rfl, Step.land _ rfl, Step.endB _ rfl (by decide), Step.reset _ rfl rfl rfl rfl,
    rfl, rfl, rfl, rfl⟩

/-- The reuse rule (A-018) is load-bearing: a fill issued right after B's take, before B's zero has performed and
its kernel ended (`fills = takes` instead of `fills = ended`), leaves the invariant - its value can land and then be
erased by B's pending zero. -/
example : ¬ Inv ⟨2, true, 1, 1, true, 0, false⟩ := by
  simp [Inv, Normal, Broken]

end Lean2Bean.Iais.ProtoMail
