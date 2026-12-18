import Mathlib

-- Smoke test: a bounded increment satisfying the classic spec, proved in Mathlib.
def boundedInc (limit current : Nat) : Nat :=
  if current < limit then current + 1 else limit

theorem boundedInc_le_limit (limit current : Nat) :
    boundedInc limit current <= limit := by
  unfold boundedInc
  split_ifs <;> omega

theorem boundedInc_eq_succ (limit current : Nat)
    (h : current < limit) :
    boundedInc limit current = current + 1 := by
  simp [boundedInc, h]

theorem boundedInc_eq_limit (limit current : Nat)
    (h : limit <= current) :
    boundedInc limit current = limit := by
  have h' : ¬ current < limit := by omega
  simp [boundedInc, h']

theorem boundedInc_correct (limit current : Nat) :
    boundedInc limit current <= limit ∧
    (current < limit -> boundedInc limit current = current + 1) ∧
    (limit <= current -> boundedInc limit current = limit) := by
  constructor
  · exact boundedInc_le_limit limit current
  constructor
  · intro h; exact boundedInc_eq_succ limit current h
  · intro h; exact boundedInc_eq_limit limit current h
