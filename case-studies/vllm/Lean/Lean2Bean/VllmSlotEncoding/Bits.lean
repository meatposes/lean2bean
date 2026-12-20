import Std.Tactic.BVDecide

namespace Lean2Bean.VllmSlotEncoding

/-!
# vLLM KV slot encoding (B-gate model)

Source: vLLM `vllm/v1/worker/gpu/block_table.py:398-426` (CP_SIZE = 1 common case)
and `csrc/cache_kernels.cu:277-284` (slot decode). The model covers one real
request with mapping enabled; padding and the no-overflow precondition are
proved separately.
-/

/-- The 64-bit slot encoding written by vLLM: `block * block_size + offset`. -/
def slotEncode (b o s : BitVec 64) : BitVec 64 := b * s + o

/-- Independent natural-number specification: no BitVec wraparound is hidden. -/
def slotEncodeSpec (b o s : Nat) : Nat := b * s + o

/-- Division and remainder recover the encoded pair whenever `o < s`. -/
theorem slotEncodeSpec_unique (b o s : Nat) (hs : 0 < s) (ho : o < s) :
    (slotEncodeSpec b o s) / s = b ∧ (slotEncodeSpec b o s) % s = o := by
  unfold slotEncodeSpec
  constructor
  · rw [Nat.mul_comm b s, Nat.mul_add_div hs, Nat.div_eq_of_lt ho, Nat.add_zero]
  · exact Nat.mul_add_mod_of_lt ho

/-- Under the no-overflow preconditions, the BitVec encoding equals the Nat spec. -/
theorem slotEncode_toNat (b o s : BitVec 64)
    (hmul : b.toNat * s.toNat < 2 ^ 64)
    (hadd : b.toNat * s.toNat + o.toNat < 2 ^ 64) :
    (slotEncode b o s).toNat = slotEncodeSpec b.toNat o.toNat s.toNat := by
  simp [slotEncode, slotEncodeSpec, BitVec.toNat_mul, BitVec.toNat_add,
    Nat.mod_eq_of_lt hmul, Nat.mod_eq_of_lt hadd]

/-- The encoded slot decodes to its block number. -/
theorem slotEncode_div (b o s : BitVec 64) (hs : s ≠ 0) (ho : o < s)
    (hmul : b.toNat * s.toNat < 2 ^ 64)
    (hadd : b.toNat * s.toNat + o.toNat < 2 ^ 64) :
    slotEncode b o s / s = b := by
  apply BitVec.toNat_inj.mp
  rw [BitVec.toNat_udiv, slotEncode_toNat b o s hmul hadd]
  have hsNat : 0 < s.toNat := BitVec.toNat_pos_of_ne_zero hs
  have hoNat : o.toNat < s.toNat := ho
  exact (slotEncodeSpec_unique b.toNat o.toNat s.toNat hsNat hoNat).1

/-- The encoded slot decodes to its intra-block offset. -/
theorem slotEncode_mod (b o s : BitVec 64) (hs : s ≠ 0) (ho : o < s)
    (hmul : b.toNat * s.toNat < 2 ^ 64)
    (hadd : b.toNat * s.toNat + o.toNat < 2 ^ 64) :
    slotEncode b o s % s = o := by
  apply BitVec.toNat_inj.mp
  rw [BitVec.toNat_umod, slotEncode_toNat b o s hmul hadd]
  have hsNat : 0 < s.toNat := BitVec.toNat_pos_of_ne_zero hs
  have hoNat : o.toNat < s.toNat := ho
  exact (slotEncodeSpec_unique b.toNat o.toNat s.toNat hsNat hoNat).2

/-- Common-case `compute_slot_mappings`: block-table lookup plus position division. -/
def slotMapping (table : BitVec 64 → BitVec 64) (p s : BitVec 64) : BitVec 64 :=
  slotEncode (table (p / s)) (p % s) s

/-- A mapped slot recovers both the block-table entry and the position offset. -/
theorem slotMapping_roundtrip (table : BitVec 64 → BitVec 64) (p s : BitVec 64)
    (hs : s ≠ 0)
    (hmul : (table (p / s)).toNat * s.toNat < 2 ^ 64)
    (hadd : (table (p / s)).toNat * s.toNat + (p % s).toNat < 2 ^ 64) :
    slotMapping table p s / s = table (p / s) ∧
      slotMapping table p s % s = p % s := by
  have hsPos : 0 < s := by
    rw [BitVec.lt_def]
    simpa using BitVec.toNat_pos_of_ne_zero hs
  have ho : p % s < s := BitVec.umod_lt p hsPos
  constructor
  · simpa [slotMapping] using
      slotEncode_div (table (p / s)) (p % s) s hs ho hmul hadd
  · simpa [slotMapping] using
      slotEncode_mod (table (p / s)) (p % s) s hs ho hmul hadd

/-- vLLM's `PAD_SLOT_ID = -1`, represented as the all-ones 64-bit word. -/
def padSlot : BitVec 64 := 0xFFFFFFFFFFFFFFFF#64

theorem padSlot_toInt : padSlot.toInt = -1 := by decide

/-- The source's `mapping_enabled & is_real_req` guard, with `PAD_ID` otherwise. -/
def slotMappingWithPad (enabled real : Bool) (table : BitVec 64 → BitVec 64)
    (p s : BitVec 64) : BitVec 64 :=
  if enabled = true ∧ real = true then slotMapping table p s else padSlot

theorem slotMappingWithPad_disabled (real : Bool) (table : BitVec 64 → BitVec 64)
    (p s : BitVec 64) : slotMappingWithPad false real table p s = padSlot := by
  simp [slotMappingWithPad]

theorem slotMappingWithPad_not_real (enabled : Bool) (table : BitVec 64 → BitVec 64)
    (p s : BitVec 64) : slotMappingWithPad enabled false table p s = padSlot := by
  simp [slotMappingWithPad]

theorem slotMappingWithPad_real (table : BitVec 64 → BitVec 64) (p s : BitVec 64) :
    slotMappingWithPad true true table p s = slotMapping table p s := by
  simp [slotMappingWithPad]

/-- Outside the no-overflow domain, the encoding really does wrap. -/
theorem slotEncode_wraparound_counterexample :
    slotEncode (BitVec.ofNat 64 (2 ^ 63)) 0 (BitVec.ofNat 64 (2 ^ 63)) = 0 := by
  decide

/-- Therefore the round-trip theorem cannot be stated without its preconditions. -/
theorem slotEncode_wraparound_not_roundtrip :
    slotEncode (BitVec.ofNat 64 (2 ^ 63)) 0 (BitVec.ofNat 64 (2 ^ 63)) /
        (BitVec.ofNat 64 (2 ^ 63)) ≠ BitVec.ofNat 64 (2 ^ 63) := by
  decide

#print axioms slotEncode_div
#print axioms slotEncode_mod
#print axioms slotMapping_roundtrip
#print axioms slotMappingWithPad_real
#print axioms slotEncode_wraparound_not_roundtrip

end Lean2Bean.VllmSlotEncoding
