import Std.Tactic.BVDecide

/-!
# B-gate: iais's bit routines (skill v2.0.0 § B), T005 first run

Each routine is modelled over `BitVec` exactly as written in the iais source (`l2b-opt` worktree, paths under
`src/kernels/`), cited by `file:line`, and proved against a specification written independently of the code,
over the code's documented domain. Behaviour outside the domain is stated separately.

Axiom policy: `bv_decide` checks the SAT solver's LRAT certificate by compiled evaluation, and a theorem it closes may
show `<thm>._native.bv_decide.ax_*` beside propext / Classical.choice / Quot.sound. That axiom is allowed for B-gate
theorems only and is named in the report.

Model boundary: the OpenCL scalar operations are taken at their C semantics on 32-bit unsigned / two's-complement
values (`~`, `<<`, `>>` logical on `uint`, arithmetic on `int`, wrapping `+`); `as_uint` / `as_float` are bit
reinterpretations (identity on the bits). Int-to-float conversion `(float)n` is NOT modelled here: where a routine uses
it, the theorem takes its result as a hypothesis (an assumption-ledger row).
-/

namespace Lean2Bean.Iais.Bits

/-! ## The mailbox word (`tp_mail.h`) -/

/-- `tp_mail.h:14-17` `mail_put`: `w = ~as_uint(v); if (w == 0u) w = ~0x7fc00000u;` - the word stored. -/
def mailPut (v : BitVec 32) : BitVec 32 := if ~~~v = 0#32 then ~~~0x7fc00000#32 else ~~~v

/-- `tp_mail.h:35` / `:49` (`mail_take2` / `mail_take`): a non-zero word `w` is taken as `as_float(~w)`. -/
def mailTake (w : BitVec 32) : BitVec 32 := ~~~w

/-- **Rules out: a sent word ever reading as "empty".** Every word `mail_put` stores is non-zero, so a reader never
mistakes a sent value for an empty box (and never spins to its timeout on a word that was sent). -/
theorem put_nonzero (v : BitVec 32) : mailPut v ≠ 0#32 := by
  unfold mailPut; bv_decide

/-- **Rules out: a value altered in transit** - every 32-bit pattern but one arrives bit for bit. -/
theorem put_take_roundtrip (v : BitVec 32) (h : v ≠ 0xFFFFFFFF#32) : mailTake (mailPut v) = v := by
  unfold mailPut mailTake; bv_decide

/-- The one exception, stated: the NaN pattern `0xFFFFFFFF` arrives as the canonical quiet NaN `0x7fc00000`
(a NaN either way: the crossing never turns a NaN into a number). -/
theorem put_take_nan : mailTake (mailPut 0xFFFFFFFF#32) = 0x7fc00000#32 := by
  decide

/-! ## The bf16-pair mail (`q4_moe_union.cl` MAIL_BF16) -/

/-- `q4_moe_union.cl:1044` `pair = ((uint)sum_b << 16) | (uint)sh_own`. -/
def bf16Pair (hi lo : BitVec 16) : BitVec 32 := ((hi.zeroExtend 32) <<< 16) ||| lo.zeroExtend 32

/-- `q4_moe_union.cl:1045` the word stored: `mail_put(as_float(pair == ~0u ? 0x7fc07fc0u : pair))`. -/
def mailBf16Word (hi lo : BitVec 16) : BitVec 32 :=
  let p := bf16Pair hi lo
  mailPut (if p = 0xFFFFFFFF#32 then 0x7fc07fc0#32 else p)

/-- `q4_moe_union.cl:1047-1048` the reader: `got = as_uint(mail_take(..))`, then `got >> 16` and `got & 0xFFFF`. -/
def gotHi (w : BitVec 32) : BitVec 16 := ((mailTake w) >>> 16).truncate 16
def gotLo (w : BitVec 32) : BitVec 16 := ((mailTake w) &&& 0xFFFF#32).truncate 16

theorem bf16_word_nonzero (hi lo : BitVec 16) : mailBf16Word hi lo ≠ 0#32 := by
  unfold mailBf16Word; exact put_nonzero _

/-- **Rules out: a half swapped or altered** - both bf16 halves arrive in their places, bit for bit, except the one
all-ones pair. -/
theorem bf16_pair_roundtrip (hi lo : BitVec 16) (h : ¬ (hi = 0xFFFF#16 ∧ lo = 0xFFFF#16)) :
    gotHi (mailBf16Word hi lo) = hi ∧ gotLo (mailBf16Word hi lo) = lo := by
  unfold gotHi gotLo mailBf16Word bf16Pair mailPut mailTake; bv_decide

/-- The exception: the all-ones pair (two NaNs) arrives as two canonical quiet NaNs `0x7fc0`. -/
theorem bf16_pair_nan : gotHi (mailBf16Word 0xFFFF#16 0xFFFF#16) = 0x7fc0#16 ∧
    gotLo (mailBf16Word 0xFFFF#16 0xFFFF#16) = 0x7fc0#16 := by
  decide

/-! ## The bf16 wire pair (`tp.cl` TP_WIRE_BF16) -/

/-- `tp.cl:163`, `:213`, `:223` the word: `(uint)rne_bf16(a1) << 16 | rne_bf16(a0)` (the same packing as `bf16Pair`). -/
def wirePair (b1 b0 : BitVec 16) : BitVec 32 := bf16Pair b1 b0

/-- `tp.cl:254` the reader: `(ushort)((k & 1u) ? (w >> 16) : (w & 0xFFFFu))`. -/
def wireHalf (w : BitVec 32) (odd : Bool) : BitVec 16 :=
  (if odd then w >>> 16 else w &&& 0xFFFF#32).truncate 16

/-- **Rules out: the wire swapping columns k and k + 1** - the even column reads the low half, the odd the high, for
every pair (no exception: the wire's data words are not mailbox words, a stamp and a flag mark them). -/
theorem wire_pair_roundtrip (b1 b0 : BitVec 16) :
    wireHalf (wirePair b1 b0) false = b0 ∧ wireHalf (wirePair b1 b0) true = b1 := by
  unfold wireHalf wirePair bf16Pair; bv_decide

/-! ## `rne_bf16` (`bf16.h`) -/

/-- `bf16.h:9-13` as written: `u = as_uint(f); rounding = ((u >> 16) & 1u) + 0x7FFFu; return (ushort)((u + rounding) >> 16);` -/
def rneBf16 (u : BitVec 32) : BitVec 16 := ((u + (((u >>> 16) &&& 1#32) + 0x7FFF#32)) >>> 16).truncate 16

/-- An fp32 NaN: exponent all ones, mantissa non-zero. -/
def isNaN32 (u : BitVec 32) : Prop := (u >>> 23) &&& 0xFF#32 = 0xFF#32 ∧ u &&& 0x7FFFFF#32 ≠ 0#32

/-- A bf16 NaN. -/
def isNaN16 (b : BitVec 16) : Prop := (b >>> 7) &&& 0xFF#16 = 0xFF#16 ∧ b &&& 0x7F#16 ≠ 0#16

/-- The independent specification: IEEE round-to-nearest, ties to even, from fp32 to bf16, on the bit pattern -
truncate to the high half, compare the dropped half with one half-ulp (`0x8000`): above rounds the magnitude up, below
keeps it, equal breaks the tie to the even high half. Rounding the magnitude up is `+ 1` on the sign-magnitude
pattern, carries into the exponent included (the largest finite values round up to infinity, as IEEE RNE does). -/
def rneSpec (u : BitVec 32) : BitVec 16 :=
  let hi := (u >>> 16).truncate 16
  let lo := (u &&& 0xFFFF#32).truncate 16
  if 0x8000#16 < lo then hi + 1#16
  else if lo < 0x8000#16 then hi
  else if hi &&& 1#16 = 1#16 then hi + 1#16 else hi

/-- **Bounds: `rne_bf16` is IEEE RNE on its documented domain** (`bf16.h:2-3`: "NaN not expected"). Every non-NaN fp32
pattern - zeros, subnormals, normals, infinities, both signs - rounds as the specification says. -/
theorem rne_bf16_spec (u : BitVec 32) (h : ¬ ((u >>> 23) &&& 0xFF#32 = 0xFF#32 ∧ u &&& 0x7FFFFF#32 ≠ 0#32)) :
    rneBf16 u = rneSpec u := by
  unfold rneBf16 rneSpec; bv_decide

/-! Outside the domain (a NaN input), stated so that callers know: -/

/-- A NaN whose high mantissa bits (bits 16-22) are neither all zeros nor all ones stays a NaN of the same sign. -/
theorem rne_bf16_nan_stays (u : BitVec 32) (hexp : (u >>> 23) &&& 0xFF#32 = 0xFF#32)
    (hm0 : (u >>> 16) &&& 0x7F#32 ≠ 0#32) (hm1 : (u >>> 16) &&& 0x7F#32 ≠ 0x7F#32) :
    (rneBf16 u >>> 7) &&& 0xFF#16 = 0xFF#16 ∧ rneBf16 u &&& 0x7F#16 ≠ 0#16 ∧
      (rneBf16 u >>> 15) = ((u >>> 31).truncate 16) := by
  unfold rneBf16; bv_decide

/-- **Rules out: assuming a NaN input stays a NaN.** A NaN with only low mantissa bits becomes infinity... -/
theorem rne_bf16_nan_to_inf : rneBf16 0x7F800001#32 = 0x7F80#16 := by decide

/-- ...and the all-ones-mantissa NaN wraps to negative zero. -/
theorem rne_bf16_nan_to_neg_zero : rneBf16 0x7FFFFFFF#32 = 0x8000#16 := by decide

/-- The canonical quiet NaN `0x7fc00000` (what `mail_put` substitutes) rounds to the bf16 quiet NaN `0x7fc0`. -/
theorem rne_bf16_canonical_nan : rneBf16 0x7fc00000#32 = 0x7fc0#16 := by decide

/-! ## The int4 nibble (`gemm_sm.cl`, DEQ 0) -/

/-- `gemm_sm.cl:309` `nib_s`: `((int)((word ^ 0x88888888u) << (28u - 4u * i))) >> 28` - the shift by `28 - 4i` on
`uint`, then an arithmetic shift right by 28 on `int`. -/
def nibS (word i : BitVec 32) : BitVec 32 :=
  ((word ^^^ 0x88888888#32) <<< (28#32 - 4#32 * i)).sshiftRight' 28#32

/-- **Rules out: a wrong or sign-flipped nibble** - for every word and nibble index `i < 8`, `nib_s` is the nibble
`q = (word >> 4i) & 0xF` minus 8, as a 32-bit two's-complement integer in [-8, 7]. -/
theorem nib_s_spec (word i : BitVec 32) (hi : i < 8#32) :
    nibS word i = ((word >>> (4#32 * i)) &&& 0xF#32) - 8#32 := by
  unfold nibS; bv_decide

/-- `gemm_sm.cl:310-311, 320-321`: given the bits `f n` of `(float)n` (not modelled: hypothesis `hA016`, IEEE int to
float, exact for |n| ≤ 2^24), `pair_bf16(word, p)` is the high half of nibble 2p + 1's float over the high half of
nibble 2p's. -/
def pairBf16 (f : BitVec 32 → BitVec 32) (word p : BitVec 32) : BitVec 32 :=
  (f (nibS word (2#32 * p + 1#32)) &&& 0xFFFF0000#32) ||| (f (nibS word (2#32 * p)) >>> 16)

/-- An independent construction of the fp32 bits of a small integer n ∈ [-8, 7]: sign, biased exponent
127 + floor(log2 |n|), mantissa (|n| - 2^e) shifted into the top of the 23 bits; 0 is +0. -/
def smallIntBits (n : Int) : BitVec 32 :=
  if n = 0 then 0#32 else
    let s : Nat := if n < 0 then 1 else 0
    let a : Nat := n.natAbs
    let e : Nat := if a ≥ 8 then 3 else if a ≥ 4 then 2 else if a ≥ 2 then 1 else 0
    BitVec.ofNat 32 (s * 2 ^ 31 + (127 + e) * 2 ^ 23 + (a - 2 ^ e) * 2 ^ (23 - e))

/-- The bf16 value of a 16-bit pattern with a normal (or zero) exponent field, scaled by 2^134 to stay an integer:
(-1)^s * (128 + m) * 2^E, so the pattern's value is this / 2^134 (bias 127, 7 mantissa bits). -/
def bf16Scaled (b : BitVec 16) : Int :=
  let n : Nat := b.toNat
  let E : Nat := (n / 128) % 256
  let m : Nat := n % 128
  let mag : Int := if E = 0 then 0 else (((128 + m) * 2 ^ E : Nat) : Int)
  if n / 32768 = 1 then -mag else mag

/-- **Bounds: the DPAS operand of every nibble is exactly q - 8.** For each of the 16 nibble values, the integer's fp32
bits have a zero low half (so `nib_hi`'s mask and `nib_lo`'s shift lose nothing) and their high half, read as bf16, is
exactly q - 8 (value = bf16Scaled / 2^134). -/
theorem small_int_bf16_exact : ∀ q : Fin 16,
    (smallIntBits ((q : Int) - 8) &&& 0xFFFF#32) = 0#32 ∧
      bf16Scaled ((smallIntBits ((q : Int) - 8) >>> 16).truncate 16) = ((q : Int) - 8) * 2 ^ 134 := by
  decide

/-- The nibble's 32-bit value, read as a signed integer, is q - 8 for each of the 16 nibble values. -/
theorem nib_toInt : ∀ q : Fin 16, ((BitVec.ofNat 32 q) - 8#32).toInt = (q : Int) - 8 := by
  decide

/-- **Bounds: `pair_bf16` is the two nibbles' exact bf16 integers, high nibble in the high half.** Under the ledger's
int-to-float assumption `hA016` (OpenCL `(float)n` is the IEEE encoding `smallIntBits n` for n in [-8, 7]),
`pair_bf16(word, p)` for p < 4 is `smallIntBits` of nibble 2p + 1's value masked to its high half, over nibble 2p's
high half. With `nib_s_spec`, `nib_toInt` and `small_int_bf16_exact`, each half is exactly q - 8. -/
theorem pair_bf16_spec (f : BitVec 32 → BitVec 32)
    (hA016 : ∀ x : BitVec 32, BitVec.sle (-8#32) x → BitVec.sle x 7#32 → f x = smallIntBits x.toInt)
    (word p : BitVec 32) (hp : p < 4#32) :
    pairBf16 f word p =
      (smallIntBits (nibS word (2#32 * p + 1#32)).toInt &&& 0xFFFF0000#32) |||
        (smallIntBits (nibS word (2#32 * p)).toInt >>> 16) := by
  have r1 : BitVec.sle (-8#32) (nibS word (2#32 * p + 1#32)) ∧ BitVec.sle (nibS word (2#32 * p + 1#32)) 7#32 := by
    rw [nib_s_spec word _ (by bv_decide)]; constructor <;> bv_decide
  have r0 : BitVec.sle (-8#32) (nibS word (2#32 * p)) ∧ BitVec.sle (nibS word (2#32 * p)) 7#32 := by
    rw [nib_s_spec word _ (by bv_decide)]; constructor <;> bv_decide
  unfold pairBf16
  rw [hA016 _ r1.1 r1.2, hA016 _ r0.1 r0.2]

end Lean2Bean.Iais.Bits
