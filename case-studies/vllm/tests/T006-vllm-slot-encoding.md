# T006 — vLLM slot-encoding B-gate scope review (2026-12-19)

## Scope

Source: `<vllm-src>`. The model covers the common `CP_SIZE = 1`
path in `vllm/v1/worker/gpu/block_table.py:398-426` and the slot decode in
`csrc/cache_kernels.cu:277-284`. It does not model the scheduler, attention math,
CUDA device-memory layout, or serving throughput.

## G1 served-metric arithmetic

For one decode step:

```
T_step = T_sched + T_prepare + T_model + T_attn + T_sample + T_gap
served_tok_s = 1 / T_step
share_i = T_i / T_step
 d(served_tok_s) / d(T_i) = -1 / T_step^2
```

There is no vLLM stage profile in `lean2bean`; the existing B70 calibration is not
reused as a vLLM measurement. The largest measured share is therefore **UNKNOWN**,
and no speedup claim is made. The delegation trace identifies decode-attention KV
reads as the likely bandwidth-bound component at batch=1, but that remains a
hypothesis. The selected boundary is a proof-boundary choice: it is on every token
and has an exact CUDA counterpart.

## Candidate ranking

| Candidate | Proof cost | Impact / reachability | Decision |
|---|---:|---|---|
| `FreeKVCacheBlockQueue` (`vllm/v1/core/kv_cache_utils.py:247`) | lowest | pure Python LRU; no GPU boundary | next candidate; delegation's lowest-cost recommendation |
| `BlockTables.compute_slot_mappings` (`block_table.py:398-426`) | low | per-token deterministic encoding with CUDA decode | selected for this execution-path B-gate |
| `reshape_and_cache_kernel` (`csrc/cache_kernels.cu:266`) | higher | device-memory layout and interleaved-V branches | later P-gate/E-gate candidate |

The delegation ranked the free-block queue first on proof cost. This run selected
the slot mapping because the active goal was the first per-token execution-path
boundary with a hardware counterpart; the queue remains the next model candidate.

## B-gate results

`Lean/Lean2Bean/VllmSlotEncoding/Bits.lean` proves:

- `slotEncodeSpec_unique`: an independent Nat specification recovers `(block, offset)`.
- `slotEncode_toNat`, `slotEncode_div`, `slotEncode_mod`: the BitVec implementation
  equals that specification under explicit non-wrap preconditions.
- `slotMapping_roundtrip`: the common-case block-table mapping recovers both values.
- `slotMappingWithPad_*`: disabled or non-real requests produce `PAD_SLOT_ID` (`-1`).
- `slotEncode_wraparound_counterexample` and `slotEncode_wraparound_not_roundtrip`:
  the theorem cannot be stated without its preconditions; at `2^63` the product wraps.

Proof preconditions are `s ≠ 0`, `o < s`, and the two no-overflow bounds. The
no-wrap runtime precondition is registered as A-029, status `open-risk`.

Verification run:

```
lake build Lean2Bean
```

Result: `Build completed successfully (18451 jobs).` Direct module compilation also
exited 0. `#print axioms` reported only `propext`, `Classical.choice`, and
`Quot.sound` for the checked theorems; no `sorryAx` or `bv_decide` native axiom
remains in the headline proof.

## Ledgers and next gates

- `ASSUMPTIONS.md`: appended A-029; no prior entries changed.
- `DEAD_ENDS.md`: logged the failed bare-`bv_decide` variable-division approach.
- Skill copies: upstream and active `lean-software-development-analysis` now record
  the Nat-bridge fallback for variable-width BitVec division.
- `PREDICTIONS.md`: no new entry, because no build or measurement was made.
- P-gate: not started; next relevant boundary is the free-block queue or KV manager.
- E-gate: not started; needs executable comparison with Python operation sequences.
- Measurement: blocked until P-gate, E-gate, and the rig calibration are complete.
