# Assumption ledger (vLLM)

Append-only; format as in `skill/lean-software-development-analysis/references/assumption-ledger.md`.

## A-029 — vLLM slot encoding has no unsigned 64-bit wrap in valid allocations  (2026-12-19)
For the common `CP_SIZE = 1` path in `vllm/v1/worker/gpu/block_table.py:398-426`,
valid allocations are assumed to satisfy `block.toNat * block_size.toNat < 2^64` and
`block.toNat * block_size.toNat + offset.toNat < 2^64`. These are the `hmul` and `hadd`
preconditions in `Lean2Bean.VllmSlotEncoding.Bits`.
Status: open-risk. This is a source-level runtime precondition, not a the rig measurement.
Cheapest falsifier: a debug assertion in the slot-mapping/cache path with a large block
product; `slotEncode_wraparound_counterexample` proves that the Lean model wraps at 2^63.
Used by: B-gate `slotMapping_roundtrip`; no serving or speed claim is made.

