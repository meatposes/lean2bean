# Case study: vLLM (started)

**Target:** upstream [vLLM](https://github.com/vllm-project/vllm) at `f943c94721`, and a private custom branch (`<custom-vllm-src>`, not published) that adds an XPU runner and host weight offload.

**Rig:** the same rig as `../iais/`. No measurements have been made on vLLM yet, so the rig does not enter any result here.

**Period:** 2026-12-19 to 2026-12-20. The test numbers are this target's own: this `T006` is unrelated to the iais T006 work.

**Status:** an early run, kept because it shows the difference between a Lean proof that pays and one that doesn't.

## Reading order

| file | what |
|---|---|
| `tests/T006-vllm-slot-encoding.md` | B-gate on the KV slot encoding (`block_table.py:398-426` → `cache_kernels.cu:277-284`). The round trip is proved for every 64-bit block, offset and size in the no-wrap domain, and the wraparound counterexample is proved just outside it. **The useful result.** |
| `tests/T007-vllm-branch-path-diff.md` | Upstream vs the custom branch. The source findings hold, but the Lean "proof" is `decide` over hand-copied step lists: a diff in Lean syntax. Its review section explains why, and what would make Lean useful there. **The cautionary example**; `leancheck.py` fails it. |
| `ASSUMPTIONS.md` | A-029: no unsigned 64-bit wrap in valid allocations (open-risk). Ids are shared with the iais ledger, which is why this one starts at A-029. |
| `DEAD_ENDS.md` | Bare `bv_decide` on variable-width 64-bit division: exponential. Use a Nat spec and the `BitVec.toNat_*` bridge. |
| `Lean/Lean2Bean/VllmSlotEncoding/` | `Bits.lean` (B-gate) and `BranchDiff.lean` (the path comparison). |

## Reproducing

```
cd case-studies/vllm/Lean && lake exe cache get && lake build Lean2Bean
python3 ../../../skill/lean-software-development-analysis/scripts/leancheck.py Lean2Bean/VllmSlotEncoding/Bits.lean Lean2Bean/VllmSlotEncoding/BranchDiff.lean
```

Expected: `Bits.lean` PASS; `BranchDiff.lean` FAIL ("no theorem ranges over anything").

Placeholders (`<vllm-src>`, `<custom-vllm-src>`, `<agent-data>`) are site-specific paths, as in `../iais/`.
