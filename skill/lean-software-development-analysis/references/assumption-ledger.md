# Assumption ledger format

The ledger is `ASSUMPTIONS.md` in the project, beside `PREDICTIONS.md`. It is append-only. A row is never edited: a status change is a **new line** with the same id and a later date, and the latest line for an id is its current status.

```markdown
| id | date | assumption | model term / Lean name | validating measurement (method → result, log) | status | used by |
|---|---|---|---|---|---|---|
| A-001 | 2026-12-16 | peer store from kernel K arrives ≤ Tf after K ends, Tf ≤ 30 µs | `Tf`, `hA001` in `Iais.VerifyList.verify_time_le` | issue+arrival stamps, same run (bench/x.cpp) → 13–30 µs, bench/runs/…log | validated | P-018 |
| A-002 | 2026-12-16 | out_proj GEMV throughput-bound at 64 WGs | `hA002` | WG sweep 16..128 → time flat vs bytes | falsified | — |
```

Status values:
- `open`: listed, not yet measured. A prediction may not rest on it.
- `validated`: a measurement that could have falsified it didn't. Name the measurement and its log.
- `falsified`: a measurement contradicted it. Every theorem that takes it as a hypothesis feeds a dead candidate. Log the candidate in `DEAD_ENDS.md`.
- `open-risk`: deliberately unvalidated. Say why it can't be validated cheaply. At most one per prediction, and it must be named as that prediction's main falsifier. Two or more need the user's OK, recorded in the row as `user-OK <date>`.
- `fitted`: back-solved from the measurement it predicts. Treat it as `open` until an independent measurement fixes it.

Rules:
- Every id appears in Lean as a hypothesis named `hA<NNN>` of the theorem that uses it. `grep hA` over `Lean/` must find each id that a prediction cites.
- The validating measurement must test the mechanism itself (G5's "valid by design" check). A GB/s number that happens to match is not validation of a regime.
- After a MISS, the missed prediction's `open`, `open-risk` and `fitted` assumptions are the first suspects. Re-measure them before proposing new ones.
