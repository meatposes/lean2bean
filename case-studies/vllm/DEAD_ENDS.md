# Dead ends

Queries, topics, sources, or approaches investigated for this project that produced nothing usable. Only actually-investigated items; no speculation.

Format: `date | query/topic | what was tried, what was found (or not found), why it's a dead end`

| Date | Query/topic | What was tried, what was found, why it's a dead end |
|------|-------------|------------------------------------------------------|
| 2026-12-19 | vLLM slot encoding with bare `bv_decide` | Variable 64-bit division remained exponential under increased `bvDecide.timeout`; the first counterexample at `2^63` exposed missing no-wrap preconditions. Replaced by an independent Nat specification plus `BitVec.toNat_*` bridge, with concrete wraparound and padding checks. |
