# Prediction ledger format

The ledger is `PREDICTIONS.md` in the project. It is append-only. Write the "Prediction" block and commit or save it **before** any A/B measurement. Fill in "Result" only afterwards. Never edit a Prediction block after its result exists. A prediction may cite only assumptions that are `validated`, plus at most one `open-risk` (see `assumption-ledger.md`). If the model changes, write a new entry instead.

```markdown
## P-<NNN> — <short title>  (registered <ISO date>)

**Target / component:** <repo @ commit> / <kernel or phase>
**Change under test:** <what is changed between A and B>
**Metric:** <e.g. decode tok/s at batch 1, ctx 4k, TP=2>
**Calibration key:** calibration/<key-slug>.json
**Correctness gates:** E: <thm> (contraction: off/on) · P: <thm> · B: <thm> · or "n/a: <why>" (axioms checked: yes)
**Perf rule-out theorems (optional):** <thm> — `Rules out:` <what>; otherwise "ranking is arithmetic: <script>"
**Assumptions:** A-<NNN> (validated), A-<NNN> (open-risk: <why not validated cheaply>) — see `ASSUMPTIONS.md`
**Candidate source:** G3 sensitivity pass on <family/parameter> (or: intuition, entered into model as <thm>)
**Model boundary:** <what the model ignores>

### Prediction
- Baseline (A) expected: <value> (from model) — proved ceiling: <value>
- Change (B) expected: <value>, interval [<lo>, <hi>]
- Predicted delta: <+x%>
- Falsified if: measured B is outside [<lo>, <hi>], or B ≤ A

### Result  (filled after measurement)
- Output hash: match / MISMATCH (a mismatch after a passing E-gate = embedding wrong → G6)
- A measured: <median> (spread <x%>, n=<runs>)
- B measured: <median> (spread <x%>, n=<runs>)
- Error vs prediction: <x%>  → tolerance <y%>  → **HIT / MISS**
- If MISS: discriminating measurement run (G5) and its result; the missing/wrong term; assumptions now falsified
- Model repair (G6, required before the next prediction): <theorem added / theorem deprecated / commit>, ranking re-derived: yes
- Re-validation trigger fired, DEAD_ENDS entry link
- Evidence: <metric exports, bench logs>
```
