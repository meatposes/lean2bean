# T003 skill handoff: what the lean-software-development-analysis skill let go wrong, and the rule changes it needs

This brief is for the session that owns the skill `lean-software-development-analysis` (v1.1.0). On the rig it lives at
`<skills>/lean-software-development-analysis/`, the same skill as in the Hermes profile. Read this brief
first, then the skill. Change the skill, and bump it to 1.2.0.

After the skill changes, the analysis session will fix the T003 model under the new rules. That fix is the first test
of the new version, so state the new gates in a form that session can follow step by step.

## Context

The analysis ran on lean2bean, at `<repo>/case-studies/iais` on the rig with a copy on a second host. The target was
iais (intel-arc-inference-server). The served model is Qwen4-35B-A3B on two B70s with tensor parallelism: one request,
DFlash 2, int8 KV cache. The component was the 8-row verify list.

Everything is in the project:
- `tests/T003-verify-list-model.md`: the full write-up.
- `PREDICTIONS.md`: P-010 to P-017, with results.
- `DEAD_ENDS.md`.
- `Lean/Lean2Bean/Iais/VerifyList.lean`.
- `calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais-l2b8_verify8.json`.
- `bench/`: the probe wrappers, `t003_*.py`, `p2p_exchange.cpp`, `p2p_fused.cpp`.

Outcome: eight registered predictions, about ten builds and fifteen test windows, and **no speed gain**. The only
gain in this line of work, the side-thread poll (+1.4% at one request), came from T002, which ran without a model.

The user's assessment, which the analysis agrees with:
1. The session drifted to informal theory and away from proof.
2. The skill was not used to find the candidates.
3. The assumptions behind the builds were tested empirically after the build, not validated with the math before it.
4. The model's math was falsified by the measurements and never repaired.

## What went wrong, with evidence

### F1. Ceremony theorems passed as the model
Most theorems in `VerifyList.lean` are a single `linarith` over inequalities the session wrote itself:
- `overlap_saving_le` is min(R, P) ≤ R.
- `saving_le_headroom`, `fusion_saving_le`, `early_mail_needs`, `early_mail_calibrate`, `served_gain_le`.

The skill already says "If a theorem says nothing beyond `min(a, b) ≤ a`, it is ceremony." Nothing enforces it, and
`#print axioms` passes trivial theorems as easily as real ones. Only `union_card_bounds` (8 ≤ distinct experts ≤
min(M k, E)) and `split_no_gain` are about the target's own parameters.

### F2. The decisive assumptions were never in the model
Each build depended on an assumption that stayed in prose:

| prediction | assumption it rested on | what the measurement showed |
|---|---|---|
| P-013 | the out_proj GEMV is throughput-bound, so passes cost nothing; the "evidence" was one coincidental GB/s match | latency-bound: +10% |
| P-014 / P-015 | a peer payload can overlap reads at link rate | data sent from inside a kernel reaches the peer only after that kernel ends |
| P-015 | the finish's wait on the peer is a small skew (0-2 us) | about 11 us |

None of these was written as a model term with a validating measurement before code was written.

### F3. Calibration after building, not before
The early-mail redesign was built first, at about 3.7x slower. Its cost terms were measured afterwards:
- election cost F = 18.3 us a layer, tile sums X = 1.45 us (window G);
- tile completion spread (stamps, window H);
- arrival against issue (window M).

Measured first, the proofs `early_mail_no_go` and `early_mail_flush_ceiling` would have killed or redirected it
before any kernel code.

### F4. The candidates did not come from the model
The ranking was floor arithmetic: max(n l, b / B) a kernel family, which a spreadsheet does. All four candidates the
session built (bf16 mail, out_proj passes, early mail, the flag-word form) came from intuition. The three largest
ceilings the ranking produced were never modelled:
- QSA attention, 0.69 ms a list;
- the HC chain, ~0.92 ms;
- launch gaps, 0.79 ms.

### F5. Misses did not repair the model
The skill says a miss means the model is wrong and to find the missing term. In practice the missing term was named
in prose in the ledger, and the Lean file and the ranking were left stale:
- `overlap_saving_le` still stands as if it applied.
- The ranking still lists ceilings for the card-to-card families that the kernel-end term makes about zero.
- `wt` was a fudge term back-solved from measurements.

The next prediction was then made from the stale model.

### F6. Diagnostic sprawl instead of a discriminating design
After P-015 missed, the session ran seven diagnostic builds and benches, one hypothesis each:
WN/WP, WU/WF, WS, WD, p2p_contend, p2p_fused, finish stamps. One of them (p2p_contend) was invalid by design: it
measured kernel scheduling, not the link. A model of the receive path would have named the one measurement that
decides between the hypotheses: issue and arrival stamps in the same run.

### F7. Scope stayed on one component
The model covered the verify list's kernels only. Possibly larger levers were never modelled:
- the draft pass, ~9% of a round;
- acceptance: 2.34 ids a round, where +0.1 is about +4% throughput;
- the 16-row lists used for 2 to 8 requests.

## Proposed skill changes (concrete)

### C1. A mechanism model before any build (hard gate)
Before writing code for a candidate change, the session must:
1. List every assumption the predicted gain depends on, such as "the GEMV is throughput-bound at 64 work-groups" or
   "a peer store reaches the peer while its kernel runs".
2. Write each one as a parameter or hypothesis in the Lean model. The prediction's theorem must take it as an
   explicit hypothesis (`h_assume : ...`), not a hidden step in prose.
3. Validate each one with the cheapest measurement that can falsify it (a microbenchmark, a stamp, a diagnostic arm)
   and record the result in the assumption ledger (C3).
4. Build only when every assumption is validated, or is explicitly accepted as a risk in the ledger.

### C2. An anti-ceremony test for headline theorems
A headline theorem passes only if all of these hold:
- It is stated over the target's own parameters: shapes, byte counts, crossing counts, union bounds.
- Its conclusion rules out or bounds a concrete candidate change.
- Its proof needs more than `linarith` / `le_refl` over hypotheses the author wrote just for it.

A theorem that is a rearranged inequality may stay as a lemma, but it does not count toward success criterion 1.
Ask, for each headline theorem: "what option does this remove that a spreadsheet would not?"

### C3. An assumption ledger (new artifact, append-only)
Add `ASSUMPTIONS.md` beside `PREDICTIONS.md`, one row per assumption:

| id | assumption | model term / Lean name | validating measurement | status (open / validated / falsified) | used by predictions |
|---|---|---|---|---|---|

A prediction may cite only validated assumptions, or open ones flagged as risks. When a prediction misses, its open
assumptions are the first suspects.

### C4. A miss repairs the model before the next prediction
After a MISS, in this order:
1. Name the missing or wrong term.
2. Change the Lean model: add the term, or retire the theorem it falsifies. Do not leave a falsified theorem standing
   as if it applied.
3. Rebuild and recheck the axioms.
4. Re-derive the ranking and every ceiling that depends on the term.
5. Only then register the next prediction.

The ledger's result block must name the commit or theorem change that repairs the model.

### C5. Generate candidates from the model, not only ceilings
After ranking, run a sensitivity pass. For each family with headroom:
- which model parameter would have to move to cut its time (launches, bytes, a serial path, a crossing);
- whether a feasible change moves it;
- what the model then predicts.

Candidates come from this pass. A candidate from intuition must first be written into the model the same way (C1).

### C6. A discriminating-experiment rule after a miss
When a miss leaves two or more hypotheses, write each one as a model variant and derive the single measurement on
which they disagree most. Run that measurement before any build or any second diagnostic. One hypothesis per build
is not allowed.

### C7. Scope review before the first prediction
Before step 2's "pick one component", model the served metric end to end: for DFlash, a round is draft + verify +
commit, times acceptance. Rank components by their share of the served metric, so a 9% component (the draft) or a
multiplier (acceptance) is not skipped for the one the session looked at first.

### C8. Success criteria (rewrite)
A run passes only if all of these hold:
1. At least one headline theorem passes C2.
2. Every prediction's assumptions are in the assumption ledger, validated or flagged.
3. Every miss is followed by a model repair (C4) before the next prediction.
4. The report shows predicted against measured, the ranking re-derived after the last repair, and which candidates
   the model ruled out without a build.

## The model fix the analysis session will do next, under the new rules
Listed here so the skill's wording covers it:
- Replace `overlap_saving_le`'s use for the card-to-card payload with a kernel-boundary term: data sent from a kernel
  arrives no sooner than Tf after the kernel ends. The evidence is window M:
  - column groups finish 10.6-21 us after the down's end;
  - done minus issue is 13-30 us;
  - P-016 and P-017 rule out cache policy and link load.
- Retire or downgrade the ceremony theorems (F1). Keep `union_card_bounds` and `split_no_gain`.
- Re-derive the ranking, with the card-to-card ceilings under the kernel-boundary term.
- Model the serial paths of the latency-bound families: QSA attention, the HC chain, gdn_step. Then their headroom is
  no longer just floor arithmetic.
- Run the C7 scope review: draft pass, acceptance, the 16-row lists.

## Constraints that carry over
- `PREDICTIONS.md` is append-only. P-001's block is never edited.
- iais-serve on cards 0+1 must end every window serving; `bench/q4probe.sh --restore` checks the config hash and a chat.
- Do not stop xmxmon. Do not touch GPU2-4 or their containers.
- No lab hostnames in public repos. Never print config values or secrets.
- iais commits stay local on the `l2b-opt` branch.
- The staged image `iais:1.9.1-l2b2` is the user's to deploy.

## Status (2026-12-15)
Skill updated to **v1.2.0** (C1–C8 applied as gates G1–G6; backup `SKILL.md.bak-v1.1.0-*`). Changes beyond the brief:
- C1: at most one `open-risk` assumption per prediction; two or more need the user's recorded OK.
- C2: the "spreadsheet" question is the primary test; a heavier tactic doesn't rescue a theorem that fails it. Headline docstrings need a `Rules out:` or `Bounds:` line.
- C4: falsified theorems are retired with `@[deprecated "falsified by P-NNN: …" (since := …)]`, so a live use warns in the build (checked on Lean v4.37.0-rc2).
- C6: if the discriminating measurement costs as much as a build, ask the user.
- Fitted parameters (`wt`) count as open assumptions.
- `ASSUMPTIONS.md` has been created, but it is empty. The analysis session fills it as part of the T003 model fix.
