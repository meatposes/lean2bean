# lean-software-development-analysis — changelog

- **v1.0.0** (2026-12-15). First draft, written by the measurement agent. It framed the skill as "prove where this codebase can be improved" with Lean, plus a calibration cache keyed by machine, driver, toolchain and workload class.
- **v1.1.0** (2026-12-15). Review pass. Added an 11-step procedure, a prediction ledger (register before measuring), the calibration policy, rig facts (switch topology, measured roofs), the `#print axioms` gate, and the rule that proofs must be about the target's own parameters. First run: case study T001 (HIT).
- **v1.2.0** (2026-12-15). After T003: 8 predictions, about 10 builds, no gain. Added hard gates:
  - G1: scope review of the served metric.
  - G2: anti-ceremony test for headline theorems.
  - G3: candidates generated from the model.
  - G4: a mechanism gate. Every assumption goes in `ASSUMPTIONS.md`, appears as a named Lean hypothesis, and is validated by microbenchmark before building.
  - G5: one discriminating measurement after a miss.
  - G6: repair the model, and `@[deprecated]` falsified theorems, before the next prediction.

  See `case-studies/iais/tests/T003-SKILL-HANDOFF.md`.
- **v2.0.0** (2026-12-16). Change of purpose: Lean for correctness, measurement for speed. Added three gates:
  - E-gate: bitwise equivalence via an opaque-float expression tree with no algebraic laws. It states the FP-contraction status of the code region it covers.
  - P-gate: protocol safety, as a transition system plus invariants.
  - B-gate: bit routines, proved with `bv_decide` against independent specs over the documented domain. Its compiled-LRAT axiom is allowed for B-gate theorems only.

  Performance theorems are optional and allowed only when they rule a candidate out. The output-hash check stays as the backstop for the model-to-code gap. See `case-studies/iais/tests/T004-SKILL-HANDOFF.md`, and T005 for the first run.
