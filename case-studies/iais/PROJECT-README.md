# leantobean

Goal: take existing open-source codebases and prove, mathematically, where changes and improvements can be applied to focus development effort — specifically Intel Arc GPUs, SYCL, XMX, and GPU cores / VRAM / RAM / PCIe bandwidth and saturation.

Method: Lean (Lean 4 + Mathlib) — express requirements and invariants as theorems, prove them, run proofs in CI; differential-test the Lean model against production code (verification-guided development, per the AWS Cedar practice).

## Structure
- SOURCES.md — every source consumed (seed articles + research)
- KEY_CONCEPTS.md — concepts that drive the approach
- DEAD_ENDS.md — queries/topics/approaches investigated that produced nothing usable
- research/ — per-topic research artifacts produced by subagents
- ARCHITECTURE.md — extract → model → prove → rank → measure → gate
- PREDICTIONS.md — append-only prediction ledger (register before measuring)
- calibration/ — calibration vectors, one JSON per key
- bench/ — microbenchmark sources
- Lean/ — Lean 4 + Mathlib project (lib Lean2Bean)

## Status
2026-12-15: seed articles captured; research fan-out complete (lean-existing-codebases, gpu-performance-models, arc-sycl-xmx); synthesis complete — SOURCES.md, KEY_CONCEPTS.md, DEAD_ENDS.md merged from research/ artifacts.
2026-12-15 (Claude review): skill v1.1.0 — procedure, prediction ledger, calibration format, rig facts (PEX9781 Gen3 switch, B50 at x1), Cedar ratio fixed. Lean toolchain + Mathlib live; smoke proof builds.
