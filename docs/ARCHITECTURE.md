# Architecture: the leantobean approach

Pipeline: **extract → model → prove → rank → measure → gate.**

## Stage 1 — Extract (spec from code)
For the target OSS codebase, extract each kernel's resource semantics as pure functions:
- bytes read/written (global, cache, SLM), FLOPs issued, occupancy inputs
  (work-group size, register pressure, shared-memory footprint)
- Each kernel becomes a Lean function; its resource semantics become a Lean
  proposition (the "spec"). Start with ONE kernel/component (seed-article rule).

## Stage 2 — Model (hardware as axioms)
A Lean model of the platform as declared constants/axioms:
- Xe core count, vector lanes, XMX dimensions/throughput, memory bandwidth caps,
  cache hierarchy, PCIe generation x lanes
- These are UNPROVEN assumptions — the model boundary. The kernel side is proved;
  the hardware side is assumed.

## Stage 3 — Prove (machine-checked claims about the model)
Theorems over kernel + hardware model:
- Capacity: "kernel K's VRAM working set ≤ X"
- Saturation: "kernel K is memory-bound at arithmetic intensity ≥ A" (roofline
  ridge point as a proved threshold)
- Monotonicity/bounds: "change C does not increase predicted bytes moved or VRAM pressure"
- Conservation: "tiling preserves total bytes moved"

## Stage 4 — Rank (focus effort)
Use the proved model to rank candidate optimizations by predicted delta:
- raise arithmetic intensity past the ridge point vs raise occupancy vs reduce bytes
- The proofs guarantee what a change CANNOT exceed; the model predicts the gain.

## Stage 5 — Measure + gate (differential testing, Cedar pattern)
- Calibration: VTune / Level Zero / intel_gpu_top measurements on real hardware;
  model predictions must match measurements within tolerance (differential testing)
- CI gate: proofs + differential tests re-run on every kernel change; a change that
  makes a theorem unprovable fails the build (Cedar release-gate pattern)

## Hardware factor: parameterized model + per-machine calibration vector
The hardware factor is handled as **data, not axioms**:
- `HardwareModel` = structure of measured constants (host↔device bandwidth, per-engine
  throughput, XMX rate, hierarchy sizes, PCIe lanes)
- Measure each constant on the actual machine via microbenchmarks → **calibration vector**
  = measured/datasheet ratio per parameter (e.g. "0.7× slower on param A, 1.4× faster on param B")
- Prove structure-level theorems over an **arbitrary** `HardwareModel` (bounds, capacity caps,
  saturation thresholds, monotonicity) — machine-independent, number-independent
- Instantiate predictions with the measured constants; A/B before-after is the differential-testing
  gate that validates them

**Proofs give you structure; measurements give you the numbers.** The calibration vector is the
key artifact: per-machine, per-parameter, measured, feeds the model.

## What the proof buys, and what it doesn't
Buys: machine-checked guarantees about the MODEL — bounds, capacity caps,
saturation thresholds, monotonicity. Any claimed improvement is constrained by
proved properties of the model.

Doesn't buy: a proof about real hardware. Model constants come from vendor
datasheets and benchmarks; the proof inherits the truth of the model, not the
truth of the hardware. Contention, queueing, warp scheduling, PCIe arbitration
are empirical and hard to model faithfully — roofline and occupancy models are
approximations.

**Bottom line:** viable as a decision-support layer that turns "which optimization
is worth it" from opinion into checked claims about a model — but it complements
benchmarking, never replaces it. The proofs are the bookkeeping; the measurements
are the ground truth.

## Effort economics (from the Cedar case study)
1,673 model LOC + 5,714 proof LOC to verify 24,915 production LOC (model+proof ≈ 0.3× production, ~1:3.4).
Proof effort dominates; start small (one kernel), prove the process pays, then scale.