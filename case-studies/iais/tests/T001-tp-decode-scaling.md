# T001 — Why does TP barely speed up Qwen4-35B-A3B decode? (iais-serve, GPU0+GPU1)

Status 2026-12-15: **done. P-001 HIT** (tp 198.08 t/s measured vs 204.8 predicted, +3.4%, inside [174.6, 215.5]). Secondary per-family check MISSED (6/25); see the PREDICTIONS.md result. iais-serve was stopped for the runs and restored with `iais-up.sh`. The restored config matched the pre-test `docker inspect` (Cmd/Image/Env/Mounts).

## Question
iais docs: plain decode is 149–153 t/s on one card and 175 t/s under `tp`, only ~1.15×. The dense 27B gets 1.61×.
Per-card bytes/token under tp are 1.401 GB (loader-derived), so the 590 GB/s floor is 2.37 ms. Measured tp is 5.71 ms, 2.4× floor.
Goal: a model that predicts the tp step from one-card measurements plus a calibrated crossing cost, written down before measuring tp.

## Instrument
- `b70-decode --bench --depth 4096 --tg 256` from image `iais:1.9.1-sched2`, run via `bench/iais-decode.sh`.
  It is iais's own plain-decode instrument; documented drift ≤0.09%/day.
- Not used: benchy / served_bench (served path: scheduler + DFlash spec mix in), gsm8k (accuracy).
- `--profile` is not built for Qwen4-35B-A3B. Per-kernel timing needs an external Level Zero tracer (unitrace, from intel/pti-gpu).
  Built at tools/pti-gpu (OpenMP, OpenCL, ITT, XPTI and MPI off) and mounted into the run container (bench/iais-decode.sh TRACE=).

## Calibration so far
| run | GPU | t/s | ms/token | W read/token | floor @590 | MBU |
|---|---|---:|---:|---:|---:|---:|
| bench/runs/20261215T081618Z_card0-bench-try.log | GPU0 (1d:00.0), --parallel 1 | 152.58 | 6.55 | 2.298 GB | 3.90 ms | 59% (351 GB/s) |

One-card step = 661 launches. The surplus over the bandwidth floor is 2.65 ms/token.

## Next
1. A unitrace kernel timeline of the one-card step → split into bandwidth-bound kernels and fixed (launch/latency-bound) kernels.
2. GPU1 one-card bench (cards may differ, per iais 01-hardware.md).
3. Lean model + theorems: t_tp ≥ W_tp/B; speedup bound; break-even crossing cost.
4. Register prediction P-001 in PREDICTIONS.md. Only then measure tp (bench ≥5 runs + trace).

## Result and what it ranks (2026-12-15)
- tp step 5.05 ms/card = families 4.44 + crossings and gap ~0.61. The model's split: **replicated families (hyper-connections, router, indexer, PLE) 1.84 ms measured, ~36% of the tp step**. Split kernels ~2.6 ms; crossings ~0.38 ms (80 × 4.8 µs).
- `stepTp_floor` / `speedup_le` (proved): whatever the split kernels do, tp ≥ replicated + crossings + gap ≈ 2.40 ms, so speedup ≤ 2.72×. Today's 1.30×.
- Ranked levers for tp decode, by model-predicted gain per card-step:
  1. **Hyper-connections replicated on both cards: 1.24 ms at 292 GB/s.** Splitting them (or bringing them to the roof) is the largest lever: up to ~0.6 ms (r → 0.5) or ~0.6 ms (292 → 590 GB/s). Needs an iais design change (HC is replicated by design: model::q4_tp_card).
  2. Routed experts at 360 GB/s (61% of roof): ~0.2 ms/card if brought to roof.
  3. Crossings: 80 × 4.8 µs ≈ 0.38 ms; fusing the two crossings per layer into one saves ≤ 40 × 4.8 µs ≈ 0.19 ms. The P2P latency floor (3.1 µs) bounds it.
- Model fixes before the next prediction: (a) a noise term on every family interval (± max(run spread, 2%)); (b) the folded send's bytes charged to `gemv` under tp; (c) crossings calibrated without the tracer.
