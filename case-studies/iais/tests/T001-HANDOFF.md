# T001 handoff: review and fix

Self-contained brief for a new session. Load the skill `lean-software-development-analysis` first, and follow its procedure and rules. Everything below is on the rig: the project is `<repo>/case-studies/iais`, and the same folder is `<repo>/case-studies/iais` inside the Hermes container.

## What T001 did (2026-12-15)
Question: why do two B70s under tensor parallelism (TP) speed up Qwen4-35B-A3B decode only ~1.3×?
- Engine: iais (`<iais-src>`). Image `iais:1.9.1-sched2`; the serving container is `iais-serve`, on GPU0+GPU1.
- Model: one-card per-kernel device times (unitrace) + exact bytes per kernel family (iais loader layout) + a measured P2P latency
  → Lean-proved bounds on the TP step → prediction P-001, registered before measuring.
- Result: predicted 204.8 t/s [174.6, 215.5]; measured 198.08 t/s → **primary HIT (+3.4%)**.
  Secondary per-family check **MISSED** (6/25 families inside their intervals). Full numbers are in `PREDICTIONS.md` under P-001.

## What T001 found about iais
Measured 2026-12-15 on GPU0+GPU1, `b70-decode --bench --depth 4096 --tg 256`, default bf16 KV. Times are per card per token, from the unitrace tables.

**Performance (TP decode, 5.05 ms/token):**
1. **Hyper-connections are replicated on both cards and run at half the roof.** `q4_hc_up_mix` + `q4_hc_down_i8` + `q4_hc_combine_norm` = 1.17 ms/card under TP (1.27 ms on one card). They read 370 MB per token at ~292 GB/s against the 590 GB/s launch roof. With the router, indexer and PLE (also replicated, per `model::q4_tp_card`), the replicated work is 1.84 ms, ~36% of the TP step, and TP cannot shrink it. This is the largest lever: up to ~0.55 ms/token by splitting the HCs or bringing them to the roof. It is a design change; the HCs are replicated on purpose.
2. **Routed experts run at 61% of the roof.** `q4_moe_gate_up` + `q4_moe_down` read 535 MB/token at ~360 GB/s on one card: 8 scattered ~1.1 MB blocks per layer. Worth ~0.2 ms/card at the roof.
3. **80 card-to-card crossings per token** (`tp_device_launches` = 661 + 2×40): `tp_sum` for out_proj/o_proj and `q4_moe_finish_mail` for the MoE, each its own launch. Implied ~4.8 µs each (~0.38 ms/token) against a measured 3.085 µs P2P one-way floor. Fusing the two crossings per layer saves at most ~0.19 ms.
4. Already at the roof, nothing to tune: the int8 `lm_head` (`gemm_sm_i8w` / `gemv_i8w`) reads 509.6 MB at 591 GB/s. Split projections (`gemm_sm`) run at ~536 GB/s.
5. Proved ceiling (`speedup_le`): TP ≥ replicated + crossings + gap ≈ 2.40 ms, so speedup ≤ 2.72×. Measured 1.30×.

**Docs, tooling and environment:**
6. **The TP number in iais's docs doesn't match this config.** `docs/benchmarks.md` gives TP plain decode as 175 t/s (int8 KV cache); `b70-decode`'s default (bf16 KV) measured 198.08 t/s. Either the docs' row is stale or the KV form changes it by ~13%. Unverified; check before quoting either.
7. **`b70-decode --profile` isn't built for Qwen4-35B-A3B** ("--bench times it"). Per-kernel timing needs unitrace.
8. **Runtime versions differ.** The iais image runs compute-runtime 26.40.40196; the host has 26.27.39122.11. Calibrate under the container's.
9. The serving config (`iais-up.sh`) runs speculative decoding (`--spec auto` → DFlash 2) and `--max-num-seqs 8`, the TP maximum (`kTpSlots`). T001 measured plain decode only; served speed is a different question.

## Your task (do in order)
### Part A — review (report before changing anything)
Check that P-001 holds up. Look for:
- Arithmetic or attribution errors in `bench/t001_predict.py`. In particular the kernel→bytes mapping in `families()`, and the r-ratios (which families split under TP and which are replicated). The source of truth for r is the comment above `model::q4_tp_card` in `iais/src/src/model/qwen4exp.h`.
- Whether the Lean theorems in `Lean/Lean2Bean/Iais/TpDecode.lean` actually support the claims made from them (the step interval, the floor, the speedup ceiling).
- Whether the crossing-cost interval (3.085 / 4.57 / 8.35 µs) and its stated reasons are defensible.
- Anything in the ledger, calibration file or T001 report that overstates the result.

### Part B — fix the model's known flaws, then re-predict
1. **No noise term.** Replicated families (r = 1) got zero-width intervals, so ±5% run noise reads as a miss. Add per-family tolerance: ± max(measured run spread, 2%). Prove the widened interval in Lean (extend `stepTp_bounds`).
2. **The folded send.** Under TP, the out_proj/o_proj all-reduce's send runs inside the linear (`gemv`; see `iais/src/src/runtime/qwen4exp/qwen4exp_capture.cc` `cross()`), and the MoE's runs in its down/finish. Charge those P2P stores to the right family: tp `gemv` measured 0.876 ms against hi 0.837.
3. **Tracer-confounded crossings.** Under unitrace the TP device time per card (5.44 ms) exceeds the untraced wall (5.05 ms). Spin kernels (`tp_sum`) absorb tracer-induced skew. Calibrate the crossing cost without the tracer, e.g. extend `bench/p2p_pingpong.cpp` to send an 8 KB row the way the mailbox does (a word per value with its own flag).
4. **Mismatches in the TP kernel set.** `q4_hc_combine_norm` is 25% cheaper under TP (a different variant); find out why from the iais source.

Then register **P-002** in `PREDICTIONS.md`: the same A/B (one card → TP), using the fixed model and a fresh one-card trace. Register before any TP run. P-001's block must not be edited.

### Part C (only if A and B are done and the user agrees) — first real lever
The ranked levers are in `tests/T001-tp-decode-scaling.md` ("Result and what it ranks"). The top one is that hyper-connections are replicated on both cards (~1.2 ms/token/card at 292 GB/s). That is an iais design change. Propose it with a registered prediction; do not build it unasked.

## How to run measurements
- Wrapper: `bench/iais-decode.sh <ZE_AFFINITY_MASK> <tag> <b70-decode args>`. It runs iais's own `b70-decode` from the `iais-serve` image and mounts, and logs to `bench/runs/`. Add `TRACE="-d"` for a unitrace per-kernel table. Traced runs are for decomposition only, never for totals.
- Standard run: `--bench --depth 4096 --tg 256`. One card: mask `0` or `1` with `--parallel 1`. TP: mask `0,1` with `--parallel tp`. About 53 s each; use ≥5 untraced runs per arm.
- unitrace build: `tools/pti-gpu/tools/unitrace/build` (OpenMP, OpenCL, ITT, XPTI and MPI off; it runs inside the iais image).
- Bytes per component: `tools/q4bytes/q4bytes.cc`. Compile it in the `iais:builder-pool` image (GCC 16), against the read-only iais source. The command is in the T001 history: `g++-16.2 -std=c++26 -freflection -I/src/src q4bytes.cc /src/src/model/qwen4exp.cc /src/src/common/contract_handler.cc`.
- P2P microbench: `bench/p2p_pingpong.cpp`. Build with host `icpx -fsycl`. To run under the container's runtime, mount `/opt/intel/oneapi` and put the compiler lib, `umf/1.1/lib` and a copy of host `libhwloc.so.15` on `LD_LIBRARY_PATH`.
- Lean: `export ELAN_HOME=<elan-home> PATH=$ELAN_HOME/bin:$PATH; cd Lean; lake build Lean2Bean`. Check every headline theorem with `#print axioms`: only propext, Classical.choice and Quot.sound are allowed.

## Rules
- **GPUs:** GPU0 = 1d:00.0, GPU1 = 21:00.0 (iais-serve, the TP pair), GPU2 = 25, GPU3 = 29 (vllm-serve), GPU4 = 3f (B50). Pin the card from the workload's `ZE_AFFINITY_MASK` before measuring. Inside a container, masks renumber from 0. Do not touch GPU2–4 or their containers.
- **iais-serve must end up serving.** Stop it with `docker stop iais-serve` for GPU0/1 runs. Restore it with `cd <iais-deploy> && ./iais-up.sh`, then confirm `/health` and a real chat request on port 18084. Compare `docker inspect` Cmd/Image/Env with a snapshot you take before stopping it.
- Do not stop or reconfigure xmxmon (it holds the metric streams; that's why unitrace `-q` shows nothing).
- Register predictions before measuring. A miss is a model bug: write it down in `PREDICTIONS.md` and `DEAD_ENDS.md`, and do not explain it away.
- Model-boundary assumptions go in the ledger entry, not just in prose.

## Files
| file | what |
|---|---|
| `PREDICTIONS.md` | P-001 registration + result (the record) |
| `tests/T001-tp-decode-scaling.md` | test plan, calibration notes, ranked levers |
| `bench/t001_predict.py` | predictor (implements `stepTp_bounds` numerically) |
| `bench/runs/t001_prediction.registered.txt` | the registered per-family table |
| `bench/runs/20261215T082811Z_card0-trace-d4096.log` | one-card trace (model input) |
| `bench/runs/20261215T084355Z_tp-trace-d4096.log` | TP trace (secondary check) |
| `bench/runs/*card[01]-bench-r*.log`, `*tp-bench-r*.log`, `*_p2p-container.log` | raw measurements |
| `calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais1.9.1-sched2_decode-mixed.json` | calibration vector |
| `Lean/Lean2Bean/Iais/TpDecode.lean` | model + theorems |
| `DEAD_ENDS.md` | instrument dead ends found in T001 |
