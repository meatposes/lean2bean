# Predictions

Append-only ledger. Format: skill reference `references/prediction-ledger.md`. Register each prediction before measuring.

## P-001 — Qwen4-35B-A3B plain decode under tp on GPU0+GPU1  (registered 2026-12-15T08:45Z)

**Target / component:** iais `iais:1.9.1-sched2` (`b70-decode`), Qwen4-35B-A3B Swift W4A16 g64 RTN export / one plain decode step at depth 4096
**Change under test:** `--parallel 1` (GPU0 alone) → `--parallel tp` (GPU0 1d:00.0 + GPU1 21:00.0, `ZE_AFFINITY_MASK=0,1`)
**Metric:** `b70-decode --bench --depth 4096 --tg 256` t/s and ms/token; secondary: per-family device time from unitrace `-d`
**Calibration key:** machine GPU0=1d:00.0,GPU1=21:00.0 B70 TP=2 behind PEX9781 Gen3 (root 17:00.0); container runtime libze-intel-gpu 26.40.40196 / L0 loader 1.34; image iais:1.9.1-sched2; workload class: decode, mixed bandwidth + latency + interconnect
**Lean theorems:** `Lean2Bean.Iais.TpDecode.stepTp_bounds`, `stepTp_floor`, `speedup_le` (axioms checked: propext, Classical.choice, Quot.sound only)
**Model boundary:** affine per-family cost `T = L + b/B`, with `L` and `B` unchanged under tp; tp adds exactly 80 crossings (`tp_device_launches` = 661 + 2·40); dispatch gap scales with launch count; ignores card skew, P2P contention with the other cards' traffic, and clock differences.
**Known in advance (contamination):** iais docs (benchmarks.md) state tp plain decode = 175 t/s at 4k / int8 cache. The prediction below uses none of it: only the one-card runs, the engine's byte layout (tools/q4bytes) and the P2P microbench.

Inputs:
- one card, 10 runs (GPU0 ×5, GPU1 ×5): median 6.55 ms (152.51–152.79 t/s)
- one-card trace (bench/runs/20261215T082811Z_card0-trace-d4096.log): device 6.347 ms/step, gap 0.203 ms
- P2P one-way GPU0↔GPU1 (container runtime): 3.085 µs median (bench/runs/*_p2p-container.log)
- crossing cost c ∈ [3.085, 8.35] µs, point 4.57 µs (lo: latency only; pt: + launch floor 0.805 + 8 KB at 12 GB/s; hi: round trip + floor + 8 KB at 6 GB/s)

### Prediction
- Baseline (A, one card) expected: 6.55 ms (measured as calibration)
- Change (B, tp) expected: **4.88 ms/token = 204.8 t/s**, interval **[4.64, 5.73] ms = [174.6, 215.5] t/s**
- Predicted speedup: 1.34× (interval 1.14–1.41×); proved ceiling from the replicated floor: 2.72×
- Secondary (tp trace): each split family's device time within its [lo, hi] from bench/runs/t001_prediction.json's table; the 80 crossing launches total within [0.247, 0.668] ms
- Falsified if: B median is outside [174.6, 215.5] t/s, or the crossings' total falls outside [0.247, 0.668] ms

### Result  (filled after measurement)
- Measured 2026-12-15T08:39–08:44Z, after registration (ledger sha256 before result: e30f3611…).
- A one card: median 6.55 ms, 152.51–152.79 t/s (spread 0.18%, n=10, GPU0 ×5 + GPU1 ×5)
- B tp: median **5.05 ms = 198.08 t/s**, 197.57–199.83 t/s (spread 1.1%, n=5)
- Error vs point: point 204.8 vs measured 198.08 = **+3.4%** (tolerance 10%); inside the interval [174.6, 215.5] → **HIT**
- Measured speedup 1.30× (predicted 1.34×, interval 1.14–1.41×)
- Secondary (tp trace, bench/runs/20261215T084355Z_tp-trace-d4096.log):
  - families' total 4.438 ms/card, inside [4.190, 4.830] → in
  - per family, strict: 6/25 inside → **MISS**. Causes: (1) replicated families got zero-width intervals (r=1) with no noise term, so ±5% run noise falls outside; (2) tp `gemv` 0.876 ms is above its hi 0.837, because the send is folded into the linear (the P2P stores run inside it), so part of the crossing cost is in `gemv`; (3) `q4_hc_combine_norm` is 25% below, a different tp variant
  - crossings: traced `tp_sum` + `q4_moe_finish_mail` 0.995 ms, outside [0.247, 0.668]. **Instrument-confounded:** the traced tp device time per card (5.44 ms) exceeds the untraced wall (5.05 ms), so the spin kernels absorb tracer-induced card skew. The untraced wall implies 0.612 ms crossings + gap → 4.81 µs per crossing (point was 4.57, interval [3.085, 8.35]) → consistent
- The iais docs' 175 t/s (int8 KV) does not apply to this config (`b70-decode` default bf16 KV, same for A and B); not used.
- Evidence: bench/runs/*tp-bench-r*.log, *card[01]-bench-r*.log, *_p2p-container.log, t001_prediction.registered.txt

## P-002 — sub-group polling of the q4 tp MoE finish mail  (registered 2026-12-15T09:51Z)

**Target / component:** iais branch l2b-opt @ e2f9909a (on 29e991cf = deployed iais:1.9.1-sched2) / q4_moe_finish_mail in the tp verify lists
**Change under test:** B70_TP_MAIL_SGPOLL=1 (one lane per sub-group spins on the mail, the rest take after a sub-group barrier) vs unset; same image iais:builder-l2b3
**Metric:** per-card device time of q4_moe_finish_mail in the profiled lists of qwen4_dflash_rounds (the 8-row list in c1 mode; the 16-row list at 4 x K3 in rows mode); secondary: list span, ids hash
**Calibration key:** GPU0+GPU1 tp2, container runtime 26.40.40196, int8 KV, n-gram table in RAM, depth 4096 (q4exp_4k.ids)
**Lean theorems:** none (engineering A/B; no Lean model of the mailbox)
**Model boundary:** hypothesis only: the crossing's cost is the polling traffic of every lane's system-scope loads, not the payload. The bf16-pair mail (an unregistered exploratory A/B at 09:40Z) cut the 8-row finish_mail only 0.601 -> 0.540 ms and the 16-row one not at all.

### Prediction
- Baseline (A, unset): 8-row finish_mail 0.60 ms/card, 16-row 1.30 ms/card (window-3 measurements)
- Change (B): 8-row **0.40 ms** [0.25, 0.55]; 16-row **0.85 ms** [0.60, 1.20]
- ids hash: identical to A (the change is bitwise)
- Falsified if: either list's finish_mail is outside its interval, or the ids hash differs

### P-002 Result  (filled after measurement, 2026-12-15T09:59-10:03Z; ledger sha256 before result: b1dd366da8df1e70)
- A (unset), B (B70_TP_MAIL_SGPOLL=1), same image iais:builder-l2b3, one window, n = 1 run each (the probe's 8-replay profile means)
- 8-row finish_mail: A 0.593 / 0.618 ms (d0 / d1), B 0.631 / 0.661 -> outside [0.25, 0.55] -> **MISS** (slower, +6%)
- 16-row finish_mail (4 x K3): A 1.362 ms (d0), B 1.527 -> outside [0.60, 1.20] -> **MISS** (slower, +12%)
- ids hash: identical (125e9c7f0b5cb360 c1; aa33054ce21b2fa2 4 x K3) -> bitwise as predicted
- The model was wrong: the crossing's cost is neither its payload (the bf16-pair mail) nor every lane's polling. The
  sub-group barrier only adds a wait. Evidence: bench/runs/q4probe-w4-*.log. DEAD_ENDS entry added.

## P-003 — card 1's execute on a spinning side thread  (registered 2026-12-15T10:06Z)

**Target / component:** iais branch l2b-opt @ e4e7f2e7 / the tp engine's execute_pair (card 1's list submitted on runtime::SideThread)
**Change under test:** B70_SIDE_SPIN_US=2000 (the side thread polls for its next task for 2 ms before it sleeps) vs unset; same image iais:builder-l2b4
**Metric:** the plain step (qwen4_dflash_rounds "plain: ... ms a step") and the verify median (c1, K 7); card 0's first tp_sum (L0) device time in the profiled 1-row and 8-row lists; B70_TP_SUBMIT_TRACE's host timings
**Calibration key:** as P-002
**Lean theorems:** none (host-side A/B)
**Model boundary:** hypothesis: card 1 starts its list ~150-190 us after card 0 (card 0's L0 tp_sum waits 192 us in the 1-row list, 146 us in the 8-row one, every other layer ~4 us) because the side thread wakes from a futex sleep. If the driver serialises the two executes instead, spinning gains nothing.

### Prediction
- Baseline (A): plain 5.27 ms a step; c1 verify 9.34 ms; card 0 L0 tp_sum 192 us (1-row) / 146 us (8-row)
- Change (B): card 0 L0 tp_sum **40 us** [0, 100] in both lists; plain **5.15 ms** [5.05, 5.24]; c1 verify **9.22 ms** [9.10, 9.31]
- ids hash identical (host-side change)
- Falsified if: L0 tp_sum stays above 100 us, or the plain step is above 5.24 ms

### P-003 Result  (filled after measurement, 2026-12-15T10:14-10:17Z)
- A (unset) / B (B70_SIDE_SPIN_US=2000), image iais:builder-l2b4, order A B A B in one window
- plain step: A 5.236, 5.232 ms; B 5.254, 5.273 ms -> outside [5.05, 5.24] -> **MISS** (no gain, +0.6%)
- c1 verify: A 9.282, 9.322 ms; B 9.362, 9.343 ms -> outside [9.10, 9.31] -> MISS
- card 0 L0 tp_sum (r1): 1-row A 91 us, B 112 us; 8-row A 218 us, B 122 us -> noisy, not < 100 us in the 1-row list
- ids hash identical (125e9c7f0b5cb360)
- The side thread's wake-up is not what delays card 1. B70_TP_SUBMIT_TRACE printed nothing (256-pair interval longer
  than the probe's steps; now every 32). Evidence: bench/runs/q4probe-w5-*.log

## P-004 — compute-runtime direct submission (ULLS) for the tp lists  (registered 2026-12-15T10:20Z)

**Target / component:** iais branch l2b-opt @ 2cb58e38, image iais:builder-l2b5 / every list's zeCommandQueueExecuteCommandLists (iais: ~170 us an execute of an ~875-launch list)
**Change under test:** env NEOReadDebugKeys=1 EnableDirectSubmission=1 (B) vs unset (A); a third arm EnableDirectSubmission=0 shows whether the default already is direct submission
**Metric:** B70_TP_SUBMIT_TRACE's card 0 / card 1 execute means; the plain step; the c1 verify median; card 0's L0 tp_sum
**Calibration key:** as P-002 (runtime 26.40.40196, xe KMD, kernel 7.0.0-48)
**Lean theorems:** none (driver-setting A/B)
**Model boundary:** hypothesis: each execute's ~170 us is the driver's submission path (exec ioctl, residency); under direct submission the host writes the batch into a ring the GPU polls. Ignores power and the GPU's polling cost, and any instability (judged separately by served quality runs).

### Prediction
- A: execute ~170 us a card; plain 5.23 ms; c1 verify 9.30 ms
- B: execute **30 us** [5, 90]; plain **5.05 ms** [4.90, 5.18]; c1 verify **9.12 ms** [8.95, 9.25]; ids hash identical
- Falsified if: B's execute mean is above 90 us, or the plain step is above 5.18 ms

### P-004 Result  (filled after measurement, 2026-12-15T10:25:25Z window 6, one run an arm, base / ds1 / ds0 / ds1)
- plain step: base 5.110 ms; EnableDirectSubmission=1 5.256, 5.251; =0 5.401 -> B above 5.18 -> **MISS**
- execute means (B70_TP_SUBMIT_TRACE, 32 pairs): base card 0 15-71 us, card 1 16-79 us, card 1 done 10-22 us after card 0;
  ds1 card 1 92-218 us, done 155-208 us after card 0 -> direct submission makes card 1 later, not earlier
- ids hash identical in every arm (125e9c7f0b5cb360)
- What the trace shows instead: the same build and settings give card 1 done 10-20 us after card 0 in one run and
  150-210 us in others (side wake 9-73 us). The host's timing varies run to run; see P-005.

## P-005 — iais's host threads on the GPUs' NUMA node, and no deep C-state while it runs  (registered 2026-12-15T10:32Z)

**Target / component:** iais l2b5 image (no code change) / host submission of the tp lists
**Change under test:** four arms, two runs each, interleaved: base; CPUSET=0-15,32-47 (NUMA node 0, where GPU0 1d:00.0 and GPU1 21:00.0 sit); QOS_US=20 (the probe process holds /dev/cpu_dma_latency at 20 us: C6, exit latency 133 us, is not entered; C1/C1E are); both
**Metric:** plain step ms; c1 verify median; tp submit trace (side wake, card 1 done after card 0)
**Calibration key:** as P-002; host 2 x Xeon Gold 6142, governor schedutil, idle states POLL/C1/C1E/C6 (133 us)
**Lean theorems:** none
**Model boundary:** hypothesis: card 1's late start (and the run-to-run spread 5.11-5.40 ms of the plain step) is the side thread waking from C6 (133 us) and/or running on the other socket. Ignores power (holding QoS keeps idle cores out of C6 system-wide while the process runs).

### Prediction
- base: plain 5.25 ms mean [5.10, 5.40], card 1 done after card 0 > 50 us in most windows
- QOS_US=20: plain **5.10 ms** [5.02, 5.16], side wake < 20 us, card 1 done after card 0 < 40 us
- CPUSET node 0 alone: plain **5.18 ms** [5.05, 5.30]
- both: plain **5.07 ms** [4.98, 5.14]
- ids hash identical everywhere
- Falsified if: the QoS arm's mean plain step is not below base's mean by at least 0.07 ms, or its card-1 lag stays above 40 us

### P-005 Result  (filled after measurement, window 7, two runs an arm, interleaved; image iais:builder-l2b5)
| arm | plain ms (r1, r2) | c1 verify ms | side wake us | card 1 done after card 0 us |
|---|---|---|---|---|
| base | 5.201, 5.245 | 9.347, 9.340 | 52, 69 | 131, 162 |
| QOS_US=20 | 5.103, 5.151 | 9.184, 9.189 | 7, 15 | 2, 49 |
| CPUSET node 0 | 5.252, 5.326 | 9.209, 9.268 | 41, 70 | 87, 155 |
| both | 5.137, 5.236 | 9.249, 9.165 | 13, 15 | 46, 55 |
- QoS mean plain 5.127 vs base 5.223 (-0.096 ms, -1.8%), inside [5.02, 5.16] -> **HIT**; c1 verify -1.7%; card-1 lag mean 25 us (< 40)
- NUMA pinning alone: 5.289, inside its interval but no gain (worse than base) -> not a lever
- both: 5.187, outside [4.98, 5.14] -> MISS (the pinning costs what QoS gains)
- ids hash identical everywhere. Evidence: bench/runs/q4probe-w7-*.log

## P-006 — poll the step fences instead of sleeping (B70_FENCE_SPIN=1, B70_SIDE_SPIN_US=2000)  (registered 2026-12-15T10:41Z)

**Target / component:** iais l2b-opt @ 4a898e08, image iais:builder-l2b6 / l0::Fence::wait_for (zeFenceQueryStatus loop) and SideThread
**Change under test:** arms base; QOS_US=20; FSPIN (B70_FENCE_SPIN=1 B70_SIDE_SPIN_US=2000); FSPIN + QOS_US=20; two runs each, interleaved
**Metric:** plain step ms; c1 verify median; submit trace
**Lean theorems:** none
**Model boundary:** hypothesis: QoS gained by keeping the waiting host threads out of C6; threads that never sleep during a step get the same without a system-wide QoS. Ignores the driver's own threads.

### Prediction
- FSPIN: plain **5.12 ms** [5.02, 5.17]; c1 verify **9.19 ms** [9.08, 9.26]; side wake < 15 us
- FSPIN + QoS: plain **5.08 ms** [4.98, 5.14]
- ids hash identical
- Falsified if: the FSPIN mean plain step is not at least 0.07 ms below the base mean of the same window

### P-006 Result  (filled after measurement, window 8, two runs an arm, interleaved; image iais:builder-l2b6)
| arm | plain ms | c1 verify ms | side wake us | card 1 lag us |
|---|---|---|---|---|
| base | 5.264, 5.248 | 9.344, 9.315 | 71, 70 | 167, 157 |
| QOS_US=20 | 5.130, 5.142 | 9.227, 9.211 | 14, 14 | 47, 47 |
| FSPIN | 5.247, 5.256 | 9.238, 9.335 | 52, 72 | 112, 164 |
| FSPIN + QoS | 5.160, 5.139 | 9.220, 9.168 | 15, 12 | 61, 31 |
- FSPIN mean 5.252 vs base 5.256 -> **MISS** (no gain). The arm was wrong, not only the model: B70_SIDE_SPIN_US=2000 polls
  for 2 ms after a task, shorter than a step (5-10 ms), so the side thread was asleep again at the next submit (side wake
  still 52-72 us). The fence polling alone gains nothing measurable.
- QoS reproduces: 5.136 vs 5.256 (-2.3%), verify 9.219 vs 9.330 (-1.2%). ids hash identical everywhere.

## P-007 — a side thread that keeps polling across steps (B70_SIDE_SPIN_US=20000) with fence polling  (registered 2026-12-15T10:53Z)

**Change under test:** arms base; QOS_US=20; SPIN20 (B70_SIDE_SPIN_US=20000 + B70_FENCE_SPIN=1); SPIN20 without fence polling; two runs each, interleaved; image iais:builder-l2b6
**Model boundary:** as P-006: the gain QoS gives comes from the side thread's wake (side wake 52-72 us without QoS, 7-15 with). A side thread polling for 20 ms after each task never sleeps while steps run.

### Prediction
- SPIN20 (+ fence polling): side wake **< 5 us**; card 1 lag < 40 us; plain **5.13 ms** [5.04, 5.18]; c1 verify **9.21 ms** [9.10, 9.28]
- SPIN20 without fence polling: plain within 0.03 ms of SPIN20's
- ids hash identical
- Falsified if: SPIN20's side wake is not below 5 us, or its mean plain step is not at least 0.07 ms below base's mean

### P-007 Result  (filled after measurement, window 9, two runs an arm, interleaved; image iais:builder-l2b6)
| arm | plain ms | c1 verify ms | side wake us | card 1 lag us |
|---|---|---|---|---|
| base | 5.293, 5.242 | 9.310, 9.316 | 69, 68 | 153, 154 |
| QOS_US=20 | 5.160, 5.134 | 9.232, 9.234 | 16, 13 | 54, 37 |
| SPIN20 + fence polling | 5.115, 5.140 | 9.202, 9.188 | 2, 2 | 14, 4 |
| SPIN20 alone | 5.102, 5.103 | 9.175, 9.167 | 2, 2 | 3, 0 |
- SPIN20 + fence: side wake 2 us (< 5), plain 5.128 vs base 5.268 (-0.140 ms), inside [5.04, 5.18] -> **HIT**
- SPIN20 alone: 5.103 (-3.1% plain, -1.5% c1 verify), within 0.03 of SPIN20 + fence -> HIT; the fence polling adds nothing
- ids hash identical everywhere. Evidence: bench/runs/q4probe-w9-*.log

## P-008 — B70_SIDE_SPIN_US=20000 on the served path  (registered 2026-12-15T11:01Z)

**Target / component:** runtime image iais:1.9.1-l2b1 (branch l2b-opt @ 4a898e08: deployed sched2 + opt-in env switches only)
**Change under test:** env B70_SIDE_SPIN_US=20000 (B) vs unset (A), same image; prod flags (tp, 8 seqs, int8 KV, int8 prompt pass, DFlash 2, n-gram in RAM, split-last, pool/scheduler env) minus the disk tier; test container iais-ab on :18094; order A B A B
**Metric:** bench/ccload.py total decode t/s at c1 and c4 (wl.py prompts, 1024 tokens, 90 s windows after 20 s warm)
**Lean theorems:** none
**Model boundary:** the probe's -3.1% plain / -1.5% verify; served rounds are draft + verify + host work, so the served gain is diluted by the draft pass and by host work the probe does not have. Ignores acceptance differences between runs (same prompts, same seeds where the server's sampling is greedy).

### Prediction
- c1 total t/s: B / A = **+1.8%** [+0.3%, +4.0%]
- c4 total t/s: B / A = **+1.2%** [-0.5%, +3.0%]
- Falsified if: the c1 ratio of the arms' means is below +0.3%

### P-008 Result  (filled after measurement, bench/runs/served-spin/, order A1 B1 A2 B2, 90 s windows, sampled)
| arm | c1 total t/s | c1 a request | c4 total t/s |
|---|---|---|---|
| A1 | 368 | 433 | 555 |
| B1 | 376 | 452 | 563 |
| A2 | 381 | 442 | 543 |
| B2 | 372 | 434 | 552 |
- c1 total: B / A = 374.0 / 374.5 = -0.1% -> below +0.3% -> **MISS** (not resolved: the arms' own spread is +-2-3%)
- c4 total: +1.5% (inside its interval); c1 a request: +1.3%
- The served windows use the server's default sampling, so acceptance and output lengths differ between runs; that
  noise is larger than the probe's -1.5% verify. Next: the same A/B with greedy requests (identical work in both arms).

## P-009 — side-thread polling on the served path, greedy requests  (registered 2026-12-15T11:24Z)

**Target / component:** runtime image iais:1.9.1-l2b2 (l2b-opt @ 0c58cffd: SideThread polls 20 ms by default)
**Change under test:** B70_SIDE_SPIN_US=0 (A: the deployed behaviour) vs default (B); bench/ccload_greedy.py (ccload with temperature 0); order A B A B; 90 s windows
**Metric:** c1 a-request decode rate (excludes TTFT) and total; c4 total; output token counts per request (identical work check)
**Model boundary:** as P-008; greedy removes acceptance noise only if the server's greedy path is deterministic across runs.

### Prediction
- c1 a request: B / A = **+1.8%** [+0.5%, +3.5%]; c1 total within [0%, +3.5%]
- c4 total: B / A = **+1.2%** [-0.5%, +3.0%]
- the same requests produce the same token counts in A and B
- Falsified if: the c1 a-request ratio is below +0.5%

### P-009 Result  (filled after measurement, bench/runs/served-greedy/, order A1 B1 A2 B2, 90 s windows, temperature 0)
| arm | c1 total t/s | c1 a request | c4 total t/s | c4 a request |
|---|---|---|---|---|
| A1 (B70_SIDE_SPIN_US=0) | 401.2 | 482.2 | 604.7 | 165.3 |
| B1 (default 20 ms poll) | 408.7 | 489.4 | 611.3 | 166.6 |
| A2 | 402.7 | 483.0 | 604.9 | 165.7 |
| B2 | 407.7 | 488.9 | 606.5 | 166.2 |
- c1 a request: B / A = 489.2 / 482.6 = **+1.4%**, inside [+0.5%, +3.5%] -> **HIT**; c1 total +1.6%
- c4 total: 608.9 / 604.8 = +0.7%, inside [-0.5%, +3.0%]
- identical work: the same requests end with the same token counts in both arms (one request 505 vs 519 in A2 only);
  the greedy arms' own spread is 0.2-0.4%, against 2-3% for the sampled windows of P-008
- after the fix the cards are balanced: 8-row spans 9.013 / 9.036 ms, tp_sum 0.155 / 0.182 ms; card 1 now waits 26 us
  at L0 for card 0's extra launches (embed, PLE, taps)
- Evidence: bench/runs/served-greedy/{summary.txt,*.json,*.server.log}; image iais:1.9.1-l2b2 (l2b-opt @ 0c58cffd)

## P-010 — the out_proj's peer payload is serial after its reads (8-row verify list)  (registered 2026-12-15T14:27Z)

**Target / component:** iais tp, the 8-row DFlash verify list (K 7, int8 KV, depth 4096), family `linear_out_tp_send`
(gemm_sm_M8_K2048_N2048_S1_L0_wg_mg_b2d_tp x40: o_proj / out_proj with GEMV_TP_SEND, 64 KB of fp32 partials a launch
to the peer's landing, 64 work-groups of 32 columns)
**Model:** Lean/Lean2Bean/Iais/VerifyList.lean (floor, saving_le_headroom, span_ge); the crossing term from the
calibration: payload S costs S / beta when it is serial after the GEMV's reads
**Calibration key:** calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais-l2b8_verify8.json (beta 11.2 GB/s, 9.4 at 64 KB)
**Change under test (DIAGNOSTIC, wrong results):** image iais:builder-l2b9diag (branch l2b-diag-nosend @ 7bb4c840):
the send's data words not stored, the stamps and flags kept. Baseline: iais:builder-l2b8 (a644dbf9).
**Metric:** the family's device time in the profiled 8-row list, mean of the two cards (bench/t003_families.py)
**Baseline:** 0.526 ms (4 logs, spread 0.001)

### Prediction
- No-data out_proj: **0.292 ms** [0.24, 0.33] (payload 65,536 B at 9.4-11.2 GB/s = 5.9-7.0 us a launch, x40,
  serial after the reads)
- Falsified if: >= 0.40 ms (the payload is mostly overlapped). Then any overlap lever for the send is ruled out,
  and the family's headroom (0.375 ms) sits in the GEMV, not the link.

### P-010 Result  (filled after measurement, bench/runs/q4probe-t003a-{base,nodata}-r1..5.log, interleaved, 5 each)
| arm | linear_out_tp_send (mean of cards) | per run | verify wall (median) |
|---|---|---|---|
| base (l2b8) | 0.526 ms | 0.526 0.525 0.527 0.526 0.526 | 9.208 ms |
| no payload (l2b9diag) | 0.331 ms | 0.331 0.333 0.331 0.331 0.332 | 8.751 ms |
- Measured 0.331 against the prediction 0.292 [0.24, 0.33]: **MISS** (0.001 above the interval; error 11.8% of measured,
  over the 10% tolerance: error trigger fires). The falsifier of the hypothesis (>= 0.40, payload overlapped) did not
  fire: the payload IS serial after the reads. It costs 0.195 ms a list (4.9 us a launch, 37% of the launch).
- Missing term: the payload's rate at 64 KB is 13.4 GB/s with the out_proj's 64 writing work-groups, against 9.4 GB/s
  in bench/p2p_exchange.cpp with 32. The exchange rate depends on the number of concurrent writers; recalibrate at
  G = 64 before reusing beta for 64 KB crossings.
- Data-dependent families moved in the diagnostic arm: the wrong sums change the routing (ids hash 1cbd7931e3925c0d
  vs 125e9c7f0b5cb360). MoE gate||up -0.180, down -0.073, finish +0.064 ms are that artifact. Only families with fixed
  bytes (the out_proj) are read from a diagnostic arm.
- Lever this leaves: overlapping the payload with the reads. Ceiling (saving_le): the payload's 0.195 ms a list,
  c1 ceiling (served_gain_le) 0.195 / (10.091 - 0.195) = 2.0%.

## P-011 — the MoE finish's mail payload (8-row verify list)  (registered 2026-12-15T14:27Z)

**Target / component:** family `moe_finish_mail` (q4_moe_finish_mail ..._TBL_U_PL_NW x40 under B70_TP_MAIL_NOWAIT=1)
**Change under test (DIAGNOSTIC):** the same image; with B70_TP_MAIL_NOWAIT=1 the finish neither waits nor sends (two
4-byte words a column: 8 rows x 2048 x 8 B = 128 KB a launch). Baseline: no-wait alone, 0.469 ms (W11, one run;
re-measured in this window on l2b8).
**Metric / calibration:** as P-010.

### Prediction
Two hypotheses, distinguished by this run:
- (a) payload serial (the P-010 model): saving 40 x 128 KB / 11.2 GB/s = 0.47 ms, so the finish drops below 0.10 ms
- (b) payload mostly overlapped with the finish's sums: the bf16-pair mail (half the bytes) saved 0.061 ms, so all of
  it saves about 0.12 ms
- Registered: **(b), 0.35 ms [0.30, 0.42]**. Falsified if below 0.30 (then (a)'s direction holds and the mail's bytes
  are a lever) or above 0.42.

### P-011 Result  (filled after measurement, bench/runs/q4probe-t003b-{nowait,nosend}-r1..5.log, interleaved, 5 each)
| arm (B70_TP_MAIL_NOWAIT=1 both) | moe_finish_mail (mean of cards) | per run |
|---|---|---|
| no wait (l2b8) | 0.469 ms | 0.469 x5 |
| no wait + no send (l2b9diag) | 0.076 ms | 0.076 x5 |
- Measured 0.076 against the registered (b) 0.35 [0.30, 0.42]: **MISS**. Hypothesis (a) (payload serial, < 0.10) held.
- The mail payload costs 0.393 ms a list: 128 KB a launch in 9.8 us = 13.4 GB/s, the same rate P-010 measured for
  the out_proj's 64 KB (4.9 us). One link rate fits both crossings: 13.4 GB/s = 85% of Gen3 x16 line rate.
- The bf16-pair mail's earlier result (T002: 0.601 -> 0.540, half the bytes) contradicts this: payload_cut predicts
  0.196 ms for half the bytes. That run predates the side-thread fix (card 1 late at every list). Open: re-measure it.
- What it rules out (overlap_saving_le): overlapping the finish's send with its own work saves at most
  min(0.076, 0.393) = 0.076 ms. Only an overlap with another family's reads (the down's 0.615 ms) could reach the
  0.393. The finish's sums alone are not enough to hide the mail.

## P-012 — the MoE mail as bf16 pairs, re-measured after the side-thread fix (8-row verify list)  (registered 2026-12-15T15:16Z)

**Target / component:** family `moe_finish_mail` in the 8-row verify list (c1, K 7, int8 KV, depth 4096)
**Model:** VerifyList.payload_cut (serial send: cutting p to p' saves exactly (p - p') / beta), served_gain
**Calibration key:** calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais-l2b8_verify8.json, p2p_payload_in_list_GBps 13.4
**Change under test:** image iais:builder-l2b8 (a644dbf9), B70_TP_MAIL_BF16=1 (the _MB finish: routed sum and shared
partial as ONE word, a bf16 pair - 64 KB a launch instead of 128 KB) vs default. NOT bitwise (the sums cross rounded).
Five runs an arm, interleaved.
**Metric:** the family's device time (mean of cards, bench/t003_families.py); the verify wall median; ids a round
**Baseline:** 0.609 ms (t003a base, 5 runs, spread 0.006); T002's earlier bf16 run (w3, before the side-thread fix)
measured 0.601 -> 0.540

### Prediction
- finish: **0.413 ms** [0.37, 0.46] (64 KB fewer a launch at 13.4 GB/s = 4.9 us, x40 = 0.196 ms)
- verify wall: about 0.2 ms lower (the finish is on the critical path of every layer)
- Falsified if: the finish is above 0.50 ms (the waiting finish does not pay the payload serially; the T002 number
  stands and payload_cut does not apply to it)
- Not predicted: ids a round (the rounding may change acceptance); reported, and it decides served value

### P-012 Result  (filled after measurement, bench/runs/q4probe-t003c-{base,mb}-r1..5.log, interleaved, 5 each)
| arm | moe_finish_mail | per run | verify wall (median) | ids a round | ids hash |
|---|---|---|---|---|---|
| default | 0.609 ms | 0.608 0.609 0.608 0.611 0.611 | 9.204 ms | 2.34 | 125e9c7f0b5cb360 |
| B70_TP_MAIL_BF16=1 | 0.553 ms | 0.552 0.553 0.554 0.553 0.553 | 9.289 ms | 2.28 | 9ee3155ef583880f |
- Measured 0.553 against 0.413 [0.37, 0.46]: **MISS**; the falsifier (> 0.50) fired. T002's -0.06 ms stands after the
  side-thread fix. payload_cut holds for the send alone (P-011, no wait), not for the finish that waits on the peer.
  Missing term: in the waiting finish, the payload overlaps the wait for the peer's own payload, so halving both
  moves the time little. A model of the waiting finish needs the arrival side, not just the send.
- Served value: the rounded mail lowers acceptance (2.34 -> 2.28 ids a round, -2.6%) and the verify wall rose 0.09 ms.
  c1 rate ids / round time: 2.28 / 10.18 against 2.34 / 10.09 = **-3.4%**. A net loss: dead end.

## P-013 — out_proj send pipelined: TP_PASSES chunks a work-group (8-row and 16-row lists)  (registered 2026-12-15T15:19Z)

**Target / component:** gemm_sm GEMV_TP_SEND (gemm_sm_M{8,16}_K2048_N2048_S1_L0_wg_mg_b2d_tp) + tp_sum _W32, the
out_proj crossing of the wide lists
**Change:** branch l2b-opt, TP_PASSES (gemm_sm.cl): a work-group computes P adjacent 32-column chunks one after the
other, each with its own stamps, so chunk p's payload drains while chunk p+1 reads. Grid unchanged (N / 32), the
work-groups past N / 32 / P exit at once. Bitwise by construction (a chunk's columns, K order, stores unchanged).
**Model:** a pair costs L + P C_p + D / P (C_p the pass's GEMV, D = 64 KB / 13.4 GB/s = 4.9 us at 8 rows).
overlap_saving_le caps the saving at D (8 rows: 4.9 us a pair, 0.195 ms a list).
Evidence for the throughput hypothesis (P C_p = C): the 8-row int4 GEMVs scale with columns at ~410 GB/s from 64
work-groups (out_proj, no payload) to 192 (qkvz).
**Calibration key:** calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais-l2b8_verify8.json (p2p_payload_in_list_GBps 13.4)
**Instrument:** iais's own tests/qwen4exp_tp_wire_test --wide <ref dir> q4m (two cards: 40 pairs a list, past L2,
bitwise check of the sums against the reference build, 3 rounds of 20 replays A / B interleaved, median), ref =
iais:builder-l2b8's binaries. Run 5 times an image.
**Metric:** us a pair, this build against ref, at M 8 and M 16

### Prediction
- P = 2, M 8: **-2.45 us a pair** [-3.5, -1.0] (D / 2 hidden); bitwise PASS
- P = 4, M 8: -3.7 us [-5.0, -1.0] (3 D / 4) if the throughput holds at 16 work-groups (less sure)
- M 16 (128 KB, D = 9.8 us): P = 2 -4.9 us [-7, -2]
- Falsified if: P = 2 at M 8 is not faster (>= 0): the pass costs latency (P C_p = 2 C), and the send pipelining is
  ruled out at this shape
- In the list (if HIT): 40 pairs, about -0.1 ms of the 8-row list, c1 about +1.0% (served_gain)

### P-013 Result  (filled after measurement, bench/runs/t003d-{l2b8,l2b10p2,l2b10p4}-r1..5.log, images interleaved)
qwen4exp_tp_wire_test --wide /ref q4m against iais:builder-l2b8's binaries (bench/refk-l2b8); us a send-folded
out_proj + tp_sum pair, both cards, median of each run's three rounds; 5 runs an image.
| image | M 8 this / ref | ratios | M 16 this / ref | ratios | sums bitwise |
|---|---|---|---|---|---|
| l2b8 (control, ref against itself) | 14.86 / 14.84 | x1.000 1.002 1.001 1.001 1.000 | 25.05 / 25.09 | x0.996-1.000 | yes x5 |
| l2b10p2 (TP_PASSES 2) | 16.32 / 14.82 | x1.099 1.103 1.105 1.101 1.097 | 25.86 / 25.10 | x1.030-1.033 | yes x5 |
| l2b10p4 (TP_PASSES 4) | 18.82 / 14.83 | x1.267 1.270 1.270 1.265 1.269 | 29.14 / 25.08 | x1.160-1.165 | yes x5 |
- P = 2 at M 8: **+1.50 us** a pair against the predicted -2.45 [-3.5, -1.0]: **MISS, falsified** (>= 0). P = 4: +3.99.
  M 16, P = 2: +0.76 against -4.9.
- The throughput hypothesis is wrong at this shape. Halving the work-groups (64 -> 32) more than doubles the pass:
  with the model's L + P C_p + D / P, P = 2 gives 2 C_p - C = 1.50 + 2.45 = 3.95 us of extra GEMV for 2.45 us of
  drain hidden. The GEMV is concurrency-bound at 64 work-groups, not throughput-bound; the 410 GB/s match with qkvz
  was a coincidence of the two shapes.
- Ruled out: pipelining the send by serial chunks inside a work-group. The kernel stays one pass (TP_PASSES reverted
  on l2b-opt; the test branches l2b-passes{2,4}-test keep it). The 0.195 ms of out_proj payload has no bitwise
  lever left in this family; only a change of the crossing itself (fewer bytes, not bitwise; see P-012) moves it.

## P-014 — the MoE crossing sent by the down, tile by tile (EARLY_MAIL, 8-row verify list)  (registered 2026-12-15T16:10Z)

**Target / component:** the 8-row list's MoE down + finish (families moe_down, moe_finish_mail), tp, c1, K 7, int8 KV,
depth 4096
**Change:** image iais:builder-l2b11em (l2b-opt @ b6b804e0), B70_TP_MOE_EARLY_MAIL=1 binds the _EM twin: the down's
work-groups run tile-major, and the last work-group of each 16-column tile (a device-scope counter) forms the tile's
routed sums and shared partials (q4_fin_mail_col's chain) and mails them; the finish only waits, takes and adds.
Bitwise by construction. Baseline: the same image, default (the deployed path).
**Model:** VerifyList.overlap_saving_le (payload P = 0.393 ms a list from P-011, overlapped with the down's reads R =
0.615-0.688 ms: saving <= min(R, P) = 0.393), plus the finish's wait on the peer (0.14 ms, the peer's payload, which
now also drains during its down); span_ge for the list
**Calibration key:** calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais-l2b8_verify8.json (13.4 GB/s in the list)
**Instrument:** bench/q4probe.sh, 5 runs an arm interleaved; bench/t003_families.py
**Baseline (l2b8, t003c base):** down 0.688, finish 0.609 ms (sum 1.297); verify wall 9.204 ms; ids hash
125e9c7f0b5cb360

### Prediction
- ids hash **identical** (125e9c7f0b5cb360). Falsified if it differs (a bug, not a speed result).
- finish: **0.12 ms** [0.08, 0.20] (its own sums 0.076 + a short wait: the peer's words mostly landed during the down)
- down: **0.80 ms** [0.70, 0.95] (+0.11: the tiles' sums and stores, the counter, the last tiles' drain at the end)
- down + finish: **0.92 ms** [0.80, 1.10] (-0.38); verify wall **-0.3 ms** [-0.45, -0.15]; c1 (served_gain at D
  10.091) about +3% [+1.5, +4.5]
- Falsified if: down + finish is not below 1.297 ms (the payload does not overlap: dispatch order not tile-major, or
  the counter costs more than the overlap gains)

### P-014 Result  (filled after measurement, bench/runs/q4probe-t003e-smoke.log; ONE run, not five - see below)
| | down | finish | down + finish | verify wall | ids hash |
|---|---|---|---|---|---|
| baseline (l2b8, t003c, 5 runs) | 0.688 | 0.609 | 1.297 | 9.204 ms | 125e9c7f0b5cb360 |
| _EM @ b6b804e0 (1 run) | 2.539 | 0.531 | 3.070 | 11.218 ms | 125e9c7f0b5cb360 |
- Bitwise: **yes** (the hash is identical).
- down + finish 3.070 against the predicted 0.92 [0.80, 1.10]: **MISS, falsified** (not below 1.297). One run instead
  of five: the effect (+1.77 ms) is over 500x the families' run-to-run spread (<= 0.003 ms), so the verdict does not
  hang on the count. The five-run window goes to the fixed form, registered separately.
- The down got 3.7x slower. Suspects: the tile-major order (the concurrent work-groups now read ~33 experts' 2 KB
  pieces instead of streaming a few experts' blocks), or the device-scope release fence on every work-item of 1024
  work-groups a layer. Measurement arms in l2b-opt @ 55a769a6: _EMR (order alone), _EMC (mail alone, one fence a
  work-group), _EM (both, one fence a work-group).

## P-015 — the MoE crossing sent by the down with flag-word partials, no election (_EMW, 8-row list)  (registered 2026-12-15T17:33Z)

**Target / component:** the 8-row list's MoE down + finish (moe_down, moe_finish_mail), tp, c1, K 7, int8 KV, depth 4096
**Change:** l2b-opt @ fb1d85dc, image iais:builder-l2b11em, B70_TP_MOE_EARLY_MAIL=W: tile-major down work-groups write
each slot partial as a tp_mail.h flag word (no fence, no atomic); the tile's last-dispatched work-group (set row
ny - 1) waits for the tile's 9 x 8 x 16 words, forms q4_fin_mail_col's sums, mails them and keeps them for the finish,
which only waits, takes and adds. Bitwise by construction. Baseline: the same image, default.
**Model:** VerifyList.early_mail_needs with F replaced by the gathering work-group's wait d (the election is gone);
calibrated terms per layer a card: Tr 18.56 us (window F/G arm R), X 1.45 (window G: X - F), De 1.14 [0.70, 1.85]
(window H stamps: tiles completing at 10-18.6 us, the mail replayed at 13.4 GB/s), o' <= o = 1.90, budget 11.93.
Predicted per layer: down = Tr + X' + d + De, X' = X + the words' decode and zeroing [1.5, 2.5], d [0, 3];
finish = o' + we, o' [1.0, 1.9], we (the peer's tail) [0, 2].
**Calibration key:** calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais-l2b8_verify8.json + windows F, G, H
**Instrument:** bench/q4probe.sh, 5 runs an arm interleaved; bench/t003_families.py
**Baseline (window G base, 2 runs; l2b8 t003c, 5 runs):** down 0.688, finish 0.608 ms, sum 1.296; verify 9.20 ms

### Prediction
- ids hash identical (125e9c7f0b5cb360); falsified if not (a bug)
- down **0.85 ms** [0.79, 0.95]; finish **0.06 ms** [0.04, 0.16]
- down + finish **0.92 ms** [0.85, 1.10] (a list): saving 0.38 [0.20, 0.45]; verify wall -0.3 ms [-0.45, -0.15]
- Falsified if down + finish >= 1.296 (no saving): then the wait d or the flag words' traffic is the missing term

### P-015 Result  (filled after measurement, bench/runs/q4probe-t003i-{base,w}-r1..5.log + smoke, interleaved)
Code under test: l2b-opt @ 93faa2e3 (fb1d85dc + a gs::Outside annotation on the buffer, no runtime change).
| arm | down | finish | down + finish | verify wall | ids hash |
|---|---|---|---|---|---|
| base (5 runs) | 0.688 (0.687-0.688) | 0.613 (0.609-0.617) | 1.301 | 9.214 | 125e9c7f0b5cb360 x5 |
| W (5 runs + smoke) | 0.846 (0.845-0.846) | 0.531 (0.531-0.532) | 1.377 | 9.328 | 125e9c7f0b5cb360 x6 |
- Bitwise: yes.
- down 0.846 against 0.85 [0.79, 0.95]: **term HIT** (the calibrated Tr, X, De hold; the election's 18.3 us is gone).
- finish 0.531 against 0.06 [0.04, 0.16]: **MISS**; down + finish 1.377 >= 1.296: **P-015 falsified**.
- Missing term: the finish's receive. With the mail sent during the down, the finish still takes 13.3 us a layer
  (as in arms C and 1). Its own work is now an add and two roundings, so ~11 us is the mailbox take. Two candidates:
  the peer's words arrive late (peer stores flushed at the end of the down), or the take's system-scope loads of
  128 KB cost ~11 us on their own. Next arm: the W down with a finish that loads its box once, without spinning.

## P-016 — why the early mail arrives late: cache-held stores vs a busy link (W down, 8-row list)  (registered 2026-12-15T18:12Z)

**Evidence before:** window J (bench/runs/q4probe-t003j-*): the W finish takes 13.3 us a layer; loading the box once
without spinning (WN, WP) takes 2 us but reads words not yet arrived (hashes differ). The mail issued during the down
(tiles done 10-18.6 us into it, stamps) reaches the peer ~D (9.8 us) after the down ends.
**Hypotheses:** (C) the gathering work-group's peer stores sit in the card's caches until the kernel's end flush;
(L) the link moves them slowly while both downs saturate VRAM (the stores leave, the payload queues).
**Change under test:** l2b-opt @ 28002474, two bitwise arms against W (same image, interleaved, 5 runs each):
WU - the mail as uncached LSC stores (L1UC_L3UC); WF - the plain stores, then a system-scope release fence a lane.
**Model:** early_mail_needs with the finish's wait = the payload's exposure after the down. Under (C), WU's words leave
at issue: exposure = De (1.14 us, the stamps' replay at 13.4 GB/s), finish = o' + De. Under (L) nothing moves.
**Metric:** moe_finish_mail, moe_down (bench/t003_families.py); ids hash

### Prediction (registered: C, prior ~60%)
- WU: finish **0.10 ms** [0.06, 0.20]; down 0.86 [0.83, 0.92]; down + finish **0.96** [0.89, 1.12] (base 1.30)
- WF: finish 0.10 [0.06, 0.20]; down 0.85-1.20 (the fence's cost unknown: 128 a layer, one a gathering lane)
- ids hash identical in both
- Falsified if: WU's finish >= 0.45 ms. Then (C) is out, (L) stands, and no store-side change can hide the payload
  inside the down: the redesign's best is W (1.377), so it is dead.

### P-016 Result  (filled after measurement, bench/runs/q4probe-t003k-{W,WU,WF}-r1..5.log, interleaved)
| arm | down | finish | ids hash |
|---|---|---|---|
| W | 0.846 (0.846-0.847) | 0.531 (0.531-0.532) | 125e9c7f0b5cb360 x5 |
| WU (uncached LSC mail) | 0.846 (0.844-0.847) | 0.531 (0.531-0.532) | same x5 |
| WF (system-scope release a lane) | 1.029 (1.027-1.032) | 0.531 (0.531-0.532) | same x5 |
- WU's finish 0.531 >= 0.45: **falsified**; (C) cache-held stores is out. The fence costs 4.6 us a layer and moves
  nothing.
- The registered alternative (L, a busy link) is not the only one left. A third, not modelled before: the gathering
  work-group checks its 9 slot words one after another, each by a system-scope spin load, while both downs saturate
  VRAM. If each load costs ~1-2 us, every tile's gather and mail land at the down's end whatever the store's cache
  policy (WU = W fits). Calibration: _EMWS stamps the gathers (window L).

## P-017 — the peer payload's rate while both cards stream VRAM (calibration of the overlap term)  (registered 2026-12-15T18:46Z)

**Evidence before:** window L (bench/runs/q4probe-t003l-ws-*): in the W down the tiles' mail leaves steadily (half by
~12 us of a 21 us down; the gather 1.25 us after a tile's other work-groups), so at 13.4 GB/s only 0.35 us of payload
would remain at the down's end, yet the finish waits ~11.3 us (~ the whole 9.8 us payload). Inference: the payload
makes little progress while the cards' VRAM is saturated.
**Bench:** bench/p2p_contend.cpp (host runtime, GPU0 + GPU1): the exchange of p2p_exchange (64 writing work-groups, 4 B
a lane, padded flags) idle, and while a second queue on each card streams 1 GiB 40 times; send + wait device time, the
iterations that ran inside the stream only.
**Model consequence:** overlap_saving_le assumes the send runs beside the reads at the link's rate. If the rate under
load is beta_load << beta, a payload overlapped with a bandwidth-bound kernel saves at most D x beta_load / beta.

### Prediction
- 128 KB idle: ~10.5 us (13.4 GB/s in the list; the bench measured 15.1 + 5.1 at 32 writers)
- 128 KB under load: **>= 2x idle** (registered: >= 21 us; point 40 us, beta_load ~3 GB/s or less)
- Falsified if under load < 1.5x idle: the link is not the missing term, and the W finish's wait is something else

### P-017 Result  (filled after measurement)
First bench (bench/p2p_contend.cpp, runs/*_p2p-contend.log): **invalid** - no exchange iteration completed inside the
72 ms stream: the stream kernel held every EU slot, so the second queue's exchange kernels never ran beside it. It
measured kernel scheduling, not the link. Replaced by bench/p2p_fused.cpp (one kernel a card: 64 senders, the rest
streaming; runs/*_p2p-fused.log; device clock via __spirv_ReadClockKHR, ext_oneapi_clock_device is not supported):
| payload | idle (arrival ticks) | under the stream |
|---|---|---|
| 64 KB | 27,714 | 33,526 |
| 128 KB | 76,905 | 71,999 |
- Under load 0.94-1.21x idle, against the registered >= 2x: **MISS, falsified**. The link keeps its rate while the
  card streams VRAM. The W finish's ~11 us wait is not link contention.
- Open: where the wait goes. Next: stamps in the W finish (when each work-group's words have all arrived, from its
  start): uniform lateness vs a few late tiles.

## P-018 — the launch boundary's floor: dependent empty launches in one in-order list (T005 step 3)  (registered 2026-12-16T07:35Z)

**Evidence before:** the 8-row list on card 0 spends 0.804 ms between its 787 launches = **1.02 us a boundary**
(bench/runs/q4probe-t003a-base-r1..3.log, probe --launches, which signals a kernel-timestamp event on every launch).
Rig fact: launch floor 0.805 us. Unknown: how much of the 1.02 us is the list's floor, how much the events add, and
whether grid size matters.
**Bench:** bench/t005_l0.cc (Level Zero as iais uses it: regular in-order list, in-order queue; GPU0 alone): N = 1000
dependent empty launches, 1 / 32 / 128 work-groups x 16 / 256 lanes, with and without a timestamp event a launch.
**Model consequence:** Fusion.lean's ceilings use g = 1.02 us a removed boundary. If the floor without events is well
below the in-list gap, part of every boundary is not the boundary's own cost: 787 x (1.02 - floor) is a lead of its own
(find what iais adds). If the floor is ~1 us, the gap is irreducible except by removing boundaries.

### Prediction
- no events: **0.7-1.1 us a launch**, flat in work-groups up to 128 (point 0.9)
- with events: device gap 0.8-1.1 us, host per-launch at most 0.3 us above no events
- Falsified if no events < 0.6 us (a reducible part >= 0.4 us a boundary)

## P-019 — a software grid barrier's price at fused-launch sizes (T005 step 3)  (registered 2026-12-16T07:35Z)

**Evidence before:** A-012: a device fence + atomic a work-group cost 18.3 us a layer at 1024 work-groups (election,
window G). Fusion.lean: every dependent boundary on the layers' chains needs a grid barrier to keep its cores, so
grid-barrier fusion is the only way past 56 removable launches a list.
**Bench:** bench/t005_l0.cc: one launch of W work-groups x 256 lanes doing K = 2000 barriers (monotone counter, device
acq_rel add, acquire spin), W = 8, 32, 64, 128; cost = (duration(K) - duration(0)) / K.
**Model consequence:** a barrier replaces a boundary only if b(W) < g (1.02 us) at the W the fused launch needs (>= 32).

### Prediction
- **b(32) in 0.5-2.5 us** (point 1.2), rising with W; b(128) >= b(32)
- Grid-barrier fusion dead if b(32) >= 1.0 us; alive (a new lead: persistent layer kernels) if b(32) <= 0.5 us

## P-020 — A-022: in-kernel delivery when the sender then waits (T005 step 3)  (registered 2026-12-16T07:35Z)

**Evidence before:** A-006 (window M): the down's mail reaches the peer only after the down ends. Against it:
q4_moe_finish_mail sends and waits inside one kernel and completes; P-017's p2p_fused (send, system fence, flag, wait,
one kernel) completed. Fusion.lean's only core-keeping dependent merge (out_proj + tp_sum re-tiled, ceiling
<= 201 us an 8-row list) needs this.
**Bench:** bench/t005_p2p.cpp, GPU0 + GPU1 at once: 64 senders a card, S = 0 / 32 / 64 KB (an 8-row crossing is
64 KB fp32), data -> system release fence -> flag; fused (wait in the same kernel) vs split (a second kernel waits).
Time from the send's start to the last waiter's release.
**Model consequence:** fused completes and fused <= split: A-022 holds for this pattern; the merge saves about the
boundary plus tp_sum's own ramp. Fused hangs (spin cap) or fused >> split: the merge is dead, A-006 stands as written.

### Prediction
- fused completes at every S (no spin cap)
- **fused <= split - 0.5 us** at 32 and 64 KB (point: split - 1, one boundary)
- 64 KB fused: 4-12 us (13.4 GB/s gives 4.9 us of payload plus the flag round trip ~3 us)

### P-018 / P-019 / P-020 Results  (filled after measurement, window B: bench/runs/t005b-20261216T073556Z.log)
iais-serve stopped ~4 min, restored: back after 55 s, chat OK, config hash same.

**P-018, the boundary's floor: MISS (falsified as registered), and the 1.02 us is mostly the probe's own events.**
| 1000 dependent empty launches | no events (host, us a launch) | timestamp event a launch (host) | device: kernel + gap |
|---|---|---|---|
| 1 x 16 lanes | 1.090 (first config measured: warm-up) | 1.481 | 0.466 + 0.971 |
| 1 x 256 | 0.476 | 1.450 | 0.463 + 0.974 |
| 32 x 16 / 32 x 256 | 0.481 / 0.543 | 1.450 | 0.464 + 0.972 |
| 128 x 16 / 128 x 256 | 0.543 / 0.543 | 1.449 | 0.465 + 0.972 |
- Without events a boundary plus an empty kernel costs **0.48-0.54 us**, flat in grid size: below the registered
  0.7-1.1 us. With a kernel-timestamp event on every launch, the device gap is 0.97 us, which is the probe's
  1.02 us. So **the probe's `--launches` gap is its own measurement cost**. The served (unprofiled) list pays
  ~0.5 us a boundary. The plain 1-row list agrees: a 5.108 ms step over 4.796 ms of launches and 741 boundaries is
  <= 0.42 us a boundary, host included.
- Consequences:
  - every ceiling that used g = 1.02 us uses ~0.5 us;
  - T003's "gap about 1 us a launch" rig fact holds for profiled lists only;
  - a `--launches` span overstates the served 8-row list by ~0.4 ms.
- Not a reducible part in iais, as registered: the 1.02 us is not paid when serving.

**P-019, a grid barrier: MISS low.** Per barrier: W 8: 0.348 us, W 32: **0.390 us**, W 64: 0.573, W 128: 1.142 (no spin
cap hit). Registered 0.5-2.5 us at W 32. Against the served boundary (~0.5 us), not the 1.02 assumed when
registering: a barrier at 32 work-groups saves ~0.1 us over a boundary, and from 64 work-groups on it costs more. A
persistent kernel of <= 32 work-groups also gives up occupancy (one 256-lane work-group a core). **Grid-barrier fusion
is dead**: ceiling ~0.1 us x ~730 boundaries = ~0.07 ms a list (< 1%), before the occupancy loss.

**P-020, A-022: HOLDS for the wire's pattern** (data, system release fence, system-scope atomic flag, then wait).
| S | fused card0 | fused card1 | split card0 | split card1 |
|---|---|---|---|---|
| 0 | 11.56 | 3.44 | 12.81 | 13.02 |
| 32 KB | 14.06 | 6.04 | 14.17 | 12.60 |
| 64 KB | 17.08 | 9.06 | 18.12 | 12.71 |
- Every fused run completed with no spin cap hit.
- Card 0 starts ~8 us before card 1, because SYCL submits per queue from the host. Card 1 is released at
  start + 3.4 / 6.0 / 9.1 us while card 0's kernel is still running (it ends at 11.6 / 14.1 / 17.1). So card 0's flag
  and payload reached card 1 **while the sending kernel still ran**.
- fused < split on both cards at every S, as predicted. But the split numbers include SYCL host gaps between the two
  kernels (0.8-8.9 us, card 0), so the margin is not a clean boundary measure.
- Refines A-006. The down's early mail (plain stores, no later system atomic; P-016's system fence alone did not
  help) leaves at its kernel's end. Here the flag is a system-scope atomic store, and it delivers in-kernel.
  Hypothesis A-024: a thread's peer stores leave when it issues a later system-scope atomic, or at the kernel's end.

## P-021 — A-024: does a system-scope atomic after the down's mail make it leave mid-kernel? (T005, item 3)  (registered 2026-12-16T08:12Z)

**Evidence before:** P-015/P-016/window M: the W down's mail (plain stores; a system release fence did not help) is in
the peer's box only 10.6-21 us after the down ends, so the W finish waits ~11 us a layer (finish 0.531 ms an 8-row
list against 0.06 predicted). P-020: plain data + system release fence + a system-scope atomic flag reached the peer
while the sender still ran. finish_mail (plain mail, then system-scope loads) also delivers mid-kernel.
**Arms** (iais:builder-l2b12, l2b-opt f750d18f, B70_TP_MOE_EARLY_MAIL): W (as P-015), WL (each mailing work-item then
one system-scope load of its own card), WR (system release fence + that load), WT (the second word of each pair by a
system-scope atomic store). Probe, 8-row list, --launches; 2 runs each, interleaved with the plain list.
**Model consequence:** A-024 true: the finish's wait shrinks toward the payload's drain, and the early-mail ceiling
(early_mail_flush_ceiling, built on Tf >= 10.6 us) must be re-derived: up to B - (Td + small) a layer. False: A-006
stands for the down, and the line between A-006 and A-022 is the waiting itself, not the atomic.

### Prediction
- A-024 true if some arm's finish <= 0.30 ms an 8-row list (W: 0.531); false if every arm's finish >= 0.45 ms
- point: WT and WR <= 0.25 ms; WL 0.25-0.45 (a load alone may not push the stores)
- down: WL / WR within +0.03 ms of W (0.846); WT up to +0.15 (atomic stores cost, tp_mail.h: 62 vs 17 us all-atomic)
- every arm bitwise (the ids hash equals the plain list's)

## P-022 — A-023: can an independent launch run beside another on one card? (T005, item 1)  (registered 2026-12-16T08:13Z)

**Evidence before:** Hermes (research/t005/merge_feasibility.md): iais records every list in-order and has no second
compute queue. Merging kernels by group id is blocked or costly: gemm_sm's N and S are compile-time, the GRF modes and
SLM shapes differ, and attn_prep vs qsa_prep differ in work-group size, sub-group size and FP_CONTRACT. The hazard
check is clean: the independent launches write disjoint buffers. So the cheapest form is a list **without**
ZE_COMMAND_LIST_FLAG_IN_ORDER: a barrier after every launch except between independent partners. Kernels unchanged,
bitwise by construction. Unknown: what a barrier costs there, and whether the driver co-runs the two launches.
**Bench:** bench/t005_l0.cc P-022: (a) empty launches each followed by a barrier, in a non-in-order list; (b) a
192-work-group 6 MB stream (stand-in for the qkvz gemm) and a 2-work-group ALU chain (stand-in for the a‖b gemv), 200
pairs a list: in-order S;C against non-in-order C,S,barrier and S,C,barrier.
**Model consequence:** the ceiling of the side-by-side lead (<= 334 us an 8-row list) holds only if (a) is about the
in-order boundary (~0.5 us) and (b) saves about min(S, C) + a boundary.

### Prediction
- (a) launch + barrier: 0.5-1.2 us (point 0.7)
- (b) the pair co-runs: ooo saves >= 0.6 x min(S, C) against in-order, in at least one order (point C,S: ~0.9 x)
- Falsified if the ooo pair saves < 0.25 x min(S, C) in both orders (the driver serialises, or barriers eat it)

### P-021 Result  (window C, bench/runs/q4probe-t005c-*-r1/r2.log, iais:builder-l2b12)
| arm | moe_down ms | moe_finish_mail ms | verify ms | ids hash |
|---|---|---|---|---|
| plain | 0.688 / 0.685 | 0.610 / 0.613 | 9.170 / 9.165 | 125e9c7f0b5cb360 |
| W | 0.846 / 0.846 | 0.531 / 0.531 | 9.340 / 9.322 | same |
| WL (system load after) | 0.847 / 0.846 | 0.531 / 0.531 | 9.338 / 9.320 | same |
| WR (system release + load) | 1.032 / 1.031 | 0.531 / 0.531 | 9.474 / 9.478 | same |
| WT (atomic store word) | 1.143 / 1.149 | 0.533 / 0.531 | 9.498 / 9.493 | same |
- Every arm's finish is 0.531 ms against the registered <= 0.30: **A-024 falsified**. A system-scope load, a release +
  load, or an atomic store after the down's mail does not make it arrive sooner. The extra atomics only slow the down
  (+0.19, +0.30 ms). All arms are bitwise.
- So the line between A-006 (the down: the mail arrives after the kernel ends) and A-022 (P-020, finish_mail: in-kernel)
  is not the atomic. Candidate left: the sending work-group still being resident (spinning) when its data is wanted.
  Not chased. The early-mail redesign stays dead under its existing ceiling.

### P-022 Result  (window D, bench/runs/t005d-20261216T082031Z.log)
- (a) launch + barrier in a non-in-order list: **0.361 us**. In range 0.5-1.2? No, below it, and **cheaper** than the
  in-order boundary (0.48-0.54, P-018).
- (b) the stand-ins came out lopsided (the 6 MB stream is L2-resident: 2.17 us; the chain 91 / 272 us), but the
  mechanism is clear. The non-in-order pair saves 2.33 / 2.16 us (C,S / S,C) at chain 4000 and 2.61 / 2.44 at 12000,
  against min(S, C) = 2.17. So the shorter launch is hidden whole, plus about a boundary: **HOLD** (>= 0.6 x min).
  The driver co-runs independent launches in a list without the in-order flag, in either order.

## P-023 — side-by-side wide verify lists in iais (B70_SIDE_BY_SIDE=1, l2b-opt 3817e2c7, iais:builder-l2b13)  (registered 2026-12-16T08:32Z)
**Change:** the tp wide verify lists become non-in-order lists, with a barrier after every command except after:
- the qkv||z gemm (the a||b gemv beside it);
- the qkvg gemm (the idx gemv beside it);
- attn_prep (qsa_prep beside it);
- tap_mean.

Kernels are unchanged.
**Predicted from:** Fusion.lean's removable set and the P-018 / P-022 rates. The hidden launches: a||b 4.8 us x 29,
idx 7.1 x 11, qsa_prep 5.9 x 11, tap 1.85 x 5, minus contention; plus ~0.15 us a boundary cheaper over ~730
boundaries (P-022a vs P-018).
### Prediction
- ids hash identical (bitwise)
- 8-row verify (unprofiled rounds): 9.17 -> **8.75-9.05 ms** (point 8.90: -0.27 ms, -2.9%)
- Falsified if verify >= 9.12 ms

### P-023 Result  (window E, bench/runs/q4probe-t005e-*.log, iais:builder-l2b13)
| run | in-order verify / span | side-by-side verify / span |
|---|---|---|
| 1 | 9.188 / 9.025 | 9.070 / 8.478 |
| 2 | 9.192 / 9.002 | 9.063 / 8.477 |
| 3 | 9.159 / 9.041 | 9.040 / 8.470 |
- **Bitwise**: the ids hash is 125e9c7f0b5cb360 in all six runs, and all nine hashes of the rows profile match,
  including the 2-request steps.
- 8-row verify **-0.12 ms (-1.3%)**: 9.06 against the registered 8.75-9.05 (point 8.90). Just outside the range,
  well inside the falsification line (9.12). **Partial hit**: real, but about 40% of the 0.33 ms ceiling (the hidden
  launches contend with their partners).
- The profiled span drops 0.55 ms. With an event per launch, barriers in a non-in-order list cost less than the
  in-order gap. That is the profiling cost again (P-018), not served time.
- Rows profile (one request, ms): 5 rows 7.663 -> 7.578 (-1.1%), 6: 8.214 -> 8.150, 7: 8.636 -> 8.547,
  8: 9.069 -> 8.953 (-1.3%). 1-4 rows unchanged: the narrow lists are not switched.

## P-024 — served A/B: iais:1.9.1-l2b3 (l2b-rel 2e05cef8 = sched2 + side-thread polling + upstream CLI + side-by-side lists)  (registered 2026-12-16T08:40Z)
**Arms** (bench/served_ab2.sh, greedy ccload c1 / c4, 90 s; greedy_hash.py: six fixed greedy replies hashed):
P1 prod iais:1.9.1-sched2; A1 / A2 l2b3 with B70_SIDE_BY_SIDE=0 (= l2b2 + CLI); B1 / B2 l2b3 default.
### Prediction
- greedy hash equal in every arm (bitwise)
- B vs A: c1 a request **+0.5-1.2%** (verify 85% of a round, 5-row -1.1% / 8-row -1.3%); c4 +0-0.8%
- B vs P1 (prod): c1 **+1.8-3%** (l2b2's +1.4% + the above)

### P-024 Result  (bench/runs/served-l2b3/summary.txt; greedy, 90 s a window)
| arm | greedy hash | c1 total / a request | c4 total / a request |
|---|---|---|---|
| P1 prod sched2 | b34d2a81ba5749de | 397 / 484 | 605 / 165 |
| A1 l2b3, B70_SIDE_BY_SIDE=0 | same | 406 / 489 | 611 / 167 |
| B1 l2b3 | same | 410 / 494 | 610 / 167 |
| A2 l2b3, B70_SIDE_BY_SIDE=0 | same | 405 / 488 | 608 / 167 |
| B2 l2b3 | same | 403 / 494 | 611 / 167 |
- **Bitwise in every arm.**
- B vs A, c1 a request: **+1.1%** (494 vs 488.5): HIT (0.5-1.2). c4: +0.2%: HIT (0-0.8).
- B vs prod, c1 a request: **+2.1%**: HIT (1.8-3). c4 +1.1%. The c1 total is noisier (+1.5 to +3.3%).

## P-025 — side-by-side for every tp list (B70_SIDE_BY_SIDE=all, l2b-opt feb9443b, iais:builder-l2b14)  (registered 2026-12-16T09:21Z)
Adds the decode (plain), the narrow 1-4 row verify lists and the drafter's lists to the wide ones.
### Prediction
- every ids hash equal to B70_SIDE_BY_SIDE=1's
- plain step: -0.5% to -2% (5.11 ms; boundaries ~0.36 instead of ~0.5 us over ~740 launches, plus the a||b gemv hidden)
- verify at 1-4 rows: -0.5% to -2%; draft pass: -0% to -3%; 5-8 rows: unchanged (+-0.3%)
- Falsified (not worth shipping) if plain and 1-4 rows each change by less than 0.3%

### P-025 Result  (window F, bench/runs/q4probe-t005f-*.log, iais:builder-l2b14)
| | SIDE_BY_SIDE=1 | =all |
|---|---|---|
| plain step r1 / r2 (ms) | 5.213 / 5.155 | **4.980 / 4.970** (-3.6 to -4.5%) |
| verify by rows 1 / 2 / 3 / 4 | 5.060 / 6.310 / 7.584 / 8.236 | **4.924 / 6.115 / 7.442 / 7.940** (-2.7 / -3.1 / -1.9 / -3.6%) |
| rows 5-8 | 7.558 / 8.129 / 8.540 / 8.944 | 7.558 / 8.142 / 8.548 / 8.945 (unchanged) |
| draft pass | 0.868 | 0.871 (unchanged) |
| ids hashes | 125e9c7f0b5cb360; rows set 3e2699e1 | identical |
- **HIT** on plain (registered -0.5 to -2%, measured larger) and on 1-4 rows. Bitwise. The drafter's lists gain
  nothing. Shipped as the release default (l2b-rel 62d78760, iais:1.9.1-l2b4).

## P-026 — served A/B: iais:1.9.1-l2b4 (every tp list side-by-side) vs l2b3 vs prod  (registered 2026-12-16T09:33Z)
### Prediction
- greedy hash equal in every arm
- l2b4 vs l2b3, c1 a request: +0.2-0.8% (2-row rounds are 11.8% of rounds, -3.1% each); c4: +0.5-3% (multi-request
  steps and decode use the narrow lists)
- l2b4 vs prod: c1 +2.3-3.5%, c4 +1.5-4%

### P-026 Result  (bench/runs/served-l2b4/summary.txt; greedy, 90 s a window)
| arm | greedy hash | c1 total / a request | c4 total / a request |
|---|---|---|---|
| P1 prod sched2 | b34d2a81ba5749de | 401 / 484 | 605 / 166 |
| X1 l2b3 | same | 409 / 493 | 610 / 166 |
| Y1 l2b4 | same | 412 / 494 | 614 / 168 |
| X2 l2b3 | same | 410 / 493 | 613 / 168 |
| Y2 l2b4 | same | 412 / 495 | 613 / 168 |
- Bitwise in every arm.
- l2b4 vs l2b3: c1 a request +0.3% (HIT, 0.2-0.8). c4 total +0.2%, a request +0.6%: below the registered
  0.5-3% on the total (**MISS low**): the c4 load's steps are mostly wide lists already switched in l2b3.
- l2b4 vs prod: c1 a request **+2.2%** (total +2.7%), c4 total **+1.4%** (a request +1.2%). Both a hair under the
  registered low ends (2.3 / 1.5): **near hit**.

## P-027 — the latency constants of the kernel floor map (T006, A-026)  (registered 2026-12-16T10:29Z)
**Bench:** bench/t005_lat.cc + t005_lat.cl, GPU0 alone. Each kernel is one dependent chain; a step's latency is
(t(n2) - t(n1)) / (n2 - n1), from kernel timestamps, so the launch and the tail cancel. Load latency comes from a
one-lane pointer chase over a random cyclic permutation, at 16 KB - 512 MB footprints.
**Model consequence:** these are `lat` in CritPath.lean's `wdepth`. Every chain floor in the map scales with them.
### Prediction (ns a dependent step, at the 2.8 GHz clock)
- fma, add: 1.4-3 (4-8 cycles)
- rsqrt + add, exp + mul: 5-25
- shuffle_xor + add: 2-8
- 2 barriers + SLM round trip: 100-500 (at 256 lanes)
- pointer chase: 16 KB 20-80; 4 MB (L2) 100-350; 512 MB (VRAM) 350-900

### P-027 Result  (bench/runs/t006a-20261216T103320Z.log; two earlier runs fixed the bench, see below)
| constant (ns a dependent step) | predicted | measured |
|---|---|---|
| fma, unrolled x16 (the kernels' unrolled loops) | 1.4-3 | **2.94** (~8 cycles) |
| fma in a rolled loop (branch every step) | - | 17.1 (53 cycles: the loop's branch, not the fma) |
| shuffle_xor + add, unrolled | 2-8 | **7.87** |
| rsqrt + add, unrolled | 5-25 | **10.74** |
| exp + mul, rolled | 5-25 | 41.4 (rolled; unrolled not measured) |
| 2 work-group barriers + SLM round trip, wg 64 / 256 / 512 / 1024 | 100-500 | **167 / 174 / 181 / 212** (~87 a barrier at 256) |
| pointer chase 16 KB / 256 KB | 20-80 | **22.5 / 29.0** |
| pointer chase 4-64 MB (L2) | 100-350 | **85-96** (below the range) |
| pointer chase 256 MB / 1 GB (VRAM) | 350-900 | **435 / 495** |
- HIT on the ALU and barrier ranges. L2 latency is lower than registered (85-96 against >= 100), and 64 MB still
  hits, so the L2 is large.
- Bench fixes before this run. The first run chased the same 22,000 lines every repetition, so 512 MB measured L2
  (97 ns); the chase now runs 1.1 M hops at >= 64 MB. Rolled loops measured the branch, so unrolled forms were
  added. The cycle counter reads 2.8 GHz against kernel time: the clock is up even for one work-group.

## P-028 — the bf16 DPAS latency (T006, A-026)  (registered 2026-12-16T11:40Z)
**Bench:** bench/t006.cc + t006.cl, GPU0. One sub-group of 16 runs `acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc)`
(the form q4_hc.cl:992 and gemm_sm.cl:550/626 use), unrolled x16; a step = (t(n2) - t(n1)) / (n2 - n1). Also four
independent accumulators a step (the issue rate) and DPAS -> fma (the hc_down step).
**Model consequence:** `lat .dpas` for the chain floors of hc_down, the gemm_sm GEMMs, gate_up and qsa_attn (A-026 used
~6 ns, unmeasured).
### Prediction
- dependent DPAS: 4-10 ns (11-28 cycles at 2.8 GHz)
- 4 independent chains: 2-6 ns a step (more than one DPAS in flight)
- DPAS -> fma: the DPAS latency + 2-4 ns

## P-029 — does a crossing kernel make the next kernel's reads miss L2? (T006, the combine's in-list excess)  (registered 2026-12-16T11:40Z)
**Why:** in the 8-row verify list hc_combine_norm takes 4.3-4.8 us right after a card-to-card kernel (finish_mail,
tp_sum) and 2.7-3.1 us after other kernels; iais's standalone bench gives ~1.8 us. Hypothesis: a kernel whose
arguments include another card's memory makes the driver either mark its accesses uncached or flush/invalidate L2
after it, so the next kernel reads fresh data from VRAM (~450 ns) instead of L2 (~90 ns).
**Bench:** bench/t006.cc, cards 0+1, one context, regular in-order list as iais. A writer kernel (32 x 256 lanes)
copies a 256 KB pointer-chase permutation into x; then one lane chases x, each of 4096 lines once; the chase's
kernel time / 4096 = ns a hop. Cases: A writer(local side arg); B writer with a peer-card pointer argument, untouched;
C writer storing one word to the peer card; D writer with a system-scope fence + atomic on local memory; E writer
storing one word to host memory; F writer(local) then a one-lane kernel storing to the peer, then the chase; G as F
with a local store; H chase after a chase (read-only, warm); I writer, 256 MB evict, chase (the VRAM baseline).
### Prediction
- A, G, H: L2 latency, 80-130 ns a hop. I: 400-550 ns a hop.
- B or C (or both): >= 250 ns a hop (the hypothesis). F: same as C if the driver flushes after a peer kernel.
- If none of B, C, D, E, F is >= 250 ns a hop, the hypothesis is FALSIFIED and the excess comes from elsewhere
  (clock, the peer's incoming writes, or the combine's own data path).

## P-030 — resident work-groups of the verify list's kernels (T006, A-027 / rounds_ge)  (registered 2026-12-16T11:40Z)
**Bench:** bench/t006_occ.cc on iais:1.9.1-l2b4's own kernel binaries: zeKernelSuggestMaxCooperativeGroupCount at the
launch's group size; rounds = ceil(grid / resident).
### Prediction
- hc_down N272 (512 lanes, 34 groups): 32 resident -> 2 rounds (34 > 32); N256 (32 groups): 1 round.
- hc_up_mix (512 lanes, 128 groups): 32-64 resident -> 2-4 rounds.
- qsa_attn (256 GRF, 256 lanes, 256 groups): 64 resident -> 4 rounds.
- moe gate_up (256 lanes, 576 groups): 64-128 resident -> 5-9 rounds.

## P-031 — the combine's after-crossing excess, reproduced or not, with two real cards (T006)  (registered 2026-12-16T12:05Z)
**Why:** P-029 ruled out an L2 flush or uncached marking caused by peer arguments. Remaining candidates: the spin
itself (16K lanes of system-scope polling), the peer's words landing, or the peer card's traffic into this card.
**Bench:** bench/t006x.cc, cards 0+1, one context, one in-order queue and list a card. Card 0: a first kernel of
64 x 256 lanes (finish_mail's grid) that writes y, then mini_combine (32 x 256, the combine's shape: 8 bf16 a lane,
a sum of squares, a work-group sum, rsqrt) reading y; its kernel time is the measure. Cases: A no crossing; B the
real handshake (each lane stores to the peer's box, spins on its own; card 1 runs the same at the same time);
C wait only, the peer's words already landed; D send only; E no crossing while card 1 pushes 32 MB into card 0.
### Prediction
- A: 1.5-2.5 us (iais's standalone combine bench: ~1.8 us).
- If the iais effect is the crossing's, B is >= A + 1.0 us. My lean: B and E slow, C and D not (incoming traffic,
  not the spin).
- If B < A + 0.5 us, the microbench does not reproduce iais's excess: the cause lies in iais's own buffers or
  ordering, and the next step is an in-situ probe.

### P-028 Result  (bench/runs/t006c-20261216T132754Z.log)
| ns a step | predicted | measured |
|---|---|---|
| dependent bf16 DPAS k16 | 4-10 | **10.67** (~30 cycles) |
| 4 independent chains (4 DPAS a step) | 2-6 a DPAS | 60.9 a step = 15.2 a DPAS |
| DPAS -> fma | DPAS + 2-4 | 19.2 |
- MISS by a little on the dependent DPAS (10.67 against 4-10). CritKernels.lean uses 10.67.
- The independent-chain figure is slower per DPAS than the dependent chain. That suggests a back-to-back accumulator
  forwarding path for dependent DPAS, or the compiler serialised the four chains. It is unexplained and not used.

### P-029 Result  (same log)
All the cases A-H measure 84.5-86.3 ns a hop, which is the L2 latency. The VRAM baseline I measures 138 ns a hop
(after the evict, the 256 KB lands in few DRAM pages). **FALSIFIED.** A peer pointer argument, a peer store, a
system-scope fence and atomic, a host store, or a peer-touching kernel in between: none of them makes the next
kernel's reads miss L2. The combine's in-list excess is not a cache flush.

### P-030 Result  (same log)
| kernel | predicted | resident | rounds |
|---|---|---|---|
| hc_down N272 (34 groups) | 32 -> 2 rounds | **64** | **1** (MISS: no second round) |
| hc_up_mix (128) | 32-64 -> 2-4 | 64 | 2 (HIT) |
| qsa_attn (256) | 64 -> 4 | 64 | 4 (HIT) |
| moe gate_up (576) | 64-128 -> 5-9 | 128 | 5 (HIT) |
Also: gemm_sm N6144 runs 64 resident, 3 rounds. N4608 S2 runs 128 resident, 3 rounds. lm_head i8w runs 512, 4 rounds.
moe_down (144 lanes) runs 224, 5 rounds. qsa cand/select (1024 lanes) run 32, 4 rounds. gdn_step runs 64, 1 round.
combine runs 128, 1 round. finish_mail (64 groups) runs 256, 1 round. 64 resident at 256 lanes means 2 a core
(the 256-GRF build).

### P-031 Result  (bench/runs/t006d-20261216T133233Z.log)
| case | pass 0 | pass 1 |
|---|---|---|
| A no crossing | 2.50 | 1.14 |
| B send + wait, both cards (real handshake) | 2.50 | 1.14 |
| C wait only, words already landed | 2.50 | 1.14 |
| D send only | 2.50 | 1.14 |
| E card 1 pushes 32 MB into card 0 | 1.14 (max 2.29) | 1.14 |
- **Not reproduced.** B equals A in both passes, so a crossing does not slow the next kernel by itself. The cause of
  iais's excess lies in iais's own list: its buffers, its ordering, or its card state. Next is an in-situ probe: an
  empty kernel inserted before the combine.
- **New:** the same kernel takes 2.2x longer in the first pass (2.50 against 1.14 us) in every case. It switched
  during E's 32 MB push. A short kernel's time depends on card state (clock or power) as much as on its code.

## P-032 — the combine's in-list excess, in iais itself: boundary or cold inputs? (T006)  (registered 2026-12-16T14:40Z)
**Why:** the 8-row probe log (q4probe-t005f-all-r2) shows the "after a crossing" pattern was a confound. Every normed
combine follows a crossing kernel, and the fast ones are other variants. After the same finish_mail, `_Y_NN` (no
norm) takes 2.96 us and `_Y` takes 4.74 us. `_S1` after tp_sum takes 4.36 us. iais's standalone `_Y` takes ~1.8 us of
kernel time. P-029 and P-031 ruled out a cache flush and the crossing itself.
**Arms** (iais:builder-t006a = l2b-rel + B70_T006_PAD, branch l2b-t006 7d260d6a; probe tp, 8-row list `--launches`,
2 runs each, interleaved): off; `1` = an empty launch (t006_touch, on 0) before each wide combine; `2` = that launch
reads the combine's H, its source and its norm weights first (on 1). Both arms write nothing, so the result is bitwise.
### Prediction
- off: combine `_Y` median 4.5-5.0 us, `_S1` 4.2-4.6.
- arm 1: the combine stays within 0.4 us of off. The excess is not a boundary or card-state effect after the
  crossing.
- arm 2: `_Y` and `_S1` drop by >= 0.8 us. The excess is cold inputs (the norm weights and H come from VRAM).
- Ids hash identical in all arms.

### P-032 Result  (bench/runs/q4probe-t006e-{off,1,2}-r{1,2}.log, iais:builder-t006b; bench/t006_combine.py)
| arm | combine `_Y` (d0 / d1) | `_S1` (d0 / d1) | the extra launch | verify ms |
|---|---|---|---|---|
| off | 4.69-4.73 / 4.61-4.65 | 4.37-4.38 / 4.44-4.46 | - | 9.076 / 9.088 |
| 1 empty launch | 4.78-4.80 / 4.63-4.69 | 4.27-4.42 / 4.34-4.38 | 0.64-0.69 us | 9.161 / 9.168 |
| 2 read the inputs first | **3.45-3.48 / 3.48-3.52** | **3.40-3.49 / 3.37** | 1.63-1.64 us | 9.167 / 9.173 |
- **HIT.** The empty launch changes nothing. Reading the combine's inputs first cuts it by 1.0-1.25 us, although this
  arm read only a quarter of the norm weights (8 KB of 32 KB). The in-list excess is cold inputs (H and the norm
  weights come from VRAM), not the crossing and not a boundary effect. Ids hash 125e9c7f0b5cb360 in all six runs.
- As serial launches, both arms cost more than they save (+0.08 ms a list). The fix must hide the read.
- First attempt (window t006e, iais:builder-t006a): the pad arms failed iais's launch-count check (869 launches
  against 787). The fixed build counts them.

## P-033 — the combine's input read beside the crossing (T006, workstream 5, dev item 1)  (registered 2026-12-16T16:10Z)
**Change** (iais branch l2b-t006, B70_T006_PAD=3, iais:builder-t006c): the wide lists hold finish_mail and tp_sum
back to the next combine, as the HC tail does at 16 rows. The combine then launches t006_touch beside the crossing,
in the side-by-side list with no barrier between them. t006_touch reads all of H (128 KB) and the norm weights
(32 KB) into nothing. The crossing's lanes spin on the peer meanwhile. Kernels unchanged; t006_touch writes nothing.
### Prediction
- The combine drops to 3.3-3.7 us (from ~4.4-4.7).
- finish_mail and tp_sum grow by <= 0.3 us a launch.
- The 8-row verify (probe) falls by 0.05-0.10 ms (0.5-1.1%).
- Ids hash 125e9c7f0b5cb360.

## P-034 — the next HC block's weights read beside the crossing (T006, workstream 5, dev item 2)  (registered 2026-12-16T16:30Z)
**Why:** each crossing (finish_mail ~15 us a launch, tp_sum ~4.3 us, mostly waiting on the peer) is followed by
exactly one HC triple: combine, hc_down, up_mix. hc_down and up_mix are byte-bound on cold weights (55% / 46% of
VRAM bandwidth, chain floors proved far below: CritKernels.lean). The P-027 chase shows L2 latency up to 64 MB.
**Change** (l2b-t006 b0668516, iais:builder-t006d): B70_T006_PAD=4 makes the read beside each held-back crossing
cover the whole next HC block (down||inject weights, up weights, norm: ~4.4 MB a block) plus H, on 128 work-groups.
B70_T006_PAD=5 does this beside finish_mail only, keeping mode 3's H + norm read beside tp_sum. Kernels unchanged;
writes nothing.
### Prediction
- Mode 5: hc_down a launch after finish_mail drops by >= 1.5 us and up_mix by >= 1.5 us. finish_mail grows by
  <= 1 us. The 8-row verify falls by >= 0.1 ms against mode 3.
- Mode 4: beside tp_sum the 4.4 MB read outlasts the 4.3 us crossing, so the tp_sum slot grows by 3-8 us. Mode 4
  ends no better than mode 5.
- Ids hash 125e9c7f0b5cb360.

### P-033 Result  (bench/runs/q4probe-t006f-{3,off}-r{1,2,3}.log, iais:builder-t006c; bench/t006_after.py)
| | off | mode 3 |
|---|---|---|
| verify ms (r1 / r2 / r3) | 9.100 / 9.076 / 9.032 | **9.000 / 9.019 / 9.009** |
| combine after finish_mail (d0 / d1, r1) | 4.74 / 4.62 | 3.41 / 3.48 |
| combine after tp_sum | 4.36 / 4.34 | 3.31 / 3.35 |
| finish_mail | 15.02 / 15.22 | 15.50 / 15.76 |
| tp_sum | 3.83 / 4.06 | 3.75 / 3.99 |
| the read beside tp_sum / beside finish_mail | - | 2.44 / 13.8 us (overlapped) |
- **HIT** on the combine (3.3-3.5 us) and on the list: median verify 9.076 -> 9.009 ms, -0.067 ms (-0.74%).
  tp_sum is unchanged. finish_mail grew by 0.5 us, slightly above the <= 0.3 registered. Ids hash
  125e9c7f0b5cb360 in all six runs.
- hc_down and up_mix are unchanged (they read their own cold weights), which is what P-034 goes after.

### P-034 Result  (bench/runs/q4probe-t006g-{5,4,3}-r{1,2}.log, iais:builder-t006d)
| | mode 3 | mode 5 (block beside finish_mail) | mode 4 (block beside both) |
|---|---|---|---|
| verify ms r1 / r2 | 8.999 / 9.043 | 8.995 / 9.057 | 9.245 / 9.254 |
| up_mix after finish_mail (d0 / d1, r1) | 8.23 / 8.40 (t006f) | **5.86 / 5.77** | 5.70 / 5.91 |
| up_mix after tp_sum | 8.16 / 8.01 | 8.35 / 8.11 | **5.50 / 5.45** |
| hc_down (either) | 7.33 | 7.33-7.38 | 7.33-7.50 |
| finish_mail | 15.5 / 15.8 | 16.5 / 17.0 | 16.9 / 17.0 |
| tp_sum | 3.75 / 3.99 | 3.89 / 4.44 | 11.3 / 11.3 |
- **Half HIT.** up_mix with warm weights drops 2.4 us. Its 46%-of-bandwidth gap is cold VRAM weights.
- **hc_down does not move with warm weights (7.33 us).** Its gap is inside the kernel, not bytes. The byte floor is
  the wrong bound for it.
- The 4.4 MB read costs finish_mail +1.2 us (contention), so mode 5 nets ~0 against mode 3. Beside tp_sum it
  outlasts the crossing (11.3 us): mode 4 loses 0.25 ms, as registered.

## P-035 — only the up-mix weights beside finish_mail (T006, dev item 2b)  (registered 2026-12-16T17:25Z)
**Change** (l2b-t006 dcd692cb, iais:builder-t006e, B70_T006_PAD=6): beside finish_mail, read the up weights and the
norm (~2.2 MB, the block from o.up) plus H on 64 work-groups; beside tp_sum, mode 3's H + norm read.
### Prediction
- up_mix after finish_mail 5.6-6.2 us (-2 us).
- finish_mail grows by <= 0.6 us against mode 3.
- verify below mode 3 by 0.04-0.09 ms (~0.5-1%). Ids hash unchanged.

### P-035 Result  (bench/runs/q4probe-t006h-{6,3,off}-r{1,2,3}.log, iais:builder-t006e)
| | off | mode 3 | mode 6 |
|---|---|---|---|
| verify ms (r1 / r2 / r3) | 9.116 / 9.107 / 9.068 | 8.978 / 8.980 / 9.052 | 8.919 / 8.984 / 8.971 |
| device span d0 (profiled) | 8.465 / 8.464 / 8.457 | 8.398 / 8.393 / 8.396 | **8.316 / 8.326 / 8.324** |
| device span d1 | 8.482 / 8.486 / 8.490 | 8.420 / 8.453 / 8.414 | **8.349 / 8.343 / 8.354** |
| up_mix after finish_mail (r2) | - | 8.25 / 8.33 | **5.72 / 5.87** |
| finish_mail | - | 15.35 / 15.61 | 15.57 / 16.05 |
- **HIT** on up_mix (5.7-5.9 us) and on finish_mail (+0.2-0.45 us). The device span falls 0.075 ms against mode 3
  and 0.14 ms against off (-1.7%). The verify wall median falls only 0.009 ms against mode 3 (8.971 / 8.980), below
  the 0.04-0.09 registered; it is noisier than the device span (host submit and the two cards' skew). Ids hash
  125e9c7f0b5cb360 in all nine runs.
- Mode 6 is the release candidate. The gate is a served A/B with greedy hashes.

## P-036 — served A/B: B70_T006_PAD=6 against prod l2b4 (T006, the gate for dev items 1 + 2b)  (registered 2026-12-16T18:10Z)
**Arms** (bench/served_ab2.sh, LOADER=ccload_greedy.py, interleaved P1 T1 P2 T2): P = iais:1.9.1-l2b4 (prod);
T = iais:1.9.1-t006 (l2b-t006 dcd692cb = l2b-rel + the t006 arms) with B70_T006_PAD=6. Prod's flags.
### Prediction
- Greedy hashes identical between P and T (bitwise).
- T's c1 decode tok/s +0.5 to +1.5% over P. Verify is ~70% of a c1 step; -1.7% device span on it, diluted by draft,
  host time and the other list kinds.
- c4 within -0.5 .. +1.5%.

## P-037 — what bounds hc_down_i8 at 8 rows (T006, dev item 3 scouting)  (registered 2026-12-16T18:20Z)
**Bench:** bench/t006_ktime.cc, iais l2b4's binaries standalone on GPU0, 96 launches a list with zero data, weights
cold (48 copies) or warm (1 copy). Forms: A_R4 (the list's), R4, R2, R1, one work-group for all 8 rows, A_R4_SC (the
scalar chain), and noop for the floor.
### Prediction
- A_R4: 6-7.5 us cold, and warm within 10% of cold (P-034 in-list: no change warm).
- If warm is not faster, the down is bound by its own path (sub-group issue, the 5-barrier tree, dispatch of 34
  work-groups of 512 lanes), not by memory. The R-forms then move it more than warmth does.

### P-036 Result  (bench/runs/served-t006i/summary.txt; a first attempt failed: the t006 image was built from the
`tarball` stage, which has no entrypoint, so T1 never started and iais-serve was down ~30 min; rebuilt with `--target runtime`)
| arm | greedy hash | c1 a request | c4 total |
|---|---|---|---|
| P1 / P2 (l2b4) | b34d2a81ba5749de | 491 / 493 | 611 / 613 |
| T1 / T2 (t006, PAD=6) | b34d2a81ba5749de | 498 / 500 | 611 / 615 |
- **HIT.** Greedy outputs are identical. c1 is +1.4% a request (registered +0.5 to +1.5) and c4 +0.2% (within
  -0.5..+1.5). The server logs have zero error lines.

### P-037 Result  (bench/runs/t006j-20261216T164229Z.log; first run t006j-20261216T164033Z discarded: no clock warm-up,
times fell in run order as P-031's did; t006_ktime now runs each list ~300 ms before timing)
| form, 8 rows, standalone (zero data) | cold (48 copies) | warm (1) |
|---|---|---|
| A_R4 (the list's) | 6.24 us | 6.14-6.24 |
| R4 | 5.62 | 5.41 |
| R2 | 8.22 | 8.11 |
| R1 | 13.00 | 12.58-12.79 |
| A_R4_SC (scalar chain) | 10.30 | 10.09-10.19 |
| one work-group, all 8 rows | **4.99** | **4.78** |
| noop | - | 0.42 |
- **HIT.** Warm is within 0.2 us of cold, so hc_down is not memory-bound.
- New: on the DPAS, one work-group for all 8 rows beats the list's four-row split by 0.6 us (4.99 against 5.62
  without _A). The split was measured when the down summed on the scalar chain (qwen4exp_kernels.h). _A costs 0.6 us
  on top.
- Caveat: iais's own --bench-hc-rows (t006b, real data, older harness) ranked one-group 7.23-7.35 against R4 6.46,
  so the in-list A/B decides.

## P-038 — the 8-row hc down in one work-group (T006, dev item 3)  (registered 2026-12-16T19:20Z)
**Change** (l2b-t006 34a2e514, B70_T006_DOWN1=1): at 8 rows q4_hc_down_i8_M8_N{272,256}_KS32_A (grid (17, 1),
DN_MR = 8) in place of _A_R4 (grid (17, 2)). Every row's chain and tree are the same, so the build is bitwise.
**Arms** (probe, 3 runs each, interleaved): mode 6 (the new default) with and without DOWN1.
### Prediction
- hc_down 7.2-7.4 -> 6.3-6.9 us in-list. Device span -0.03 to -0.08 ms. Ids hash unchanged.
- If iais's own bench ranking holds in the list instead, DOWN1 is slower (>= +0.5 us a launch). Then this is a
  dead end, logged.

### P-038 Result  (bench/runs/q4probe-t006k-{d1,base}-r{1,2,3}.log, iais:builder-t006f)
| | base (mode 6) | DOWN1 |
|---|---|---|
| device span d0 / d1 (r1, r2, r3) | 8.332/8.352, 8.331/8.349, 8.329/8.351 | 8.383/8.399, 8.368/8.392, 8.367/8.391 |
| verify ms | 8.929 / 8.972 / 8.965 | 8.970 / 8.998 / 9.012 |
| hc_down after finish_mail / after tp_sum (r2, d0) | 7.21 / 7.37 | 7.89 / 7.81 |
- **MISS: a dead end.** In the list the one-group down is 0.45-0.7 us slower and the span is +0.04 ms. iais's own
  bench ranking (real data) holds. The standalone zero-data timer (P-037) misranked the forms; its cold/warm
  comparison stands, its form ranking does not. Ids hash 125e9c7f0b5cb360 in all six runs. Mode 6 reproduces: span
  8.33/8.35 (P-035 8.32/8.35).
