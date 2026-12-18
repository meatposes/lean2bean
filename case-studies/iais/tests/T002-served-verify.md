# T002 — Optimise iais on the served shape (tp verify lists, int8 KV, DFlash), GPU0+GPU1

Status 2026-12-15 12:00Z: **one shippable win, staged, not deployed.** Image `iais:1.9.1-l2b2` (branch l2b-opt @ 0c58cffd) = deployed sched2 + the side thread polling 20 ms between tasks; served greedy c1 +1.4% a request (+1.6% total), c4 +0.7%, bitwise. Branch `l2b-opt` in `<iais-src>`, on 29e991cf (= deployed `iais:1.9.1-sched2`). Every change is opt-in by env, so one image A/Bs it and the default behaviour is the deployed one.

## Why not plain decode (T001)
T001 measured one-row plain decode with the bf16 KV cache. The server runs DFlash 2: each round is a draft pass plus an 8-row verify list (one request) or 16-row lists (2-8 requests), on the int8 KV cache. The kernel forms and the ranking differ, so T002 measures the verify lists directly.

## Instrument
- `bench/q4probe.sh TAG IMG [args]` runs iais's own `tools/probe/qwen4_dflash_rounds` (tp, int8 KV, q4exp_4k prompt, depth 4096) from a builder image on GPU0+GPU1, iais-serve stopped for the run and restarted after (config hash compared, a chat request checked; retried, since the first request after a tp start can fail with an all-reduce timeout - known, launcher warms up).
  - Default (c1): plain step, 32 DFlash rounds at K 7 (draft / verify medians, ids hash), the 8-row list profiled per launch (8 replays).
  - `rows`: several requests' rounds; the 16-row lists profiled.
  - `B70_PROBE_PLE=ram` always (prod serves the n-gram table from RAM; from the drive the probe shows a 242 us gap before q4_ple_gather and ~2.5 ms of gaps in 16-row lists that prod does not have).
  - `PROBE_ENV`, `CPUSET`, `QOS_US`: arm settings.
- `bench/served_ab.sh TAG "ARMS"`: served A/B on a test container (prod flags minus the disk tier, port 18094), `bench/ccload.py` c1 and c4.
- New in the branch for measurement: `B70_PROBE_GAPS=1` (device time before each launch), `B70_TP_SUBMIT_TRACE=1` (the two cards' execute timings).

## Baseline (int8 KV, depth 4096, per card)
| list | span | biggest parts |
|---|---|---|
| plain (1 row) | 5.24-5.29 ms a step (wall) | gemv 0.95, MoE gate_up 0.52, HC 1.18, lm_head 0.43 |
| 8-row verify (c1, K 7) | 9.15 ms device, 9.31-9.35 ms wall | MoE 3.1 (gate_up 1.47), dense 2.1, HC 1.6, attention+GDN 1.2, gaps 0.8 |
| 16-row verify (4 x K3) | 14.7 ms device | MoE 7.2 (gate_up 3.6, down 1.7, finish 1.36), dense 2.5, HC 1.7 |

Launch gaps are ~1 us each (787 launches, 0.8 ms) - not a lever once the probe reads the n-gram table from RAM.

## What was tried (ledger P-002..P-008, dead ends in DEAD_ENDS.md)
| idea | result |
|---|---|
| bf16-pair MoE mail (half the crossing's words) | 8-row finish 0.601 -> 0.540 ms (-1.2% of the list), 16-row unchanged; not bitwise. Not shipped. |
| one polling lane a sub-group (P-002) | slower (+6% / +12%). MISS. |
| side thread spins 2 ms (P-003) | no gain - the window was shorter than a step. MISS. |
| driver direct submission (P-004) | worse (card 1 later). MISS. |
| PM QoS 20 us, no C6 (P-005) | plain -1.8%, verify -1.7%. HIT, but system-wide. |
| NUMA node 0 pinning | no gain. |
| fence polling (P-006) | nothing. MISS. |
| **side thread spins 20 ms (P-007)** | **plain -3.1%, c1 verify -1.5%, bitwise. HIT.** |

## The finding behind the win
Under tp the engine submits card 1's list on a side thread while the main thread submits card 0's (`Qwen4ExpTpEngine::execute_pair`). The side thread sleeps on a futex between steps. On the rig (2 x Xeon Gold 6142, schedutil, C6 at 133 us exit latency) its wake took 52-72 us, so card 1 finished its execute 130-170 us after card 0, and card 0 spun that long at the first crossing of every list (card 0's L0 tp_sum: 146-218 us; every other layer ~4 us). Keeping the side thread polling for 20 ms after each task (it never sleeps while steps run) removes the lag: wake 2 us, lag 0-14 us. Cost: one host core busy while the server generates, idle 20 ms after the last step.

## Served validation (P-008 sampled: unresolved; P-009 greedy: HIT)
| arm (image iais:1.9.1-l2b2) | c1 total | c1 a request | c4 total |
|---|---|---|---|
| A1 B70_SIDE_SPIN_US=0 (deployed behaviour) | 401.2 | 482.2 | 604.7 |
| B1 default (20 ms poll) | 408.7 | 489.4 | 611.3 |
| A2 | 402.7 | 483.0 | 604.9 |
| B2 | 407.7 | 488.9 | 606.5 |

Same requests, same token counts in both arms. Server log verify by rows (8 rows): 8.86 / 9.16 ms A, 8.77 / 9.03 B.
Sampled windows (P-008) spread 2-3% run to run and could not resolve it; use bench/ccload_greedy.py for served A/Bs.

## Deploy (the user decides)
- `cd <iais-deploy> && IMG=iais:1.9.1-l2b2 ./iais-up.sh` (rollback: `./iais-up.sh`, the default image iais:1.9.1-sched2)
- Turn the polling off without a rebuild: add `-e B70_SIDE_SPIN_US=0` to the container.
- Cost: one host core polling while the server generates; it sleeps 20 ms after the last step.
- Diffs: <iais-deploy>/l2b-side-spin.diff (the shipped change), <iais-deploy>/l2b-opt.diff (the branch: also the
  default-off experiment switches B70_TP_MAIL_BF16, B70_TP_MAIL_SGPOLL, B70_FENCE_SPIN, B70_TP_SUBMIT_TRACE, B70_PROBE_GAPS).

## Depth check (32K prompt, 8-row list)
9.40 ms device (4K: 9.01). q4_qsa_select_cand 0.104 -> 0.441 ms (44 us a QSA layer at 32K); iais already splits the
select in two launches past 2 x 16 x 513 blocks for several rows (its own note: 8 rows at 32k, 0.44 ms either way).
Not a new lever at 32K; check 128K+ if long sessions matter.

## Not tried / open
- 2-4 row verify lists in the wide (gemm_sm) form: the narrow ones cost 7.1 / 7.7 / 8.3 ms against 7.6 for 5 rows, so
  the server's stop rarely picks 3-4; a wide form at 2-4 rows would price them ~6.1-7.1. Multi-hour (kernels per M,
  capture, bitwise contract), small served share.
- MoE crossing (finish_mail 15 us at 8 rows, 34 at 16) is neither payload nor polling; a no-wait diagnostic would show
  whether it is arrival latency.

## MoE crossing decomposed (diagnostic, 2026-12-15 ~12:05Z, image iais:builder-l2b7 @ 2cc00e40)
B70_TP_MAIL_NOWAIT=1 builds the 8-row finish without the peer wait (wrong sums, timing only): finish_mail 0.593 ->
0.469 ms a card (40 layers). The wait is ~3 us a layer; ~12 us a layer is the kernel's own work (the 9 partials summed,
two 4-byte peer stores a column, the roundings). The bf16 pair (half the stores) saved ~1.5 us of it. A redesign of
the crossing protocol cannot win much; the stores and reads inside the finish can. Evidence: bench/runs/q4probe-w11-*.
