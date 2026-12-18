# T003 — The 8-row verify list, modelled in Lean, calibrated, ranked (the skill run T002 skipped)

Status 2026-12-15: **model built and verified (11 theorems); calibration written; families ranked; P-010 and P-011
measured (both MISS, both informative).** T002 found the side-thread win without a model. T003 runs the skill's procedure on the served component.

## Component (step 2)
The 8-row DFlash verify list (one request, K 7) on each card of the tp pair (GPU0 1d:00.0 + GPU1 21:00.0), int8 KV,
depth 4096 (q4exp_4k), image iais:builder-l2b8 (l2b-opt @ a644dbf9: deployed sched2 + side-thread poll + probe switches).
A c1 round: draft 0.916 + verify 9.174 + commit 0.001 ms, 2.34 ids a round. The list: 9.03 ms on the device a card,
8.23 ms of 787 launches and 0.79 ms of gaps between them.

## Model (step 5): `Lean/Lean2Bean/Iais/VerifyList.lean`
Boundary: a form of a family that reads `b` bytes in `n` launches takes at least `max (n l) (b / B)`. Compute and the
serial paths a bitwise contract imposes are ignored. They only raise the true floor, so every ceiling stays a
ceiling.

| theorem | says |
|---|---|
| `floor_mono` | the floor only rises with more launches or bytes |
| `saving_le_headroom`, `saving_le` | a rewrite of a family saves at most its time minus its floor |
| `span_ge` | rewriting any set of families cannot take the list below the span minus their summed headroom |
| `fusion_saving_le` | fusing launches saves at most the time plus the removed gaps minus the merged floor |
| `union_card_bounds` | an M-row list's distinct experts a layer lie in [k, min(M k, E)] = [8, 64], whatever the routing |
| `moeBytes_mono` | the MoE's bytes rise with the union |
| `split_no_gain` | splitting a replicated family across the cards cannot lower its floor when a crossing costs at least b / (2 B n) |
| `overlap_saving_le` | a serial read R + send P, overlapped, saves at most min(R, P) |
| `payload_cut` | with a serial send, cutting the payload p to p' saves exactly (p - p') / beta |
| `served_gain`, `served_gain_le` | a saving s in the list raises the c1 rate by exactly s / (D - s); a ceiling S caps the gain at S / (D - S) |

Step 6: `lake build Lean2Bean` exits 0; `#print axioms` on all eleven shows only propext, Classical.choice, Quot.sound.

## Calibration (step 4): `calibration/b70x2-gpu0-gpu1-tp2_cr26.40.40196_iais-l2b8_verify8.json`
- B 591 GB/s, l 0.805 us (carried); gaps 1.01 us a launch
- MoE union: **31.87 distinct experts a layer** (15-57; B70_PROBE_UNION=1, 1280 layer samples) - inside [8, 64]
- Peer exchange (bench/p2p_exchange.cpp, both cards sending, iais-style chunk flags): **11.2 GB/s a direction**,
  9.4 at 64 KB; send launch 2.6 us at S = 0. 4 B and 16 B a lane are equal: bytes-bound, not transaction-bound.

## Ranking (step 7): bench/t003_families.py | bench/t003_predict.py (4 logs, spread <= 0.003 ms a family)
| family | n | T ms | MB | floor | headroom | c1 ceiling |
|---|---|---|---|---|---|---|
| qsa_attention | 70 | 0.748 | - | 0.056 | 0.692 | 7.4% |
| moe_finish_mail | 40 | 0.606 | - | 0.032 | 0.574 | 6.0% |
| linear_out_tp_send | 40 | 0.526 | 89.1 | 0.151 | 0.375 | 3.9% |
| hc_up_mix | 81 | 0.670 | 180.5 | 0.305 | 0.365 | 3.8% |
| hc_combine_norm | 82 | 0.350 | 2.7 | 0.066 | 0.284 | 2.9% |
| gdn_step | 30 | 0.385 | 62.9 | 0.106 | 0.279 | 2.8% |
| hc_down | 81 | 0.591 | 191.8 | 0.324 | 0.267 | 2.7% |
| moe_route_plan | 80 | 0.324 | - | 0.064 | 0.260 | 2.6% |
| moe_gate_up | 40 | 1.473 | 732.4 | 1.239 | 0.234 | 2.4% |
| linear_gdn_qkvz | 30 | 0.493 | 200.5 | 0.339 | 0.154 | 1.6% |
| tp_sum_crossing | 40 | 0.169 | - | 0.032 | 0.137 | 1.4% |
| router_bf16 | 40 | 0.200 | 44.6 | 0.075 | 0.125 | 1.3% |
| gdn_ab_bf16 | 30 | 0.144 | 15.7 | 0.027 | 0.117 | 1.2% |
| small_other | 41 | 0.132 | - | 0.033 | 0.099 | 1.0% |
| moe_down | 40 | 0.688 | 366.2 | 0.620 | 0.068 | 0.7% |
| linear_qsa_qkvg | 10 | 0.124 | 50.1 | 0.085 | 0.039 | 0.4% |
| qsa_idx_bf16 | 10 | 0.073 | 26.2 | 0.044 | 0.029 | 0.3% |
| ple_kv_bf16 | 1 | 0.089 | 41.9 | 0.071 | 0.018 | 0.2% |
| lm_head_i8 | 1 | 0.447 | 254.8 | 0.431 | 0.016 | 0.2% |

All families together: floor 4.10 ms, headroom 4.13 ms. The c1 ceiling if every family hit its floor at once is
69%. That never happens; the table ranks where a lever can exist at all.

What the table rules out (proved ceiling under 0.5% c1, below the greedy served noise of 0.2-0.4% x 2):
lm_head, the PLE, the QSA indexer and qkvg projections, the MoE down. Weight streaming is near the roof everywhere
it dominates: MoE gate||up 497 GB/s (84%), down 532 (90%), lm_head 570 (97%), qkvz 407. **No byte-side lever is
left above 2.4%.** The headroom sits in latency-bound families (QSA attention, the MoE finish, the HC chain,
combine_norm, gdn_step, route + plan) and in the crossings.

Ruled out by the author's own measurements (kernel header comments, read before any work):
- the HC tail fused into the finish / tp_sum at 8 rows: 19.63 -> 20.01 us a block tp (slower); bound at 16 rows only
- the HC up-mix's 8 rows: "bound neither by its bytes nor by the SiLUs but by each work-group's serial path"
- QSA attention: the per-wave form, more slices (one row) and the DPAS dots measured; the DPAS form is bound

Ruled out by `split_no_gain`: splitting HC across the cards (b = 374.8 MB) needs two crossings at each of the 81
points. The down's partial sums cross once, and the up's half of the streams crosses back, because every next
combine reads all four streams. So n = 162, and the split pays only below b / (2 B n) = 1.96 us a crossing. That
is under even the one-way peer latency (3.085 us), so the split cannot lower the floor.

## P-010 / P-011 (steps 8-10): the crossings' payload
Diagnostic image iais:builder-l2b9diag (branch l2b-diag-nosend @ 7bb4c840; wrong results, timing only): the peer
payload stores removed, the stamps and flags kept. Five runs an arm, interleaved; spreads 0.000-0.003 ms.

| prediction | family | base | no payload | predicted | verdict |
|---|---|---|---|---|---|
| P-010 | out_proj with the send | 0.526 ms | 0.331 ms | 0.292 [0.24, 0.33] | MISS by 0.001 (error 12%), direction held |
| P-011 | MoE finish (no wait both arms) | 0.469 ms | 0.076 ms | (b) 0.35 [0.30, 0.42] | MISS: the alternative (a) held |

What the model learned:
- **The crossings' payload is serial and link-bound.** It is 64 KB per out_proj and 128 KB per finish, both at
  13.4 GB/s: 85% of Gen3 x16 line rate, so the link itself has no speed left. The payload costs **0.588 ms of
  each 8-row list (6.5%)**: out_proj 0.195, finish 0.393.
- The p2p_exchange bench under-read the rate (11.2 GB/s at 32 writers against the list's 64). P-010's error trigger
  fired. The calibration now carries the in-list rate (p2p_payload_in_list_GBps 13.4).
- A diagnostic arm's wrong sums change the routing (ids hash 1cbd7931e3925c0d). MoE times moved by up to 0.18 ms
  there. Only families with fixed bytes may be read from a diagnostic arm.
- The bf16-pair mail (T002) saved 0.061 ms. payload_cut predicts 0.196 ms for half the bytes. That run predates
  the side-thread fix. Open: re-measure it.

## Next levers, by proved ceiling and mechanism (step 11)
| lever | ceiling (theorem) | c1 ceiling | bitwise | mechanism | cost |
|---|---|---|---|---|---|
| ~~out_proj: send while still reading (serial chunks a work-group)~~ | 0.195 ms | 2.0% | yes | **dead (P-013: slower)** | - |
| MoE: send from the down (a column-owner down that sums its slots and mails them) | 0.393 ms (overlap with the down's 0.615) | 4.1% | yes if the slot order is kept | confirmed by P-011 | days: a new down form; the union form reads each expert once, and that must stay |
| ~~MoE mail as bf16 pairs~~ | 0.196 ms | 2.0% | no | **dead (P-012: -0.056 ms, acceptance -2.6%, c1 -3.4%)** | - |
| QSA attention, gdn_step, the HC chain, route + plan | 0.26-0.69 ms each (saving_le_headroom) | 2.6-7.4% | - | latency-bound; the author's measurements already cover the forms tried | unknown: no mechanism found |

Model boundary: the floors ignore compute and serial paths, so headroom overstates what is reachable in the
latency-bound families. Ceilings are per family and do not add when two levers touch the same launches.

## Chased: the two cheapest levers (P-012, P-013), both dead
| prediction | change | predicted | measured | verdict |
|---|---|---|---|---|
| P-012 | MoE mail as bf16 pairs (B70_TP_MAIL_BF16=1), probe, 5 + 5 | finish 0.413 ms [0.37, 0.46] | 0.553 (base 0.609); acceptance 2.34 -> 2.28 ids a round; verify wall +0.09 ms | MISS; c1 about -3.4%: dead |
| P-013 | out_proj in 2 / 4 serial chunks a work-group (TP_PASSES), wire harness, 5 a image, bitwise | -2.45 us a pair [-3.5, -1.0] | +1.50 (P 2), +3.99 (P 4) at 8 rows; +0.76 / +4.06 at 16 | MISS, falsified: dead |

- P-012: halving the mail saves 0.056 ms, not 0.196. A waiting finish overlaps its own send with the peer's
  arrival, so payload_cut (a lone send) does not model it. The rounding also costs acceptance, so it loses outright.
- P-013: the GEMV at this shape is bound by work-group concurrency, not throughput. Halving the work-groups costs
  3.95 us of GEMV to hide 2.45 us of drain.
- Where that leaves the crossings: their 0.588 ms of payload a list is real (P-010, P-011). No bitwise lever inside
  the out_proj or the finish touches it. What is left is a different crossing design, such as the MoE down
  mailing per-column sums so the payload overlaps the down's 0.615 ms of reads (ceiling 0.393 ms, c1 4.1%, days of
  work), or nothing.

## The MoE down redesign (EARLY_MAIL): built, bitwise, then calibrated and proved no-go in its current form
l2b-opt @ 55a769a6, opt-in B70_TP_MOE_EARLY_MAIL (1 / R / C). P-014 (the first form, a fence every work-item):
bitwise (hash identical) but down + finish 3.07 ms against 1.297: falsified. Diagnostic window F (2 runs an arm,
bench/runs/q4probe-t003f-*):

| arm | down | finish | down + finish |
|---|---|---|---|
| base | 0.688 | 0.608 | 1.296 |
| R: tile-major order only | 0.743 | 0.612 | 1.355 |
| C: election + mail in the down, original order | 1.565 | 0.532 | 2.097 |
| 1: both | 1.541 | 0.530 | 2.071 |

Model (VerifyList.lean: early_mail_needs, early_mail_calibrate, early_mail_no_go), per layer, a card:
Td 17.20 us, Tr 18.58, Tc 39.13, D 9.83 (P-011), o 1.90 (P-011), wt 3.47 (finish 15.20 = o + D + wt).
- Budget a win needs under: (Td - Tr) + D + wt = **11.93 us**
- Calibrated election + sums: F + X >= Tc - Td - D = **12.10 us**
- 12.10 >= 11.93, so early_mail_no_go holds: **no dispatch order makes this form win** (any w; the margin is
  0.17 us a layer against spreads of ~0.03).
- What could still win: a form with F + X + D / w < 11.93 us. That needs F (the election: one fence and one atomic
  per work-group, 1024 work-groups a layer) and X (the tiles' sums and stores) measured apart first.

### The receive term, and the redesign's ceiling (windows J-M, P-015 - P-017)
| step | measured | what it settled |
|---|---|---|
| P-015 (W: flag words, no election) | down 0.846 (predicted 0.85: hit), finish 0.531 (predicted 0.06: miss) | the election is gone; the finish still waits ~11 us |
| J: the finish loads its box once (WN / WP) | finish 0.081, hash wrong | the loads are cheap; the words are not there yet |
| P-016 (WU uncached stores / WF system fence) | finish 0.531 both | not cache-held stores |
| L: gather stamps | gather 1.25 us after a tile; mail leaves through the down (half by ~12 of 21 us) | not a slow gather |
| P-017 (p2p_fused: payload inside a VRAM-streaming kernel) | arrival 0.94-1.21x idle | not link contention |
| M: down + finish stamps, fit | every column group done 10.6-21 us after the down's end, done - issue 13-30 us, no consistent link to issue time | **mail sent from inside a kernel reaches the peer only after that kernel ends** |

Model (VerifyList.early_mail_flush_floor / early_mail_flush_ceiling): any form that mails from the down ends the
crossing no sooner than its down plus Tf. Per layer: today's down + finish B = 32.5 us; the down's fastest known form
Td = 17.2; Tf >= 10.6 (the earliest column group, the most favourable reading). Ceiling B - (Td + Tf) = 4.7 us a layer
= 0.19 ms a list = **c1 <= +1.9%**, and only if the down paid nothing for the mail. With the whole crossing's arrival
(the last group, Tf ~17.4) the ceiling is negative. The built forms lose (W: 1.377 against 1.301). **Redesign: dead.**

## Model repair under skill v1.2.0 (G6 for P-012..P-017, G2, G1) - 2026-12-15 evening

### Lean (VerifyList.lean; lake build clean, no deprecation warnings; axioms propext / Classical.choice / Quot.sound)
- Deprecated, each naming the prediction that falsified it:
  - `overlap_saving_le` (A-004);
  - `payload_cut` (A-005);
  - `early_mail_needs`, `early_mail_calibrate`, `early_mail_no_go` (built on De >= D / w and the fitted wt, A-010).
- Downgraded to lemmas (fail G2 (c)/(d)): `saving_le`, `saving_le_headroom`, `span_ge`, `fusion_saving_le`,
  `served_gain`, `served_gain_le`, `floor_mono`, `floor_nonneg`, `moeBytes_mono`, `split_no_gain`,
  `early_mail_flush_floor`, `early_mail_flush_ceiling`.
- Headline theorems (G2 pass):
  - `union_card_bounds`: any routing, M = 8, k = 8, E = 256: 8 <= distinct <= 64.
  - **`split_saving_le`** (new): cutting a sender into s launches under the kernel-boundary term (A-006, A-007,
    A-008) saves at most (sqrt D - sqrt g)^2 at any s (AM-GM; the best s = sqrt(D / g)).
  - **`split_no_gain_if`** (new): no s >= 1 saves anything if g >= D.

### Re-derived ranking of the crossings (the rest of the table unchanged, floors only, serial-path models open)
| family | before (floor headroom) | after (kernel-boundary term) |
|---|---|---|
| MoE finish + its payload | 0.574 ms, c1 <= 6.0% | the payload (0.393) moves only at kernel boundaries; split of the down: <= (sqrt 9.8 - sqrt g)^2 x 40 = 0.18 ms (g = 1 us), 0.12 (g = 2), 0 if g >= 9.8 |
| out_proj with its send | 0.375 ms, c1 <= 3.9% | GEMV part 0.180 (latency-bound, not modelled); payload split <= 0.06 ms (g = 1), 0 if g >= 4.9 |
| tp_sum | 0.137 | unchanged (floor; serial-path model open) |

### G1 scope review: the served round (bench/t003_round.py over runs/served-greedy/{A1,A2,B1,B2}.server.log, ~10,000 rounds each)
| part of the round | time | share |
|---|---|---|
| draft | 0.913-0.919 ms | 9.8% |
| verify | 7.85-7.99 ms | 85% |
| host between rounds | 0.45-0.48 ms | 5% |
| ids a round | 3.92 | multiplier |

| rows verified | share of rounds | price | share of verify time |
|---|---|---|---|
| 2 | 11.8% | 6.2-6.35 ms | 9% |
| 5 | 47% | 7.47-7.62 ms | 45% |
| 6 | 7.8% | 8.07-8.23 ms | 8% |
| 7 | 3.7% | 8.47-8.61 ms | 4% |
| 8 | 29.5% | 8.97-9.11 ms | 34% |
| 3, 4 | 0% (the stop never picks them: their narrow lists price above 5 rows) | | |

Sensitivity:
- **The verify list's fixed cost.** The prices fit ~5.3 ms + ~0.47 ms a row, so the fixed part is ~5.3 of the 7.9 ms
  average verify: about 57% of the round. Its serial path (the latency-bound families, the crossings, 787 launches)
  is common to every row count.
- **Rows chosen.** A 3-4 row list priced on the 2 -> 5 line (~6.6-7.1 ms) would give the stop new choices. Its value
  is computable without a build: the probe's server::dflash_stop replay over recorded rounds with a modified price table.
- **Host between rounds.** 0.45 ms, 5%, never modelled.
- **The draft pass.** 9.8%.
- **Acceptance.** x1 a percent.

T003's component (the 8-row list) is 34% of the verify time, not the largest share. A-013 is falsified.

### Candidates now generated by the model (G3), none built
1. **Split the MoE down / out_proj senders at kernel boundaries.** Bounded by split_saving_le: c1 <= 1.8% (g = 1).
   Needs A-007 and A-008 validated (G4) first.
2. **Wide 3-4 row verify lists, so the stop can choose them.** Evaluate by stop replay with the priced rows before
   any kernel work.
3. **The fixed cost of every list (~5.3 ms).** Needs serial-path models of QSA attention, the HC chain, gdn_step and
   the crossings: the largest reachable share.
4. **Host between rounds (5%).** Needs a model of what it is.

### Candidate 1 (G3): repricing the 3-4 row verify lists - the stop replay (runs/q4probe-t003n-stop.log)
Measured prices (ms, by drafts verified = rows - 1):

| prompt | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| code | 4.92 | 6.15 | 7.32 | 7.93 | 7.29 | 7.75 | 8.05 | 8.48 |
| 4k | 5.08 | 6.34 | 7.60 | 8.22 | 7.67 | 8.24 | 8.67 | 9.04 |

The narrow 3-4 row lists price ABOVE the 5-row wide list, so the stop never picks them. The wide form's slope (5 -> 8
rows: ~0.40 ms a row) extended down to 3-4 rows is the f = 1 line (2-row 6.15 lies on it).

ids/s of server::dflash_stop replayed over the same recorded rounds, by the price of 3 and 4 rows (f: 0 = the 2-row
price, 1 = the wide slope, 2 = as measured or capped):

| prompt (ids a round at K 7) | as measured | f 0 | f 0.5 | f 1 | f 1.5 |
|---|---|---|---|---|---|
| code (6.17) | 672.98 | +0.8% | +0.4% | +0.3% | 0 |
| prose (1.89) | 230.81 | +15.2% | +9.1% | +3.1% | +0.9% |
| agentic (2.17) | 251.53 | +6.7% | +2.8% | +2.2% | +0.9% |
| 4k (2.33) | 275.38 | +9.8% | +4.5% | +2.1% | +0.9% |

- At the physically motivated price (f = 1, A-015 open): +0.3% to +3.1% depending on acceptance.
- Served acceptance (3.92) sits between code and the rest. Estimate: served c1 about +1-2%, if a wide 3-4 row form
  reaches the 5-8 row slope.
- G4 before any build: validate A-015 (the profile comparison above), then register the prediction.
- A-015 checked (stop --launches, runs/q4probe-t003o-stopl.log):
  - The narrow 4-row list's excess over the wide 5-row list is in its linears: out_proj 1.259 vs 0.423 ms, qkvz + qkvg
    +0.27.
  - QSA attention and the MoE are cheaper at 4 rows.
  - A wide 4-row list keeps the wide form's fixed cost: estimate 7.4-7.7 ms, f 1.2-1.5. The replay at f 1.5 gives
    +0.9% on the low-acceptance prompts and 0 on code, so about +0.5% served: under 2x the served noise.
  - **Candidate 1 dropped by G3, without a build.**
