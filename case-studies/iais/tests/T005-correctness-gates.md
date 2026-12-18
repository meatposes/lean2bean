# T005 - first run under skill v2.0.0: correctness gates for iais's crossings and kernels

Order (skill v2.0.0): B-gate (bit routines), then P-gate (protocols), then E-gate (bitwise equivalence). No build,
no measurement window in the B-gate.

## B-gate - `Lean/Lean2Bean/Iais/Bits.lean` (2026-12-16)
`lake build Lean2Bean` clean. Axioms: propext, Classical.choice, Quot.sound. Twelve theorems also show `<thm>._native.bv_decide.ax_*`:
the compiled LRAT certificate check, allowed for B-gate theorems only (skill, Lean rules). `put_take_roundtrip`,
`put_take_nan`, `bf16_pair_nan`, the `rne_bf16_nan_to_*` / `canonical_nan` examples and `small_int_bf16_exact` were
closed by preprocessing or `decide` and need none; `nib_toInt` needs no axiom at all.

| routine (source) | theorem | what it rules out / bounds |
|---|---|---|
| mailbox word `mail_put` / `mail_take` (`tp_mail.h:14-17, 35, 49`) | `put_nonzero` | a sent word ever reading as empty (a lost value, a reader timing out on a sent word) |
| | `put_take_roundtrip`, `put_take_nan` | any value altered in transit; the one exception: NaN `0xFFFFFFFF` arrives as the canonical NaN `0x7fc00000` (still a NaN) |
| bf16-pair mail MAIL_BF16 (`q4_moe_union.cl:1044-1048`) | `bf16_word_nonzero`, `bf16_pair_roundtrip`, `bf16_pair_nan` | a half swapped or altered; the all-ones pair arrives as two canonical NaNs |
| bf16 wire pair TP_WIRE_BF16 (`tp.cl:163, 213, 223, 254`) | `wire_pair_roundtrip` | columns k and k + 1 swapped on the wire; no exception |
| `rne_bf16` (`bf16.h:9-13`) | `rne_bf16_spec` | **IEEE round-to-nearest-even on every non-NaN fp32 pattern**: zeros, subnormals, normals, infinities, both signs, carries into the exponent. Spec independent: truncate, compare the dropped half with 0x8000, ties to even |
| | `rne_bf16_nan_stays`, `rne_bf16_nan_to_inf`, `rne_bf16_nan_to_neg_zero`, `rne_bf16_canonical_nan` | outside the domain: see the finding below |
| int4 nibble `nib_s` / `pair_bf16`, DEQ 0 (`gemm_sm.cl:309-311, 320-321`) | `nib_s_spec`, `nib_toInt`, `small_int_bf16_exact`, `pair_bf16_spec` | a wrong or sign-flipped nibble; a lossy mask or shift: each half of the DPAS operand is exactly q - 8 (under A-016, int-to-float exact) |

Smoke tests: the spec rounds a tie at an odd high half up (`0x3F818000` gives `0x3F82`) and keeps it at an even one
(`0x3F808000` gives `0x3F80`), and the code agrees.

### Finding: `rne_bf16` does not keep every NaN a NaN
`bf16.h` documents "NaN not expected and not handled". The proofs say what happens anyway:
- **Stays a NaN** when the NaN's high mantissa bits (16-22) are neither all zeros nor all ones. That covers the
  canonical quiet NaN `0x7fc00000` -> `0x7fc0`, and any NaN that arithmetic produces (`rne_bf16_nan_stays`).
- **Becomes +infinity** when only low mantissa bits are set: `0x7F800001` -> `0x7F80`.
- **Becomes -0** for the all-ones NaN: `0x7FFFFFFF` -> `0x8000`.

So a NaN that comes from bit garbage (stale or uninitialised memory, a torn word), rather than from arithmetic, can
pass through any `rne_bf16` as an infinity or a signed zero: a plausible number instead of a NaN. For the P-gate this
means a protocol bug that hands a reader garbage words would not necessarily surface as NaN output.

Not covered: the DEQ 1 magic-exponent form (`gemm_sm.cl:316-317`). Its claim to be bitwise with DEQ 0 needs fp32
subtraction (`- 136.0f`), which is an E-gate or float-semantics question, not a bitvector one.

## P-gate - the mailbox (`tp_mail.h`), `Lean/Lean2Bean/Iais/ProtoMail.lean` (2026-12-16)
One word, A -> B, as the MoE crossing uses it (`q4_moe_union.cl:1058-1059` sender, `:1078` reader).
- The model is a transition system: A's plain store in flight (`fill`, `land`); B's take with its own in-flight zero
  store (`take`, `zland`); B's kernel end; the timeout path (`state` set, zeros returned, the zero store still issued,
  the session broken); `reset()` (`zero_own`).
- Assumptions as guards: A-017 (in-order lists, validated), A-018 (the reuse rule: open, a proof obligation for the
  tp_wire P-gate), A-019 (reset only after both lists complete, validated by code reading).
- `lake build` clean. Axioms: the strict three only, no solver axiom.

| theorem | rules out |
|---|---|
| `inv_init`, `inv_step` | (inductive invariant over every reachable state: five normal shapes, the broken shapes) |
| `take_reads_own_call` | B taking a stale (previous call's) or foreign value |
| `no_overwrite` | a fill landing on an untaken value |
| `zero_clears_only_taken` | B's zero erasing a value it has not taken (a lost value, a timeout on the next take) |
| `reset_clean` | a stale word surviving a failure: the first event that re-enables fills and takes is reset, and it leaves the word empty with nothing in flight |
| `no_deadlock` | a stall: every reachable state has an enabled event |

Vacuity checks:
- Two whole calls run under the guards.
- The failure path reaches a clean reset with a stale late word in between.
- **The reuse rule is load-bearing**: a fill issued right after B's take (before its zero performs and its kernel
  ends) leaves the invariant (`¬ Inv ⟨2, true, 1, 1, true, 0, false⟩`). That is exactly the race the rule exists to
  prevent: the value lands, then B's pending zero erases it.

Note for the design: the timeout path does leave a stale word behind (the late fill lands after the zero). Safety then
rests entirely on the engine refusing every step until reset (A-019). A future change that retries a crossing in place
without reset would reintroduce the race. The model shows it: take is enabled again only through reset.

## P-gate - the wire crossing (`tp.cl` route P, `tp_wire.h`), `Lean/Lean2Bean/Iais/ProtoWire.lean` (2026-12-16)
One chunk, one direction, as written:
- writer: data words, then the stamp line, a system-scope release fence and a barrier, then the flag (`tp.cl:225-236`,
  `gemm_sm.cl:227-237`);
- reader: polls the flag, re-reads the stamp until it reads n, an acquire fence, then reads the data words unchecked
  (`tp.cl:276-295`, `:434-451`);
- slot rule: call n uses slot n & 1 (`tp.cl:35-37`).

Every store lands independently, in any order. Checked on 3 calls over both slots, every interleaving. The reachable
set is a certificate (169 states, generated by bench/wire_bfs.py) that Lean checks to be closed under every event, so
the theorems hold for runs of any length (`reach_in_LA`). Checks run with `decide +kernel`. Axioms: propext,
Quot.sound (Classical.choice in one), none at all in two.

| theorem | result |
|---|---|
| `wire_safe_a020` | **under A-020** (a chunk's data lands no later than its stamp): the reader never takes a stale or missing data word, and no store is issued over an in-flight one |
| `take_after_issue` | the reader takes call n only after the writer issued call n's flag; with A-017 this **discharges A-018**, the mailbox's reuse rule |
| `wire_no_deadlock` | every reachable state has an enabled event or is finished |
| `stalePath_run`, `stale_reuse_without_a020` | **without A-020 the wire is unsafe, silently**. A concrete 19-event run: the reader sees flag 2 and stamp 2 while call 2's data store is still in flight, and takes call 0's values from the reused slot 0. No timeout, no stale-stamp record: plausible numbers, wrong. (Python mirror: 322 of 592 reachable states take a wrong word without A-020; 0 of 169 with it.) |

### Finding: the wire's data correctness rests on an unenforced hardware ordering (A-020)
The code orders data before the stamp only by program order and a release fence. Its own comment documents that the
fence did not order a stamp before its flag at the reader (`tp.cl:43-45`, once in a 78-request replay), which is why
the stamp re-read exists. Data words have no such check: a data line that lands after its stamp line is read as the
previous use of the slot (call n - 2), and nothing records it. iais's stress test checks only the state words.
Whether this happens on the rig is A-020, now open. G4's cheapest falsifier: a stress with cycling inputs and a bitwise
data check (above).

### A-020 checked (G4): `qwen4exp_tp_wire_test --stress-data` (new mode, l2b-opt)
Three inputs cycle over 64 crossings a list, so call n - 2, the same slot, carries other values. Each crossing writes
its own output region. Every list is compared bitwise to a clean reference (each pair run alone, both cards synced).
It runs under the existing 32 MiB copy load.

| | |
|---|---|
| detectable by design | crossing i's reference differs from i - 2's in 62 of 62 on both cards |
| run | 900 s, 81,941 lists, 5,244,224 crossings a card, all data-checked |
| data mismatches | **0** |
| recorded state failures / late stamps | 0 / 0 |
| rate bound | < 5.7e-7 a crossing a card (rule of three) |

A-020 holds in this stress. The caveat is honest and matters: the stress also showed zero late stamps, while the one
documented stamp-after-flag event came from real DFlash serving. So the stress may not reproduce the condition under
which stores reorder at the reader, and A-020 stays an open risk for the serving regime. A served-path check would
close it: the engine's own crossings with a data check, for example a debug build that also stamps the last data word
of each chunk and checks it in the reader, run under served load.

## Serial-path model, step 1: the lists' structure (2026-12-16)
- **Launch skeleton:** generated mechanically from the probe logs, with no model in the loop
  (bench/t005_skeleton.py -> research/t005/launch_skeleton.json). The 8-row and 5-row lists have the same shape:
  787 launches a card = 7 prologue/epilogue + 24 GDN layers x 18 + 11 QSA layers x 23 + 5 layers x 19
  (the PLE / drafter-tap layers). The lists are in order (A-017), so the serial path is the whole sequence.
- **Access classes:** extracted by Hermes (PRIMARY), session
  `<agent-session>`, 274 messages, about 25 min, read-only, from
  research/t005/HERMES-BRIEF-access-classes.md -> research/t005/access_classes.md. 27 kernel entries in 36 rows with
  variants; for each: grid and ownership, reads and writes, reduction, dependence on the previous launch (a own /
  b whole row / c all / d cross-card), crossing protocol. Each fact is cited; nine are listed UNKNOWN rather than guessed.
- **Verified by Claude:** 10 high-impact facts against the source (grids, ownership, reductions). All 10 are correct.
  Three citations drift by 1-3 lines or name the wrong header: hc_down launch `capture:581` (cited 582),
  `hc_down_i8_mr` in `qwen4exp_kernels.h:278` (cited `kernels.h:278`), combine launch `capture:510` (cited 513). The
  Lean encoding carries the corrected citations.
- **Read off the table already:** almost every adjacent pair is class (b). The consumer needs whole rows that several of
  the producer's work-groups wrote. The class-(a) pairs (a consumer needs only one producer work-group's output) are
  few: plan -> gate_up (the plan is one work-group), select_cand -> qsa_attn (the row's list), and attn_prep ->
  qsa_reduce (the gate). That is the starting point for step 2's fusion-legality proofs.

## Serial-path model, step 2: which launches can merge without a grid barrier (2026-12-16)
`Lean/Lean2Bean/Iais/Fusion.lean`. `lake build Lean2Bean` is clean (18447 jobs). Every theorem below shows only
propext, Classical.choice and Quot.sound. No `decide` over a solver; the `decide` calls check small finite facts
(chains, schedules).

**The question.** Each launch boundary costs a gap (about 1 us) plus ramp and tail. A boundary can go three ways:
- barrier-free fusion: the two launches become one, synchronised only by work-group barriers;
- grid-barrier fusion: a persistent kernel with a software grid barrier, whose cost is a step 3 measurement;
- recompute: not covered here.

This step settles the first way for every boundary of the GDN, QSA and tap layers.

**The model.** A barrier-free fusion is any assignment of the two launches' work-groups to fused work-groups. A
consumer work-group and every producer work-group it reads must share one (`Valid`). The reads come from
research/t005/access_classes.md, and each theorem cites its rows.

**The one lemma.** `width_le_of_hub`: group the consumers so that each group reads one common producer
work-group, and let every producer work-group be read by someone. Then **every** barrier-free fusion has at most
(number of groups) work-groups, whatever the assignment. `keyed_reached` shows the bound is reached.
`Keeps` asks whether a fused launch still has at least min(max(producer, consumer work-groups), 32) work-groups.
A work-group runs on one Xe core and a B70 has 32 (A-021); with fewer, the fused launch leaves idle cores that one
of the two launches fills today.

| boundary | theorem | most work-groups of any barrier-free fusion | today |
|---|---|---|---|
| whole-row readers of column-tiled producers (down -> up_mix, up_mix -> each linear, prep -> out_proj, reduce -> o_proj, out_proj -> combine, router -> route, route -> plan, plan -> gate_up) | `complete_boundary` | 1 | 17-1024 |
| combine -> down, 8 rows (5 rows: complete) | `combine_down_8` | 2 | 32 + 34 |
| qkvz gemm -> gdn_step (any column layout: UNKNOWN 6 does not matter) | `qkvz_gdn` | 16 | 128 + 32 |
| gdn_step -> prep_gated_head | `gdn_prep` | 16 | 32 + 16M |
| out_proj -> tp_sum, as tiled | `out_tpsum` | 16 | 64 + 16M |
| tp_sum -> combine `_S1` | `tpsum_combine` | M | 16M + 4M |
| gate_up -> moe down | `gateup_down` | M | 72M + 128M |
| moe down -> finish_mail (any routing; the shared expert is in set 0) | `down_finish` | 8 | 128M + 8M |
| idx gemv -> qsa_prep | `idx_qsaprep` | 5 | 40 + 5M |
| qsa_prep -> score (whatever else score reads: UNKNOWN 2 does not matter) | `qsaprep_score` | 2 | 32 + 2G |
| score -> select_cand | `score_select` | 2 | 2G + 8 |
| select_cand -> qsa_attn | `select_attn` | M | M + 32M |
| qsa_attn -> qsa_reduce | `attn_reduce` | M | 32M + 8M |

Every one is below the cores (`¬ Keeps`, proved for M = 1..31). The one dependent boundary that can keep the cores is
**out_proj + tp_sum, re-tiled** (`out_tpsum_retiled`). tp_sum's sum is column-wise, so its fold can use out_proj's
32-column tiles: 64 fused work-groups, valid. But the card-to-card wait then sits inside the sending kernel. That
needs A-022 (new, open): A-006 says mail leaves only at the kernel's end, while finish_mail sends and waits inside
one kernel and completes. The two facts conflict as written, so A-006's scope is the open question.

**The layers (headline).** Launches get stages, and a barrier boundary forces a later stage (`Sched`). A chain of
barrier boundaries forces one stage per launch on it (`stages_ge`).
- `gdn_stages`: a GDN layer keeps at least **16 of its 18** launches, and `gdn_stages_tp` at least 17 unless
  out_proj and tp_sum merge. The removable ones are the a‖b gemv (beside the qkvz gemm: they share no data) and
  tp_sum (A-022).
- A tap layer (GDN + `tap_mean`) has the same chain, so it keeps at least 16 of 19: tap_mean reads up_mix's x and
  nothing reads it in the layer.
- `qsa_stages`: a QSA layer keeps at least **19 of its 23**, and `qsa_stages_all` at least 21 if cand and tp_sum are
  barriers. The removable ones:
  - the idx gemv beside the qkvg gemm;
  - attn_prep beside qsa_prep, or beside any stage up to select_cand (it reads only the qkvg gemm's output);
  - cand into score (if UNKNOWN 3's slice arithmetic allows);
  - tp_sum into o_proj (A-022).
- Each bound is reached, checked as an `example`: a schedule that respects every data edge, with 17 and 21 stages.

**What this rules out.** "Fuse the layer and save the gaps" is dead without a grid barrier. Of 787 launches, at
most 56 can go unconditionally (24 x 1 + 5 x 2 + 11 x 2), 40 more under A-022, and 11 more under UNKNOWN 3. Every
other boundary needs a grid barrier or gives up cores. Whether a grid barrier is cheaper than a launch boundary at
these grid sizes is step 3's question. The only data point: A-012, a device fence + atomic a work-group, cost
18.3 us a layer at 1024 work-groups.

**Ceilings (arithmetic, skeleton times, g = 1 us).** A merge saves at most the shorter launch plus one gap (A-023).

| | 8-row list | 5-row list |
|---|---|---|
| independent launches side by side (unconditional) | <= 362 us (GDN 5.8, tap 8.7, QSA 16.2 us a layer) | <= 373 us |
| + tp_sum into out_proj (A-022) | <= 201 us | <= 196 us |
| + cand into score (UNKNOWN 3) | <= 32 us | <= 29 us |
| list (layers' kernels + 787 gaps + embed/head) | ~9.0 ms | ~7.6 ms |

So the unconditional lead is worth at most ~4% of an 8-row list and ~4.9% of a 5-row list. It is bitwise by
construction: each part's code is unchanged, only the launch boundary moves. The ceiling is optimistic in two ways:
- The pairs that stream weights share bandwidth. The qkvg gemm (4.7 MB) and the idx gemv (2.6 MB) together need
  12.1 us at 608 GB/s, against 12.3 us for the gemm alone, so that merge saves at most ~7 us, not 8.1.
- The tp_sum term is mostly waiting on the peer (wait decomposition: step 3), and a merge does not remove the wait.

**Step 3, updated.** The two measurements stand: the wait decomposition at the crossings, and the launch-gap floor
(a dependent empty-kernel chain). Two cheap ones now decide the leads:
- A-023 and the horizontal lead: one launch that runs the a‖b gemv's work-groups beside the qkvz gemm's (split by
  group id), timed against the two launches. If it saves about T(gemv) + g, the QSA merges follow.
- A-022: a kernel that sends a chunk to the peer and then waits for the peer's chunk, against the same with a kernel
  end between, with arrival stamps. This also fixes A-006's scope.

## Serial-path model, step 3: the boundary, the grid barrier, in-kernel delivery (2026-12-16)
Window B (bench/window_t005b.sh, bench/runs/t005b-20261216T073556Z.log). Predictions P-018 - P-020 were registered
before the run; results are in PREDICTIONS.md. iais-serve was stopped ~4 min and restored: chat OK, config hash same.

| measurement | predicted | measured | verdict |
|---|---|---|---|
| P-018 boundary + empty kernel, no events | 0.7-1.1 us | **0.48-0.54 us**; with a timestamp event a launch, device gap 0.97 us | MISS: the probe's 1.02 us gap is its own events (A-025) |
| P-019 grid barrier at 32 / 64 / 128 work-groups | 0.5-2.5 us at 32 | **0.39 / 0.57 / 1.14 us** | MISS low; against a 0.5 us served boundary it still does not pay: grid-barrier fusion dead |
| P-020 send then wait in one kernel (A-022) | completes; fused <= split - 0.5 | completes at 0 / 32 / 64 KB; the peer is released while the sender still runs | HOLD for the wire's pattern (atomic flag); split margin contaminated by SYCL host gaps |

**What changed in the model.**
- g = 0.5 us served (A-025), not 1.02. The T003 rig fact holds for profiled lists only.
- Grid-barrier fusion is dead (DEAD_ENDS). With Fusion.lean, the whole "fewer launches" family is now bounded by
  the 56 barrier-free removals plus the out_proj + tp_sum merge. Nothing else.
- A-022 holds for an atomic flag after the data, which is what the wire does. The out_proj + tp_sum merge is no longer
  conditional on an unknown.
- New hypothesis A-024 reconciles A-006 with A-022: peer stores leave at a later system-scope atomic or at the
  kernel's end. If it holds, the early-mail redesign's ceiling (built on "leaves at the kernel's end") must be
  re-derived. It is not chased here.

**Ceilings, re-derived with g = 0.5 us** (served device span: launches + 787 x 0.5 us):
| lead | 8-row list (~8.6 ms) | 5-row list (~7.5 ms) | status |
|---|---|---|---|
| independent launches side by side (GDN: a‖b gemv; tap: + tap_mean; QSA: idx gemv, attn_prep) | <= 334 us (3.9%) | <= 345 us (4.6%) | A-023 open: merged >= the longer part |
| out_proj + tp_sum merged, re-tiled (40 a list) | <= 181 us (2.1%) | <= 176 us (2.3%) | A-022 holds; tp_sum's wait share unknown |
| cand into score (11 a list) | <= 27 us | <= 24 us | UNKNOWN 3 |
| grid-barrier fusion of the rest | < 1%, minus occupancy | same | dead |

Served weight (G1): verify is 85% of a round, and 5-row lists take 45% of verify time, 8-row 34%. If every lead
reached its ceiling, c1 would gain at most ~5%. Real gains are lower: the qkvg + idx pair shares bandwidth, and
tp_sum is partly waiting.

**Not done in this step** (originally planned):
- The crossings' wait decomposition (stamps in tp_sum). It now bounds only the 181 us lead.
- A-023, the merged-launch test. It needs a kernel change (one launch dispatching the a‖b gemv's work-groups
  beside the qkvz gemm's). That is the cheapest G5 test of the largest remaining lead.

## Serial-path model of the 8-row list, by class (2026-12-16, item 2)
Sources:
- families: bench/t003_families.py over q4probe-t003a-base-r1..3, profiled durations; device span 9.03 ms;
- bandwidth: 591 GB/s, calibration;
- boundary: 0.5 us served (A-025);
- the classes' bounds: Fusion.lean and P-018 - P-023.

The served (unprofiled) span is ~8.24 ms of kernels plus 787 x ~0.5 us = ~8.6 ms.

| class | ms an 8-row list | what bounds it | status |
|---|---|---|---|
| **bandwidth floor** (bytes / 591 GB/s) of the families with a byte model | 1.96 of their 4.45 | irreducible without fewer bytes | lm_head 96%, qkvz 69%, qkvg 68%, ple 80%: at the floor |
| MoE gate_up + down (no byte model; ~32 distinct experts a layer x ~0.84 MB a card) | 2.16 (floor ~1.9, rough) | bytes | ~85-90% of the floor: no lever |
| **boundaries** | ~0.39 (787 x 0.5) | Fusion.lean: >= 16 / 16 / 19 stages a GDN / tap / QSA layer without a grid barrier; grid barriers dead (P-019) | side-by-side lists: 56 launches hidden, boundaries ~0.36 instead of ~0.5 (P-022a) |
| **independent launches** (a‖b, idx, qsa_prep, tap) | ~0.33 hideable | Fusion.lean + P-022 | **P-023 in measurement** |
| **protocol** (crossings) | finish wait ~0.14 (nowait diag), out_proj send ~0.20 (nosend diag), tp_sum 0.17 | early mail dead (A-024 falsified, P-021); the out_proj + tp_sum merge <= 0.18 (A-022 holds) | merge open (needs a kernel change) |
| **latency headroom** of latency-bound families (time - byte floor) | HC chain: combine 0.34 + down 0.27 + up_mix 0.36 = **0.97**; gdn_step 0.28; out_proj 0.38 (incl. send); router 0.13; a‖b 0.12 | none proved | the largest remaining class |
| no byte model, latency-bound | qsa_attention 0.75, route + plan 0.32, finish 0.61, small 0.13 | - | - |

**The next ghost, by this table.** The HC chain (combine -> down -> up_mix, 81 times a list) is 1.61 ms, 0.97 ms
above its byte floor. Fusion.lean bounds barrier-free fusion of combine -> down at 2 work-groups (8 rows), so
fusion is out. Recompute is not: each down work-group could recompute the combine for its own 4 rows x 4 streams
(16 norms of 2048 values; the inputs are ~200 KB of L2 a work-group) instead of reading xn. That removes the combine
launch, 4.3 us + a boundary, 81 times a list.
- Arithmetic ceiling: ~0.39 ms an 8-row list (4.5%), minus the recompute's own cost (~1-2 us a launch).
- Bitwise, if the norm tree is the combine's.
- iais measured the HC_TAIL form (the combine done in the finish's tail) slower at 5-8 rows (`qwen4exp_kernels.h:99-104`).
  That form serialises on M work-groups; recompute-into-down keeps the down's 34.
- Needs: an E-gate (the recompute's arithmetic equals the combine's), then one build. Not started tonight.

## Overnight 2026-12-16: items 1-3 and a release
### Item 3: A-024, the early mail with a system atomic (P-021) - falsified
Arms WL / WR / WT (l2b-opt f750d18f) add a system-scope load, a release + load, or an atomic store after the down's
mail. Every finish stays at 0.531 ms, so the mail still arrives only after the down ends; the atomics only slow the
down. The early-mail redesign stays dead. What makes finish_mail and t005_p2p deliver in-kernel is not the atomic.
The candidate left is that the sending work-group is still resident and spinning. Not chased.

### Item 1: side-by-side lists (P-022 - P-026)
- Hermes (research/t005/merge_feasibility.md) found merging the kernels blocked or costly: compile-time N / S,
  different GRF modes and SLM shapes, and for attn_prep vs qsa_prep, different work-group size, sub-group size and
  FP_CONTRACT. iais has no second compute queue. The hazard check was clean.
- So: Level Zero lists without the in-order flag, a barrier after every command except between launches with
  disjoint writes (`l0::CmdList::regular_side_by_side`, `side_by_side()`). Kernels unchanged.
- t005_l0 (P-022): the driver co-runs the pair (the shorter launch hidden whole), and launch + barrier costs
  0.36 us, against 0.48-0.54 for an in-order boundary.
- In iais (P-023, P-025): bitwise everywhere (every probe hash and every served greedy hash equal to prod).

| list | in-order | side-by-side |
|---|---|---|
| 8-row verify | 9.18 ms | 9.06 (-1.3%) |
| 5-row verify | 7.66 | 7.58 (-1.1%) |
| 1 / 2 / 3 / 4-row verify | 5.06 / 6.31 / 7.58 / 8.24 | 4.92 / 6.12 / 7.44 / 7.94 (-2 to -4%) |
| plain decode step | 5.16-5.21 | 4.97-4.98 (-3.6 to -4.5%) |

The gain on the narrow lists and decode is mostly the cheaper boundary, not hidden launches.

### Item 2: serial-path model
See the section above. The HC chain is the largest class above its byte floor. Hermes's
research/t005/hc_recompute.md shows the combine-into-down recompute costs 17x the combine's work (every column
work-group of a row block redoes it), needs the norm's exact lane order regathered, and needs one H writer.
iais measured the producer-side tail (HC_TAIL) slower at 5-8 rows. Weak lead; not started.

### Release
`iais:1.9.1-l2b4` (branch l2b-rel 62d78760) = prod sched2 + side-thread polling (l2b2) + upstream's CLI commits
(--served-model-name, --override-generation-config) + side-by-side lists for every tp list.
`B70_SIDE_BY_SIDE=0` restores in-order lists, and `B70_SIDE_SPIN_US=0` the old side thread.
