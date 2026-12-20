# Assumption ledger

Append-only (skill v1.2.0, references/assumption-ledger.md). A status change is a new line with the same id and a
later date; the latest line for an id is its current status. Rows A-001..A-013 were entered retroactively from T003
(P-010..P-017) at the v1.2.0 model repair.

| id | date | assumption | model term / Lean name | validating measurement (method -> result, log) | status | used by |
|---|---|---|---|---|---|---|
| A-001 | 2026-12-15 | weight bytes a family a card come from iais's layout functions, MoE union 31.87 experts a layer at 8 rows | `Fam.b`, `moeBytes`, `union_card_bounds` | tools/q4bytes + B70_PROBE_UNION=1 (1280 layer samples, 15-57) -> runs/q4probe-t003-union.log | validated | ranking |
| A-002 | 2026-12-15 | read roof through a launch B = 591 GB/s; launch floor l = 0.805 us | `Rig.B`, `Rig.ℓ` | calibration vector (lm_head gemv_i8w 591; 8-row gemm_sm_i8w 570) | validated | ranking |
| A-003 | 2026-12-15 | the out_proj GEMV is throughput-bound at 64 work-groups (passes cost nothing) | (prose only, P-013) | P-013 wire harness: 2 passes +10%, 4 passes +27% | falsified | P-013 |
| A-004 | 2026-12-15 | a peer payload overlaps the sender kernel's reads at link rate | `overlap_saving_le` (deprecated) | window M stamps: arrival 10.6-21 us after the kernel end whatever the issue | falsified | P-013, P-014, P-015 |
| A-005 | 2026-12-15 | the finish that waits on the peer pays its payload serially (halving it saves half) | `payload_cut` (deprecated) | P-012: half the payload saved 0.056 of 0.196 ms | falsified | P-012 |
| A-006 | 2026-12-15 | data a kernel writes to peer memory leaves at the kernel's end and arrives tau + drain later, whenever issued inside it | `splitEnd` (the kernel-boundary term) | window M (issue + arrival stamps, same run; runs/q4probe-t003m-ws-*); P-016 rules out cache policy, P-017 link load, window L the gather | validated | split_saving_le |
| A-007 | 2026-12-15 | a launch's payload drains beside the next launch's reads at the link's rate | `splitEnd` (drains overlap later launches) | none yet - cheapest: kernel A writes to the peer and ends, kernel B streams VRAM; the peer stamps arrival against A's end | open | kernel-split candidate |
| A-008 | 2026-12-15 | each extra launch of a split sender costs the same g (launch, gap, ramp, tail) | `splitEnd` `g` | none yet - cheapest: the down launched as two half-grids without mail, against one | open | kernel-split candidate |
| A-009 | 2026-12-15 | the link keeps its rate while the card streams VRAM (in-kernel) | (bench fact) | P-017 bench/p2p_fused.cpp: 0.94-1.21x idle | validated | A-006 diagnosis |
| A-010 | 2026-12-15 | the finish's wait on the peer wt = 3.47 us a layer | `wt` (early_mail_*, deprecated) | back-solved from finish = o + D + wt | fitted | early_mail_needs |
| A-011 | 2026-12-15 | the down's work-groups dispatch in linear group-id order (tile-major remap completes tiles through the launch) | (EM_REMAP) | window H stamps: tiles complete 10-18.6 us into the down, spread | validated | P-015 |
| A-012 | 2026-12-15 | a device-scope release fence + atomic per work-group is cheap | (election, P-014) | window G: F = 18.3 us a layer at 1024 work-groups | falsified | P-014 |
| A-013 | 2026-12-15 | the served round is the probe's c1 K 7 round (8-row lists, 2.34 ids a round) | T003 scope | served greedy logs (G1): 3.92 ids a round; 5-row lists 47% of rounds / 45% of verify time, 8-row 29% / 34%, host 5% of the round | falsified | T003 component choice |
| A-014 | 2026-12-15 | the probe's stop replay over the golden prompts (code, prose, agentic, 4k) chooses rows like the served greedy workload (5 rows ~47%, 8 rows ~30%, 2 rows ~12%) | B70_PROBE_PRICES replay (T003 G3, candidate 1) | the replay's own as-measured histogram against bench/t003_round.py's served one | open | candidate 1 sensitivity |
| A-014 | 2026-12-15 | (status) the probe's stop replay over the golden prompts chooses rows like the served workload | B70_PROBE_PRICES replay | runs/q4probe-t003n-stop.log: same structure (3-4 rows never chosen; 5 rows the mode: 54% vs served 47%), but more 2-row rounds (21% vs 12%) and fewer 8-row (18% vs 30%): lower acceptance than served (code 6.2, prose 1.9, agentic 2.2, 4k 2.3 ids a round vs 3.92) | validated (structure); gains read per prompt and weighted toward high acceptance | candidate 1 |
| A-015 | 2026-12-15 | a wide (gemm_sm-form) list at 3-4 rows prices on its 5-8 row slope (~0.40 ms a row below 5 rows: f ~ 1 in the replay) | candidate 1 price | none yet - cheapest: stop mode --launches profiles the narrow 4-row and the wide 5-row lists by kernel family; check the 5-8 row prices for linearity | open | candidate 1 |
| A-015 | 2026-12-15 | (status) a wide 3-4 row list prices on the 5-8 row slope (f ~ 1) | candidate 1 price | runs/q4probe-t003o-stopl.log, stop --launches: narrow 4-row 7.850 ms of launches (span 8.59) vs wide 5-row 7.183 (7.98). The narrow excess sits in the linears (out_proj 1.259 vs 0.423, qkvz + qkvg +0.27), but the wide form carries more fixed cost (787 launches, the union plan, HC). Wide 4-row estimate 7.4-7.7 ms = f 1.2-1.5 | falsified | candidate 1 |
| A-016 | 2026-12-16 | OpenCL `(float)n` for an int n in [-8, 7] is the IEEE fp32 encoding (`smallIntBits n` in Bits.lean): exact, round-to-nearest irrelevant at |n| <= 2^24 | `hA016` in `Lean2Bean.Iais.Bits.pair_bf16_spec` | OpenCL C 6.4 / IEEE 754 (integers up to 2^24 convert exactly) + iais's own gemm_sm_test (DEQ 0 bitwise against the host reference at every built M) | validated (spec + existing test) | B-gate pair_bf16 |
| A-017 | 2026-12-16 | a kernel's stores are performed before the next kernel of its (in-order) list starts | `fly = false` guard on `fill`, `zfly = false` on `endB` (Lean2Bean.Iais.ProtoMail) | iais creates every list and queue with ZE_COMMAND_LIST_FLAG_IN_ORDER / ZE_COMMAND_QUEUE_FLAG_IN_ORDER (l0/cmdlist.cc:24, :40); T003 window M stamps: the finish starts 2.5-4 us after the down's last end | validated (spec flag + stamps) | P-gate tp_mail |
| A-018 | 2026-12-16 | the reuse rule: card A fills call k + 1 of a box only after its mixer crossing waited for words card B sent after B's finish of call k ended (tp_mail.h:5-8) | `fills = ended` guard on `fill` (ProtoMail) | none yet - a property of the list order plus the tp_wire crossing: to be proved by the tp_wire.h P-gate (not a hardware fact) | open (proof obligation) | P-gate tp_mail |
| A-019 | 2026-12-16 | after a recorded failure, reset() runs only once both cards' lists have completed, so every issued store has performed before zero_own | `reset` guards (ProtoMail) | the engine marks the session broken on any crossing error and every entry point throws until reset() (qwen4exp_tp_engine.cc:520-525, 887, 957, ...); reset() settles running lists first (:457-461) | validated (code reading) | P-gate tp_mail |
| A-018 | 2026-12-16 | (status) the mailbox reuse rule | `Lean2Bean.Iais.ProtoWire.take_after_issue` + A-017 | proved: the wire reader takes call n only after the writer issued call n's flag (every reachable state, under A-020); with A-017 the writer's send of call n follows its finish of call n - 1, so A fills the MoE box for call k + 1 only after B's finish of call k ended | validated (proof, conditional on A-020) | P-gate tp_mail, tp_wire |
| A-020 | 2026-12-16 | a chunk's data words land in the reader's memory no later than its stamp line (`tp.cl:225-236`, `gemm_sm.cl:697, 731, 228-237`: data stores, then the stamp line, a release fence, the flag) - the code does not enforce it, and the documented flag-before-stamp case (`tp.cl:43-45`) shows the release fence does not order stores at the reader | `a020` in `Lean2Bean.Iais.ProtoWire` | none yet. iais's `qwen4exp_tp_wire_test --stress` checks only the state words (timeouts, stale stamps), never the data. Cheapest falsifier: the stress lists with three distinct inputs cycling (so call n - 2's values differ from call n's), each list's sums compared bitwise to that input's clean reference, under the 32 MiB copy load, for minutes | open | P-gate tp_wire; every tp crossing's data |
| A-020 | 2026-12-16 | (status) a chunk's data words land no later than its stamp line | `a020` (ProtoWire) | qwen4exp_tp_wire_test --stress-data 900 s on GPU0+GPU1 under the 32 MiB copy load (bench/runs/t005a-stress-data-20261216T042447Z.log): 81,941 lists, 5,244,224 crossings a card, every one data-checked: 0 mismatches. Detectable by design: crossing i's reference differs from i - 2's in 62 of 62. Rate bound (rule of three): < 5.7e-7 a crossing a card. Caveat: the stress also produced 0 late stamps, while the documented stamp-after-flag case appeared once under DFlash serving, so the stress may not reach the condition that reorders stores | validated (stress), open-risk for the serving regime | P-gate tp_wire |
| A-021 | 2026-12-16 | a work-group runs on one Xe core (its SLM lives there), and a B70 has 32 Xe cores | `cores := 32`, `Keeps` (Lean2Bean.Iais.Fusion) | `clinfo` / `xpu-smi discovery` on GPU0: 8 slices x 4 sub-slices, 256 EUs, 8 threads an EU; OpenCL/Level Zero place a work-group on one sub-slice (shared local memory is per sub-slice) | validated (device query + spec) | T005 step 2, fusion legality |
| A-022 | 2026-12-16 | data a kernel stores to the peer reaches the peer while that kernel still runs, when the kernel then waits for the peer | `out_tpsum_retiled` (Fusion), `gdnBarriers` / `qsaBarriers` leave tp_sum out of the chain | contradicts A-006 as written: A-006 (window M) says the down's mail leaves only at the down's end, yet `q4_moe_finish_mail` stores to the peer and waits for the peer inside one kernel and completes with ~3 us of waiting (DEAD_ENDS no-wait diagnostic). The line between the two cases is unknown. Cheapest test: a two-card kernel that stores a chunk to the peer and then spins on the peer's chunk, against the same with a kernel end between, arrival stamps on both | open | out_proj + tp_sum merge (conditional fusion) |
| A-023 | 2026-12-16 | a launch's work merged beside another launch's (one launch, split by work-group id, or two lists side by side) takes no less time than that launch alone, so a merge saves at most the shorter launch plus one gap | fusion ceilings (T005 step 2 arithmetic) | none yet: cheapest is the merge itself (gemv a‖b beside the qkvz gemm in one launch), timed against the two launches | open | horizontal-merge ceiling |
| A-022 | 2026-12-16 | (status) in-kernel delivery when the sender then waits | `out_tpsum_retiled` (Fusion) | P-020, bench/t005_p2p.cpp, window B: with data -> system release fence -> system-scope atomic flag (the wire's order), card 1 was released while card 0's sending kernel still ran (3.4-9.1 us from card 1's start vs card 0's end 11.6-17.1 us), at 0, 32 and 64 KB; every fused run completed | validated for that pattern (the down's plain-store early mail stays A-006) | out_proj + tp_sum merge |
| A-024 | 2026-12-16 | a work-item's stores to peer memory leave the card when it later issues a system-scope atomic (or the kernel ends); a fence alone does not push them | reconciles A-006 (down, plain stores, leaves at kernel end; P-016 system fence did not help) with A-022 / finish_mail (atomic flag or atomic polling after the stores, delivers in-kernel) | none yet - cheapest: the W early-mail down with one system-scope atomic store after each tile's mail, finish stamps as window M | open | early-mail redesign (would reopen its ceiling), A-006 scope |
| A-025 | 2026-12-16 | a launch boundary in a served (event-free) in-order list costs ~0.5 us; the probe's 1.02 us gap is its own timestamp events | g in the fusion ceilings (T005 step 2-3) | P-018, bench/t005_l0.cc: 1000 dependent empty launches 0.48-0.54 us each without events, device gap 0.97 us with an event a launch; the plain 1-row list: 5.108 ms step over 4.796 ms of launches = <= 0.42 us a boundary with host | validated | T003 rig fact "gap ~1 us" (profiled lists only), fusion ceilings |
| A-026 | 2026-12-16 | an operation's result is ready no sooner than its latency after its last operand; latencies: fma 2.94 ns, shuffle + add 7.87, rsqrt + add 10.74, work-group barrier ~87 (wg 256), L1 22.5, L2 85-96, VRAM 435-495 | `lat` in `Lean2Bean.Iais.CritPath.Sched` / `wdepth` | P-027, bench/t005_lat.cc (unrolled dependent chains; one-lane pointer chase) | validated (microbench) | kernel floor map (T006) |
| A-027 | 2026-12-16 | a work-group holds its core slot for its whole life (no preemption) | `rounds_ge` (CritPath) | Xe hardware thread model; no preemption within a kernel on these lists (spec) | validated (spec) | kernel floor map, the work-round bound |

## A-028 — DPAS latency measured (closes A-026's DPAS gap)  (2026-12-16)
A dependent bf16 DPAS (k16, SIMD16) costs 10.67 ns (P-028); `latB70 .dpas = 1067` in CritKernels.lean. add, mul and
round still take the fma's 2.94 ns (A-026). The shuffle (4.93 ns) and special (7.80 ns) figures are paired
measurements minus an add.

## A-029 — vLLM slot encoding has no unsigned 64-bit wrap in valid allocations  (2026-12-19)
For the common `CP_SIZE = 1` path in `vllm/v1/worker/gpu/block_table.py:398-426`,
valid allocations are assumed to satisfy `block.toNat * block_size.toNat < 2^64` and
`block.toNat * block_size.toNat + offset.toNat < 2^64`. These are the `hmul` and `hadd`
preconditions in `Lean2Bean.VllmSlotEncoding.Bits`.
Status: open-risk. This is a source-level runtime precondition, not a the rig measurement.
Cheapest falsifier: a debug assertion in the slot-mapping/cache path with a large block
product; `slotEncode_wraparound_counterexample` proves that the Lean model wraps at 2^63.
Used by: B-gate `slotMapping_roundtrip`; no serving or speed claim is made.

## A-030 — the hc down kernel's per-row instruction sequence is the build's  (2026-12-20)
Each row's accumulator chain is computed inside the work-group from that row's own activations; no
cross-row communication in the kernel body. q4_hc.cl:933 (DN_MR), 935-937 ("a row's chain and tree
are the one-group build's"), 945-947 ("a row's DPAS dot does not depend on the rows beside it"),
966-968 (r0 = get_group_id(1) * DN_MR), 1032 (acc[m] = 0.0f seed), 1039-1042 (per-row fma chain).
Status: closed by code reading - the kernel structure is visible in the source; no measurement needed.
Used by: BranchDiff `chainOff_leaves`, `rowwise_leaves`, `rowSlots_disjoint`, `rowwise_indep`.

## A-031 — the hardware work-group barrier has positive latency and no arithmetic content  (2026-12-20)
A barrier instruction neither adds nor multiplies; its latency enters the schedule, not the tree.
Op.barrier (CritPath.lean:32); the barrier latency value is the A-026 window's measurement.
Status: open-risk - the "no arithmetic content" half is a hardware semantic fact, not re-measured.
Cheapest falsifier: a barrier instruction that changes a row's output bits; the tree-invariance
theorem rules this out at the model level, so a hardware counterexample would falsify the semantic claim.
Used by: BranchDiff `barrier_tree_invariance` (the hlat hypothesis).

## A-032 — the hardware max instruction returns the non-NaN operand  (2026-12-20)
sub_group_reduce_max / the hardware max instruction return the non-NaN operand (maxps semantics);
"NaN never wins; ties choose the lower id" (df_candidate.cl:2 comment).
Status: open-risk - a hardware semantic fact; the bit-level NaN behavior is proved for rne_bf16 in
Bits.lean, not for the hardware max instruction.
Cheapest falsifier: a NaN lane value changing the sub_group_reduce_max result.
Used by: BranchDiff `sg_reduce_invariance` (the hA032 hypothesis).

## A-030 — status line  (2026-12-20, proof review)
Status unchanged (closed by code reading). Used-by correction: no BranchDiff theorem takes `hA030` as a
binder; it appears in docstrings only (leancheck: "docstring names hA030 but it is not a binder"). The
four cited theorems are lemmas about one model and do not rest on it. See T008 "Review (2026-12-20)".

## A-031 — status line  (2026-12-20, proof review)
Status unchanged (open-risk). Used-by correction: `barrier_tree_invariance` is vacuous (its conclusion
follows from its own `hbar` hypothesis; schedule hypotheses unused) and is retired with
`@[deprecated]`. No theorem currently uses A-031.

## A-032 — status line  (2026-12-20, proof review)
Status unchanged (open-risk). Used-by correction: `sg_reduce_invariance` is stated over an abstract
lattice, takes no `hA032` binder and has no bridge to the kernel's two-step reduce
(df_candidate.cl:36-37). It does not certify the SG 32->16 change. No theorem currently uses A-032.
