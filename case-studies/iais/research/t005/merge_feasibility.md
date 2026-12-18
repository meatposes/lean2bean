# T005 — can independent launches of iais's wide verify lists run side by side? (merge feasibility)

Extracted read-only from `<agent-data>/projects/iais/src/.claude/worktrees/l2b-opt/` on 2026-12-16.
Citations are `file:line`; `src/`-relative unless the path starts with `docs/` (worktree root
`../docs/`). Shape set is q4m (Qwen4-35B-A3B) under `--parallel tp`: the wide (5..8-row) verify
lists are the tp card's `ListKind::Wide` lists, M = 5..8 (`runtime/qwen4exp/qwen4exp_tp_engine.cc:195-219`,
built per card; `kDfRows = 8` at `src/kernels/qwen4exp_kernels.h:1219`). Card shapes: qkvz N = 6144,
qkvg N = 4608 (2*8*256 + 2*1*256), idx N = 640 ((4+1)*128), FA heads 8 q / 1 kv, GDN 8 k / 16 v
(`src/kernels/CMakeLists.txt:5109-5126` `_qh = QH/2` etc.).

---

## Q1 — How the lists are built

### List type and flags

- The captured list is `l0::CmdList::regular(ctx)` with default ordinal 0 (`Walk` ctor,
  `src/runtime/qwen4exp/qwen4exp_capture.cc:56`): `ze_command_list_desc_t` with
  `commandQueueGroupOrdinal = 0`, `flags = ZE_COMMAND_LIST_FLAG_IN_ORDER`
  (`src/l0/cmdlist.cc:37-45`). `CapturedStep::list` is documented "closed, in-order"
  (`src/runtime/capture.h:56-57`); regular lists are "recorded once, closed and replayed by
  Queue::execute for decode" (`src/l0/cmdlist.h:10-12`).
- Execution: one `l0::Queue` per card, `ordinal = 0`, `index = 0`, asynchronous
  (`src/l0/queue.cc:7-15`; `src/runtime/qwen4exp/qwen4exp_tp_card.h:85`). `Card::run` submits
  `ctl_in` + the step list(s) + `ctl_out` in ONE `zeCommandQueueExecuteCommandLists` with the card's
  fence (`src/runtime/qwen4exp/qwen4exp_tp_card.h:136-141`).

### What `launch()` appends

- `Walk::launch(k, gx, gy, gz)` (`qwen4exp_capture.cc:462-475`): if `spec_.prof`, it first creates a
  profiling `l0::Event` (465-469) and passes it as the signal; then
  `step_.list.launch(k, gx, gy, gz, signal)` → `zeCommandListAppendLaunchKernel(l_, k.handle(), &gc,
  signal ? signal->handle() : nullptr, 0, nullptr)` (`src/l0/cmdlist.cc:69-73`). No barriers, no
  waits, no event resets from `launch()` itself.
- The signal event only observes: `d.wait = 0; // nothing in the list waits on these; they only
  observe.` (`src/l0/event.cc:54-59`; also `src/l0/cmdlist.h:29-33`: "a profiled list runs the same
  commands in the same order as an unprofiled one"). In production (no `spec_.prof`) the launch is a
  bare `zeCommandListAppendLaunchKernel` with null signal.
- `kernel()` (before each launch) looks up/creates the `l0::Module` by variant name and the
  `l0::Kernel` by entry, sets the work-group size (`qwen4exp_capture.cc:450-461`).

### Non-launch commands in the wide verify lists

On a tp card the Control copies are NOT inside the captured list: `Card::run` puts `ctl_in` /
`ctl_out` (immediate copy lists) around it in the same queue execution
(`src/runtime/qwen4exp/qwen4exp_tp_card.h:88-92, 136-141`). (The single-card engine instead sets
`buffers.control_host` (`src/runtime/qwen4exp/qwen4exp_engine.cc:42`) and the walk appends Control
copies inside the list at start/end (`qwen4exp_capture.cc:60, 148`) — not the tp path.)

Everything else the wide list can contain between launches, with conditions:

| command | where | when / why |
|---|---|---|
| `wait_event(b_->ple_ready)` | `qwen4exp_capture.cc:757-758`, before the `q4_ple_gather` launch | only if the PLE table is host-staged (`b_->ple_stage` set, `--n-gram-location ssd`; engine wires `ple_ready` on both cards at `qwen4exp_tp_engine.cc:93-99`); waits the host's staged rows landing (host signals at `qwen4exp_tp_engine.cc:548`) |
| `reset_event(ch.done)` | `qwen4exp_capture.cc:1293` | only in the CPU-experts build (`spec_.cpu`, `wide_cpu` lists: `qwen4exp_tp_engine.cc:188-193, 1303-1311`) |
| `barrier_signal(ch.ready)` | `qwen4exp_capture.cc:1306`, after `q4_route` | CPU-experts only: signals the CPU that x/route are ready |
| `wait_event(ch.done)` | `qwen4exp_capture.cc:1406` (wide path `moe_wide`; narrow path 1326) | CPU-experts only: device waits the CPU's sums before `q4_moe_down` |
| `copy(H → mb.hh_row(1))` | `qwen4exp_capture.cc:1697` (`head_kv_pass`) | card 1 only (the MTP head is wholly card 1's, `qwen4exp_tp_engine.cc:61-63`), at the end of the wide verify list (`qwen4exp_capture.cc:99-100`) |
| `copy(H → h_tap)` | `qwen4exp_capture.cc:511-513` | diagnosis only, single-card engine (`src/runtime/qwen4exp/qwen4exp_capture.h:111-113`; set at `qwen4exp_engine.cc:1383`); never in tp lists |

For a plain GPU-only wide verify list on a card, the captured list contains **zero** non-launch
commands; ordering is entirely the IN_ORDER flag. The commit list (`wide_commit`,
`qwen4exp_capture.cc:975-1019`) also contains none ("no Control copies: the device's Control is not
read, so the list may run before any other", 1017) and rides the same submission as the verify list
(`qwen4exp_tp_engine.cc:571-583`).

---

## Q2 — Call sites, buffers, hazards

Order within a GDN/QSA layer (`layer()`, `qwen4exp_capture.cc:668-700`): `hc(hc_attn)` (combine →
hc_down → up_mix, which WRITES `b_->x`, 553-566) → `df_tap(l-1)` if `taps_at_read` (680-681) →
`gdn()` or `qsa()` → `hc(hc_mlp)` → `moe()`.

### GDN layer — `gdn()`, `qwen4exp_capture.cc:834-858`

1. **`gemm_sm` qkvz** — `linear(*L.gdn_qkvz, b_->x.ptr(), b_->partials)` (837) → int4 path
   `qwen4exp_capture.cc:628-661`: kernel = `gemm_sm_variant(M, t)` / entry `gemm_sm` / WG
   `gemm_sm_wg_size` = 256 (645-648; `src/kernels/kernels.h` `gemm_sm_wg_size` = 16·2·8, and
   `src/kernels/gemm_sm.cl:107-118,146-148`: NSGN 2, KSL 8, SG 16).
   Args as bound: `arg0 = w.mem.ptr()` (int4 qkvz weights), `arg1 = w.scales->ptr()`,
   `arg2 = b_->x.ptr()`, `arg3 = b_->partials.ptr()` (649-652). Grid
   `(6144/32 = 192, gemm_sm_grid_y = S = 1)` (657-658; tuning row `src/kernels/kernels.h:371`
   `{2048, 6144, 1, 0, …, kSmWide16, …, ordered}`; build `src/kernels/CMakeLists.txt:3967-3969`
   `KO MG G256 B2D` → `SPLITK=2 DEQ=1 BLK2D=1` + `-cl-intel-256-GRF-per-thread`).
   **reads** `b_->x` + weights/scales; **writes** `b_->partials` slice 0.
2. **`gemv_bf16` a‖b** — `ab_linear(*L.gdn_ab)` (838) → `qwen4exp_capture.cc:864-880`: tiling
   `{16,16}` for N = 128 (668-669; `src/kernels/CMakeLists.txt:3581` builds
   `gemv_bf16_M{5..8}_K2048_N128_C16_S16`), `tiles = ceil(2·16/16) = 2` (869), row-group off under tp
   (871), kernel WG = `t.cols * t.ksplit` = 256 (872).
   Args: `arg0 = w.mem.ptr()`, `arg1 = b_->x.ptr()`, `arg2 = b_->ab.ptr()` (873-875). Grid `(2)`
   (876-879) — covers the first 32 columns of the padded N128 row only (860-863 comment).
   **reads** `b_->x` + weights; **writes** `b_->ab`.
3. Consumer: `gdn_step` reads `b_->partials` (arg1) and `b_->ab` (arg2) (890-898).

**Hazard check:** writes `{partials}` vs `{ab}` — disjoint; both only READ `b_->x` (written earlier by
up_mix in the same list). No write-write, no write-read. Independent.

### QSA layer — `qsa()`, `qwen4exp_capture.cc:1202-1264`

`idx` = `b_->wide_idx_layer(l)` for a wide single-request list (1205).

1. **`gemm_sm` qkvg** — `qsa_proj()` 1037-1045 → `linear(*L.qsa_qkvg, b_->x.ptr(), b_->partials)`
   (1040): same arg pattern as above (649-652), out = `b_->partials`. Grid
   `(4608/32 = 144, S = 2)` (657-658; tuning row `src/kernels/kernels.h:372`
   `{2048, 4608, 2, 0, …, kSmWide16, g256_from 16, ordered}`; build
   `src/kernels/CMakeLists.txt:3968` `KO MG B2D G256_FROM 16` → no GRF option at M 5..8).
   **reads** `b_->x`; **writes** `b_->partials` (2 slices).
2. **`gemv_bf16` idx** — 1041-1043: `bf16_linear(L.qsa_idx->mem.ptr(), K, 640, b_->x.ptr(), idx, …)`
   → `bf16_linear` `qwen4exp_capture.cc:585-597`: tiling `{16,16}` (640/64 = 10 < 32;
   `src/kernels/CMakeLists.txt:4236-4252` `q4_set_bf16` → `add_gemv_bf16_variant(MM 2048 640 16 16)`
   at 4612, defines `M K N COLS_PER_WG=16 KSPLIT=16`, 154-165). Args: `arg0 = w`, `arg1 = x`,
   `arg2 = idx` (590-592). Grid `(640/16 = 40)` (596). **reads** `b_->x`; **writes** the wide-idx
   rows `b_->wide_idx_layer(l)`.
3. **`attn_prep_kv8`** — `qsa_prep()` 1069-1072 → `attn_prep()` `qwen4exp_capture.cc:1076-1097`:
   binary `attn_prep_M{5..8}_Q8KV1_KV8` (card() → `tp_attn_prep_variant`,
   `src/kernels/qwen4exp_kernels.h:398-400`; build `src/kernels/CMakeLists.txt:5274-5276`:
   `CTRL_DEFINES QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M QKV_S=2 FA_Q_HEADS=8 FA_KV_HEADS=1`, no GRF
   option). Args: `0 = ctrl_`, `1 = b_->partials.ptr()`, `2 = L.qsa_small->ptr()`, `3 = part_.rope->ptr()`,
   `4 = b_->attn_q.ptr()`, `5 = b_->attn_gate.ptr()`, `6 = t.k` (`b_->k_layer(l)`), `7 = t.v`
   (`b_->v_layer(l)`), `8 = t.ks`, `9 = t.vs` (1081-1091). Grid `(c_.q_heads + c_.kv_heads = 9, M)`
   (1096). **reads** `b_->partials`, `qsa_small`, `rope`, `ctrl`; **writes** `b_->attn_q`,
   `b_->attn_gate`, `kv_k`, `kv_v`, `k_scale`, `v_scale`.
4. **`q4_qsa_prep`** — `idx_prep()` `qwen4exp_capture.cc:1100-1113`: binary
   `q4_qsa_M{5..8}_T512_W1024_PF_I4H_LD640` (`wide_qsa_variant`,
   `src/kernels/qwen4exp_kernels.h:1221-1223`; build `src/kernels/CMakeLists.txt:4711-4714`:
   `M TOPB=512 SEL_WG=1024 QSA_PF=1 SCORE_R=4 QSA_I4H=1 QSA_IDX_LD=640` + CTRL defines, no GRF
   option). Args: `0 = ctrl_`, `1 = idx` (wide-idx rows), `2 = L.qsa_small->ptr()`, `3 = rope`,
   `4 = b_->idx_q.ptr()`, `5 = t.tail`, `6 = t.keys` (1103-1109). Grid `(d_.idx_heads + 1 = 5, M)`
   (1112). **reads** the idx rows, `qsa_small`, `rope`, `ctrl`; **writes** `b_->idx_q`, the tail ring,
   `idx_keys` (compressed keys, `src/kernels/qwen4exp/q4_qsa.cl:9-30`).

**Hazard check (all four pairwise):** write sets `{partials}`, `{wide_idx}`, `{attn_q, attn_gate,
kv_k, kv_v, ks, vs}`, `{idx_q, tail, idx_keys}` are pairwise disjoint; shared reads (`x` in 1-2,
`qsa_small`+`rope` in 3-4) are read-only. The only edges are producer→consumer: qkvg→attn_prep
(partials) and idx-gemv→idx_prep (wide_idx), which the list order already provides. So both
"independent" pairs are safe, and in fact all four are pairwise hazard-free.

Scratch reuse: `b_->partials` is rewritten by each layer's next gemm (out_proj etc.) and by the next
layer — safe only because the list is strictly ordered; within a layer exactly one launch writes it.
`b_->ab` is written only by the a‖b gemv. The wide-idx rows are per-layer (`wide_idx_layer(l)`).

### Tap layers — `df_tap()`, `qwen4exp_capture.cc:528-539`

Called from `layer()` 680-681 (q4m: `taps_at_read` true, `src/kernels/qwen4exp_kernels.h:448`), AFTER
the layer's `hc(hc_attn)` up_mix wrote `b_->x` (553-566), and BEFORE the attention projections.
Binary `tap_mean_H2048_HC1` (`tap_mean_variant(sh, 1)`; build `src/kernels/CMakeLists.txt:6731`,
defines `H=2048 HC=1`). Args: `0 = b_->x.ptr()` (read, 532-534), `1 = spec_.df_taps + layer offset`,
`2 = M_`, `3 = out_stride` (534-537). Grid `(2048/256 = 8, M)` (538).
**reads** `b_->x`; **writes** its slice of the drafter's taps buffer.

**Hazard check vs the qkvz gemm:** both read `b_->x`; writes `{taps slice}` vs `{partials}` —
disjoint. Independent.

---

## Q3 — Existing concurrency

1. **Two cards' executes overlap via a host thread (the only within-step concurrency).**
   `SideThread` ("the tensor-parallel engines submit card 1's list here while the caller submits card
   0's, so the two executes … overlap", `src/runtime/side_thread.h:13-17`); used in `execute_pair`
   (`qwen4exp_tp_engine.cc:567-607`: side_.start at 577-581, card-0 run at 583, join at 590). Join:
   `side_.join()` + per-card fence waits (`qwen4exp_tp_engine.cc:550-555, 590`). Measured numbers in
   the header comment (`side_thread.h:45-52`, lean2bean P-007).
2. **Multiple lists in one queue execution** (in-order within the queue): `Card::run` ctl_in + list +
   ctl_out (`src/runtime/qwen4exp/qwen4exp_tp_card.h:136-141`); commit list + wide list
   (`qwen4exp_tp_engine.cc:579-583`); the row-cards' ctl block (`qwen4exp_tp_engine.cc:1811-1818`).
3. **Copy-only engine beside compute.** `CmdList::immediate_copy` — "An asynchronous in-order
   immediate list on the device's copy-only engine … its copies run beside the compute lists"
   (`src/l0/cmdlist.h:18-21`; `src/l0/cmdlist.cc:32-35`; engine enumeration
   `src/l0/context.cc:190-202`). Used by prefill (`src/runtime/qwen4exp/qwen4exp_tp_prefill.cc:71-72`;
   `src/runtime/prefill/tp_prefill.cc:33` "B70 (every B70 shows ordinal 1, COPY-only, one queue)",
   104-105; `src/runtime/qwen4exp/qwen4exp_prefill.cc:1967-1968`) and snapshots
   (`qwen4exp_tp_engine.cc:853-857`). Documented effect: `docs/15-step-anatomy.md:116-117` ("while
   chunk A's half crosses to the other card on the copy engine, the compute engine runs chunk B's
   unit"), `docs/17-running-models.md:731-732`.
4. **No second compute queue exists.** `l0::Queue` is always `ordinal = 0`, `index = 0`
   (`src/l0/queue.cc:7-15`); every `Card` owns one queue (`qwen4exp_tp_card.h:85`); no code path
   passes a non-zero compute ordinal anywhere in `src/` (the only non-zero ordinals are copy-engine
   ones). Several requests are serialized by `run_mu_` ("another request's lists are not on the
   cards", `qwen4exp_tp_engine.cc:527, 1765`).
5. **Cross-device event joins.** `SyncEvent` pools (`src/l0/sync_event.cc:14-35`;
   `src/l0/cmdlist.h:36-44`): `draft_ev` — card 1 signals via `barrier_signal` after its up_mix
   (`qwen4exp_capture.cc:1541`), card 0's `draft_head_half` waits (`qwen4exp_capture.cc:1796`;
   wiring `qwen4exp_tp_engine.cc:107-112`). `ple_ready` (host-signalled, `qwen4exp_tp_engine.cc:95-99,
   548`; list waits `qwen4exp_capture.cc:758`). Drafter's `x_ready_`/`c_ready_`
   (`src/runtime/dflash/dflash_drafter.cc:303-315, 361-362`).
6. **CPU experts overlap the device list.** `reset_event`/`barrier_signal(ch.ready)`/`wait_event(ch.done)`
   (`qwen4exp_capture.cc:1293, 1306, 1326, 1406`) — the CPU computes while the card runs the rest of
   the list; the join is the in-list `wait_event`.
7. **Drafter beside target: no.** `draft_tap` (`qwen4exp_tp_engine.cc:1070-1103`) submits the
   drafter's layers (card 0) and head (card 1) — the two callbacks run sequentially on the caller
   thread (`dflash_drafter.cc:355-368`), overlapping only device-to-device like (1); join = both
   fences (1094-1095). The target's verify runs afterwards, not beside the drafter (1098-1102 copies
   `cur_token` back first). A rejected-idea comment on this boundary: driving reads ahead of the
   draft crossing caused stale chunks — `qwen4exp_tp_engine.cc:1454-1456`.
8. **TP kernels themselves are the concurrency mechanism between cards:** send-folded gemm writes
   the peer's landing with stamps (`src/kernels/gemm_sm.cl:717-737` GEMV_TP_SEND), `tp_sum` spins on
   the peer's flags (`src/kernels/tp.cl:428-450` per the previous extraction); failure join = fences +
   `check_crossings` (`qwen4exp_tp_engine.cc:550-556`).

Nothing in iais overlaps two kernels on ONE device's compute queue today; every within-device
ordering is the IN_ORDER flag.

---

## Q4 — One merged kernel: what blocks each pair

### `gemm_sm` qkvz (N6144) vs qkvg (N4608)

Shared: same source/entry (`src/kernels/gemm_sm.cl:375`), `reqd_work_group_size(WG,1,1)` +
`intel_reqd_sub_group_size(SG)` with SG 16, WG = 16·2·8 = 256 for both (`gemm_sm.cl:107-118,146-148,
353-354`; `src/kernels/kernels.h` `gemm_sm_wg_size`). Same defines: `SPLITK=2` (KO), `DEQ=1` (MG),
`BLK2D=1` (B2D) (`src/kernels/CMakeLists.txt:3967-3969` → `add_gemm_sm_variant`,
`src/kernels/CMakeLists.txt:3826-3860` region). No file-level FP_CONTRACT pragma in gemm_sm.cl; the
only `#pragma OPENCL FP_CONTRACT OFF` is inside the INK_ATTN_POST block (`gemm_sm.cl:703`), which is
off for these builds (`gemm_sm.cl:65` guard) → **not** a blocker.

Blockers:
- **N and S are compile-time** and load-bearing everywhere: grid x = N/32, grid y = S
  (`kernels.h` `gemm_sm_cols`/`gemm_sm_grid_y`; capture `qwen4exp_capture.cc:657-658`), the output
  index `out[(s*M + m)*N + n]` (`gemm_sm.cl:745` region), the weight-group math `G = K/64`,
  `G_PER_S = G/S` (`gemm_sm.cl:148-151`). A merged kernel needs runtime N/S per branch. Precedent
  that group-id dispatch with runtime `columns` exists in this same kernel under QKV_NKV
  (`gemm_sm.cl:398-430`), but define combinations are policed (`gemm_sm.cl:138-140`).
- **GRF mode differs**: qkvz's line carries `-cl-intel-256-GRF-per-thread` at every M (`G256`,
  CMakeLists 3967); qkvg only from M 16 (`G256_FROM 16`, 3968). GRF is bitwise-neutral ("GRF changes
  who holds a value, not the value", `src/kernels/kernels.h:178-180`), so adopting 256 GRF for qkvg
  would not change results — but it is a per-binary ocloc option; a merged binary has one.
- **SLM shape differs via ORD_ROUNDS**: `ORD_ROUNDS = (G_PER_SG >= 4)` (`gemm_sm.cl:176`); qkvz
  G_PER_SG = (2048/64/1)/8 = 4 → 1 (`__local float8 term[2][KSL][NSGN][RB][SG]`, 458-461); qkvg
  G_PER_SG = (2048/64/2)/8 = 2 → 0 (`__local float8 term[G_PER_S][NSGN][RB][SG]`, 464-465). A merged
  kernel carries both arrays or the larger.

No work-group-size or sub-group conflict; no FP_CONTRACT conflict.

### `gemv_bf16` N128 (a‖b) vs N640 (idx)

Shared: same source/entry (`src/kernels/gemv_bf16.cl:149`), same tiling `{16,16}` → COLS_PER_WG 16,
KSPLIT 16, SG 16, WG_N 256 (`gemv_bf16.cl:71-77, 131-132`); same M (5..8) and K (2048) in one list;
`BF16_XREG` defaults to 1 for both (K8_PER_SG·8 = 128, M ≤ 8: `gemv_bf16.cl:127-133`); same
`__local float red[SG_PER_WG][M][SG]` (`gemv_bf16.cl:157`); no FP_CONTRACT pragma anywhere in the
file; no GRF option on either build (`CMakeLists.txt:3581`, `4247-4255` — `add_gemv_bf16_variant`
passes no OPTIONS, 154-165).

Blockers: essentially one —
- **N is compile-time**: the grid is N/COLS_PER_WG (a‖b launches only `tiles = 2` WGs covering 32 of
  the padded 128 columns, `qwen4exp_capture.cc:866-879`; idx launches 40, `qwen4exp_capture.cc:596`),
  the output stride is `out[m*N + n]` (`gemv_bf16.cl:276, 278, 292, 294`), and `N % COLS_PER_WG` is
  `#error`-guarded (`gemv_bf16.cl:79-81`). Weight tile addressing uses only K
  (`w + n_tile*K8*128 + …`, `gemv_bf16.cl:176`), so the two weight pointers would just be two
  arguments. A merged kernel = 42-WG grid, `get_group_id(0) < 2` branch, runtime N/out-stride per
  branch. No WG/SG/GRF/FP_CONTRACT/SLM conflict.

### `attn_prep_kv8` vs `q4_qsa_prep`

- `attn_prep_kv8`: `reqd_work_group_size(KV8_WG=256)` + `intel_reqd_sub_group_size(KV8_SG=32)`
  (`src/kernels/kv8.cl:518-520`; KV8_WG 256 at `kv8.cl:189`, KV8_SG 32 at `kv8.cl:207`);
  `__local float red[256]`, `nrm[HD=256]`, `xch[KV8_XCH = 256 + 4·(256/32) = 288]`
  (`kv8.cl:553-555, 208`). No FP_CONTRACT pragma in kv8.cl.
- `q4_qsa_prep`: `reqd_work_group_size(WG_PREP,1,1)` with WG_PREP = IDX_DIM = 128
  (`src/kernels/qwen4exp/q4_qsa.cl:263, 195, 112-113`); NO `intel_reqd_sub_group_size` attribute;
  `__local float v[128], red[128]` (`q4_qsa.cl:292`); file-level
  `#pragma OPENCL FP_CONTRACT OFF` (`q4_qsa.cl:71`).

Blockers (hard):
- **Different required work-group sizes (256 vs 128)** — one kernel has one `reqd_work_group_size`;
  q4_qsa_prep's lane-per-dim algorithm is written against WG = IDX_DIM = 128 (`q4_qsa.cl:195, 292`).
- **Sub-group size 32 vs unspecified** — merging forces one sub-group choice onto the other kernel;
  q4_qsa_prep's effective sub-group width at build time is not pinned by any attribute or CMake
  option (UNKNOWN below).
- **FP_CONTRACT OFF (q4_qsa.cl) vs default (kv8.cl)** — a merged file would apply one contraction
  mode to both kernels' code unless the pragma is re-scoped, which is a kernel-code change (excluded
  by the bitwise-identical constraint).
- Define namespaces do not collide fatally (KV8_PREP/QKV_S/FA_* vs QSA_PF/SCORE_R/QSA_IDX_LD/TOPB/
  SEL_WG) but every one is compile-time; SLM usage differs (553-555 vs 292).

---

## Q5 — Out-of-order / multi-engine / concurrency discussion in iais

Measured, recorded positions (all say the list is in-order, or record a rejected idea):

- `src/l0/cmdlist.cc:41` — regular lists: `d.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;`
- `src/runtime/capture.h:57` — `l0::CmdList list; // closed, in-order`
- `src/kernels/prefill/pf_probe_chain.cl:10-14` — "…an out-of-order or concurrent pair loses or
  duplicates an increment. That is the empirical proof behind `ZE_COMMAND_QUEUE_FLAG_IN_ORDER` in
  src/sycl/context.cc, and the property `gdn_chunk`'s ten launches rest on."
- `src/kernels/prefill/pf_gdn_conv.cl:25-27` — "…because the read happened in a previous launch and
  the list is in-order (`src/sycl/context.cc` sets ZE_COMMAND_QUEUE_FLAG_IN_ORDER; the 1024-launch
  chain in tests/prefill/context_test.cc is the empirical check)."
- `docs/15-step-anatomy.md:20-21` — "It is one in-order Level Zero command list (a recorded sequence
  of kernel launches the driver can resubmit without the host rebuilding it), with every argument
  baked in."
- `docs/12-kernels.md:1194` — "…every GEMM is one of the engine's own OpenCL C kernels on the same
  in-order command list as everything else"; `docs/12-kernels.md:1211-1215` — "one int4 linear, on
  one in-order list … the pair alternates on the in-order list with no host wait between the two".
- `docs/05-perf-model.md:131-132` — "The Level Zero prefill backend, the engine's own DPAS GEMM and
  slab dequant on one in-order command list, replaced an earlier backend built on sycl-tla…".
- `src/cli/b70_decode.cc:409-413` — "One queue for both lists: the ingestion and the measured replays
  go through the same ordering domain the Engine would use, so nothing about the measurement depends
  on a second queue landing somewhere else."
- The only concurrency iais ships: the copy engine beside compute (`src/l0/cmdlist.h:18-21`;
  `src/runtime/prefill/tp_prefill.cc:33` "B70 (every B70 shows ordinal 1, COPY-only, one queue)";
  `docs/15-step-anatomy.md:116-117`; `docs/17-running-models.md:731-732` "Two chunks are in flight,
  each one's sums crossing on the copy engine beside the other's compute"), the two-card SideThread
  overlap (`src/runtime/side_thread.h:13-17, 45-52`), and the CPU-expert hand-off
  (`qwen4exp_capture.cc:1293-1306, 1406`).
- Rejected-idea records relevant to side-by-side execution: the pre-read beside draft crossings
  (`qwen4exp_tp_engine.cc:1454-1456`, "3 stale chunks in one served tp MTP run"); HC_TAIL measured
  slower at 5-8 rows (`src/kernels/qwen4exp_kernels.h:99-104` region comment); gemv_bf16's
  "measured and rejected, in situ, 2026-08-25 … Do not re-derive either idea from first principles"
  (`src/kernels/gemv_bf16.cl:48-58`).

**No code, comment or doc found that discusses non-in-order command lists, multiple CCS/compute
engines, or running two kernels concurrently on one compute queue.** The absence is itself the
finding: every mechanism above joins with fences, in-list waits, or host threads — never with an
out-of-order list.

---

## UNKNOWN

1. **q4_qsa_prep's effective sub-group size at build time.** No `intel_reqd_sub_group_size` attribute
   (`q4_qsa.cl:263`) and no sub-group option on its CMake line (`CMakeLists.txt:4712-4714`); the
   compiler picks. Matters only for the merge question in Q4 (a merged kernel would pin one).
2. **Whether the driver/hardware would actually co-run two kernels if a list were made
   non-IN_ORDER.** No such list, flag or test exists in the tree; everything recorded (Q5) asserts
   in-order behavior from the flag, not from a measured co-scheduling rate.
3. **The exact `foreach(MM …)` list of `add_q4_shape_set` that builds
   `gemv_bf16_M{5..8}_K2048_N640_C16_S16` and `q4_qsa_M{5..8}_…_PF_I4H_LD640`.** The guards
   (`CMakeLists.txt:4711` `MM GREATER 4`) and the bound names (from `qwen4exp_kernels.h:1221-1223`,
   `4612`) are verified; the loop's MM list line was not read.
4. **Whether the deployed cmake cache has B70_KV8 ON** (i.e. the wide list binds `attn_prep_kv8`
   rather than plain `attn_prep`). The brief states attn_prep_kv8; the cache was not inspected.
5. **Which CMake target actually builds `gemv_bf16_M{5..8}_K2048_N128_C16_S16` under B70_TP** —
   `CMakeLists.txt:3581` (single-card q4m block) and the `q4_set_bf16` dedup rule ("a name some block
   already builds is that block's", `CMakeLists.txt:4225-4226`) both could; the bind names match
   either way.