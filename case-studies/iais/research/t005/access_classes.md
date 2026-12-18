# T005 step 1 — access classes of iais's verify-list kernels

Extracted read-only from `<agent-data>/projects/iais/src/.claude/worktrees/l2b-opt/src/` on 2026-12-16.
Citations are `file:line` relative to that `src/` root (kernels under `kernels/`, capture in
`runtime/qwen4exp/qwen4exp_capture.cc`).

**What the lists are.** The skeleton's 8-row/5-row lists are ONE tensor-parallel card (rank 0,
`tp_cross_..._R0_sum_W32` skeleton line; `card()` binaries `gemm_sm_..._tp`, `gdn_step_defer_..._GK8V16_G1`
= card's 8 k / 16 v GDN heads, `attn_prep_M8_Q8KV1_KV8` = card's 8 q / 1 kv head) of shape set
**q4m** (`kernels/qwen4exp_kernels.h:122`: hidden 2048, 4 hc streams, hc_low 256, 16 q / 2 kv heads,
head_dim 256, GDN 16 k / 32 v heads, 4 idx heads x 128, 256 experts top-8, inter 512, PLE 16x128,
vocab 248320; card halves heads/inter/vocab). `hc_down_rows(kQwen4Moe) == 272` asserted at
`kernels/qwen4exp_kernels.h:143`. Grids below are the capture launch's, with q4m/M8 and M5 values
substituted; M5 differs only where noted. Read classes: `own` / `row` / `all` / `gather` per the brief.

The skeleton's "prologue" (7 launches) maps to `embed()` (capture:477-484) plus the FINAL mixer/head
path (`mixer_and_head()` capture:1523-1544, `head_linear` capture:1550-1574, `head_pick`
capture:1577-1607): combine `_Y` folds the last layer's MoE output, down is N256 (no inject), up_mix
has no `_I`, then the int8 head and argmax. The `_E` / `_X` / `_Y_NN` combines, `q4_ple_gather`,
`gemv_bf16_N10240`, `q4_pf_ple_gate`, `tap_mean` are bound by the 5 "19-launch" (PLE/drafter) layers
that the skeleton does not expand; rows for them come from `unique_binaries` + `ple()`/`df_tap()`
capture sites. Layer composition of those 5 layers: UNKNOWN (skeleton gives counts only,
`launch_skeleton.json` per_layer_counts).

`reduction` (col 6) answers: does one work-group's output need a reduction over data other work-groups
OF THE SAME LAUNCH produce/read? All in-work-group trees (K-slice SLM trees, norm trees) are noted but
count as "no".

---

## GDN layer (18 launches) and QSA layer (23 launches), prologue

### 1. embed_gather — `embed_gather_M{8,5}_D2048`

| col | fact |
|---|---|
| source | entry `kernels/embed_gather.cl:47` (`m = get_group_id(1)`:50); capture:479-483 |
| grid/ownership | (1, M), WG 256 (`kEmbedWg`, capture:41,479). One WG = one row m: whole 2048-wide embed row (8/lane). |
| reads | `ctrl` `own` (CTRL_CUR+m, embed_gather.cl:47-51); embed table `gather` (row by token id; under tp the table is `tp_->embed`, capture:481) |
| writes | `b_->x` row m, `own` (one WG = whole row) |
| reduction | no (one WG per row; nothing to merge) |
| depends | first launch; token id from host-written Control — no previous-launch data dependency |
| cross-card | no |
| notes | grid (1, M) comment capture:477 |

### 2. q4_hc_combine_norm `_Y` — `q4_hc_combine_norm_M{8,5}_Y_D2048L256`

| col | fact |
|---|---|
| source | entry `kernels/qwen4exp/q4_hc.cl:184` and `:310` (two #if forms; `s = get_group_id(0)` q4_hc.cl:214/313, `m = get_group_id(1)` :192/314); header q4_hc.cl:15-25; capture:490-514 (`launch(k, d_.hc, M_)` capture:513) |
| grid/ownership | (4, M), WG 256 (`kHcWg` qwen4exp_kernels.h:70). One WG = one (stream s, row m): folds y into H[s] then grouped-norm → xn[s] over the stream's 2048 (q4_hc.cl:22-25). |
| reads | `b_->H` row m stream s `own`; `b_->y` row m `all` (2048 cols); `b_->inj[m*4+s]` `own`; norm_w `own` (stream slice) |
| writes | `b_->H` (s,m) `own`; `b_->xn` (s,m) `own` |
| reduction | no — "One work-group owns one (stream, row): no cross-work-group dependency" (q4_hc.cl:24-25); norm tree in-WG (q4_hc.cl:22-23) |
| depends | (b): y row m produced by the 8 finish_mail WGs of the previous MoE (finish_mail grid (8, M), row 24 below); H[s] written by the same (s,m) WG of the previous layer's combine (own) |
| cross-card | no |
| notes | `_Y` = HC_SRC 2 (q4_hc.cl:20). The wide lists' first combine per layer runs normed `_Y` via the y-maker's tail when `tail_` is set (q4_hc.cl:25-26, capture:491-499) — in these lists it runs as its own launch |

### 3. q4_hc_combine_norm `_S1` — `q4_hc_combine_norm_M{8,5}_S1_D2048L256`

| col | fact |
|---|---|
| source | entry q4_hc.cl:184/310 (same as row 2); `_S<S>` = HC_SRC 1, y = rne(sum of SRC_S slices) ascending (q4_hc.cl:18); capture:490-514 with `src = HcSrc::Slices` → sp = `b_->partials` (capture:502) |
| grid/ownership | (4, M), WG 256; same ownership as `_Y` |
| reads | `b_->H` (s,m) `own`; `b_->partials` slice 0 [1][M][2048] row m `all` (SRC_S=1: `slices_ = 1` set in cross(), capture:407); `b_->inj` `own`; norm_w `own` |
| writes | `b_->H`, `b_->xn` `own` |
| reduction | no (q4_hc.cl:24-25) |
| depends | (b): partials row m produced by the 16 tp_sum WGs (row 17 below) |
| cross-card | no |
| notes | `_S1` because the send-folded gemm_sm (row 12) writes ONE slice (out_s 1 via wg knob, kernels.h:373) and tp_sum folds both cards into it |

### 4. q4_hc_combine_norm `_E` / `_X` / `_Y_NN` (unique_binaries only; 19-launch layers)

| col | fact |
|---|---|
| source | variants from `hc_combine_norm_variant(M, src, slices, norm, sh)` (qwen4exp_kernels.h:231-247 region); `_E` HC_SRC 0 (embed row), `_X` HC_SRC 3 (nothing pending), `_NN` HC_NORM 0 (no xn) — q4_hc.cl:16-23; capture:500-503 (`_X` reads nothing: sp unused; `_NN` passes no norm weight, capture:508) |
| grid/ownership | (4, M), WG 256, same as row 2 |
| reads | `_E`: `b_->x` row m `all` (embed's whole row); `_X`: none; `_Y_NN`: `b_->y` row m `all` |
| writes | `_E`/`_Y_NN`: `b_->H` (s,m) `own` (+ xn for `_E`); `_X`: H only, no fold; `_Y_NN`: no xn |
| reduction | no |
| depends | `_E`: (a) — embed's single WG per row produced the whole x row; `_Y_NN`: (b) as row 2; `_X`: n/a |
| cross-card | no |
| notes | `_Y_NN` is the PLE prologue's combine (capture:731-732: `combine(src_, false, nullptr)`); `_X` = PLE block output already in H / two-card hand-off landing (q4_hc.cl:21) |

### 5. q4_hc_down_i8 (layer, inject) — `q4_hc_down_i8_M8_N272_KS32_A_R4_D2048L256` / `q4_hc_down_i8_M5_N272_KS32_A_D2048L256`

| col | fact |
|---|---|
| source | entry q4_hc.cl:959 (`n = get_group_id(0)*16 + lane`:964, `r0 = get_group_id(1)*DN_MR`:966, tile:969); ownership header q4_hc.cl:46-49; DN_MR q4_hc.cl:921-926, `hc_down_i8_mr` kernels.h:278 (M8→4, else 0); capture:568-582 (`launch(k, o.down_n/16, mr ? M_/mr : 1)` capture:582) |
| grid/ownership | (17, M8: 2 / M5: 1), WG 512 = 16 x DN_KS 32 (`hc_down_i8_wg` qwen4exp_kernels.h:265-266). One WG = 16 output columns x DN_MR rows (M8: rows [4gy, 4gy+4); M5: all rows, `_R` absent since mr=0). |
| reads | `b_->xn` rows r0..r0+DN_MR `row` (whole K = HCN = 4x2048 = 8192 per row); int8 w tiles `own` (its 16 columns x all K); fp16 scales `own` (q4_hc.cl:46-49, 969-971) |
| writes | `b_->down_f32[m][n]` `own` (16 cols x its rows); `_A` (DN_ACT): merged lanes write a_j (n<256) and inject values (256<=n<260) in place of raw sums (q4_hc.cl:70-72) |
| reduction | no across WGs; in-WG K split: sub-group q owns k slice, slices merge by the fixed pairwise SLM tree (strides DN_KS/2..1, q4_hc.cl:46-49, 1048) |
| depends | (b): xn row produced by the 4 combine WGs of that row (one per stream) |
| cross-card | no |
| notes | DN_DPAS on by default (<=16 rows/WG, q4_hc.cl:928-941); `reqd_work_group_size(16*DN_KS)` + `intel_reqd_sub_group_size(16)` (q4_hc.cl:955-957); N272 = hc_low 256 + 4 inject padded (qwen4exp_kernels.h:141-143) |

### 6. q4_hc_down_i8 (prologue, final mixer, no inject) — `q4_hc_down_i8_M8_N256_KS32_A_R4_D2048L256` / `..._M5_N256_KS32_A_D2048L256`

| col | fact |
|---|---|
| source | same entry q4_hc.cl:959; capture:568-582 via `hc_down(mixer, o)` from mixer_and_head (capture:1529) |
| grid/ownership | (16, M8: 2 / M5: 1), WG 512; same ownership, N256 (no inject columns) |
| reads | `b_->xn` rows `row` (all 8192); w/scales `own` |
| writes | `b_->down_f32[m][n<256]` `own` (activations `_A`; no inject) |
| reduction | no across WGs (in-WG tree as row 5) |
| depends | (b): xn row from the final combine (row 2) |
| cross-card | no |
| notes | differs from row 5 only in N (256 vs 272) and no inject writes |

### 7. q4_hc_up_mix (layer, inject) — `q4_hc_up_mix_M{8,5}_I_Q8_B_KR8_A_D2048L256`

| col | fact |
|---|---|
| source | entry q4_hc.cl:719 (UP_KR form; `g = get_group_id(0)`:722, `m0 = get_group_id(1)*UP_KR`:723); header q4_hc.cl:56-70 (math), 76-84 (`_KR8_A`); `up_mix_kr`/`up_mix_groups`/`up_mix_wg` qwen4exp_kernels.h:138-141 (kr(8)=kr(5)=8 → groups 1); capture:552-566 (`launch(k, d_.hidden/16, up_mix_groups(M_))` capture:566) |
| grid/ownership | (128, 1), WG 512 = 64 x (hc_low/32 = 8) (qwen4exp_kernels.h:138-139). One WG = 16 columns g of hidden x up to 8 rows (M8: rows 0..7; M5: rows 0..4). |
| reads | `b_->down_f32` rows m0.. `row` (activations a_j n<256 + inject, written by down `_A`; read straight, no SLM copy — q4_hc.cl:80-83); up int8 tiles `own` (16 cols x K=HCN, block reads `_B`, q4_hc.cl:56-62); `b_->xn` rows `own` (its columns) |
| writes | `b_->x[m][c]` `own` (16 cols x rows); `_I`: work-group g==0 writes `b_->inj[m][s]` = inject rows (q4_hc.cl:36-38) |
| reduction | no across WGs; in-WG: each k-group its own sub-group, slice q finishes rows q, q+UP_KSL, ... (q4_hc.cl:704-707) |
| depends | (b): down_f32 row produced by the 17 down WGs of that row |
| cross-card | no |
| notes | per-row chain is the one-row form's, bitwise (q4_hc.cl:700-708); `reqd_work_group_size(WG_UP*UP_KSL)` (q4_hc.cl:718) |

### 8. q4_hc_up_mix (prologue, final mixer) — `q4_hc_up_mix_M{8,5}_Q8_B_KR8_A_D2048L256`

| col | fact |
|---|---|
| source | entry q4_hc.cl:719; capture:1530-1541 (mixer_and_head's own up_mix, `hc_up_mix_variant(M_, false, true, sh())` — no inject) |
| grid/ownership | (128, 1), WG 512; same as row 7 |
| reads | `b_->down_f32` rows `row`; up tiles `own`; `b_->xn` `own` |
| writes | `b_->x[m][c]` `own`; NO inj write (final mixer has none, q4_hc.cl:38) |
| reduction | no (as row 7) |
| depends | (b): down_f32 from the final down (row 6) |
| cross-card | no |
| notes | differs from row 7 only by `_I` (inject) absence |

### 9. gemm_sm (GDN qkv‖z) — `gemm_sm_M{8,5}_K2048_N6144_S1_L0_ko_mg_g256_b2d`

| col | fact |
|---|---|
| source | entry `kernels/gemm_sm.cl:375` (`group = get_group_id(0)`:395, `n_tile = (get_group_id(0)*NSGN + col_sg)*NT`:436, `s = get_group_id(1)`:440); tuning row kernels.h:371 ("q4m GDN qkv||z"); knobs: ko=ordered (kernels.h:442-452), mg=DEQ 1, g256=256 GRF option, b2d=BLK2D (gemm_sm.cl:35-46); capture:640-660 (`launch(k, s.N/gemm_sm_cols(M_,*t), gemm_sm_grid_y(*t))`) |
| grid/ownership | (192, 1) = (6144/32, S1), WG 256 (16 x col_sgs 2 x wg_ksl 8, kernels.h:545-547). One WG = 32 output columns x ALL M rows; ordered in-WG split-K: 8 K-slice sub-groups, SLM merge in group order (gemm_sm.cl:26-33). |
| reads | `b_->x` rows `row` (whole K=2048 per row); int4 w `own` (32 cols x all K); scales `own` |
| writes | `b_->partials` slice 0 [1][M][6144] `own` (32 cols x rows); out[(s*M+m)*N+n] (gemm_sm.cl:11-13) |
| reduction | no across WGs (S=1); in-WG ordered SLM tree (gemm_sm.cl:30-33) |
| depends | (b): x row from the 128 up_mix WGs; Property R: "a DPAS output row depends only on its own A row" (gemm_sm.cl:52-56) |
| cross-card | no |
| notes | consumer gdn_step reads slice 0 only (capture:884-885) |

### 10. gemm_sm (QSA q‖gate‖k‖v) — `gemm_sm_M{8,5}_K2048_N4608_S2_L0_ko_mg_b2d`

| col | fact |
|---|---|
| source | entry gemm_sm.cl:375 (same get_group_id lines); tuning row kernels.h:372 ("q4m QSA q||gate||k||v"): S=2, magic, blk2d, g256_from 16 (no g256 at M8), wg_ksl 8, ordered; capture:640-660 |
| grid/ownership | (144, 2) = (4608/32, S2), WG 256. One WG = 32 columns x K slice s (grid y = slice, ordered: grid y is the S slices, gemm_sm.cl:28-33); in-WG 8 K-slice sub-groups merged via SLM. |
| reads | `b_->x` rows `row`; w/scales `own` |
| writes | `b_->partials` slices [2][M][4608] `own` (out[(s*M+m)*N+n]) |
| reduction | no across WGs (slices are separate outputs; consumer folds S=2) |
| depends | (b): x row from up_mix (128 WGs) |
| cross-card | no |
| notes | consumer attn_prep_kv8 folds the two slices in fixed order (kv8.cl:305-311 `qkv_sum`) |

### 11. gemm_sm (int8 head, card vocab half) — `gemm_sm_i8w_M{8,5}_K2048_N124160`

| col | fact |
|---|---|
| source | entry gemm_sm.cl:356 (`gemm_sm_i8w`); LAYOUT 2 semantics gemm_sm.cl:19-21 ("writes out[m N + n], scaled"), 52-58 (Property R: "LAYOUT 2: one DPAS chain over all K, the column scale at the end"); tuning row kernels.h:356 {2048,124160,1,2,...}; capture:1550-1574 (`launch(k, lm.shape.N/gemm_sm_cols(*t), gemm_sm_grid_y(*t))` capture:1567-1568) |
| grid/ownership | (1940, 1) = (124160/64, 1), WG 64 (16 x cols_sg 4, kernels.h:547,452). One WG = 64 columns x M rows, full K, no split. |
| reads | `b_->x` rows `row` (K 2048); int8 w `own` (64 cols x K); column scales `own` |
| writes | head `logits[m][n]` fp32 `own` |
| reduction | no |
| depends | (b): x row from the final up_mix (row 8) |
| cross-card | no (the two cards' halves merge on the host, capture:1579) |
| notes | N124160 = 248320/2 card vocab half |

### 12. gemm_sm (out_proj / o_proj, send-folded) — `gemm_sm_M{8,5}_K2048_N2048_S1_L0_wg_mg_b2d_tp`

| col | fact |
|---|---|
| source | entry gemm_sm.cl:375; tuning row kernels.h:373 ("q4m GDN out_proj, QSA o_proj (its _tp build)"): wg=true → out_s 1 (`gemm_sm_out_s`, kernels.h:429), in-work-group split-K (gemm_sm.cl:26-30); GEMV_TP_SEND gemm_sm.cl:202-208, 717-737; capture:640-660 (send args peer_land/send_ctr capture:653-656) |
| grid/ownership | (64, 1) = (2048/32, 1), WG 256. One WG = 32 columns x M rows, full K via 8 in-WG K-slice sub-groups. |
| reads | input rows (`b_->attn_out` for GDN out, `b_->attn_out` for QSA o) `row`; w/scales `own` |
| writes | `b_->partials` slice 0 [1][M][2048] `own`; PLUS each WG's chunk sent to the peer's landing: own value + stamp lines (gemm_sm.cl:728-736) |
| reduction | no across WGs |
| depends | (b): input row from prep_gated_head (16 WGs) / q4_qsa_reduce (8 WGs) |
| cross-card | **YES — sender**: GEMV_TP_SEND writes its columns into the peer's `land` with call-number stamps (`tp_send_stamps`, gemm_sm.cl:228, 736); protocol: tp_wire flag + stamp (gemm_sm.cl:202-208, 225) |
| notes | `_tp` suffix from `tp_wide_out_variant` (capture:647-648); requires N==hidden, S==kTpOutS=4 (capture:643-646) |

### 13. gemv_bf16 (GDN a‖b) — `gemv_bf16_M{8,5}_K2048_N128_C16_S16`

| col | fact |
|---|---|
| source | entry `kernels/gemv_bf16.cl:149` (`sg = get_sub_group_id()`:160, `tile_idx = sg/KSPLIT`:163-164, `n_tile = get_group_id(0)*TILES_PER_WG + tile_idx`:172); header gemv_bf16.cl:11-16 (COLS_PER_WG), 35-44 (KSPLIT tree contract); capture:864-880 (`ab_linear`: tiles = ceil(2*c_.gdn_v_heads/16) = 2, `launch(k, tiles)` capture:879-880) |
| grid/ownership | (2), WG 256 = 16 cols x KSPLIT 16 (tiling {16,16}, kernels.h:96-99). One WG = one 16-column tile x all M rows; 16 sub-groups split K into 16 slices. |
| reads | `b_->x` rows `row` (whole K 2048); w tile `own` (16 cols x K/16 slice) |
| writes | `b_->ab[m][16 cols]` `own` (fp32) |
| reduction | no across WGs; in-WG fixed pairwise SLM tree over the 16 K slices (gemv_bf16.cl:35-44) |
| depends | (b): x row from up_mix (128 WGs) |
| cross-card | no |
| notes | launch covers only the first 2x16 = 32 columns of the padded N128 row; the rest is padding (capture:866-868). a/b column layout within the 32: UNKNOWN (not re-verified; gdn_step reads "its first 2 x v-heads columns", capture:860-861) |

### 14. gdn_step (DEFERRED) — `gdn_step_defer_M{8,5}_GK8V16_G1`

| col | fact |
|---|---|
| source | entry `kernels/gdn_step.cl:678` (`h = get_group_id(0)` v-head:727, `c = get_group_id(1)` state-column chunk:728); GDN_COLS ownership gdn_step.cl:383-390; build: DEFERRED=1, GDN_COLS=64, PEND_PAR (CMakeLists.txt:5253-5256, tp block); capture:884-899 (`launch(k, c_.gdn_v_heads, kGdnDeferChunks)` capture:898) |
| grid/ownership | (16, 2), WG 256 (`kWgGdn` capture:41; kGdnDeferChunks = kGdnHd/64 = 2, qwen4exp_kernels.h:1085). One WG = v-head h x state columns [64c, 64c+64); one work-item = one whole state column (128 k-rows in registers, gdn_step.cl:383-390). |
| reads | `b_->partials` (qkvz) `row` (head h's q/k/v columns for its rows; per-head column offsets inside the entry body: UNKNOWN — entry verified, offsets not re-verified); `b_->ab` `own` (its head's a/b columns); `b_->conv_ring_layer(l)` `row` (last conv rows); `b_->gdn_state_layer(l)` `own` (its columns); `b_->gdn_pend_layer(l)` `own`-parity (replay: pending rows' kf/v/scalars, gdn_step.cl:390-393); `gdn_small` `own` |
| writes | `b_->gdn_o[m][h][cols]` `own`; `gdn_state` in place `own` (deferred replay of committed rows first, capture:886-888); `gdn_pend` other parity `own` (its rows' recurrence inputs, gdn_step.cl:393-395) |
| reduction | no across WGs (columns disjoint); in-WG band tree over 16 sub-groups (gdn_step.cl:44-60 header) |
| depends | (b) on gemm_sm qkvz (row 9): head h's q/k/v columns span ~4 gemm WGs (32 cols each, N 6144); also persistent conv_ring/state/pend from the PREVIOUS STEP (not a previous launch in this list) |
| cross-card | no |
| notes | GDN_COLS=64 → grid y 2 (DIM/GDN_COLS); `-cl-intel-256-GRF-per-thread` (CMakeLists.txt:5256); replay-before-run is the DEFERRED contract (capture:885-888) |

### 15. prep_gated_head — `prep_gated_head_M{8,5}_GK8V16_SIG`

| col | fact |
|---|---|
| source | entry `kernels/prep.cl:470` (`h = get_group_id(0)`:473, `m = get_group_id(1)`:474, `i = get_local_id(0)`:475); doc comment prep.cl:452-468; capture:845-853 (`launch(k, c_.gdn_v_heads, M_)` capture:853) |
| grid/ownership | (16, M), WG 128 (`kWgGated` capture:41 = WG_GATED, prep.cl:468). One WG = (v-head h, row m): lane i owns channel i of the head's 128. |
| reads | `b_->gdn_o[m][h][128]` `own` (head h's whole vector); `b_->partials` Z slice `own` (Σ_s over GATED_S=1 slices at Z_OFF + h*128 + i, prep.cl:481-483); `gated_w` `own` |
| writes | `b_->attn_out[m][h*128+i]` `own` |
| reduction | no across WGs; in-WG variance tree over 128 lanes (prep.cl:486-492) |
| depends | (b): gdn_o head-h row produced by gdn_step WGs (h,0)+(h,1) — 2 WGs; qkvz Z columns by ~4 gemm WGs |
| cross-card | no |
| notes | `_SIG` = sigmoid gate (gate_silu false, qwen4exp_kernels.h:122); silu factor deliberately last op (prep.cl:466-468) |

### 16. tp_sum — `tp_cross_M{8,5}_K2048_G16_S1_X_R0_sum_W32`

| col | fact |
|---|---|
| source | entry `kernels/tp.cl:418` (plain TP_SUM form; `g = get_group_id(0)`:420, `m = get_group_id(1)`:421); wire wait tp.cl:428-450; variant name qwen4exp_kernels.h:421-423 (`W32` = TP_WIRE_COLS 32, gemm_sm.cl:205); capture:406-435 (`launch(k, tp_fold_g(sh()), M_)` capture:426; tp_fold_g = hidden/128 = 16, qwen4exp_kernels.h:399) |
| grid/ownership | (16, M), WG 256 (`kTpWg` qwen4exp_kernels.h:397). One WG = (fold group g, row m): K range [128g, 128g+128). |
| reads | `buf` (= `b_->partials`, own card's gemm_sm out) `own` (its chunk); `land` (peer's landing) `gather`-by-wire: waits then reads the peer's chunk (tp.cl:428-450) |
| writes | `out` (= same buf) [m][k] `own` chunk; zeroes slices 1..TP_SUM-1 (tp.cl:465-466) |
| reduction | no across WGs; per-column sum is local+remote in fixed rank order (rank 0: local first, tp.cl:458-464) |
| depends | (b): own partials row from the 64 out-gemm WGs; peer data via wire |
| cross-card | **YES — receiver**: waits the sender's (chunk, row) flag then stamp (`tp_next`, `FLAG`, `TRAILER`, `tp_stamp`/`tp_late`, tp.cl:428-450); protocol: tp_wire flag + stamp, TP_WIRE_COLS 32 (one wire wait a lane, gemm_sm.cl:205) |
| notes | `S1` = sums the ONE slice each card sent (qwen4exp_kernels.h:416-423); runs immediately (M != hc_tail_rows 16, capture:428-434) |

### 17. tp_argmax_stage1 — `tp_argmax_M{8,5}_N124160_U124160_B0`

| col | fact |
|---|---|
| source | entry `kernels/tp.cl:559` (`g = get_group_id(0)`:560, `m = get_group_id(1)`:561); CHUNk_V 1024, GROUPS 122, ID_BASE = rank*vocab = 0 (tp.cl:545-557); capture:1583-1587 (`launch(k, (c_.vocab + 1023)/1024, M_)` capture:1587) |
| grid/ownership | (122, M), WG 256 (`kArgmaxWg` qwen4exp_kernels.h:78). One WG = (1024-column vocab chunk g, row m). |
| reads | head `logits` row m chunk `own` (k < VOCAB_USED mask, tp.cl:571-575) |
| writes | `b_->argmax_part[(m*GROUPS+g)*2..1]` (value, global id) `own` |
| reduction | no across WGs; in-WG comparator tree (tp.cl:580-586) |
| depends | (b): logits row from the 1940 head-gemm WGs |
| cross-card | no |
| notes | ids are GLOBAL (ID_BASE + k); host merges the two cards' winners (capture:1579-1580) |

### 18. tp_argmax_stage2 — same binary

| col | fact |
|---|---|
| source | entry tp.cl:595; capture:1601-1605 (`launch(k, 1, 1)`) |
| grid/ownership | (1, 1) single WG, 256: loops m < n_act; lane < GROUPS (122) holds one partial a row |
| reads | `b_->argmax_part` `all` per row (all 122 groups' partials, tp.cl:604-606) |
| writes | `ctrl[CTRL_OUT + m]`, `ctrl[CTRL_OUTV + m]` (tp.cl:619-622); then CTRL_CUR/POS advance (tp.cl:624-626) |
| reduction | no across WGs (single WG; in-WG tree tp.cl:610-616) |
| depends | (c): all of stage1's part rows (122 WGs each) |
| cross-card | no |
| notes | B0 = ID_BASE 0 (rank 0) |

### 19. gemv_bf16 (router) — `gemv_bf16_M{8,5}_K2048_N272_C16_S16`

| col | fact |
|---|---|
| source | entry gemv_bf16.cl:149 (as row 13); N272 = router_n (qwen4exp_kernels.h:194: (256+1+15)/16*16 = 272); capture:1266-1269 (`linear(*L.router, b_->x.ptr(), b_->logits_r)` → bf16 path → `bf16_linear` capture:585-597, `launch(k, N/t.cols)` capture:596) |
| grid/ownership | (17), WG 256. One WG = 16 columns x M rows, 16 K-slice sub-groups. |
| reads | `b_->x` rows `row`; w `own` |
| writes | `b_->logits_r[m][16 cols]` fp32 `own` |
| reduction | no across WGs; in-WG KSPLIT tree (gemv_bf16.cl:35-44) |
| depends | (b): x row from up_mix (128 WGs) |
| cross-card | no |
| notes | routing is replicated per card (binary has no card tag) |

### 20. q4_route — `q4_route_M{8,5}_E256_T8_N272_L256`

| col | fact |
|---|---|
| source | entry `kernels/qwen4exp/q4_moe.cl:190-197` (`reqd ROUTE_WG`, `m = get_group_id(1)`:197); body: reads logits row q4_moe.cl:209, max/sum trees :227-243, top-K :245-277, route write :280+; `route_lanes` qwen4exp_kernels.h:197-198 (256); capture:1295-1304 (`launch(k, 1, M_)` capture:1304) |
| grid/ownership | (1, M), WG 256. One WG = one row m: whole 256-expert softmax + top-8 in-WG. |
| reads | `b_->logits_r` row m `all` (ROUTE_LN 272: all 256 + padding, q4_moe.cl:209) |
| writes | `rt` (= route row) m `own` (ids, weights, shared gate — RW words) |
| reduction | no across WGs (one WG per row; all trees in-WG) |
| depends | (b): logits row from the 17 router-gemm WGs |
| cross-card | no |
| notes | E256/T8 = experts/top_k; L256 = route_lanes; no `_HO` (no CPU route in these lists) |

### 21. q4_moe_plan — `q4_moe_M{8,5}_E256_T8_D2048_I256_SH4_TBL_U_PL`

| col | fact |
|---|---|
| source | entry `kernels/qwen4exp/q4_moe_union.cl:694-696` (UNION_PLAN; `p = get_local_id(0)`:702); NPAIR < WG_PLAN constraint q4_moe_union.cl:666-668; build: UNION_PLAN=1, MOE_TP_FIN=1, INTER=256 (card half), TBL (CMakeLists.txt:5281-5289); capture:1381-1393 (`launch(k, 1)` capture:1393) |
| grid/ownership | (1), WG 256. Single WG: pair a work-item (p < NPAIR = M*8), set 0..nd a work-item (q4_moe_union.cl:690-693). |
| reads | `rt` (route) `all` (every row's ids: route[(p/MOE_K)*RW + R_IDS + p%MOE_K], q4_moe_union.cl:706) |
| writes | `plan` (= `b_->argmax_part`) `own` (whole schedule: per-set expert id/first/count, per-pair list, q4_moe_union.cl:748-756) |
| reduction | no (single WG; scans in-WG) |
| depends | (c): all route rows (single WG consumes everything) |
| cross-card | no |
| notes | TBL: expert ids are indirect-host (`k.indirect_host()` capture:1384-1385 for gate_up; plan itself reads no weights unless CPU_ROUTE) |

### 22. q4_moe_gate_up — same binary

| col | fact |
|---|---|
| source | entry q4_moe_union.cl:760-762; `PL_SETUP` (no PL_ROWS) → set = u (q4_moe_union.cl:658); `set = get_group_id(1)*SLOTS + get_group_id(0)/(NT_UP/4)`:770, `blk = get_group_id(0)%(NT_UP/4)`:771, `n_tile = blk*4 + tile_idx`:772, tile_idx/q from sg:768-769; guards :773-774; capture:1395-1404 (`launch(k, tp_moe_gate_up_groups(sh), M_*ch_y)`:1404; ch_y=1 under tp, capture:1380; groups = slots(9) x (2*256/16/4 = 8) = 72, qwen4exp_kernels.h:373-374; WG 256 = 64*kUpKs(4), qwen4exp_kernels.h:376) |
| grid/ownership | (72, M), WG 256. grid y is NOT rows: set = gy*9 + gx/8 (bijective over [0, M*9) ⊇ [0, nd]); one WG = one set x 4 n-tiles (64 of the card's 256 inter columns... NT_UP=32 tiles of gate‖up over 512 = 2x256 cols; blk covers 4 tiles); sub-groups: 4 tiles x UP_KS 4 K-slices. |
| reads | `plan` `own`-per-set (its set's entry + pair list, :780, :789); `b_->x` `gather` (rows via plan pairs: rs[r]/SLOTS*HIDDEN, :790); expert w `gather`-by-plan (set's expert, own columns, card half INTER 256; TBL → host-indirect, :782); `w_sh` `own` (set 0 only) |
| writes | `b_->moe_h[pair row][i]` `gather`-scatter (h[rs[r]*INTER + i], :816 — pair rows named by plan, own 64-col slice... i = blk*32 + (tile_idx/2)*16 + lane, :810) |
| reduction | no across WGs (sets disjoint); in-WG UP_KS K-slice SLM tree (:803-808) |
| depends | (a): plan (single WG produced it all); x from up_mix (two launches back, unchanged since) |
| cross-card | no |
| notes | INTER = 256 = card half (tp_inter); each card computes its half of every chosen expert |

### 23. q4_moe_down — same binary

| col | fact |
|---|---|
| source | entry q4_moe_union.cl:824-827 (non-EARLY_MAIL); `PL_SETUP(get_group_id(1)*SLOTS + get_sub_group_id())`:833; `n_tile = get_group_id(0)`:834; `col = n_tile*SG + lane`:839; capture:1425-1448 (`launch(k, d_.hidden/16, (M_*top_k+1+top_k)/(top_k+1)*ch_y)`:1448; WG `moe_down_union_wg` = 16*slots = 144, qwen4exp_kernels.h:203) |
| grid/ownership | (128, M8: 8 / M5: 5), WG 144 (9 sub-groups = 9 sets). One sub-group = one set x one 16-column hidden tile; set = gy*9 + sg. |
| reads | `plan` `own`-per-set (:838); `b_->moe_h` `gather` (pair rows via plan: xo = rs*INTER, :851-852; full card K = 256); expert w_dn `gather`-by-plan (own 16 cols x K; DN_KS=1 → one chain, no K tree, :856-861) |
| writes | `part` (= `b_->logits`, fp32) [pair row][16 cols] `gather`-scatter (:877) |
| reduction | no (DN_KS=1: each sub-group's chain is the full K; sets disjoint) |
| depends | (b): h pair rows — each pair row's 256 card cols produced by 4 gate_up WGs (64 cols each); plan (a) |
| cross-card | no |
| notes | part rows are (row, slot) pairs — one row's 9 partials land in different WGs |

### 24. q4_moe_finish_mail — same binary

| col | fact |
|---|---|
| source | entry q4_moe_union.cl:1118 (plain, non-HC_TAIL); `m = get_group_id(1)`:1122, `col = get_group_id(0)*WG_FIN + lid`:1123; `q4_fin_mail_col` q4_moe_union.cl:1033+; TP_MROWS 16 + tp_wire.h include :959-960 region; capture:1476-1493 (`launch(k, d_.hidden/kWideMoeFinishWg, M_)`:1491-1492; WG 256 = kWideMoeFinishWg, qwen4exp_kernels.h:1247) |
| grid/ownership | (8, M), WG 256. One WG = (256-column tile, row m). |
| reads | `rt` row m `own` (weights R_W/R_SG); `part` row m `own`-column x `all`-slots (q4_fin_mail_col sums k<MOE_K: part[k*HIDDEN + col]*w, plus shared slot — q4_moe_union.cl:884-893 pattern, :1033+); peer's mail in `box` (wait) |
| writes | its two fp32 sums straight into `peer_box` (send); `y[m][col]` bf16 `own` (:1131) |
| reduction | no across WGs (per-column chain; the 9-slot + shared sum is one lane's fixed-order chain) |
| depends | (b): part row m — its 9 slot partials produced by up to 9 different down WGs (one per set); (d): peer's mail |
| cross-card | **YES — mailbox**: tp_mail (peer_box/box/state/spin_limit args, capture:1481-1484; "stores both straight into the peer's box (tp_mail.h: fp32 [M][2][HIDDEN], no fence), waits for the peer's two in its own box, adds ... card 0's first", q4_moe_union.cl:955-959 comment) |
| notes | runs immediately (M != 16 = hc_tail_rows → no _HCT, capture:1470-1476); not bitwise the per-slot crossing of the one-card form (q4_moe_union.cl:918-922 region) |

### 25. attn_prep_kv8 — `attn_prep_M{8,5}_Q8KV1_KV8`

| col | fact |
|---|---|
| source | entry `kernels/kv8.cl:520` (KV8_PREP non-PF decode writer; the reqd-16 twin at :411 is the PREP_SG/PF form — PREP_SG only allowed with KV8_PREP&&PF, kv8.cl:139-141); `qkv_sum` folds QKV_S=2 slices kv8.cl:305-311; body kv8.cl:570-660; build QKV_S=2 (CMakeLists.txt:935-936); capture:1076-1097 (`launch(k, card() ? c_.q_heads + c_.kv_heads : ..., M_)`:1096; WG `kWgAttnPrep` 256, capture:41,1079) |
| grid/ownership | (9, M) = (8 q + 1 kv card heads, M), WG 256. One WG = one head (is_q = wg < Q_HEADS, kv8.cl:580-582) x one row m. |
| reads | `b_->partials` (qkvg) `own` (its head's columns; qkv_sum adds the 2 gemm slices in fixed order, kv8.cl:586, 627, 644); `fa_small` norms `own`; `rope` row (pos+m) `own` |
| writes | q heads: `b_->attn_q`, `b_->attn_gate` [m][h][HD] `own` (kv8.cl:629-633); kv head: `kv_k`/`kv_v` int8 codes + per-row `k_scale`/`v_scale` at row (pos+m) `own` (kv8.cl:645-647) |
| reduction | no across WGs; in-WG norm tree + int8 amax (kv8.cl:588-596) |
| depends | (b): qkvg partials row — head h's columns (512 of 4608) span ~16 gemm WGs x 2 slices |
| cross-card | no |
| notes | HD 256; Q_HEADS 8 / KV_HEADS 1 (card); KV8: rotated int8 K/V + scales |

### 26. q4_qsa_prep — `q4_qsa_M{8,5}_T512_W1024_PF_I4H_LD640`

| col | fact |
|---|---|
| source | entry `kernels/qwen4exp/q4_qsa.cl:264` (`h = get_group_id(0)`:276, `m = get_group_id(1)`:289); I4H quantisation (norm+rope+Hadamard+int4) header q4_qsa.cl:57-66; PF/LD640 form q4_qsa.cl:88-95; capture:1099-1113 (`launch(k, d_.idx_heads + 1, M_)`:1113; WG = d_.idx_dim = 128, capture:1101-1102) |
| grid/ownership | (5, M) = (4 idx heads + 1, M), WG 128. One WG = (head h, row m): h<4 quantises query head h (lane i = dim i); h==4 branch handles the tail/compressed keys. |
| reads | `idx` (= gemv out, `b_->...` idx_f32 [M][640]) `own` (its head's 128 cols: idx_f32[m*IDX_LD + h*IDX_DIM + i], q4_qsa.cl:296-297; IDX_LD = 640 = the GEMV pitch, LD640); `small` (qsa norm/rope weights) `own`; `rope` row `own` |
| writes | `b_->idx_q` int4 query rows (nibbles + 2 fp32 scales per head, q4_qsa.cl:60-64) `own`; tail ring: NOT written in this form (PF+LD640: ring written by q4_qsa_ring after the commit, q4_qsa.cl:91-95 — q4_qsa_ring is not in these lists); compressed block keys `idx_keys` — h==4 branch detail: UNKNOWN (header q4_qsa.cl:57-58 says prep quantises each compressed key once; body branch not re-verified) |
| reduction | no across WGs; in-WG norm tree (v/red SLM, q4_qsa.cl:295) |
| depends | (b): idx row from the 40 idx-gemm WGs (row 28) |
| cross-card | no |
| notes | T512/W1024 = kTopBlocks/kSelectWg of the shared binary (qwen4exp_kernels.h:319 region); IDX_DIM 128 form |

### 27. gemv_bf16 (QSA indexer projection) — `gemv_bf16_M{8,5}_K2048_N640_C16_S16`

| col | fact |
|---|---|
| source | entry gemv_bf16.cl:149; capture:1042 (`bf16_linear(L.qsa_idx->mem.ptr(), K, N=d_.idx_n()=640, b_->x.ptr(), idx, ...)` → `launch(k, N/t.cols)` capture:596) |
| grid/ownership | (40), WG 256. One WG = 16 cols x M rows, KSPLIT 16. |
| reads | `b_->x` rows `row`; w `own` |
| writes | idx buffer [M][640] `own` |
| reduction | no (in-WG tree) |
| depends | (b): x row from up_mix |
| cross-card | no |
| notes | idx_n = (4+1)*128 = 640 |

### 28. q4_qsa_score — `q4_qsa_M{8,5}_T512_W1024_PF_I4H_LD640`

| col | fact |
|---|---|
| source | entry q4_qsa.cl:378 (QSA_I4H branch; QSA_PF → I4_ROWS = SCORE_R = 4, q4_qsa.cl:366-370); `g = get_group_id(0)`:387, `m0 = get_group_id(1)*I4_ROWS`:397; semantics header q4_qsa.cl:66-77; capture:1123-1135 (`launch(k, (stride + 255)/256, pf_score_groups(M_))`:1134-1135; stride = max_len/idx_compress capture:1122; pf_score_groups = ceil(M/4), qwen4exp_kernels.h:745-746) |
| grid/ownership | (ceil(stride/256), 2), WG 256 (`kScoreWg`, qwen4exp_kernels.h:67). One WG = 4 rows x 256 blocks (lane = block): int4 DPAS (i4_i4_k64) score of the 4x4 query vectors against each block key. |
| reads | `b_->idx_q` `gather`-by-rows (its 4 rows' int4 query vectors, q4_qsa.cl:405-413); `idx_keys` `own`-blocks (its 256 block slots, :425) |
| writes | `b_->scores[(m0+j)*stride + b]` `own` |
| reduction | no across WGs; per-lane DPAS + head left-fold (q4_qsa.cl:434-443) |
| depends | (b): idx_q rows (4 prep WGs per row) |
| cross-card | no |
| notes | stride value: UNKNOWN (runtime max_len/idx_compress) |

### 29. q4_qsa_cand — same qsa binary

| col | fact |
|---|---|
| source | entry q4_qsa.cl:816 (`g = get_group_id(0)`:822, `m = get_group_id(1)`:830); capture:1136-1148 (`launch(k, kSelG=16, rows)`:1148; WG `kSelectWg` 1024, qwen4exp_kernels.h:67) |
| grid/ownership | (16, M), WG 1024. One WG = (slice g, row m): per capture comment, "from 2 x kSelG x 513 blocks each slice's top 513" (capture:1137-1138); exact per-slice block arithmetic: UNKNOWN (body not re-verified line-by-line) |
| reads | `b_->scores` row m `gather` (its slice's blocks) |
| writes | `cand` (scratch after scores) `own` |
| reduction | no across WGs |
| depends | (b): scores row (ceil(stride/256) WGs) |
| cross-card | no |
| notes | — |

### 30. q4_qsa_select_cand — same qsa binary

| col | fact |
|---|---|
| source | entry q4_qsa.cl:872 (`m = get_group_id(1)` non-RUNS branch ~:884); capture:1149-1162 (`launch(k, 1, rows)`:1162; WG 1024) |
| grid/ownership | (1, M), WG 1024. One WG = one row: final selection over the candidates → the row's list of cache-row ids + count. |
| reads | `b_->scores` row m `all`; `cand` row m `all` |
| writes | `list` row m (selected ids + COUNT_W) `own`; `diag` `own` |
| reduction | no across WGs (single WG per row) |
| depends | (c): the row's whole scores + cand (produced by many WGs) |
| cross-card | no |
| notes | capture comment: "q4_qsa_select_cand ... grid (1, M): q4_qsa_select's lists, over the candidates deep in the cache" (capture:1150-1151) |

### 31. q4_qsa_attn — `q4_qsa_attn_M{8,5}_T32_Q8KV1_KV8_DP`

| col | fact |
|---|---|
| source | entry `kernels/qwen4exp/q4_qsa_attn.cl:234` (`j = get_group_id(0)`:247, `blk = get_group_id(1)`:248, `m = get_group_id(2)`:249); list/slice read :262-268; qpack from attn_q :273; part write :717-718; build TGT=32, Q4_Q_HEADS 8, Q4_KV_HEADS 1, KV8=1, QSA_DPAS=1 (CMakeLists.txt:5277-5281); capture:1170-1188 (`launch(k, card() ? c_.kv_heads : ..., kAttnTgt, rows)`:1187; WG `kAttnWg` 256, qwen4exp_kernels.h:74) |
| grid/ownership | (1, 32, M), WG 256. One WG = (kv head j — card has 1, slice blk of the row's list, row m): GQA 8 q heads x flash-style partial over its slice. |
| reads | `b_->attn_q` `own` (head j's GQA q pack, :273); `list` row m `gather` (selected cache-row ids + count, :262-265); `kv_k`/`kv_v` int8 `gather` (by list entries → cache rows) + per-row scales |
| writes | `b_->attn_part[(j*GQA+qh)*TGT + blk][m]`: mx, sm, acc per dim `own` (:717-718) |
| reduction | no across WGs (each slice's partial is final for its slice; merge happens in reduce = next launch); in-WG wave rescale chain |
| depends | (b): attn_q head-j rows (8 attn_prep WGs); (a): list (select_cand's single WG per row) |
| cross-card | no |
| notes | T32 = kAttnTgt; Q8KV1 = card heads; KV8 int8 codes; DP = QSA_DPAS three-phase form |

### 32. q4_qsa_reduce — same attn binary

| col | fact |
|---|---|
| source | entry q4_qsa_attn.cl:725 (`h = get_group_id(0)`:733, `m = get_group_id(1)`:734, `d = get_local_id(0)`); merge loop :745-770; gate/out :771-775; capture:1189-1199 (`launch(k, card() ? c_.q_heads : ..., rows)`:1199; WG 256) |
| grid/ownership | (8, M), WG 256. One WG = (q head h, row m), lane = dim d. |
| reads | `b_->attn_part` head h `all` (all TGT=32 slices' mx/sm/acc, :751-753); `b_->attn_gate` row m head h `own`; `list` count `own` |
| writes | `b_->attn_out[m][h*HD + d]` bf16 (gate-sigmoid'd, KV8-unrotated) `own` |
| reduction | no across WGs (the 32-slice merge is one WG's ascending online-softmax chain, :760-770; slices were produced by the attn launch) |
| depends | (b): part (32 attn WGs per head); (a): attn_gate (one attn_prep WG) |
| cross-card | no |
| notes | — |

### 33. tap_mean — `tap_mean_H2048_HC1`

| col | fact |
|---|---|
| source | entry `kernels/tap_mean.cl:24` (`c = get_global_id(0)`, `r = get_global_id(1)`); capture:528-538 (`df_tap`: drafter tap; `launch(k, d_.hidden/kTapMeanWg, M_)`:538; WG 256 = kTapMeanWg, qwen4exp_kernels.h:449) |
| grid/ownership | (8, M), WG 256. One WG = 256 columns x one row. HC1 variant: single stream (`taps_at_read` → reads `b_->x`, capture:534). |
| reads | `b_->x` (or H) row r `own` (element c of the single stream) |
| writes | df_tap buffer row r `own` |
| reduction | no (HC=1: sum/1) |
| depends | (b): x row from up_mix (128 WGs) |
| cross-card | no |
| notes | only bound in the drafter's tap layers (capture:519-527) |

### 34. q4_ple_gather (PF form) — `q4_ple_gather_M{8,5}_BF16_PF_D2048P16x128`

| col | fact |
|---|---|
| source | entry `kernels/qwen4exp/q4_ple.cl:140-152` (`h = get_group_id(0)`:155, `m`:156, `i`:157); PLE_PF semantics q4_ple.cl:116-124; capture:738-760 (`launch(k, d_.ple_heads, M_)`:759-760; WG = ple_dim 128, capture:747) |
| grid/ownership | (16, M), WG 128. One WG = (PLE head h, row m): n-gram id r for (m, h), gather one 128-wide table row. |
| reads | ids: PF form reads the `ids` argument (Control::wide_cur, capture:757) + ring for earlier rows (q4_ple.cl:120-124, 160-163); table row `gather` (ptrs[h][r], host USM via `k.indirect_host()` capture:748); scales `gather` (ptrs[16+h][r]) |
| writes | `b_->ple_e[m][h*128 + i]` bf16 `own`; ids_out `own` (no ring write in PF — ring written by q4_pf_ple_ring at commit, q4_ple.cl:118-124) |
| reduction | no |
| depends | ids from Control/wide_cur (host/commit-written; not a previous launch's data buffer) |
| cross-card | no (rank 1 uses `m_.ple_ptrs1`, capture:751) |
| notes | bound by the PLE layers (ple() capture:727-741) |

### 35. gemv_bf16 (PLE kv projection) — `gemv_bf16_M{8,5}_K2048_N10240`

| col | fact |
|---|---|
| source | entry gemv_bf16.cl:149; tiling {64, 1} (N/64 = 160 >= cores → default, kernels.h:96-99; no C/S suffix, kernels.h:101-105); capture:735 (`bf16_linear(at(*L.ple, o.kv), d_.ple_e()=2048, d_.ple_kv_n(), b_->ple_e.ptr(), b_->ple_kv.ptr(), ...)`) |
| grid/ownership | (160), WG 64. One WG = 64 columns x M rows, no K split. |
| reads | `b_->ple_e` rows `row` (K 2048); w `own` |
| writes | `b_->ple_kv[m][64 cols]` fp32 `own` |
| reduction | no |
| depends | (b): ple_e row (16 ple_gather WGs) |
| cross-card | no |
| notes | N10240 = ple_kv_n (binary name); exact composition (hc_n + hidden) inferred, not re-verified — see UNKNOWN 4 |

### 36. q4_pf_ple_gate — `q4_pf_ple_C{8,5}_D2048P16x128`

| col | fact |
|---|---|
| source | entry `kernels/qwen4exp/q4_pf_ple.cl:107-115` (`s = get_group_id(0)`:118, `m`:119); wg_rstd tree q4_pf_ple.cl:96-105; capture:776-790 (`launch(k, d_.hc, M_)`:789-790; WG 256 = kPfPleWg, qwen4exp_kernels.h:632) |
| grid/ownership | (4, M), WG 256. One WG = (stream s, row m): keys of stream s from kv, H stream slice, norms, qk dot, gated/gn outputs over the stream's 2048. |
| reads | `kv` row m `own` (its stream's key columns c0 = s*HIDDEN, q4_pf_ple.cl:124-129); `H` row m stream s `own`; `pw` norms `own` |
| writes | `b_->ple_gated`, `b_->ple_gn` [m][stream slice] `own` |
| reduction | no across WGs; in-WG wg_rstd trees + dot (q4_pf_ple.cl:96-105, 131+) |
| depends | (b): kv row (160 gemv WGs); H = persistent residual (written by earlier combine/finish) |
| cross-card | no |
| notes | wide PLE variant (capture:777-778); P16x128 = ple heads x dim; the comment "the kv rows at 12800" (capture:782) is Flash-Next's width |

---

## UNKNOWN list

1. **q4_qsa_score grid x**: stride = max_len/idx_compress is runtime (capture:1122); numeric value not in the skeleton.
2. **q4_qsa_prep h==4 branch** under PF+LD640: header says prep quantises queries and compressed keys (q4_qsa.cl:57-58) and the ring is written by q4_qsa_ring after the commit (q4_qsa.cl:91-95, a launch NOT in these lists); the h==4 WG's exact writes in this build were not re-verified line-by-line.
3. **q4_qsa_cand / q4_qsa_select_cand internals**: slice arithmetic ("2 x kSelG x 513 blocks", top-513) taken from capture comments (capture:1137-1139, 1150-1151); the kernel bodies were not re-verified line-by-line in this pass.
4. **ple_kv_n composition** (row 35): N10240 is from the binary name; "hc_n + hidden" is inferred, not read from the shape accessors.
5. **gemv_bf16 N128 (a‖b)**: which 16 of the 32 covered columns are a vs b (k-head vs v-head layout) not re-verified; capture says gdn_step reads the first 2 x v-heads columns (capture:860-861, 866-868).
6. **gdn_step qkvz column offsets**: entry, grid and ownership verified (gdn_step.cl:678, 727-728, 383-390); the exact q/k/v column offsets per head inside the body were not re-verified.
7. **Prologue ordering**: the skeleton labels embed + the final-mixer/head path as "prologue"; the mapping to `embed()` + `mixer_and_head()`/`head_half()` (capture:477-484, 1523-1544) is from binary-name signatures (N256 down, no-inject up_mix, `_Y` combine, i8w head, argmax). Why the probe lists them first (vs. list order embed…head) is UNKNOWN.
8. **The 5 "19-launch" layers**: skeleton gives counts only (per_layer_counts). Rows 4, 33-36 are covered from `unique_binaries` + `ple()`/`df_tap()` capture sites; the exact launch composition of those layers is UNKNOWN.
9. **Entry-count discrepancy**: the brief says 19 entry points; the lists bind 27 distinct entry names (19 in `unique_binaries`, plus q4_moe_gate_up/down/finish_mail, q4_qsa_score/cand/select_cand/reduce, tp_argmax_stage2 sharing binaries with q4_moe_plan / q4_qsa_prep / q4_qsa_attn / tp_argmax_stage1). All 27 are covered above (36 rows with variant splits).