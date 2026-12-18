# T005 — recomputing q4_hc_combine_norm inside q4_hc_down_i8: source facts

Read-only extraction, 2026-12-16. Citations are `file:line` relative to
`<agent-data>/projects/iais/src/.claude/worktrees/l2b-opt/src/` (same convention as
`research/t005/access_classes.md`). Files read: `kernels/qwen4exp/q4_hc.cl` (all 1089 lines),
`kernels/qwen4exp/q4_hc_tail.h` (all), `kernels/qwen4exp_kernels.h` (60-309, 1230-1259, taps/hc_tail sites),
`runtime/qwen4exp/qwen4exp_capture.cc` (417-599, 1455-1504, xn/tail/slices sites),
`runtime/qwen4exp/qwen4exp_capture.h` (68-92), `kernels/CMakeLists.txt` (1745-1854, q4_hc/HC_TAIL grep),
`kernels/qwen4exp/q4_moe_union.cl` (880-949, 1095-1144), `kernels/tp.cl` (348-377),
`kernels/qwen4exp/q4_pf_ple.cl` (90-144).

**Which combine form the wide lists bind.** M = 8 / 5, so `HC_SG`'s default `(M >= 2048)`
(`kernels/qwen4exp/q4_hc.cl:148-150`) is false: the wide lists run the **256-lane form at
`q4_hc.cl:310`** with `HC_TREE` default 1 (`q4_hc.cl:302-304`). The shape-set builds pass only
`M`, `HC_SRC`, `HC_NORM` and the shape defines (`kernels/CMakeLists.txt:4429-4447`), no `HC_TREE` /
`HC_SG` override. The `HC_SG` sub-group form (`q4_hc.cl:184`, M >= 2048 prompt builds) and the
`HC_MOE_K` fold-in-combine form (`q4_hc.cl:176-212`, built only at M2048:
`kernels/CMakeLists.txt:2081-2086`) are **not** the wide lists' form. Grid `(d_.hc, M_)` = (4, M),
WG 256 (`runtime/qwen4exp/qwen4exp_capture.cc:520,527`; `kHcWg` `kernels/qwen4exp_kernels.h:70`).
One work-group owns one (stream s, row m) (`q4_hc.cl:313-314`).

---

## Q1. Comments recording measured or rejected ways of merging / fusing / tailing the combine

### The combine-into-y-maker fusion (HC_TAIL / `_HCT`, "the y-maker's tail") — built, measured, rejected at 5-8 rows

The decisive record, `kernels/qwen4exp_kernels.h:96-100` (the `hc_tail_rows` field comment):

> "The wide lists' row count whose MoE finish (tp: and tp_sum) runs the next normed combine in its own
> launch (HC_TAIL, qwen4exp/q4_hc_tail.h, the same bits); 0: never. Kernels test, a block: q4m 16 rows
> 5.62 -> 4.57 us one card, 35.03 -> 34.30 tp; slower at 5-8 rows on both models (q4m 3.83 -> 4.51 one
> card, 19.63 -> 20.01 tp) and on Flash-Next at 16 (4.76 -> 5.56 one card, 41.99 -> 43.31 tp)."

q4m sets `hc_tail_rows = 16` (`kernels/qwen4exp_kernels.h:122`, last field); Flash-Next defaults 0
(`qwen4exp_kernels.h:100`). The 5- and 8-row lists therefore run the combine as its own launch
(`runtime/qwen4exp/qwen4exp_capture.cc:446-450`: tail only when `M_ == sh().hc_tail_rows`).

Supporting quotes for the same fusion:

- `kernels/qwen4exp/q4_hc.cl:9-12` — what the fusion is:
  > "**The pending combine (vLLM's fusion, V/nvidia/hyperconnection.py:177-203).** A block's output y
  > and its inject weights inj are NOT folded into H by the block: the NEXT combine_norm folds them,
  > once, then norms - so one launch does the reference's `H = H0 + y (x) inj` (M:1294-1301: the
  > product rounded to bf16, then the add rounded) and the next gated residual's grouped norm."
- `q4_hc.cl:22-24`:
  > "One work-group owns one (stream, row): no cross-work-group dependency, so the combine and the norm
  > are one launch. The wide verify lists run the normed _Y (and under tp _S1) in the launch that makes
  > y (q4_hc_tail.h: the MoE finish, tp_sum), the same bits."
- `kernels/qwen4exp/q4_hc_tail.h:1-9` — the tail's contract:
  > "q4_hc_combine_norm (q4_hc.cl, the 256-lane form with the norm) as the tail of the launch that makes
  > what it folds, so a gated residual after a row's MoE finish or its tp_sum costs one launch fewer. ...
  > Stream s is lanes 256 s .. 256 s + 255, each exactly q4_hc_combine_norm's work-group (s, m): lane i
  > folds k = i + 256 j, h = rne(f32(h) + rne(y x inj[m][s])), its fma chain over j ascending, the tree
  > 128 .. 1 in SLM, rstd 1 / sqrt(sum / HIDDEN + 1e-6) and xn = rne(h x rstd x w) - bitwise the two
  > launches (_Y, or _S1 after tp_sum). ... rows at or past n_active fold nothing (the combine's early
  > exit), the includer's own part runs for every row."
- `kernels/qwen4exp/q4_moe_union.cl:894-896` — the one-card finish tail:
  > "HC_TAIL (_HCT): the next gated residual's combine and norm in this launch (q4_hc_tail.h) - grid
  > (1, M), WG 1024, q4_moe_finish(route, part, ctrl, H, inj, norm_w, xn): y stays in SLM, H and xn as
  > q4_hc_combine_norm _Y writes them."
- `kernels/qwen4exp/q4_moe_union.cl:1099-1101` — the tp finish-mail tail:
  > "_HCT: q4_moe_finish_mail(route, part, peer_box, box, state, spin_limit, rank, ctrl, H, inj,
  > norm_w, xn), grid (1, M), WG 1024 - the crossing for every row, then the next gated residual's
  > combine and norm (q4_hc_tail.h)."
- `kernels/tp.cl:357-361` — the tp_sum tail:
  > "HC_TAIL (_HCT, with TP_WIRE_COLS at one slice): tp_sum and the next gated residual's combine and
  > norm in one launch - tp_sum(mine, land, ctr, state, spin_limit, ctrl, H, inj, norm_w, xn), grid
  > (1, M), WG 1024: ... y = rne(0 + sum) in SLM (q4_hc_combine_norm _S1's fold of that one slice), then
  > q4_hc_tail.h: bitwise tp_sum + _S1."
- `kernels/qwen4exp_kernels.h:1240-1243` — the wide-list binding note:
  > "The wide lists' MoE finish with the next gated residual's combine and norm (q4_moe_union.cl
  > HC_TAIL, qwen4exp/q4_hc_tail.h): q4_moe_finish(route, part, ctrl, H, inj, norm_w, xn), one
  > work-group of kHcTailWg a row, grid (1, M) - bitwise q4_moe_finish + q4_hc_combine_norm _Y. Its
  > build holds the finish alone." (`kHcTailWg = 1024`, `qwen4exp_kernels.h:1243`.)
- `runtime/qwen4exp/qwen4exp_capture.cc:503-506` (combine()'s doc):
  > "Where what is pending comes from a wide list's MoE finish or tp_sum (tail_), a normed combine is
  > that launch's tail (q4_hc_tail.h: one launch fewer, the same bits); otherwise the source's own
  > launch goes first."
- `runtime/qwen4exp/qwen4exp_capture.cc:420-422` (cross()'s doc):
  > "The wide lists at the shape set's hc_tail_rows hold it back for the next combine (combine(): with
  > its norm weights the _HCT form, tp_sum(buf, land, sum_ctr, state, spin_limit, ctrl, H, inj,
  > norm_w, xn), grid (1, M), which folds the sum into H and writes xn as q4_hc_combine_norm _S1 does
  > instead of writing the sum)."
- `runtime/qwen4exp/qwen4exp_capture.cc:1473-1474`:
  > "the finish, held back at the shape set's hc_tail_rows for the next combine (combine(): with its
  > norm weights `w` the _HCT form, which writes H and xn as q4_hc_combine_norm _Y does instead of y)"
- `runtime/qwen4exp/qwen4exp_capture.h:77-78`:
  > "At the shape set's hc_tail_rows (q4m's 16 rows) a normed combine after the MoE's finish (and under
  > tp after tp_sum) runs in that launch (the _HCT forms, q4_hc_tail.h: one launch fewer a gated
  > residual, the same bits)."

Note the asymmetry with the idea under study: `_HCT` fuses the combine **into its producer** (the
y-maker) at 1024-thread WGs, one WG a row, and was measured *slower at 5-8 rows* — the row counts the
recompute idea targets.

### Combine-into-down / norm-in-down

**No comment in `q4_hc.cl`, `qwen4exp_kernels.h` or `qwen4exp_capture.cc` records an attempted or
rejected combine-into-down or norm-in-down fusion.** I searched all three files plus the tail/moe/tp
comments above. The nearest recorded neighbour fusion runs the *other* way - the up-mix's 320 SiLUs
moved *into the down* (`DN_ACT`, `_A`), `kernels/qwen4exp_kernels.h:253-259`:

> "Whether the lists' down writes the up-mix's activations (_A) at M: ... (qwen4exp_kernels_test
> --bench-hc8, card 1, the pair down||inject + up-mix bitwise the raw-sum pair: 17.43 -> 17.35 us; the
> down alone 8.78 -> 9.28, the up-mix's 320 SiLUs gone from its 160 work-groups). The other shape sets
> and the final mixer keep the raw sums at one row (unmeasured; one launch a token for the final mixer)."

### Measured combine-kernel form changes (not neighbour fusions, recorded for completeness)

- `q4_hc.cl:157-166` (`HC_SG`, the M >= 2048 sub-group form):
  > "Bench (qwen4exp_kernels_test --bench-hc-norm, 4096 rows), 256-lane form -> this: Qwen4-35B-A3B's
  > widths _S1 513 -> 453 us (458 -> 518 GB/s), _Y 473 -> 422, _E 490 -> 285, _X 334 -> 257;
  > Flash-Next's _S1 647 -> 573, _Y 587 -> 536 - about the ~530 GB/s a device copy reaches. One
  > sub-group a (stream, row) was 1.10x at Qwen4-35B-A3B's widths but 0.91x at Flash-Next's (its
  > 2560-value row in one sub-group's registers)."
- `q4_hc.cl:298-301` (`HC_TREE`, the two-barrier sum that replaced the nine-barrier tree):
  > "HC_TREE (the 256-lane form's default; _T0 the bench's form before it): the norm's weights are read
  > before the row check, so their reads run under the Control word's and the row's instead of after the
  > sum; the sum takes two barriers in place of nine - the 16 sub-groups' partials go to SLM once,
  > sub-group 0 adds them in the tree's pairs (strides 128 .. 16 are sub-groups 8 .. 1 apart) and its
  > lanes by shuffles (8 .. 1): every addition the tree's, in its order."
  `_T0` is named as "the decode rows' form before the two-barrier sum" (`qwen4exp_kernels.h:229-231`;
  built by `kernels/CMakeLists.txt:1750-1769`).
- `q4_hc.cl:176-177` (`HC_MOE_K`, prefill only): "Cooperatively form the rank-ordered MoE row once in
  SLM. The same two subgroups per HC stream then fold and norm." No numbers given.

Adjacent measured down/up-mix numbers (context for what a merged kernel joins):
`qwen4exp_kernels.h:267-278` (`hc_down_i8_mr`: "One row a work-group lost at 4 rows (0.8x) ... at 5
rows (0.84-0.92x) and at 7 (0.83-1.02x)"; at 8 rows four rows a work-group: "q4m down||inject 17.9 ->
11.9 us, its final down 17.8 -> 7.9"); `qwen4exp_kernels.h:129-137` (`up_mix_kr`);
`q4_hc.cl:69-77` (`_KR8 _A`: "the pair down + up-mix 24.3 -> 21.0 us at q4m's 8 rows").

---

## Q2. The combine's exact arithmetic, `_Y` and `_S1` (256-lane `HC_TREE` form, `q4_hc.cl:310-391`)

### Inputs (declarations and widths: `q4_hc.cl:145-147`, Flash-Next widths; q4m: HIDDEN 2048)

| arg | type / layout | cite |
|---|---|---|
| `ctrl` | u32; row count `ctrl[CTRL_NACT]`, `n_rows` = min(n, M) | `q4_hc.cl:131-134` |
| `H` | bf16 `[M][4][HIDDEN]`, row-major (m, s, k) | `q4_hc.cl:147`, indexing `:321` |
| `src` `_Y` | bf16 `[M][HIDDEN]` — the MoE block's y (`b_->y`) | `q4_hc.cl:145-146`, capture `:519` |
| `src` `_S1` | fp32 `[1][M][HIDDEN]` — partials slice 0 (`b_->partials`, `slices_ = 1`) | `q4_hc.cl:145-146`, capture `:518,425` |
| `inj` | fp32 `[M][4]`, holding bf16 values (up-mix's output) | `q4_hc.cl:147` |
| `norm_w` | fp32, per-stream slice of HIDDEN | `q4_hc.cl:284,318` |
| `xn` (out) | bf16 `[M][4][HIDDEN]` | `q4_hc.cl:147,377` |

Per work-group: `s = get_group_id(0)`, `m = get_group_id(1)`, uniform early exit
`if (m >= n_rows(ctrl)) return` (`q4_hc.cl:313-320`); `w_inj = inj[m*HC + s]` read once
(`q4_hc.cl:324-325`).

### The fold, per k, j ascending (`k = lid + 256j`, `PER_LANE = HIDDEN/256 = 8` at q4m)

`_Y` (`q4_hc.cl:342-345`), with `rf(x) = bf16f(rne_bf16(x))` (`q4_hc.cl:106`):

```
y  = bf16f(src[m*HIDDEN + k])                      // y is already bf16
hb = rne_bf16(bf16f(h[k]) + rf(y * w_inj))         // product rounded to bf16, then the add rounded
h[k] = hb                                          // H updated in place, bf16
```

`_S1` (`q4_hc.cl:332-336`), SRC_S = 1:

```
ys = 0.0f; ys += src[0*M*HIDDEN + k]               // fp32 accumulation, ascending j (header: "rne(sum_{j < SRC_S} slices[j][m][k])", q4_hc.cl:14)
hb = rne_bf16(bf16f(h[k]) + rf(rf(ys) * w_inj))    // ys -> bf16, product -> bf16, add -> bf16
h[k] = hb
```

Header's statement of the reference rounding (`q4_hc.cl:11-12`): "the reference's `H = H0 + y (x) inj`
(M:1294-1301: the product rounded to bf16, then the add rounded)". `q4_hc_tail.h:36` performs the
identical `_Y` arithmetic (`hb = rne_bf16(bf16f(h[k]) + bf16f(rne_bf16(bf16f(yrow[k]) * w_inj)))`),
confirmed bitwise-equivalent there (`q4_hc_tail.h:7`).

### The norm (`HC_TREE` path, `q4_hc.cl:349-368`)

- Accumulation: `hv[j] = bf16f(hb)` (f32 of the bf16 H), `acc = fma(hv[j], hv[j], acc)`, j ascending
  (`q4_hc.cl:349-350`). Header (`q4_hc.cl:20-21`): "lane i accumulates fma(h, h, acc) over k = i + 256
  j, j ascending, then the pairwise tree 128 .. 1".
- Precision: fp32 throughout; the norm weights `wv[j] = norm_w[s*HIDDEN + lid + 256j]` are read as fp32
  *before* the row check (`q4_hc.cl:316-318`).
- Tree (256 partials): `red[256]` SLM, one barrier (`q4_hc.cl:353-355`); sub-group 0 (`lid < 16`)
  gathers `v[g] = red[16g + lid]`, g < 16 (`:358-360`), folds `v[g] += v[g + st]` for st = 8..1
  (`:361-362`), then `t = v[0]` across its 16 lanes by `intel_sub_group_shuffle_xor` d = 8..1
  (`:363-364`); `lid == 0` writes `rs = 1.0f / sqrt(t / (float)HIDDEN + 1e-6f)` (`:365`); barrier;
  `rstd = rs` (`:367-368`). Comment (`q4_hc.cl:298-301`): the additions are "the tree's, in its order"
  - strides 128..16 are sub-groups 8..1 apart, then lanes 8..1.
- Epsilon and rounding: `1 / sqrt(sum / HIDDEN + 1e-6)`; header (`q4_hc.cl:21`): "(correctly rounded;
  never rsqrt)". Epsilon `1e-6f`, added after the division (`q4_hc.cl:365`).
- The non-TREE fallback (`HC_TREE 0`, `_T0`) is a plain stride-128..1 SLM tree (`q4_hc.cl:370-374`) -
  same order family, more barriers; not the wide lists' form.

### What is written

- `xn[m][s][k] = rne_bf16(hv[j] * rstd * wv[j])` (`q4_hc.cl:381`; non-TREE twin `:383`): two fp32
  multiplies left-to-right, `(hv * rstd) * wv`, then **one** rounding to bf16 - this is where `xn` takes
  its storage type. Header (`q4_hc.cl:19`): "xn[m][s][k] = rne(f32(H) x rstd_s x (1 + w)[s x 2560 +
  k])". The kernel multiplies `norm_w` **as stored**; whether the buffer holds `w` or `1 + w` is
  loader-side and not in these files (UNKNOWN 2).
- `H` as per the fold above (`q4_hc.cl:336,340,345`), bf16, whole row per (s, m) WG - one writer.
- Nothing else. (`HC_NORM 0` `_NN` writes H only, `q4_hc.cl:386-390`; the prompt-only `HC_RSTD` writes
  rstd fp32 `[M][4]` in xn's place and never xn, `q4_hc.cl:278-282`.)

A recompute inside the down must reproduce: the fold's three rne_bf16 roundings (`_S1`) / two
(`_Y`), the fp32 fma chain in the exact k = lid + 256j assignment, the 256-tree in its exact order
(16 sub-groups x 16 lanes, strides 128..16 then 8..1), `1/sqrt(t/2048 + 1e-6f)` correctly rounded, and
the single final `rne_bf16` on `(hv * rstd) * w`.

---

## Q3. The down's input path (`q4_hc_down_i8`, `q4_hc.cl:959-1061`)

- **Layout / type of `xn`**: bf16 `[M][4][HIDDEN]`, pitch `HCN` = 4 x 2048 = 8192 at q4m
  (`q4_hc.cl:96`, 956's comment "x bf16 [M][10240] (xn)" is the Flash-Next width; the kernel uses the
  `HCN` pitch, `q4_hc.cl:967`). The down's argument is `x` = `b_->xn` (capture `:596`).
- **SLM staging: none.** `xn` is read straight from global per group:
  `intel_sub_group_block_read_us` (scalar per-lane sub-group block reads) at
  `q4_hc.cl:989-990` (rows 0..DN_R0-1) and `:999-1000` (rows 8..DN_MR-1 when DN_MR > 8), addresses
  `x + m*HCN + g*32` and `+ 16`, packed row-major into the DPAS operand registers `a0`/`a1` (short8)
  (`q4_hc.cl:986-993`). Comment (`q4_hc.cl:985`): "A: the rows' 16 k a lane each (lane = k)". The
  `DN_DPAS = 0` scalar twin reads `vload16` instead (`q4_hc.cl:1023-1024`). The exact lane-to-k mapping
  inside the `intel_sub_group_bf16_bf16_matrix_mad_k16` operands is Intel extension semantics not
  defined in these files (UNKNOWN 5).
- **K split**: sub-group q owns k-groups `g0 = q*DN_G .. g0 + DN_G`, `DN_G = HCN/32/DN_KS = 8` at q4m
  (`q4_hc.cl:931,965`), i.e. **contiguous k in [q*256, q*256 + 256) of the row's 8192** (all 4 streams
  are inside that K range - the stream index is part of the k address, `q4_hc.cl:377` vs `:967`).
  Slices merge by the fixed pairwise SLM tree, strides DN_KS/2..1 (`q4_hc.cl:1046-1052`; header
  `q4_hc.cl:46-49`).
- **Rows and streams one WG reads**: the WG covers `r0 = get_group_id(1)*DN_MR` .. `+DN_MR` rows
  (`q4_hc.cl:966`) and **all 4 streams** (whole HCN per row). M8: `DN_MR = 4` (`hc_down_i8_mr`,
  `qwen4exp_kernels.h:278`), grid `(272/16 = 17, 8/4 = 2)` (capture `:590-598`). M5: `mr = 0` ->
  one-group build, `DN_MR` defaults to M = 5 (`q4_hc.cl:938-940`), grid `(17, 1)`.
- **Columns**: `n = get_group_id(0)*16 + lane` (`q4_hc.cl:964`); int8 weight tiles and fp16 scales are
  its own 16 columns x all K (`q4_hc.cl:969-970`, header `:46-49`).
- **Work-group size**: `reqd_work_group_size(16 * DN_KS, 1, 1)` = 512 with
  `intel_reqd_sub_group_size(16)` (`q4_hc.cl:957-958`; `hc_down_i8_wg` / `kHcDownI8Ks = 32`,
  `qwen4exp_kernels.h:265-266`).
- **SLM in use**: the only `__local` is `float red[DN_KS][DN_MR][16]` (`q4_hc.cl:961`) = 32 x DN_MR x
  16 x 4 B = **8192 B at DN_MR 4 (M8), 10240 B at DN_MR 5 (M5)**. The device's SLM budget per work-group
  is stated nowhere in these files (UNKNOWN 1). For scale: the up-mix `_KR` form already declares
  `tg[8][8][64] + sg[8][64] + p[8][64]` floats ≈ 20 KB (`q4_hc.cl:731-732`), so at least ~20 KB is
  known to work on the device (inference from that build, not a stated budget).
- **No `ctrl`, no row guard**: the signature is `(w, x, out)` (`q4_hc.cl:959-960`) - the down computes
  and writes rows `r0 .. r0+DN_MR` unconditionally, including rows past `n_rows(ctrl)`, which the
  combine skips (`q4_hc.cl:320`).
- Output: `_A` (`DN_ACT`) writes `hc_act` / `hc_inj` values instead of raw sums (`q4_hc.cl:1053-1057`);
  otherwise raw fp32 sums (`:1058-1061`).

---

## Q4. Who else reads `xn` or the updated `H` between combines

Within one gated residual (combine -> down -> up_mix), per the capture's launch sequence
(`qwen4exp_capture.cc:570-584`):

| consumer | reads | cite |
|---|---|---|
| `q4_hc_down_i8` | `xn`, whole K of its rows (Q3) | capture `:596`; kernel `q4_hc.cl:959,967,989-990` |
| `q4_hc_up_mix` (`_KR8_A`, the wide lists' form: `up_mix_kr` 8, `qwen4exp_kernels.h:137,248-251`) | `xn` at its own columns: `xv[i] = bf16f(xn[(m0+r)*HCN + n])`, read before the chain | capture `:580`; kernel `q4_hc.cl:744` (also `:686` `_R`, `:843,911` one-row forms - not bound here) |
| `q4_hc_up_fin` | `xn` - **prompt path only** (UP_GEMM), not in the wide lists | `q4_hc.cl:500-510` |

`H` readers (persistent across layers; written by the combine at `q4_hc.cl:336,340,345`):

| consumer | reads | cite |
|---|---|---|
| the next `q4_hc_combine_norm` | its own (s, m) slice as the fold's base | `q4_hc.cl:321,335,340,345` |
| `q4_pf_ple_gate` (PLE layers) | H's stream slice: `hv[j] = bf16f(h[k])`, then its own `wg_rstd` norm and qk dot | `kernels/qwen4exp/q4_pf_ple.cl:107-125` (read at `:115,122`, norm `:125`) |
| `tap_mean` (drafter taps) | **at q4m it reads `b_->x`, not H**: `taps_at_read` is true exactly for q4m (`kernels/qwen4exp_kernels.h:448`: `&sh == &kQwen4Moe`), and capture passes `read ? b_->x.ptr() : b_->H.ptr()` | capture `:545-555` (`:551`); `qwen4exp_kernels.h:437-441` ("`streams` 1: a copy of one hidden row (taps_at_read's x rows)") |
| `h_tap` diagnostic copy | copies all of H after each combine (when `spec_.h_tap` set) | capture `:528-530` |
| `tapped()` | copies H to `tap_` after a `_Y` (or dense `_S1`) combine (when `tap_` set) | capture `:534-540` |
| `_HCT` finish (only at `hc_tail_rows` = 16, not these lists) | reads and writes H | `q4_hc_tail.h:30-37` |

Not readers of either: the PLE gather / `ple_e` path (writes `ple_e`, reads ids/table -
access_classes row 34), `gemm_sm` / `gdn_step` / attention (read `x`, the up-mix's output).

So between a combine and the next combine, the only *kernel* consumers are the down and the up-mix (both
read `xn`); `H` is read by the next combine, the PLE gate (PLE layers), and the optional host copies /
`tap_mean` (which at q4m reads `x`).

---

## Q5. What blocks the recompute, as the code stands

1. **Work-group size mismatch.** Combine: `reqd_work_group_size(256)` (`q4_hc.cl:309`; `kHcWg`,
   `qwen4exp_kernels.h:70`). Down: `reqd_work_group_size(16 * DN_KS) = 512` (`q4_hc.cl:958`). The
   combine's tree is exactly 256 lanes = 16 sub-groups (`q4_hc.cl:356-366`). One down WG at M8 spans
   DN_MR x HC = 16 (stream, row) pairs; reproducing 16 trees of 16 sub-groups each needs 256
   sub-groups in flight - the WG has 32 - so trees serialise (8 rounds with barriers) or all partials
   stage in SLM (16 x 256 floats = 16 KB, on top of `red`'s 8 KB).
2. **The norm's lane/k assignment vs the down's K split.** The combine's lane i accumulates the
   strided set k = i + 256j, j ascending (`q4_hc.cl:327-328`); the down's sub-group q owns a
   contiguous 256-k slice (`q4_hc.cl:931,965`). Per-thread fp32 groupings therefore differ, so a
   bitwise recompute must regather values into the combine's exact assignment (or rebuild the tree in
   its exact order from differently-grouped partials) - the additions' order is the observable
   ("every addition the tree's, in its order", `q4_hc.cl:298-301`).
3. **Redundancy factor.** Every one of the 17 column WGs per row-group reads the whole K of its rows
   (`q4_hc.cl:989-990`; grid `(17, M/mr)`, capture `:598`; `hc_down_rows` 272,
   `qwen4exp_kernels.h:126`), so each would recompute the same combine: 17x the combine's work
   (M8: 34 WGs x 16 (stream, row) pairs = 544 recomputes vs the list's 32; M5: 17 x 20 = 340 vs 20).
   Derived from the cited grid/ownership facts.
4. **Extra input reads per WG.** A recomputing WG needs, per row: H (4 x 2048 bf16 = 16 KB), y (2048
   bf16 = 4 KB) or partials (2048 fp32 = 8 KB), inj (4 fp32), and norm_w (4 x 2048 fp32 = 32 KB;
   `q4_hc.cl:318`). The standalone combine reads norm_w at 8 KB per (s, m) WG; the merged form reads it
   32 KB per row x 17 WGs - ~4x the per-row norm_w traffic at M8 (derived from the cited sizes and
   grid).
5. **The H write needs exactly one writer, plus the row guard.** The combine writes H per (s, m)
   (`q4_hc.cl:336,340,345`) and skips rows at/past `n_rows(ctrl)` uniformly (`q4_hc.cl:320`). The down
   has no `ctrl` argument and no guard (`q4_hc.cl:959-960`): a merged kernel must pass `ctrl`, elect
   one WG (e.g. `get_group_id(0) == 0`) to write H, and keep the guard - otherwise all 17 WGs write the
   same H, and rows past `n_act` receive H writes the standalone combine never makes (the consumer
   impact of that is UNKNOWN 4).
6. **SLM.** Current down SLM: `red[DN_KS][DN_MR][16]` = 8 KB (M8) / 10 KB (M5) (`q4_hc.cl:961`). The
   merge adds the norm tree's SLM (`red[256]` floats = 1 KB, `q4_hc.cl:353`) and possibly the 16 KB
   partial staging of item 1. The device's SLM budget is not stated in these files (UNKNOWN 1); the
   up-mix `_KR` form's ~20 KB (`q4_hc.cl:731-732`) shows ~20 KB is achievable, nothing more.
7. **`reqd_work_group_size` / sub-group attributes.** Both kernels pin `intel_reqd_sub_group_size(16)`
   (`q4_hc.cl:307,957`) - compatible - but a merged kernel must satisfy the down's exact 512 while
   running 256-lane trees; `#pragma OPENCL FP_CONTRACT OFF` (`q4_hc.cl:80`) must hold for both halves.
8. **Argument/signature changes.** The merged kernel needs `ctrl`, `src` (y or partials), `inj`,
   `norm_w` added to the down's `(w, x, out)` (`q4_hc.cl:959-960`), and the `CTRL_POS`/`CTRL_NACT`
   defines (`q4_hc.cl:85-87`; the down's builds already pass `CTRL_DEFINES`, e.g.
   `kernels/CMakeLists.txt:2616-2635`).
9. **DN_MR interacts with the row split.** The lists' down splits rows to fill the card
   (`qwen4exp_kernels.h:267-278`: one row a WG "lost at 4 rows (0.8x) ... at 5 rows (0.84-0.92x)");
   a merged kernel inherits whichever split it is built with - M8 runs DN_MR 4 (grid y 2), M5 runs
   DN_MR 5 (grid y 1), so the recompute granularity differs between the two lists (4 rows x 4 streams
   vs 5 rows x 4 streams per WG, x17 column WGs each).

---

## UNKNOWN list

1. **Device SLM budget per work-group.** Not stated in any cited file. The only bound visible: the
   up-mix `_KR` build declares ~20 KB of `__local` (`q4_hc.cl:731-732`) and ships, so >= ~20 KB works;
   the ceiling is UNKNOWN.
2. **Whether `norm_w` holds `w` or `1 + w`.** The header writes the formula as "(1 + w)"
   (`q4_hc.cl:19`) while the kernel multiplies the buffer as-is (`q4_hc.cl:318,381`); whichever side
   adds the 1 is loader-side, outside the cited files.
3. **Combine-into-down / norm-in-down prior art.** No comment recording such an attempt exists in the
   three named files (or the tail/moe/tp comments checked); whether one exists elsewhere (tests,
   research notes) was not searched.
4. **Consumer impact of H/xn writes for rows past `n_act`.** The combine skips them (`q4_hc.cl:320`);
   the down already writes `down_f32` for them unconditionally (`q4_hc.cl:959-1061`, no guard). Whether
   anything downstream reads H/xn of inactive rows is not determinable from these files.
5. **Exact DPAS operand lane-to-k mapping in the down.** The reads are 1 ushort per lane per call at
   `x + m*HCN + g*32 (+16)` (`q4_hc.cl:989-990`), packed into `a0`/`a1`; the comment says "the rows'
   16 k a lane each (lane = k)" (`q4_hc.cl:985`), but the `intel_sub_group_bf16_bf16_matrix_mad_k16`
   operand layout is extension semantics defined nowhere in these files.
6. **The 5-8-row lists' per-launch timing (~4.3 us a combine in the brief).** Not present in the cited
   source; the source's measured numbers are the block-level ones quoted in Q1
   (`qwen4exp_kernels.h:96-100,129-137,267-278`).