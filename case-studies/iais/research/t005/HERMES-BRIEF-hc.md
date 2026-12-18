# Hermes brief: the HC chain - recomputing q4_hc_combine_norm inside q4_hc_down_i8? (lean2bean T005, next lead)

You are extracting facts from source code. **Read only.**
- Do not edit any file.
- Do not build, run docker, or touch any GPU.
- Do not write Lean.

Accuracy matters more than coverage. **If a fact is not clear from the code, write `UNKNOWN` and say why. Never guess.**
Every fact needs a `file:line` citation.

## Background
In the wide (5-8 row) tp verify lists, every layer runs the hyper-connection chain twice: `q4_hc_combine_norm`, then
`q4_hc_down_i8`, then `q4_hc_up_mix`. That is 81 combines a list, ~4.3 us each, and the combine is ~1% of the card's
bandwidth (latency-bound).

The idea under study: drop the combine launch. Each `q4_hc_down_i8` work-group would recompute the combine for its
own rows (at 8 rows: 4 rows x 4 streams; at 5 rows: all 5 rows x 4 streams) from the combine's inputs, then run as
today. One designated work-group would also write H (the residual), and `inj` if needed.

## Inputs (paths inside your container)
- `<agent-data>/projects/iais/src/.claude/worktrees/l2b-opt/src/`
  - `kernels/qwen4exp/q4_hc.cl`: the combine entries near lines 184 / 310; the down near 959; the header comments at
    the top (lines 1-120)
  - `kernels/qwen4exp_kernels.h`: lines 60-300, especially HC_TAIL near 99-104, `hc_down_i8_mr`, `hc_down_i8_wg`
  - `runtime/qwen4exp/qwen4exp_capture.cc`: `hc()` / `combine()` near lines 486-582
  - `kernels/CMakeLists.txt`: the q4_hc build lines
- Background: `<repo>/case-studies/iais/research/t005/access_classes.md`, rows 2-8

## Questions
1. **Rejected ideas.** Quote every comment in `q4_hc.cl`, `qwen4exp_kernels.h` and `qwen4exp_capture.cc` that records
   a measured or rejected way of merging, fusing or tailing the combine with its neighbours. Include HC_TAIL /
   `_HCT`, "y-maker's tail", and any combine-into-down or norm-in-down idea, with the numbers given.
2. **The combine's exact arithmetic** for the `_Y` and `_S1` forms used in the wide lists:
   - the inputs (H, y or the partials slice, `inj`, the norm weights) and how H is updated;
   - the norm: which reduction tree, which precision, the epsilon, and where `xn` is rounded to its storage type;
   - what is written (H, xn, anything else).

   Cite each step. A recompute must reproduce it bitwise.
3. **The down's input path.** How does `q4_hc_down_i8` read `xn`:
   - its layout and type;
   - SLM staging, if any;
   - which rows and streams one work-group reads;
   - the work-group size and SLM budget left (sizes of `__local` arrays).
4. **Who else reads `xn` or the updated H after the combine and before the next combine** (the up_mix reads `xn`?
   the PLE? the drafter taps?). For each consumer: kernel, file:line, and what it reads.
5. **What blocks the recompute**, as the code stands:
   - SLM size;
   - `reqd_work_group_size`;
   - the combine's norm needing the whole stream row (2048 values) where the down's sub-groups split K;
   - the H write needing exactly one writer;
   - anything else you find.

## Output
Write `<repo>/case-studies/iais/research/t005/hc_recompute.md`:
- one section per question;
- a final list of every `UNKNOWN`, with the reason.

Time box: 75 minutes. Write as you go.
