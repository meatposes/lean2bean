# Hermes brief: access classes of iais's verify-list kernels (lean2bean T005, step 1)

You are extracting facts from source code for a Lean model. **Read only.**
- Do not edit any file in the iais tree.
- Do not build, run docker, or touch any GPU.
- Do not write Lean.

Your output is one Markdown table file (below). Claude checks it and encodes it.

Accuracy matters more than coverage. **If a fact is not clear from the code, write `UNKNOWN` and say why. Never guess.**
Every fact needs a `file:line` citation. A fact with no citation is treated as `UNKNOWN`.

## Inputs (paths inside your container)
- iais source: `<agent-data>/projects/iais/src/.claude/worktrees/l2b-opt/src/`
  - kernels: `kernels/` and `kernels/qwen4exp/`
  - capture (where each kernel is launched, with its arguments and grid): `runtime/qwen4exp/qwen4exp_capture.cc`
  - kernel name helpers: `kernels/qwen4exp_kernels.h`, `kernels/kernels.h`
- The launch skeleton, read mechanically from the probe: `<repo>/case-studies/iais/research/t005/launch_skeleton.json`
  - the exact launch order of one GDN layer (18 launches) and one QSA layer (23 launches) of the 8-row and 5-row
    verify lists;
  - the prologue;
  - the 59 unique binaries, which belong to 19 kernel entry points.

## What to extract

One row per kernel entry point *as bound in these lists*. If two binaries of the same entry point differ in a way that
changes the answers (for example `q4_hc_combine_norm` `_Y` against `_S1`, or a `_tp` against a plain `gemm_sm`), give
each one its own row.

Columns:

1. **kernel / binary**: the entry name, and the binary name(s) from the skeleton.
2. **source**: `file:line` of the kernel entry, and of the capture call that launches it in the wide (5-8 row) lists.
3. **grid and ownership**: the launch grid (from the capture call), and what ONE work-group computes. For example:
   "16 output columns for all M rows", "one row's whole hidden vector", "one (row, slice) of the attention",
   "one 16-column tile for one set of experts". Cite where the code derives it from `get_group_id`.
4. **reads**: each input buffer, and *which part* one work-group reads. Use one of:
   - `own` (only elements this work-group's output depends on elementwise);
   - `row` (whole row(s) of M rows);
   - `all` (the whole buffer);
   - `gather` (indexed by another buffer: route, plan or selection).
   Name the buffer as the capture call names it (for example `b_->x`, `moe_h`, `part`, `land`).
5. **writes**: each output buffer, and the part one work-group writes.
6. **reduction**: does a work-group's output need a reduction over data other work-groups of the SAME launch produce
   or read? Answer yes or no, and say over what (K, the row's hidden vector, the experts...). Cite.
7. **depends on previous launch how**: for this kernel's main input, does a work-group need
   - (a) only the part of the previous launch's output that a single work-group of that launch produced;
   - (b) a whole row of it, which several work-groups produced;
   - (c) all of it;
   - (d) something from the other card (a crossing: wait on a flag, stamp or mailbox)?

   Cite the index expressions.
8. **cross-card**: does it send to or wait on the peer? Which protocol: `tp_wire.h` flag + stamp, `tp_mail.h`
   mailbox, or the early-mail research arm? Cite.
9. **notes**: anything that limits merging it with its neighbour, such as SLM use, a work-group size requirement,
   `reqd_work_group_size`, or an `#if` variant difference.

## Method
1. Start from the skeleton's GDN layer, then the QSA layer, then the prologue. Each launch's kernel name is in the JSON.
2. For each kernel, find its capture site (search `qwen4exp_capture.cc` for the entry name in quotes, for example
   `"q4_hc_up_mix"`), then the kernel source and its `#if` branch for the binary's defines. The binary name encodes
   the defines; `kernels/CMakeLists.txt` maps names to defines.
3. Read the kernel's header comment first: iais documents grid and ownership there, often precisely.
4. Write the table as you go. Do not hold it all in memory.

## Output
Write `<repo>/case-studies/iais/research/t005/access_classes.md` with:
- the table;
- a short list of every `UNKNOWN`, with the reason.

Time box: stop after all 19 entry points, or after 2 hours, whichever comes first, and write what you have.
