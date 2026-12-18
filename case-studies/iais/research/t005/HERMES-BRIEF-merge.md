# Hermes brief: can independent launches of iais's verify lists run side by side? (lean2bean T005, lead A-023)

You are extracting facts from source code. **Read only.**
- Do not edit any file in the iais tree.
- Do not build, run docker, or touch any GPU.
- Do not write Lean.

Accuracy matters more than coverage. **If a fact is not clear from the code, write `UNKNOWN` and say why. Never guess.**
Every fact needs a `file:line` citation.

## Background (already proved; do not re-check)
In the wide (5-8 row) verify lists, some adjacent launches share no data, so they could run at the same time:
- GDN layer: `gemm_sm` qkvz (N6144) and `gemv_bf16` a‖b (N128). Both read `b_->x`.
- QSA layer: `gemm_sm` qkvg (N4608), `gemv_bf16` idx (N640), `attn_prep_kv8`, `q4_qsa_prep`.
  - attn_prep reads only the qkvg output.
  - qsa_prep reads only the idx output.
- Tap layers: `tap_mean` reads `b_->x` beside the qkvz gemm.

Today every launch goes into one in-order Level Zero list, so they run one after another. The goal is to find the
cheapest code change that lets each independent launch run beside its partner, with each kernel's code unchanged
(results bitwise identical).

## Inputs (paths inside your container)
- iais source: `<agent-data>/projects/iais/src/.claude/worktrees/l2b-opt/src/`
  - capture: `runtime/qwen4exp/qwen4exp_capture.cc` (the `launch()` helper is near line 470)
  - Level Zero wrappers: `l0/` (`cmdlist.cc`, `queue.cc`, `event.cc`, `sync_event.cc`)
  - engine: `runtime/qwen4exp/qwen4exp_tp_engine.cc`
  - kernels: `kernels/gemm_sm.cl`, `kernels/gemv_bf16.cl`, `kernels/kv8.cl`, `kernels/qwen4exp/q4_qsa.cl`,
    `kernels/tap_mean.cl`, and `kernels/CMakeLists.txt` (build options per binary)
- Previous extraction, for orientation: `<repo>/case-studies/iais/research/t005/access_classes.md`

## Questions
1. **How the lists are built.** How is a verify list recorded? Answer:
   - the list type and flags;
   - what `launch()` appends;
   - every non-launch command appended between launches in the wide verify lists (barriers, events, waits, fills,
     copies), with where and why.
2. **The call sites.** For each independent group above: the exact capture functions and lines that launch them, in
   order. Then the buffers each one reads and writes, as bound at the call (argument by argument). Say whether any
   two of them write the same buffer, or one writes what another reads (a hazard if they ran at once). Include
   scratch that is reused, for example `b_->partials` slices, `idx`, `ab`.
3. **Existing concurrency.** Does iais already run anything on a second command list or queue, overlapping the main
   one? Look for several compute queue ordinals or indices, a "side" list, signal and wait events between lists, or
   the drafter running beside the target. For each mechanism, give the code and how the join is done.
4. **One merged kernel.** For `gemm_sm` (the qkvz and qkvg binaries) and `gemv_bf16` (the N128 and N640 binaries),
   and for `attn_prep_kv8` and `q4_qsa_prep`:
   - `reqd_work_group_size` and the sub-group size;
   - GRF mode (`-cl-intel-256-GRF-per-thread` or none);
   - SLM use (`__local` sizes);
   - the build options and defines from `kernels/CMakeLists.txt`.

   Then say what blocks putting each pair into one kernel that dispatches by group id: different work-group sizes,
   GRF modes, defines that conflict, or a `#pragma OPENCL FP_CONTRACT` difference.
5. **Out-of-order option.** Do any comments, docs (`docs/`) or code in iais discuss non-in-order lists, multiple
   CCS engines, or running kernels concurrently? Quote them with citations. Many of iais's comments record measured,
   rejected ideas.

## Output
Write `<repo>/case-studies/iais/research/t005/merge_feasibility.md`:
- one section per question;
- a final list of every `UNKNOWN`, with the reason.

Time box: 90 minutes. Write as you go.
