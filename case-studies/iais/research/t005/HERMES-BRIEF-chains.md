# Hermes brief: each verify-list kernel's dependency chain (lean2bean T006, the kernel floor map)

You are extracting facts from source code for a Lean model. **Read only.**
- Do not edit any file in the iais tree.
- Do not build, run docker, or touch any GPU.
- Do not write Lean.

Accuracy matters more than coverage. **If a fact is not clear from the code, write `UNKNOWN` and say why. Never guess.**
Every fact needs a `file:line` citation.

## Why
Bitwise output fixes the order of every floating-point operation. So for each kernel there is a longest chain of
operations that must run one after another, whatever the implementation: its critical path. Claude will prove a
lower bound on each kernel's time from that chain and compare it with the measured time. Your job is to read each
kernel's chain off the code, **as the 8-row (M = 8) wide verify list binds it**, and the 5-row form where it differs.

## Inputs (paths inside your container)
- iais source: `<agent-data>/projects/iais/src/.claude/worktrees/l2b-opt/src/`
- The kernel list, grids and ownership, already extracted and checked:
  `<repo>/case-studies/iais/research/t005/access_classes.md`. Use its rows and binaries. Read its citations
  first; they point at each entry and its capture call.
- The launch order: `<repo>/case-studies/iais/research/t005/launch_skeleton.json`

## What to extract, for each kernel entry (rows 1-36 of access_classes.md)
Follow ONE output value through the code: one element of the kernel's output, as one work-item computes it. Count
the steps it must take in order. Columns:

1. **kernel / binary** (as in access_classes.md).
2. **WG size and grid at M = 8**, and the number of work-groups. Copy from access_classes.md; correct it if the code
   says otherwise.
3. **Dependent global-memory rounds:** how many times the work-item must wait for a global load before it can issue
   the next. Loads issued together are one round. A load whose address or need depends on an earlier load's value is
   a new round: an index from a route or plan, a flag being polled. Say what each round loads.
4. **Serial arithmetic chain per work-item:** the length of the longest chain of dependent floating-point operations
   one work-item runs, at M = 8. For example "an fma chain over j = 0..7 (K / 256 steps)", "a DPAS chain over 64 K
   steps", or "8 sums in sequence". Give the loop bounds and their values at M = 8 and K, N as bound. Count a DPAS as
   one step and say so.
5. **Cross-lane reduction steps:** each SLM tree level, each sub-group shuffle or reduction, each work-group barrier
   on the chain, in order. Give their counts, for example "2 barriers + 8 shuffles (HC_TREE)".
6. **Special operations** on the chain: exp, rsqrt, division, sigmoid, sort or compare-exchange stages (count the
   stages of any sorting network).
7. **Cross-card waits** on the chain: which protocol, and what is waited for.
8. **Notes:** anything that makes the chain differ between work-groups. For example, the last work-group doing a
   tail, or rows past the active count exiting early.

## Method
1. Use access_classes.md's order. Do the 8-row GDN layer's kernels first, then the QSA layer's, then the MoE's, then
   the rest.
2. For each kernel, find the `#if` branch its binary's defines select (`kernels/CMakeLists.txt` maps names to
   defines). Read the header comment, then the entry's body.
3. Write each kernel's row as soon as you finish it. Do not hold the table in memory.

## Output
Write `<repo>/case-studies/iais/research/t005/kernel_chains.md`:
- one table (the columns above) with one row per kernel entry;
- under it, a short section per kernel with the code excerpts (the loop and its bounds, with citations) that justify
  columns 3-6;
- at the end, the list of every `UNKNOWN`, with the reason.

Time box: 2.5 hours, or all 36 rows, whichever comes first. Write what you have.
