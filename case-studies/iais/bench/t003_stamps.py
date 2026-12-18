#!/usr/bin/env python3
"""T003 calibration of the early mail's waves: the _EMRS down's per-work-group start / end cycles (one layer, each
card) -> each 16-column tile's completion, then the mail replayed: a tile's 1 KB leaves at its completion and the link
drains at BETA (P-010 / P-011: 13.4 GB/s). Prints De, the payload still on the link when the down's reads end, and the
equivalent wave count w = D / De. Cycles are scaled to us by the down's measured time a layer (TR_US).
Usage: t003_stamps.py LOG [LOG...] [--tr 18.56] [--ny 8]"""
import sys, statistics
args = sys.argv[1:]
TR_US, NY = 18.56, 8
if "--tr" in args: i = args.index("--tr"); TR_US = float(args[i + 1]); del args[i:i + 2]
if "--ny" in args: i = args.index("--ny"); NY = int(args[i + 1]); del args[i:i + 2]
GATHER = "--gather" in args   # the W form: a tile's mail leaves at its gathering work-group's end (set row NY - 1)
if GATHER: args.remove("--gather")
BETA = 13.4e3          # bytes / us
TILE_B = 8 * 16 * 2 * 4  # rows x columns x two words x 4 B = 1 KB
D_US = 128 * TILE_B / BETA
res = []
for path in args:
    for line in open(path):
        if not line.startswith("stamps d"): continue
        card = line[8]
        v = [int(x) for x in line.split(":")[1].split()]
        pairs = [(v[2 * i], v[2 * i + 1]) for i in range(len(v) // 2)]
        ntile = len(pairs) // NY
        s0 = min(p[0] for p in pairs); e1 = max(p[1] for p in pairs)
        span = e1 - s0
        us = TR_US / span
        if GATHER:
            comp = sorted((pairs[t * NY + NY - 1][1] - s0) * us for t in range(ntile))
            gw = sorted((pairs[t * NY + NY - 1][1] - max(pairs[t * NY + g][1] for g in range(NY - 1))) * us
                        for t in range(ntile))
            print(f"  gather wait after the tile's other work-groups (us): p50 {gw[ntile // 2]:.2f} p90 {gw[int(0.9 * (ntile - 1))]:.2f}")
        else:
            comp = sorted((max(pairs[t * NY + g][1] for g in range(NY)) - s0) * us for t in range(ntile))
        drain = 0.0
        for c in comp: drain = max(drain, c) + TILE_B / BETA
        end = span * us
        de = max(0.0, drain - end)
        q = [comp[int(f * (ntile - 1))] for f in (0.1, 0.25, 0.5, 0.75, 0.9)]
        res.append(de)
        print(f"{path.split('/')[-1]} d{card}: tiles {ntile}, completion (us from the first start) p10 {q[0]:.2f} "
              f"p25 {q[1]:.2f} p50 {q[2]:.2f} p75 {q[3]:.2f} p90 {q[4]:.2f}, last {comp[-1]:.2f} of {end:.2f}; "
              f"De {de:.2f} us (D {D_US:.2f}), w = D / De {D_US / de if de > 0 else float('inf'):.1f}")
if res: print(f"De median {statistics.median(res):.2f} us over {len(res)} samples")
