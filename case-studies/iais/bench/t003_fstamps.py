#!/usr/bin/env python3
"""T003: the W finish's wait from its stamps (B70_TP_MOE_EARLY_MAIL=WS, B70_PROBE_STAMPS=W). The 4096 values a card:
the down's [tile][set row][start, end] (2048), then the finish's [row][column group][start, last take] (128).
Cycles to us by the down's span = TR_US. Prints, a card: the finish work-groups' take time (end - start) by column
group (8 groups of 256 columns = 16 tiles each, tile ids ascending), and the finish's start after the down's end."""
import sys
args = sys.argv[1:]
TR_US, NY = 21.15, 8
if "--tr" in args: i = args.index("--tr"); TR_US = float(args[i + 1]); del args[i:i + 2]
for path in args:
    for line in open(path):
        if not line.startswith("stamps d"): continue
        v = [int(x) for x in line.split(":")[1].split()]
        down = [(v[2 * i], v[2 * i + 1]) for i in range(1024)]
        fin = [(v[2048 + 2 * i], v[2048 + 2 * i + 1]) for i in range(64)]
        s0 = min(p[0] for p in down); e1 = max(p[1] for p in down)
        us = TR_US / (e1 - s0)
        f0 = min(p[0] for p in fin)
        print(f"{path.split('/')[-1]} d{line[8]}: finish starts {(f0 - e1) * us:+.2f} us after the down's last end")
        for g in range(8):
            row = [((fin[m * 8 + g][1] - fin[m * 8 + g][0]) * us, (fin[m * 8 + g][1] - e1) * us) for m in range(8)]
            print(f"  columns {g * 256:4d}-{g * 256 + 255:4d}: take {min(r[0] for r in row):6.2f}-{max(r[0] for r in row):6.2f} us,"
                  f" done {min(r[1] for r in row):6.2f}-{max(r[1] for r in row):6.2f} us after the down's end")
