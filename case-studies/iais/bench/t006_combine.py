#!/usr/bin/env python3
"""T006 P-032: the 8-row list's hc_combine_norm launches by variant and by the kernel before them (t006_touch skipped
over, its own time reported), card 0 and card 1, median us. Usage: t006_combine.py LOG..."""
import sys, collections, statistics as st
for path in sys.argv[1:]:
    d = collections.defaultdict(list); pad = collections.defaultdict(list); tot = {}
    prev = {}; padded = {}
    for line in open(path):
        if not line.startswith("launch 8-row"): continue
        p = line.split(); us = float(p[2]); dev = p[4]; name = p[6]; var = p[7]
        if name == "t006_touch":
            pad[dev].append(us); padded[dev] = True; continue
        if name == "q4_hc_combine_norm":
            v = var.split("_M8_")[1].split("_D2048")[0]
            d[(dev, v, prev.get(dev))].append(us)
        prev[dev] = name; padded[dev] = False
    print(path.split("/")[-1])
    for k, v in sorted(d.items()):
        if len(v) > 2: print(f"  {k[0]} {k[1]:5} after {k[2]:20} n={len(v):3} med {st.median(v):.2f} us")
    for dev, v in sorted(pad.items()): print(f"  {dev} t006_touch n={len(v)} med {st.median(v):.2f} us")
