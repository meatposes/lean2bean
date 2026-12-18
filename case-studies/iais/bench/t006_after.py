#!/usr/bin/env python3
"""T006 P-033/P-034: in the 8-row list, the HC triple's kernels (combine, down, up-mix) and the crossings, by the last
crossing before them (finish_mail or tp_sum), median us a launch, card 0 / card 1. Usage: t006_after.py LOG..."""
import sys, collections, statistics as st
KEEP = ("q4_hc_combine_norm", "q4_hc_down_i8", "q4_hc_up_mix", "q4_moe_finish_mail", "tp_sum", "t006_touch")
for path in sys.argv[1:]:
    d = collections.defaultdict(list); last = {}
    for line in open(path):
        if not line.startswith("launch 8-row"): continue
        p = line.split(); us = float(p[2]); dev = p[4]; name = p[6]
        if name in ("q4_moe_finish_mail", "tp_sum"): last[dev] = "fin" if name.startswith("q4") else "sum"
        if name in KEEP: d[(name, last.get(dev, "-"), dev)].append(us)
    out = collections.defaultdict(dict)
    for (n, a, dev), v in d.items(): out[(n, a)][dev] = f"{st.median(v):5.2f}"
    print(path.split("/")[-1].replace("q4probe-", "").replace(".log", ""))
    for (n, a), v in sorted(out.items()):
        print(f"  {n:20} after {a:3}  d0 {v.get('d0','  -  ')}  d1 {v.get('d1','  -  ')}")
