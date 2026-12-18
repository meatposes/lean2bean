#!/usr/bin/env python3
"""T003: the W crossing's arrival against its issue, from one run's stamps (down + finish on one card; the peer's
issue is taken as this card's, the cards run in step). Per finish column group (16 tiles): the latest issue of its
tiles (gathering work-group end, us before the down's end) and the group's slowest take end (us after the down's end).
Two models: (I) arrival = issue + constant latency -> done - issue constant across groups;
(K) every word leaves at the down's end -> done independent of issue."""
import sys, statistics
TR_US, NY = 22.2, 8
for path in sys.argv[1:]:
    for line in open(path):
        if not line.startswith("stamps d"): continue
        v = [int(x) for x in line.split(":")[1].split()]
        down = [(v[2 * i], v[2 * i + 1]) for i in range(1024)]
        fin = [(v[2048 + 2 * i], v[2048 + 2 * i + 1]) for i in range(64)]
        s0 = min(p[0] for p in down); e1 = max(p[1] for p in down)
        us = TR_US / (e1 - s0)
        issue = [(down[t * NY + NY - 1][1] - e1) * us for t in range(128)]   # <= 0: before the down's end
        rows = []
        for g in range(8):
            iss = max(issue[16 * g:16 * g + 16])
            done = max((fin[m * 8 + g][1] - e1) * us for m in range(8))
            rows.append((g, iss, done, done - iss))
        lat = [r[3] for r in rows]; dn = [r[2] for r in rows]; iss = [r[1] for r in rows]
        corr = statistics.correlation(iss, dn) if len(set(iss)) > 1 else float("nan")
        print(f"{path.split('/')[-1]} d{line[8]}: groups' last issue {min(iss):+.1f}..{max(iss):+.1f} us, done "
              f"{min(dn):.1f}..{max(dn):.1f}, done - issue {min(lat):.1f}..{max(lat):.1f} (spread {statistics.pstdev(lat):.1f}), "
              f"corr(issue, done) {corr:+.2f}")
