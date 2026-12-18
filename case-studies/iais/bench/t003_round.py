#!/usr/bin/env python3
"""T003 G1 scope review: the served DFlash round from b70-serve's per-request dflash lines (greedy A/B server logs).
Per request line: iterations, drafts accepted / verified, the draft pass, the host between rounds, verify ms and count
by rows. Aggregates (rounds-weighted): the round's time split (draft / verify / host), ids per round (accepted + 1 a
round), the rows chosen, and the verify price by rows. Skips warm-up lines (draft > 10 ms)."""
import re, sys, collections
rounds = ids = 0
t_draft = t_host = t_ver = 0.0
rows_n = collections.Counter(); rows_t = collections.defaultdict(float)
for path in sys.argv[1:]:
    for line in open(path):
        m = re.match(r"dflash: K \d+, (\d+) iterations, (\d+)/(\d+) drafts accepted.*round ms: draft ([\d.]+), check [\d.]+, "
                     r"host between rounds ([\d.]+) \((\d+)\), verify by rows (.*)$", line)
        if not m: continue
        it, acc = int(m.group(1)), int(m.group(2))
        dr, host, nh = float(m.group(4)), float(m.group(5)), int(m.group(6))
        if dr > 10: continue
        rounds += it; ids += acc + it
        t_draft += dr * it; t_host += host * nh
        for r, ms, c in re.findall(r"(\d+): ([\d.]+) \((\d+)\)", m.group(7)):
            rows_n[int(r)] += int(c); rows_t[int(r)] += float(ms) * int(c)
            t_ver += float(ms) * int(c)
T = t_draft + t_host + t_ver
print(f"rounds {rounds}, ids {ids}: {ids / rounds:.2f} ids a round; round {T / rounds:.3f} ms: "
      f"draft {t_draft / rounds:.3f} ({100 * t_draft / T:.1f}%), verify {t_ver / rounds:.3f} ({100 * t_ver / T:.1f}%), "
      f"host {t_host / rounds:.3f} ({100 * t_host / T:.1f}%); {1000 * ids / T:.1f} ids/s a request (rounds only)")
print("rows chosen (share of rounds) and verify price:")
for r in sorted(rows_n):
    print(f"  {r} rows: {100 * rows_n[r] / rounds:5.1f}%  {rows_t[r] / rows_n[r]:.3f} ms  ({100 * rows_t[r] / t_ver:.1f}% of verify time)")
