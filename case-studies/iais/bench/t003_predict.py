#!/usr/bin/env python3
"""T003 ranking: each family's floor max(n l, b / B) (Lean: VerifyList.floor), headroom T - floor (saving_le_headroom),
and the c1 served ceiling S / (D - S) (served_gain_le). Input: t003_families.py output on stdin.
Calibration: calibration/b70x2-gpu0-gpu1-tp2_..._verify8.json (B 591 GB/s, l 0.805 us, D from the rounds)."""
import sys
B, L = 591.0, 0.805e-3            # GB/s (= MB/ms), ms a launch
D = float(sys.argv[1]) if len(sys.argv) > 1 else 10.091   # ms a round: draft + verify + commit
rows = []
for line in sys.stdin:
    p = line.split()
    if len(p) == 6 and p[1].isdigit():
        f, n, t, mb = p[0], int(p[1]), float(p[2]), (0.0 if p[4] == "-" else float(p[4]))
        fl = max(n * L, mb / B)
        rows.append((f, n, t, mb, fl, t - fl))
    elif line.startswith(("logs", "sum")):
        print(line.rstrip())
rows.sort(key=lambda r: -r[5])
print(f"{'family':22s} {'n':>4s} {'T ms':>7s} {'MB':>7s} {'floor':>7s} {'headroom':>8s} {'c1 ceiling':>10s}")
for f, n, t, mb, fl, h in rows:
    print(f"{f:22s} {n:4d} {t:7.3f} {mb:7.1f} {fl:7.3f} {h:8.3f} {100 * h / (D - h):9.2f}%")
H = sum(r[5] for r in rows)
print(f"all families: floor {sum(r[4] for r in rows):.3f} ms, headroom {H:.3f} ms; c1 ceiling if every family hit its floor {100 * H / (D - H):.1f}%")
