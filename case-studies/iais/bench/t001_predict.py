#!/usr/bin/env python3
"""T001 prediction: TP decode step of Qwen4-35B-A3B from one-card measurements.

Implements Lean2Bean.Iais.TpDecode.stepTp_bounds numerically:
  per family  r*T  <=  T_tp  <=  T - (1-r)*b/Bmax
  step_tp = sum_f T_tp(f) + n_cross*c + g_tp
plus a point estimate (latency part = launches * lambda0, the rest scales with r).

Inputs (all measured or engine-derived, none from the TP run):
  --trace  one-card unitrace -d log (depth 4096, tg 256)
  --t1     one-card untraced wall ms/token (median of the bench rounds)
  --c-lo/--c-hi  calibrated crossing cost interval, us (P2P microbench)
"""
import argparse, json, re

# Bytes per step on one card, and per card under tp: tools/q4bytes (iais loader layout functions).
ONE = dict(hc=370278400, gdn_proj=550502400, gdn_small=3947520, qsa_proj=171048960, router=44564480,
           routed=534773760, shared=66846720, ple=42172416, final_mixer=4489216, lm_head=509552640)
TP = dict(hc=370278400, gdn_proj=283115520, gdn_small=1977600, qsa_proj=98631680, router=44564480,
          routed=267386880, shared=33423360, ple=42172416, final_mixer=4489216, lm_head=254776320)

# Kernel family -> (bytes on one card, tp byte ratio r). Bytes = 0 means not attributed (latency/state kernels):
# then the upper bound is T itself and the lower bound r*T.
def families():
    proj_one = ONE["gdn_proj"] + ONE["qsa_proj"] + ONE["shared"]
    proj_tp = TP["gdn_proj"] + TP["qsa_proj"] + TP["shared"]
    return {
        "gemm_sm_i8w":        (ONE["lm_head"], 0.5),                       # vocab split
        "q4_moe_gate_up":     (ONE["routed"] * 2 / 3, 0.5),                # expert width split
        "q4_moe_down":        (ONE["routed"] / 3, 0.5),
        "gemm_sm":            (proj_one, proj_tp / proj_one),              # GDN/QSA heads, shared expert split
        "q4_hc_up_mix":       (ONE["hc"] / 2, 1.0),                        # hyper-connections replicated
        "q4_hc_down_i8":      (ONE["hc"] / 2, 1.0),
        "q4_hc_combine_norm": (0, 1.0),
        "gemv_bf16":          (ONE["router"], 1.0),                        # router (+ small bf16), replicated
        "q4_route":           (0, 1.0),
        "gdn_step":           (0, 0.5),                                    # GDN state: v heads split
        "q4_qsa_attn":        (0, 0.5),                                    # q / kv heads split
        "q4_qsa_reduce":      (0, 0.5),
        "prep_gated_head":    (0, 0.5),
        "attn_prep":          (0, 0.5),
        "q4_qsa_prep":        (0, 1.0),                                    # indexer replicated
        "q4_qsa_select_cand": (0, 1.0),
        "q4_qsa_score":       (0, 1.0),
        "q4_qsa_cand":        (0, 1.0),
        "q4_ple_block":       (ONE["ple"], 1.0),                           # PLE replicated
        "embed_gather":       (0, 1.0),
        "q4_ple_gather":      (0, 1.0),
        "argmax_stage1":      (0, 0.5),
        "argmax_stage2":      (0, 1.0),
        "zeCommandListAppendMemoryCopy(H2D)": (0, 1.0),
        "zeCommandListAppendMemoryCopy(D2H)": (0, 1.0),
    }

SKIP = {"zeCommandListAppendMemoryCopy(M2D)", "zeCommandListAppendMemoryCopy(D2M)",
        "zeCommandListAppendMemoryFill(D)", "q4_expert_check", "q4_ple_check"}   # load-time only

def parse_trace(path):
    rows, on = {}, False
    for line in open(path):
        if "== L0 Backend ==" in line: on = True; continue
        if "=== Kernel Properties" in line: break
        if not on: continue
        m = re.match(r'\s*"(.+?)",\s*(\d+),\s*(\d+),', line)
        if m: rows[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--t1", type=float, required=True, help="one-card wall ms/token")
    ap.add_argument("--bmax", type=float, default=590e9)
    ap.add_argument("--steps", type=int, default=4368, help="steps in the traced run (ingest + timed + untimed)")
    ap.add_argument("--lambda0-us", type=float, default=0.805, help="device per-launch floor, us (smallest kernel)")
    ap.add_argument("--n-cross", type=int, default=80)
    ap.add_argument("--c-lo", type=float, required=True, help="crossing cost lower, us")
    ap.add_argument("--c-pt", type=float, required=True, help="crossing cost point, us")
    ap.add_argument("--c-hi", type=float, required=True, help="crossing cost upper, us")
    ap.add_argument("--launches1", type=int, default=661)
    ap.add_argument("--launches2", type=int, default=741)
    a = ap.parse_args()

    tr = parse_trace(a.trace)
    fam = families()
    missing = set(tr) - set(fam) - SKIP
    if missing: raise SystemExit(f"unattributed kernels in trace: {sorted(missing)}")
    lo = pt = hi = 0.0; dev1 = 0.0; rep = 0.0; table = []
    for k, (b, r) in fam.items():
        if k not in tr: continue
        calls, ns = tr[k]
        T = ns / a.steps * 1e-9                       # s per step
        n = calls / a.steps                            # launches per step
        dev1 += T
        f_lo = r * T
        f_hi = T - (1 - r) * (b / a.bmax) if b else T
        f_hi = max(f_hi, f_lo)
        L = min(T, n * a.lambda0_us * 1e-6)
        f_pt = L + r * (T - L)
        lo += f_lo; hi += f_hi; pt += f_pt
        if r == 1.0: rep += T
        table.append((k, n, T * 1e3, b / 1e6, r, f_lo * 1e3, f_pt * 1e3, f_hi * 1e3))
    g1 = a.t1 * 1e-3 - dev1                           # one-card dispatch gap (wall - device)
    g2 = g1 * a.launches2 / a.launches1               # scaled by launches
    X = lambda c: a.n_cross * c * 1e-6
    t_lo = lo + X(a.c_lo) + g1
    t_pt = pt + X(a.c_pt) + g2
    t_hi = hi + X(a.c_hi) + g2
    floor = rep + X(a.c_lo) + g1
    out = dict(
        t1_ms=a.t1, device_sum_one_ms=dev1 * 1e3, gap_one_ms=g1 * 1e3, gap_tp_ms=g2 * 1e3,
        families_lo_ms=lo * 1e3, families_pt_ms=pt * 1e3, families_hi_ms=hi * 1e3,
        replicated_one_ms=rep * 1e3,
        crossings=dict(n=a.n_cross, c_us=[a.c_lo, a.c_pt, a.c_hi]),
        tp_step_ms=dict(lo=t_lo * 1e3, pt=t_pt * 1e3, hi=t_hi * 1e3),
        tp_tps=dict(lo=1 / t_hi, pt=1 / t_pt, hi=1 / t_lo),
        tp_floor_ms=floor * 1e3, speedup_ceiling=a.t1 * 1e-3 / floor,
    )
    print(f"{'family':38s} {'n/step':>6s} {'T1 ms':>7s} {'MB':>7s} {'r':>5s} {'lo':>7s} {'pt':>7s} {'hi':>7s}")
    for row in sorted(table, key=lambda x: -x[2]):
        print(f"{row[0]:38s} {row[1]:6.1f} {row[2]:7.3f} {row[3]:7.1f} {row[4]:5.3f} {row[5]:7.3f} {row[6]:7.3f} {row[7]:7.3f}")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
