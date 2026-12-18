#!/usr/bin/env python3
"""T003 calibration: the 8-row verify list's per-launch profile (qwen4_dflash_rounds --launches) grouped into kernel
families, with each family's weight bytes a card (Qwen4-35B-A3B tp card, from tools/q4bytes and the iais layout) and
its measured device time. Usage: t003_families.py LOG [LOG...] [--union U] [--rows 8]
Prints one row a family: launches, median-over-logs time (ms, mean of the two cards), bytes (MB), achieved GB/s.
"""
import re, sys, statistics, collections

args = sys.argv[1:]
U = None
rows = 8
if "--union" in args:
    i = args.index("--union"); U = float(args[i + 1]); del args[i:i + 2]
if "--rows" in args:
    i = args.index("--rows"); rows = int(args[i + 1]); del args[i:i + 2]
logs = args

# Per-launch weight bytes a card (tp card; replicated families whole). See T003 notes for the derivation.
I4 = lambda K, N: (K // 8) * N * 4 + (K // 64) * N * 2          # int4 layout 0 + f16 scales g64
BF = lambda K, N: K * N * 2
I8 = lambda K, N: K * N + (K // 32) * N * 2                      # int8 tiles + f16 scales g32
HCN, LOW, DN = 8192, 256, 272
EXP_GU, EXP_DN = 557056, 278528                                   # a routed expert's half a card
SH_GU, SH_DN = 557056, 278528                                     # the shared expert's half (int4, same shapes)

def family(kernel, binary):
    if kernel == "q4_hc_down_i8": return "hc_down", I8(HCN, DN)
    if kernel == "q4_hc_up_mix": return "hc_up_mix", I8(LOW, HCN)
    if kernel == "q4_hc_combine_norm": return "hc_combine_norm", HCN * 4   # the norm weights (fp32)
    if kernel == "gemm_sm" or kernel == "gemv":
        m = re.search(r"_K(\d+)_N(\d+)", binary); K, N = int(m.group(1)), int(m.group(2))
        if N == 2048: return "linear_out_tp_send", I4(K, N)
        if N == 6144: return "linear_gdn_qkvz", I4(K, N)
        if N == 4608: return "linear_qsa_qkvg", I4(K, N)
        return "linear_other", I4(K, N)
    if kernel == "gemm_sm_i8w" or kernel == "gemv_i8w": return "lm_head_i8", 254776320
    if kernel == "gemv_bf16":
        m = re.search(r"_K(\d+)_N(\d+)", binary); K, N = int(m.group(1)), int(m.group(2))
        name = {272: "router_bf16", 128: "gdn_ab_bf16", 640: "qsa_idx_bf16", 10240: "ple_kv_bf16"}.get(N, "bf16_other")
        return name, BF(K, N)
    if kernel == "q4_moe_gate_up": return "moe_gate_up", None
    if kernel == "q4_moe_down": return "moe_down", None
    if kernel.startswith("q4_moe_finish"): return "moe_finish_mail", 0
    if kernel in ("q4_moe_plan", "q4_route"): return "moe_route_plan", 0
    if kernel == "tp_sum": return "tp_sum_crossing", 0
    if kernel == "gdn_step": return "gdn_step", 2 * 16 * 128 * 128 * 4     # the state read + written, fp32, 16 heads
    if kernel.startswith("q4_qsa") or kernel == "attn_prep_kv8": return "qsa_attention", 0
    return "small_other", 0

times = collections.defaultdict(list)   # family -> [per-log ms (mean of cards)]
counts, nbytes = {}, {}
spans, gaps = [], []
for path in logs:
    fam_t = collections.defaultdict(lambda: [0.0, 0.0])
    fam_n = collections.Counter()
    fam_b = collections.Counter()
    for line in open(path):
        m = re.match(rf"launch {rows}-row\s+([\d.]+) us\s+d(\d) (\S+) (\S+) (\S+)", line)
        if m:
            us, d, where, kern, binary = float(m.group(1)), int(m.group(2)), m.group(3), m.group(4), m.group(5)
            f, b = family(kern, binary)
            fam_t[f][d] += us / 1000
            if d == 0:
                fam_n[f] += 1
                if b: fam_b[f] += b
        m = re.match(rf"{rows}-row list d(\d): ([\d.]+) ms span on the device, ([\d.]+) ms of (\d+) launches, ([\d.]+) ms between", line)
        if m:
            spans.append(float(m.group(2))); gaps.append(float(m.group(5)))
    for f, (a, b) in fam_t.items():
        times[f].append((a + b) / 2)
    counts.update({f: n for f, n in fam_n.items()})
    nbytes.update(fam_b)

if U is not None:
    nbytes["moe_gate_up"] = 40 * (U * EXP_GU + SH_GU)
    nbytes["moe_down"] = 40 * (U * EXP_DN + SH_DN)

print(f"logs {len(logs)}; span {statistics.median(spans):.3f} ms, gaps {statistics.median(gaps):.3f} ms (medians over cards and logs)")
print(f"{'family':22s} {'n':>4s} {'ms':>7s} {'spread':>7s} {'MB':>8s} {'GB/s':>6s}")
tot = 0
for f in sorted(times, key=lambda f: -statistics.median(times[f])):
    t = statistics.median(times[f]); tot += t
    sp = (max(times[f]) - min(times[f])) if len(times[f]) > 1 else 0
    b = nbytes.get(f)
    mb = f"{b / 1e6:8.2f}" if b else "       -"
    bw = f"{b / 1e6 / t:6.0f}" if b else "     -"
    print(f"{f:22s} {counts.get(f, 0):4d} {t:7.3f} {sp:7.3f} {mb} {bw}")
print(f"sum of families {tot:.3f} ms")
