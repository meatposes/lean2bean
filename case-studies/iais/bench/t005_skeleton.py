#!/usr/bin/env python3
"""T005 step 1 skeleton: the 5-row and 8-row verify lists' launch sequences, read mechanically from the probe's
--launches logs (no model involved). Per list and card 0: the ordered launches of one GDN layer and one QSA layer
(the middle of the stack), the prologue/epilogue launches, and the unique kernel binaries to classify."""
import re, sys, json, collections
def seq(path, rows):
    out = []
    for line in open(path):
        m = re.match(rf"launch {rows}-row\s+([\d.]+) us\s+d0 (\S+) (\S+) (\S+)", line)
        if m: out.append({"us": float(m.group(1)), "where": m.group(2), "kernel": m.group(3), "binary": m.group(4)})
    return out
res = {}
uniq = collections.OrderedDict()
for name, path, rows in [("8-row", sys.argv[1], 8), ("5-row", sys.argv[2], 5)]:
    s = seq(path, rows)
    by = collections.OrderedDict()
    for x in s: by.setdefault(x["where"], []).append(x)
    layers = [w for w in by if w.startswith("L")]
    def kinds(w): return [x["kernel"] for x in by[w]]
    gdn = next(w for w in layers[10:] if "gdn_step" in kinds(w))
    qsa = next(w for w in layers[10:] if "q4_qsa_attn" in kinds(w))
    res[name] = {"launches": len(s), "layers": len(layers),
                 "prologue": [(x["kernel"], x["binary"]) for x in by.get("--", [])],
                 "gdn_layer": {"label": gdn, "launches": [(x["kernel"], x["binary"], round(x["us"], 2)) for x in by[gdn]]},
                 "qsa_layer": {"label": qsa, "launches": [(x["kernel"], x["binary"], round(x["us"], 2)) for x in by[qsa]]},
                 "per_layer_counts": collections.Counter(len(by[w]) for w in layers)}
    for x in s: uniq.setdefault(x["binary"], x["kernel"])
res["unique_binaries"] = [{"kernel": k, "binary": b} for b, k in uniq.items()]
json.dump(res, open(sys.argv[3], "w"), indent=1, default=str)
for name in ("8-row", "5-row"):
    r = res[name]
    print(f"{name}: {r['launches']} launches, {r['layers']} layer labels, per-layer counts {dict(r['per_layer_counts'])}")
    print(f"  prologue {len(r['prologue'])}; GDN layer {r['gdn_layer']['label']} {len(r['gdn_layer']['launches'])} launches; QSA layer {r['qsa_layer']['label']} {len(r['qsa_layer']['launches'])}")
print("unique binaries:", len(uniq), "unique kernels:", len(set(uniq.values())))
