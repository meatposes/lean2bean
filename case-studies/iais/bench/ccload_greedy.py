"""ccload.py URL CONC SECS OUT: steady-state load at CONC streams for SECS seconds (prompts from wl.py, 1024 tokens,
server default sampling) while sampling xmxmon /events for devices 0,1. Writes OUT json: total decode t/s over the
window (tokens streamed inside it), per-request rates, and per-device means of the xmxmon gauges, rates and derived."""
import json, sys, time, threading, urllib.request, itertools, re, collections
U, CONC, SECS, OUT = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
src = open("<qwen4-tools>/wl.py").read()
P = eval(re.search(r"^P = (\{.*?^\})", src, re.S | re.M).group(1))
jobs = [(c, q) for c in P for q in P[c]]
stop = False; lock = threading.Lock(); stamps = []; reqs = []
WARM = 20.0
def worker(i):
    for k in itertools.count(i * 3):
        if stop: return
        cat, q = jobs[k % len(jobs)]
        body = {"model": "m", "messages": [{"role": "user", "content": q + f" (variant {k})"}], "max_tokens": 1024, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}}
        if cat != "math": body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(U + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time(); tf = None; n = 0; chunks = 0
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                for line in r:
                    line = line.decode().strip()
                    if not line.startswith("data: ") or line == "data: [DONE]": continue
                    d = json.loads(line[6:])
                    if d.get("usage"): n = d["usage"]["completion_tokens"]
                    for c in d.get("choices", []):
                        dl = c.get("delta", {})
                        if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                            now = time.time(); tf = tf or now; chunks += 1
                            with lock: stamps.append(now)
        except Exception as e:
            print("err", e, flush=True); time.sleep(1); continue
        te = time.time()
        with lock: reqs.append({"cat": cat, "n": n, "chunks": chunks, "ttft": (tf or te) - t0, "rate": (n - 1) / (te - tf) if tf and te > tf else 0, "end": te})
samples = collections.defaultdict(list)
def sampler(t_start, t_end):
    r = urllib.request.urlopen("http://localhost:9143/events", timeout=30)
    for line in r:
        if time.time() > t_end: return
        line = line.decode().strip()
        if not line.startswith("data: ") or time.time() < t_start: continue
        d = json.loads(line[6:])
        for dev in ("0", "1"):
            v = d.get(dev, {})
            if "rates" in v:
                row = {}
                for g in ("rates", "gauges"):
                    for k, x in (v.get(g) or {}).items():
                        if isinstance(x, (int, float)): row[g[0] + ":" + k] = x
                for x in v.get("derived") or []:
                    if isinstance(x.get("value"), (int, float)): row["d:" + x["label"]] = x["value"]
                samples[dev].append(row)
T0 = time.time()
ws = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(CONC)]
for w in ws: w.start()
s = threading.Thread(target=sampler, args=(T0 + WARM, T0 + WARM + SECS), daemon=True); s.start()
time.sleep(WARM + SECS); a, b = T0 + WARM, T0 + WARM + SECS
stop = True
with lock:
    tok = sum(1 for t in stamps if a <= t < b)   # streamed chunks inside the window (iais sends one id a chunk?)
    done = [x for x in reqs if a <= x["end"] < b]
ratio = sum(x["n"] for x in reqs) / max(1, sum(x["chunks"] for x in reqs))
mean = {dev: {k: sum(r.get(k, 0) for r in rows) / len(rows) for k in rows[0]} for dev, rows in samples.items() if rows}
out = {"conc": CONC, "secs": SECS, "chunk_tokens": ratio, "total_tps": tok * ratio / SECS,
       "req_rate_mean": sum(x["rate"] for x in done) / max(1, len(done)), "reqs": done, "nsamples": {k: len(v) for k, v in samples.items()}, "xmx": mean}
json.dump(out, open(OUT, "w"), indent=1)
print(f"c{CONC}: total {out['total_tps']:.0f} t/s, a request {out['req_rate_mean']:.0f}, {len(done)} done, tokens a chunk {ratio:.2f}", flush=True)
