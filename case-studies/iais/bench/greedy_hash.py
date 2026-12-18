"""greedy_hash.py URL: six fixed greedy requests (temperature 0, 384 tokens, thinking off); prints one hash a reply and
one over all - equal across arms = the served tokens are bitwise the same."""
import hashlib, json, sys, urllib.request
U = sys.argv[1]
P = ["Write a Python function that merges two sorted lists, with a docstring and three tests.",
     "Explain how a B-tree insertion splits nodes, step by step.",
     "List ten countries in Africa with their capitals, one per line.",
     "Summarise the causes of the French Revolution in five bullet points.",
     "Write a bash script that finds the ten largest files under a directory and prints their sizes.",
     "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Show the arithmetic."]
allh = hashlib.sha256()
for i, q in enumerate(P):
    body = {"model": "m", "messages": [{"role": "user", "content": q}], "max_tokens": 384, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=600))
    t = r["choices"][0]["message"].get("content") or ""
    h = hashlib.sha256(t.encode()).hexdigest()[:12]; allh.update(t.encode())
    print(f"  reply {i}: {h} ({r['usage']['completion_tokens']} tokens)")
print(f"greedy hash {allh.hexdigest()[:16]}")
