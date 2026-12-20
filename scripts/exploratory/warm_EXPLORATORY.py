"""EXPLORATORY: grade every stored run needed by the review analyses once (v2 and v2+judge for TriviaQA / PopQA, strict otherwise) and cache the keys."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_EXPLORATORY as C
t0 = time.time()
for (m, t, s) in sorted(C.runs(), key=lambda k: (k[1] == "cruxeval", k[0], k[1], k[2])):
    if s not in ("direct", "default", "cot", "direct_nothink", "direct_think"):
        continue
    for g in C.graders(t):
        C.keys(m, t, s, g)
    print("done", m, t, s, round(time.time() - t0), "s", flush=True)
print("ALL DONE", round(time.time() - t0), "s")
