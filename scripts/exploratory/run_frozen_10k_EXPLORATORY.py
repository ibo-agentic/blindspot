"""EXPLORATORY. Runs a FROZEN analysis script (unchanged, read-only) with --boot 10000 and its own recorded seed, writing only to the given output path.
Speed only: exp1._keys_for is wrapped so that a run already graded by warm_EXPLORATORY.py (same task, rows and judge setting) reuses those keys instead of re-executing CRUXEval code;
any other call falls through to the original function. usage: python run_frozen_10k_EXPLORATORY.py <script.py> <out_md> [extra args]"""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_EXPLORATORY as C
exp1 = C.exp1
SIG = {}
for (m, t, s), (d, cfg, rows) in C.runs().items():
    for g in C.graders(t):
        if (m, t, s, g) in C._KEYS and rows:
            SIG[(t, len(rows), rows[0]["id"], rows[-1]["id"], rows[0]["samples"][0]["text"][:80], rows[-1]["samples"][-1]["text"][:80], g == "v2+judge")] = (m, t, s, g)
_orig = exp1._keys_for
hits = [0, 0]


def _keys_for(rows, task, lenient, alias_map, rule=None, judge=None):
    if rows and not lenient and rule is None:
        sig = (task, len(rows), rows[0]["id"], rows[-1]["id"], rows[0]["samples"][0]["text"][:80], rows[-1]["samples"][-1]["text"][:80], bool(judge))
        k = SIG.get(sig)
        if k is not None:
            hits[0] += 1
            return C._KEYS[k]
    hits[1] += 1
    return _orig(rows, task, lenient, alias_map, rule=rule, judge=judge)


exp1._keys_for = _keys_for
script, out = sys.argv[1], sys.argv[2]
sys.argv = [script, "--boot", "10000", "--out_md", out] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(script))
try:
    runpy.run_path(script, run_name="__main__")
finally:
    print("cache hits:", hits[0], "regraded:", hits[1])
