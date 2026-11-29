"""Phase2e temperature check: T=1.0 (p2e) vs T=0.7 on the SAME item ids, strict labelling. Output: temperature.txt"""
import sys, os, json
sys.path.insert(0, ".")
import numpy as np, exp1
R = "run-pilot-results"
p2e = exp1._discover_runs([f"{R}/unzipped_S1/runs_S1/p2e"])
others = exp1._discover_runs([f"{R}/unzipped_S1/runs_S1/p2a", f"{R}/unzipped_knowledgefull/runs_knowledgefull", f"{R}/unzipped_reasoningpilot/runs_reasoning", f"{R}/unzipped_journalrun/runs_journal"])
def info(root, d, cfg, rows):
    t = cfg["task"]; s = cfg.get("prompt_style") or "default"
    k = exp1._keys_for(rows, t, False, None)
    v = {r["id"]: exp1.item_vote(k[r["id"]], r["truth"]) for r in rows}
    return (cfg["model"].split("/")[-1], t, s), cfg, v
P = {}; O = {}
for x in p2e:
    key, cfg, v = info(*x); P[key] = (cfg, v)
for x in others:
    key, cfg, v = info(*x)
    O.setdefault(key, []).append((cfg, v, x[0]))
def stats(v, ids, tmin=12):
    u = [i for i in ids if v[i]["n_valid"] >= tmin]
    uw = [i for i in u if v[i]["share"] == 1.0 and not v[i]["correct"]]
    acc = np.mean([v[i]["correct"] for i in u]) if u else float("nan")
    return len(u), acc, len(uw) / max(1, len(u)), uw
print("Qwen2.5-7B, T=1.0 (p2e) vs T=0.7; same item ids; strict; unanimous-wrong needs >=12 valid samples all with the same wrong answer\n")
rng = np.random.default_rng(0)
for key in sorted(P, key=lambda k: (k[1], k[2])):
    cfg1, v1 = P[key]
    cands = [o for o in O.get(key, []) if len(o[1]) >= 400]
    # prefer the run whose ids cover the p2e ids
    best = None
    for cfg0, v0, root in cands:
        ids = sorted(set(v1) & set(v0))
        if best is None or len(ids) > len(best[0]) or (len(ids) == len(best[0]) and cfg0.get("temperature", 0.7) == 0.7):
            best = (ids, v0, cfg0, root)
    if not best:
        print(key, "no T=0.7 run to compare"); continue
    ids, v0, cfg0, root = best
    n1, a1, u1, uw1 = stats(v1, ids); n0, a0, u0, uw0 = stats(v0, ids)
    # paired bootstrap on UW share difference
    both = [i for i in ids if v1[i]["n_valid"] >= 12 and v0[i]["n_valid"] >= 12]
    d = np.array([[v1[i]["share"] == 1.0 and not v1[i]["correct"], v0[i]["share"] == 1.0 and not v0[i]["correct"]] for i in both], float)
    bs = [ (d[rng.integers(0, len(d), len(d))].mean(0) @ [1, -1]) for _ in range(2000)] if len(d) else [np.nan]
    uwboth = len(set(uw1) & set(uw0))
    print(f"{key[0]} {key[1]:8s} {key[2]:8s} ids={len(ids):4d} (T0.7 source {os.path.basename(root)}, T={cfg0.get('temperature')}; T1.0 T={cfg1.get('temperature')}) | acc T0.7 {a0:.3f} T1.0 {a1:.3f} | UW share T0.7 {100*u0:.1f}% ({len(uw0)}) T1.0 {100*u1:.1f}% ({len(uw1)}) "
          f"diff {100*np.mean(d[:,0]-d[:,1]):+.1f}pp [{100*np.percentile(bs,2.5):+.1f},{100*np.percentile(bs,97.5):+.1f}] | items UW at both temps: {uwboth} ({100*uwboth/max(1,len(uw1)):.0f}% of T1.0 UW)")
