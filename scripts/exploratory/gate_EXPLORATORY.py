"""EXPLORATORY gate: the loader must reproduce the frozen Result 1 numbers (n selected, break and repair with CI) in master_table.json at the ORIGINAL draw counts,
before any new analysis is trusted. Prints a table; mismatches are marked."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common_EXPLORATORY as C
MT = json.load(open(os.path.join(C.PROJ, "runs_combined", "phase2", "master_table.json")))
ref = {(r["model"], r["task"], r["style"], r["grader"].split(" ")[0]): r for r in MT}
bad = 0
print(f"{'cell':34s} {'grader':9s} {'n':>9s} | {'break pp [CI] mine':>26s} {'frozen':>26s} | {'repair pp [CI] mine':>26s} {'frozen':>26s}")
for (m, t, s1, s2) in C.CELLS:
    for gr in C.graders(t):
        k = (m, t, s1, gr)
        if k not in ref or not ref[k].get("fix"):
            print(f"{m[:5]} {t} {s1:14s} {gr:9s}  (no frozen row)"); continue
        c = C.cell(m, t, s1, s2, gr)
        nb = 500 if t in C.FACT else 1000
        res = C.exp1.regress_stats(c.sel, c.ctrl, c.cot, c.g, n_boot=nb, seed=0)
        f = ref[k]["fix"]
        mine_b = (res["effect"]["still_uw"],) + tuple(res["effect_ci"]["still_uw"]); mine_r = (res["effect"]["maj_correct"],) + tuple(res["effect_ci"]["maj_correct"])
        ok = res["n_selected"] == f["n"] and np.allclose(mine_b, f["still"], atol=1e-9) and np.allclose(mine_r, f["maj"], atol=1e-9)
        bad += not ok
        fm = lambda v: f"{100*v[0]:+.1f} [{100*v[1]:+.1f},{100*v[2]:+.1f}]"
        print(f"{m[:5]+' '+t+' '+s1:34s} {gr:9s} {res['n_selected']:4d}/{f['n']:<4d} | {fm(mine_b):>26s} {fm(f['still']):>26s} | {fm(mine_r):>26s} {fm(f['maj']):>26s} {'OK' if ok else 'MISMATCH'}", flush=True)
print("mismatches:", bad)
