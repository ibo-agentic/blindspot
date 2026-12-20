"""EXPLORATORY. Table 1 / appendix table (runs_combined/paper/table1_main.tex, table1_v2_appendix.tex): break / repair CIs of every cell at 10,000 draws, seed 0 (same convention as exp1.regress_stats),
next to the frozen values of master_table.json (500 item draws for facts, 1000 group draws for computing; Qwen3 trivia from extra_checks.json, draw count and seed not recorded). argv[1] = output json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_EXPLORATORY as C
MT = json.load(open(os.path.join(C.PROJ, "runs_combined", "phase2", "master_table.json")))
out = []
for r in MT:
    if not r.get("fix"):
        continue
    m, t, s = r["model"], r["task"], r["style"]
    g = r["grader"].split(" ")[0]
    s2 = "direct_think" if m.startswith("Qwen3") else "cot"
    c = C.cell(m, t, s, s2, g)
    W = C.weights(c.g)
    fe = C.fate_effect(c, c.sel.astype(float), c.ctrl, c.cot, W)
    out.append({"model": m, "task": t, "style": s, "grader": r["grader"], "n_old": r["fix"]["n"], "n_new": fe["n"],
                "old_break": r["fix"]["still"], "new_break": [fe["still_uw"]["effect"], *fe["still_uw"]["ci"]],
                "old_repair": r["fix"]["maj"], "new_repair": [fe["maj_correct"]["effect"], *fe["maj_correct"]["ci"]]})
    print(m, t, s, g, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
