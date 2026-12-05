"""Gate G2 of amendment 6 (draft): run all 479 gold outputs of the pinned LiveCodeBench pool through the lcbexec grader (sandbox) and a shuffled-wrong-output control.
Executes the dataset's own code in the sandbox of exp1.lcb_exec (allow-list exp1.LCB_ALLOWED); never executes a model's text.
usage: py -3.14 runs_combined/mechanism/lcb_gold_check.py [--pool kaggle_upload/blindspot-lcb/lcb_pool.json]   -> lcb_gold_check.json / .md next to this file"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
ap = argparse.ArgumentParser()
ap.add_argument("--pool", default=os.path.join(PROJ, "kaggle_upload", "blindspot-lcb", "lcb_pool.json"))
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
os.environ["LCB_POOL"] = a.pool
import exp1
t0 = time.time()
r = exp1.lcb_gold_check(a.workers)
r["seconds"] = round(time.time() - t0, 1)
r["exp1_sha256"] = exp1.code_hash()
json.dump(r, open(os.path.join(HERE, "lcb_gold_check.json"), "w"), indent=1)
md = ["# LiveCodeBench gold-output check (gate G2 of amendment 6, draft)", "",
      f"* Pool: `{os.path.relpath(a.pool, PROJ)}` sha256 `{r['pool_sha256']}`; `exp1.py` sha256 `{r['exp1_sha256'][:16]}...`; sandbox allow-list `{', '.join(r['allowed'])}`.",
      f"* **Gold outputs accepted: {r['gold_accepted']} of {r['n_items']}** (sandbox `call == gold literal` and the parse of `ANSWER: <gold>`); rejected: {len(r['gold_rejected'])}.",
      f"* **Shuffled-wrong-output control: rejected {r['control_rejected']} of {r['control_n']}**; wrongly accepted: {len(r['control_accepted'])} (seed {r['seed']}).",
      f"* **G2 {'PASSED' if r['passed'] else 'FAILED'}** ({r['seconds']} s)."]
if r["gold_rejected"]:
    md += ["", "Rejected golds (id, sandbox error):"] + [f"* `{i}`: {e or '(comparison false)'}" for i, e in r["gold_rejected"]]
if r["control_accepted"]:
    md += ["", "Control wrongly accepted: " + ", ".join(r["control_accepted"])]
open(os.path.join(HERE, "lcb_gold_check.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
sys.exit(0 if r["passed"] else 1)
