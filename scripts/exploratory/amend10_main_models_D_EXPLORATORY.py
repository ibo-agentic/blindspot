"""EXPLORATORY (not a registered analysis): recompute D = broken - repaired of the two main models (Qwen2.5-7B, Llama-3.1-8B) with the Result 1 definition, using the functions of
runs_combined/mechanism/conversion_analysis.py (build_cell, repaired, broken, finished_mask) on the stored runs listed in runs_combined/phase2/roots.txt, grader v2 (no judge), point estimates.
broken / repaired are control-adjusted: CoT samples 9-16 vs the fresh terse control samples 9-16 (exp1.split_half_arrays), among items unanimous-wrong on terse samples 1-8.
Usage: py -3.14 scripts/exploratory/amend10_main_models_D_EXPLORATORY.py --out notes/AMEND10_D_MAIN_MODELS.md   (refuses to overwrite)"""
import argparse, os, sys
import numpy as np
sys.dont_write_bytecode = True
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [PROJ, os.path.join(PROJ, "runs_combined", "mechanism")]
import exp1  # noqa: E402
import conversion_analysis as CA  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("REFUSED: " + a.out + " exists")
roots = [os.path.join(PROJ, r) for r in open(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")).read().split()]
pairs = {}
for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(exp1._discover_runs(roots)):
    pairs[(CA.FAM(m), t, s1)] = (cfg_t, rows_t, cfg_c, rows_c)
res = {}
L = ["# D = broken - repaired of the two main models, Result 1 definition (EXPLORATORY recomputation for Amendment 10)", "",
     "`conversion_analysis.build_cell` + `.repaired` + `.broken` (+ `.finished_mask`), stored runs of `runs_combined/phase2/roots.txt`, grader v2 (no judge), point estimates, pp.",
     "broken = share still_uw in the fresh terse control (samples 9-16) - share still_uw in CoT (samples 9-16); repaired = share maj_correct in CoT (samples 9-16) - in the control; both among the items unanimous-wrong on terse samples 1-8 (`exp1.split_half_arrays`).", "",
     "| model | task | style | n selected | broken | repaired | n finished (>= 6 valid CoT of 8) | broken (finished) | repaired (finished) |", "|---|---|---|---|---|---|---|---|---|"]
for fam in CA.FAMS:
    for t in ("gsm8k", "trivia", "popqa"):
        s1 = CA.STY[fam][t]
        cfg_t, rows_t, cfg_c, rows_c = pairs[(fam, t, s1)]
        kt = exp1._keys_for(rows_t, t, False, exp1._maybe_alias_map([("", "", cfg_t, rows_t)]), judge=None)
        kc = exp1._keys_for(rows_c, t, False, exp1._maybe_alias_map([("", "", cfg_c, rows_c)]), judge=None)
        A = CA.build_cell(rows_t, rows_c, kt, kc)
        w, fm = np.ones(len(A["ids"])), CA.finished_mask(A)
        res[(fam, t)] = tuple(100 * x for x in (CA.broken(A, w), CA.repaired(A, w), CA.broken(A, w, fm), CA.repaired(A, w, fm)))
        L.append(f"| {fam} | {t} | {s1} | {int(A['sel'].sum())} | {res[(fam, t)][0]:.2f} | {res[(fam, t)][1]:.2f} | {int((A['sel'] * fm).sum())} | {res[(fam, t)][2]:.2f} | {res[(fam, t)][3]:.2f} |")
L += ["", "| model | D (all selected) = mean over TriviaQA and PopQA of broken - repaired | D (items with >= 6 valid CoT samples of 8) |", "|---|---|---|"]
for fam in CA.FAMS:
    d = np.mean([res[(fam, t)][0] - res[(fam, t)][1] for t in ("trivia", "popqa")])
    df = np.mean([res[(fam, t)][2] - res[(fam, t)][3] for t in ("trivia", "popqa")])
    L.append(f"| {fam} | {d:+.2f} | {df:+.2f} |")
open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))
