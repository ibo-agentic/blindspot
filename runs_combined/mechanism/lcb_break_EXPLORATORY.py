"""EXPLORATORY: break (still-UW under CoT minus still-UW under the terse control) and a CI for repaired, for the Qwen2.5-7B-Instruct LiveCodeBench cell
(amendment 6). Not a registered quantity: amendment 6 defines repaired and the H3 gap only.

Reuses the frozen lcb_analysis.py read-only (arrays_lcb, assign_problem_index, lcb_w, repaired); changes nothing.
Bootstrap as amendment 6: LiveCodeBench PROBLEMS (question_id) resampled with replacement, selection re-applied in every draw, 2000 draws, seed 0, percentile 95%.
The generator is a fresh np.random.default_rng(0) used for LiveCodeBench problems only. The H3 CI in RESULTS_LCB.md drew trivia items from the same
generator in between, so these draws are not the H3 draws (the point estimates are unaffected).
Stops with an error if repaired does not reproduce RESULTS_LCB.md (+51.1 pp on 88 selected items).

usage: py -3.14 runs_combined/mechanism/lcb_break_EXPLORATORY.py [--lcb_root runs_combined/lcb_full/runs_LCB] [--out_md LCB_BREAK_EXPLORATORY.md]
"""
import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
sys.path.insert(0, HERE)
import exp1  # noqa: E402
import lcb_analysis as LA  # noqa: E402  (frozen, read-only)

UW = exp1.FATES.index("still_uw")


def shares(a, w):
    s = w * a["sel"]
    n = s.sum()
    if n == 0:
        return (float("nan"),) * 6
    cu, ku = (s * (a["ctrl"] == UW)).sum() / n, (s * (a["cot"] == UW)).sum() / n
    cm, km = (s * (a["ctrl"] == LA.MC)).sum() / n, (s * (a["cot"] == LA.MC)).sum() / n
    return float(ku - cu), float(km - cm), float(ku), float(cu), float(km), float(cm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcb_root", default=os.path.join(PROJ, "runs_combined", "lcb_full", "runs_LCB"))
    ap.add_argument("--out_md", default=os.path.join(HERE, "LCB_BREAK_EXPLORATORY.md"))
    a = ap.parse_args()

    L = LA.arrays_lcb(a.lcb_root, LA.MODEL)
    if L is None:
        raise SystemExit(f"no LiveCodeBench runs under {a.lcb_root}")
    G = LA.assign_problem_index({LA.MODEL: L})
    n_sel = int(L["sel"].sum())
    pt = shares(L, np.ones(len(L["sel"])))
    rep_frozen = LA.repaired(L, np.ones(len(L["sel"])))
    if n_sel != 88 or round(100 * rep_frozen, 1) != 51.1 or abs(pt[1] - rep_frozen) > 1e-12:
        raise SystemExit(f"STOP: does not reproduce RESULTS_LCB.md (+51.1 pp, 88 selected): got {100 * rep_frozen:+.4f} pp, {n_sel} selected")

    rng = np.random.default_rng(LA.SEED)
    draws = []
    for _ in range(LA.BOOT):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        draws.append(shares(L, LA.lcb_w(L, counts)))
    D = np.array(draws)
    ci = lambda j: LA.ci_of(D[:, j])
    bci, rci = ci(0), ci(1)
    f = lambda x: f"{100 * x:+.1f}"
    L_md = ["# EXPLORATORY: LiveCodeBench break and repaired CI (Qwen2.5-7B-Instruct, amendment 6 cell)", "",
            "Not a registered quantity (amendment 6 registers repaired and the H3 gap only). No frozen file changed. "
            "Script: `runs_combined/mechanism/lcb_break_EXPLORATORY.py` (reuses the frozen `lcb_analysis.py` read-only). "
            f"Runs: `{os.path.relpath(a.lcb_root, PROJ)}` (terse `direct`, `cot`).", "",
            "Split-half as amendment 6 / the master table: selected = unanimous-wrong on terse samples 1-8 (strict, execution); control = terse samples 9-16; "
            "CoT = cot samples 9-16; fates `exp1._fate` (>= 6 of 8 valid). Break = still-UW share (CoT) minus still-UW share (control), negative = consensus broke. "
            "Repaired = maj-correct share (CoT) minus (control).", "",
            f"Bootstrap: {G} LiveCodeBench problems (`question_id`) resampled with replacement, selection re-applied, {LA.BOOT} draws, fresh generator seed {LA.SEED}, percentile 95%. "
            "The frozen H3 CI interleaved trivia draws in the same generator, so these draws differ from the H3 draws.", "",
            f"Check: repaired reproduces `RESULTS_LCB.md:13` (+51.1 pp, 88 selected): **yes** ({100 * rep_frozen:+.4f} pp).", "",
            "| cell | n selected | still-UW CoT % | still-UW control % | break pp [95% CI] | maj-correct CoT % | maj-correct control % | repaired pp [95% CI] |",
            "|---|---:|---:|---:|---|---:|---:|---|",
            f"| Qwen2.5-7B-Instruct LiveCodeBench (direct -> cot) | {n_sel} | {100 * pt[2]:.1f}% | {100 * pt[3]:.1f}% | {f(pt[0])} [{f(bci[0])}, {f(bci[1])}] | "
            f"{100 * pt[4]:.1f}% | {100 * pt[5]:.1f}% | {f(pt[1])} [{f(rci[0])}, {f(rci[1])}] |"]
    with open(a.out_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L_md) + "\n")
    print(f"n_sel {n_sel} | break {f(pt[0])} [{f(bci[0])}, {f(bci[1])}] | repaired {f(pt[1])} [{f(rci[0])}, {f(rci[1])}] | "
          f"still-UW cot {100 * pt[2]:.1f}% ctrl {100 * pt[3]:.1f}% | maj cot {100 * pt[4]:.1f}% ctrl {100 * pt[5]:.1f}% | problems {G}")
    print("wrote", a.out_md)


if __name__ == "__main__":
    main()
