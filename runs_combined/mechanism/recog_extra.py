"""Exploratory additions to the recognition results (not part of any rule; uses the frozen recognition_analysis.py functions, unmodified).
  - gold-vs-foil win rate for trivia-unrepaired and PopQA-repaired, per model and pooled (95% CI: the frozen boot_rate, items resampled within blocks)
  - implied share of PopQA-unrepaired items that are 'recognised' under a two-group mixture:
        share = (w - 0.5) / (a - 0.5),  w = PopQA-unrepaired win rate, a = PopQA always-correct win rate,
    ASSUMING unrecognised items win 50% (pure chance) and recognised items win as often as always-correct items. Bootstrap CI: w and a resampled
    within their set x model blocks, 10,000 draws, seed 0, percentile.
usage: python runs_combined/mechanism/recog_extra.py --scores_root run-pilot-results/unzipped_RECOG/runs_RECOG  -> RESULTS_RECOG_EXPLORATORY.md"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import recognition_analysis as RA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scores_root", required=True)
a = ap.parse_args()
items, sc = RA.load(os.path.join(HERE, "recognition_items.json"), a.scores_root)
L = ["# Recognition test: exploratory numbers (not part of any decision rule)", "",
     "Computed by `recog_extra.py` with the frozen `recognition_analysis.py` functions (unmodified); 95% CIs: item bootstrap within set x model blocks, 10,000 draws, seed 0.", "",
     "## Gold-vs-foil win rate: trivia-unrepaired and PopQA-repaired", "", "| set | task | model | n | win rate [95% CI] |", "|---|---|---|---|---|"]
for set_, task in (("selected_unrepaired", "trivia"), ("selected_repaired", "popqa")):
    bl = RA.blocks(items, sc, {set_}, {task})
    for k in sorted(bl):
        ci = RA.boot_rate({k: bl[k]})
        L.append(f"| {set_} | {task} | {k[2].split('/')[-1]} | {len(bl[k])} | {100 * bl[k].mean():.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] |")
    ci = RA.boot_rate(bl)
    L.append(f"| {set_} | {task} | **both models** | {sum(len(v) for v in bl.values())} | {100 * RA.pooled(bl):.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] |")

pu = RA.blocks(items, sc, {"selected_unrepaired"}, {"popqa"})
ac = RA.blocks(items, sc, {"always_correct"}, {"popqa"})


def implied(bw, ba):
    w, aa = RA.pooled(bw), RA.pooled(ba)
    return (w - 0.5) / (aa - 0.5), w, aa


rng = np.random.default_rng(0)
draws = []
for _ in range(10000):
    rw = {k: v[rng.integers(0, len(v), len(v))] for k, v in pu.items()}
    ra = {k: v[rng.integers(0, len(v), len(v))] for k, v in ac.items()}
    draws.append(implied(rw, ra)[0])
s, w, aa = implied(pu, ac)
lo, hi = np.percentile(draws, [2.5, 97.5])
L += ["", "## Implied share of PopQA-unrepaired items that are recognised (two-group mixture; exploratory)", "",
      "**Assumption: unrecognised items win the gold-vs-foil comparison 50% of the time (chance), and recognised items win as often as the always-correct items.** "
      "The number is only as good as this assumption; it is not part of the frozen rules.", "",
      f"share = (w - 0.5) / (a - 0.5) with w = PopQA-unrepaired win rate {100 * w:.1f}% (n {sum(len(v) for v in pu.values())}), "
      f"a = PopQA always-correct win rate {100 * aa:.1f}% (n {sum(len(v) for v in ac.values())})", "",
      f"**implied recognised share: {100 * s:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]** (pooled over both models)", ""]
for m in sorted({k[2] for k in pu}):
    bw = {k: v for k, v in pu.items() if k[2] == m}
    ba = {k: v for k, v in ac.items() if k[2] == m}
    d = []
    for _ in range(10000):
        d.append(implied({k: v[rng.integers(0, len(v), len(v))] for k, v in bw.items()}, {k: v[rng.integers(0, len(v), len(v))] for k, v in ba.items()})[0])
    sm, wm, am = implied(bw, ba)
    l2, h2 = np.percentile(d, [2.5, 97.5])
    L.append(f"* {m.split('/')[-1]}: w {100 * wm:.1f}%, a {100 * am:.1f}% -> implied share {100 * sm:.1f}% [{100 * l2:.1f}, {100 * h2:.1f}]")
open(os.path.join(HERE, "RESULTS_RECOG_EXPLORATORY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
