"""Builds RESULTS_RECOG.md from the frozen recognition_analysis.py (imported, not modified) and the downloaded scores.
The decision, sanity and amendment-3 lines are copied verbatim from recognition_analysis.report(). The reported-only tables that the frozen script
prints without CIs (gold vs own wrong answer; win rate by answer type) get 95% CIs here with the frozen script's own bootstrap (boot_rate: items
resampled within each block, percentile, 10,000 draws, seed 0). No new rule, no interpretation.
usage: python runs_combined/mechanism/results_recog_report.py --scores_root run-pilot-results/unzipped_RECOG/runs_RECOG"""
import argparse, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import recognition_analysis as RA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scores_root", required=True)
a = ap.parse_args()
items, sc = RA.load(os.path.join(HERE, "recognition_items.json"), a.scores_root)
dec, md_frozen = RA.report(items, sc)
lines = md_frozen.splitlines()
sanity = next(l for l in lines if l.startswith("* sanity:"))
decision = next(l for l in lines if l.startswith("**Decision (DECISION_RULES.md section 1)"))
am3 = next(l for l in lines if l.startswith("**AMENDMENT 3:"))
ro = dec["reported_only"]
pc = lambda r, ci, n: f"{100 * r:.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] (n {n})"
pdiff = lambda d, ci: f"{100 * d:+.1f} pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
L = ["# Recognition test: results (frozen rules)", "",
     f"Scores: `{a.scores_root}` (1,285 items expected; scored {sum(1 for k in items if k in sc)}). Analysis: `recognition_analysis.py` sha256 `{sha(os.path.join(HERE, 'recognition_analysis.py'))}` "
     "(= the current entry of `ANALYSIS_SCRIPTS.sha256.txt`), run unmodified. Rules: `DECISION_RULES.md` section 1 + amendments 1-3 (hashes checked, see the run checks in the chat report). "
     "This file adds CIs to two reported-only tables with the frozen script's own bootstrap (`results_recog_report.py`); it adds no rule and no interpretation.", "",
     "## Verbatim from the frozen analysis", "", sanity, "", decision, "", am3, "",
     "Other lines of the frozen output:", ""]
L += [l for l in lines if l.startswith("* PopQA-unrepaired") or l.startswith("* gap trivia-repaired")]
L += ["", "## Reported-only checks (not part of the decision)", "",
      "### Foil difficulty: gold-vs-foil win rate on the always-correct (sanity) set", "",
      "| task | win rate [95% CI] |", "|---|---|",
      f"| trivia | {pc(ro['sanity_trivia']['rate'], ro['sanity_trivia']['ci'], ro['sanity_trivia']['n'])} |",
      f"| PopQA | {pc(ro['sanity_popqa']['rate'], ro['sanity_popqa']['ci'], ro['sanity_popqa']['n'])} |",
      f"| trivia - PopQA | {pdiff(ro['sanity_trivia_minus_popqa']['diff'], ro['sanity_trivia_minus_popqa']['ci'])} |", "",
      "### Within-PopQA contrast (identical foil construction)", "",
      "| group | gold-vs-foil win rate [95% CI] |", "|---|---|",
      f"| PopQA unrepaired | {pc(ro['popqa_unrepaired']['rate'], ro['popqa_unrepaired']['ci'], ro['popqa_unrepaired']['n'])} |",
      f"| PopQA always-correct | {pc(ro['sanity_popqa']['rate'], ro['sanity_popqa']['ci'], ro['sanity_popqa']['n'])} |",
      f"| unrepaired - always-correct | {pdiff(ro['popqa_unrepaired_minus_always_correct']['diff'], ro['popqa_unrepaired_minus_always_correct']['ci'])} |", "",
      "### Gold vs the model's own (terse unanimous) wrong answer: share of items where the gold scores higher (selected items only)", "",
      "| set | task | model | n | gold > own wrong answer [95% CI] | gold > foil [95% CI] |", "|---|---|---|---|---|---|"]
gw = RA.blocks(items, sc, {"selected_repaired", "selected_unrepaired"}, {"trivia", "popqa"}, ("gold", "wrong"))
gf = RA.blocks(items, sc, {"selected_repaired", "selected_unrepaired"}, {"trivia", "popqa"})
for k in sorted(gw):
    ciw, cif = RA.boot_rate({k: gw[k]}), RA.boot_rate({k: gf[k]})
    L.append(f"| {k[0]} | {k[1]} | {k[2].split('/')[-1]} | {len(gw[k])} | {100 * gw[k].mean():.1f}% [{100 * ciw[0]:.1f}, {100 * ciw[1]:.1f}] | {100 * gf[k].mean():.1f}% [{100 * cif[0]:.1f}, {100 * cif[1]:.1f}] |")
for s_ in ("selected_repaired", "selected_unrepaired"):
    for t in ("trivia", "popqa"):
        bw = {k: v for k, v in gw.items() if k[0] == s_ and k[1] == t}
        if bw:
            ci = RA.boot_rate(bw)
            L.append(f"| {s_} | {t} | **both models** | {sum(len(v) for v in bw.values())} | {100 * RA.pooled(bw):.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] | |")
L += ["", "### Gold-vs-foil win rate by answer type (amendment 2)", "",
      "| task | answer type | always-correct: win rate [95% CI] (n) | selected items: win rate [95% CI] (n) |", "|---|---|---|---|"]
for (task, typ), v in sorted(RA.by_type(items, sc).items()):
    def f(x):
        if not x:
            return "–"
        ci = RA.boot_rate({0: np.array(x)})
        return f"{100 * np.mean(x):.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] ({len(x)})"
    L.append(f"| {task} | {typ} | {f(v['always_correct'])} | {f(v['selected'])} |")
L += ["", "### Frozen script output (complete, unmodified)", "", "```", md_frozen.rstrip(), "```"]
open(os.path.join(HERE, "RESULTS_RECOG.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:40]))
