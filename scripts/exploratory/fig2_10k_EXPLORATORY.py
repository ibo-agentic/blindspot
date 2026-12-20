"""EXPLORATORY. Remakes Figure 2 with the SAME plotting code (runs_combined/paper/figures/make_figures.py, fig2(), imported unchanged) but with the break / repair intervals at 10,000 draws, seed 0
(t1.json from table1_10k_EXPLORATORY.py). Only the data lookup t1_row and the output folder are replaced; nothing is written outside figures_new/.
Cells that are not in master_table.json (2Wiki, LiveCodeBench) keep their stored intervals (they were not recomputed). usage: python fig2_10k_EXPLORATORY.py <t1.json> <out_dir>"""
import importlib.util, json, os, sys
PROJ = r"C:\projects\blindspot"
spec = importlib.util.spec_from_file_location("make_figures_ro", os.path.join(PROJ, "runs_combined", "paper", "figures", "make_figures.py"))
mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
t1 = json.load(open(sys.argv[1])); out = sys.argv[2]
os.makedirs(out, exist_ok=True)
NAME = {"code": "code", "strings": "strings", "lists": "lists", "gsm8k": "GSM8K", "cruxeval": "CRUXEval", "trivia": "TriviaQA", "popqa": "PopQA"}
NEW = {}
for r in t1:
    g = r["grader"].split(" ")[0]
    NEW[(r["model"], NAME[r["task"]], r["style"], g)] = r
fmt = lambda v: f"{100*v[0]:+.1f} [{100*v[1]:+.1f}, {100*v[2]:+.1f}]"
used, kept = [], []
_orig = mf.t1_row
def t1_row(model, task, style, grader):
    n, c, l = _orig(model, task, style, grader)
    g = grader.split(" ")[0]
    r = NEW.get((model, task, style, g))
    if r is None:
        kept.append((model, task, style, grader)); return n, c, l
    c = list(c); old = (c[7], c[10])
    c[7], c[10] = fmt(r["new_break"]), fmt(r["new_repair"])
    used.append((model, task, style, grader, old, (c[7], c[10])))
    return n, c, l
mf.t1_row = t1_row
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}_10k.{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    mf.plt.close(fig)
mf.save = save
mf.fig2()
json.dump({"replaced": used, "kept_old": kept}, open(os.path.join(out, "fig2_result1_10k_sources_EXPLORATORY.json"), "w"), indent=1)
print("replaced", len(used), "cells; kept old intervals for", sorted(set((k[1], k[2], k[3]) for k in kept)))
