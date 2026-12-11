"""Paper figures 1-4. Every plotted number is parsed from a named source file at a recorded line; the script prints a source list per figure.
Nothing is recomputed. Outputs (this folder): fig1_design, fig2_result1, fig3_correct_counts (main; counts EXPLORATORY, cached in fig3_correct_counts_EXPLORATORY.json),
fig3_conversion_bins (appendix), fig4_think_vs_cot; each .pdf and .png.

usage: py -3.14 runs_combined/paper/figures/make_figures.py [--recompute]   (--recompute rebuilds fig3_correct_counts_EXPLORATORY.json from the stored runs; slow)
"""
import json
import os
import re
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
T1 = os.path.join(PROJ, "runs_combined", "TABLE1_DATA.md")
LCB = os.path.join(PROJ, "runs_combined", "mechanism", "LCB_BREAK_EXPLORATORY.md")
BINS = os.path.join(PROJ, "runs_combined", "mechanism", "RESULTS_CONVERSION_BINS_EXPLORATORY.md")
Q3 = os.path.join(PROJ, "runs_combined", "mechanism", "RESULTS_QWEN3_THINK_VS_COT.md")
H8R = os.path.join(PROJ, "runs_combined", "mechanism", "H8_JUDGE_REMOVED_EXPLORATORY.md")

# Okabe-Ito (colourblind-safe)
C = {"Llama": "#E69F00", "Qwen2.5": "#0072B2", "computing": "#009E73", "trivia": "#0072B2", "popqa": "#D55E00",
     "frozen": "#000000", "removed": "#CC79A7", "grey": "#BBBBBB"}
SINGLE, FULL = 3.15, 6.3
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 0.9})
NUM = r"[+\-−]?\d+(?:\.\d+)?"
SOURCES = {}


def rel(p):
    return os.path.relpath(p, PROJ).replace("\\", "/")


def lines_of(p):
    with open(p, encoding="utf-8") as fh:
        return fh.read().splitlines()


def nums(s):
    return [float(x.replace("−", "-")) for x in re.findall(NUM, s)]


def val_ci(cell):
    """'-80pp [-100, -58]' -> (-80, -100, -58); '-51.8 (no CI)' -> (-51.8, None, None)."""
    m = re.match(rf"\s*({NUM})(?:pp)?\s*\[\s*({NUM})\s*,\s*({NUM})\s*\]", cell)
    if m:
        return tuple(float(g.replace("−", "-")) for g in m.groups())
    m = re.match(rf"\s*({NUM})", cell)
    return (float(m.group(1)), None, None)


def note(fig, label, value, path, ln, text):
    SOURCES.setdefault(fig, []).append((label, value, f"{rel(path)}:{ln}", text.strip()))


def t1_row(model, task, style, grader):
    """Row of TABLE1_DATA.md's main table by model, task, terse style, grader (exact cell match)."""
    for n, l in enumerate(lines_of(T1), 1):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) == 13 and c[0] == model and c[1] == task and c[2] == style and c[4] == grader:
            return n, c, l
    raise SystemExit(f"TABLE1_DATA.md: no row {model} | {task} | {style} | {grader}")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def value_grid(ax, axis):
    ax.grid(axis=axis, color="#CCCCCC", linewidth=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ Fig 1: design schematic (no data)
def fig1():
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")
    w, gap, x0, GG = 2.0, 0.3, 4.0, 8.0

    def samples(y, x, n, fc, ec, labels, hatch=None):
        for i in range(n):
            ax.add_patch(FancyBboxPatch((x + i * (w + gap), y), w, 3.2, boxstyle="round,pad=0.05,rounding_size=0.3", fc=fc, ec=ec, lw=0.6, hatch=hatch))
        return x + n * (w + gap)

    def bracket(x1, x2, y, text):
        ax.plot([x1, x1, x2, x2], [y, y - 0.8, y - 0.8, y], color="#444444", lw=0.6)
        ax.text((x1 + x2) / 2, y - 1.6, text, ha="center", va="top", fontsize=7)

    # terse row: t1-t8 all the same wrong answer, t9-t16 fresh control
    yT, yC = 25.0, 9.0
    ax.text(x0, yT + 5.0, "Terse prompt: 16 samples of one item", ha="left", va="bottom", fontsize=8, weight="bold")
    xa = samples(yT, x0, 8, "#F4C9A8", "#B85C1F", None)
    for i in range(8):
        ax.text(x0 + i * (w + gap) + w / 2, yT + 1.6, "B", ha="center", va="center", fontsize=7)
    xb = samples(yT, xa + GG, 8, "#E5E5E5", "#777777", None)
    for i in range(8):
        ax.text(xa + GG + i * (w + gap) + w / 2, yT + 1.6, "?", ha="center", va="center", fontsize=7, color="#555555")
    bracket(x0, xa - gap, yT, "t1–t8: selection, all the\nsame wrong answer B")
    bracket(xa + GG, xb - gap, yT, "t9–t16: fresh control\n(same terse prompt)")

    # CoT row: c1-c8 not used for the headline, c9-c16 scored
    ax.text(x0, yC + 5.0, "CoT prompt: 16 samples of the same item", ha="left", va="bottom", fontsize=8, weight="bold")
    xc = samples(yC, x0, 8, "white", "#BBBBBB", None)
    xd = samples(yC, xc + GG, 8, "#C6DBEF", "#0072B2", None)
    for i in range(8):
        ax.text(xc + GG + i * (w + gap) + w / 2, yC + 1.6, "?", ha="center", va="center", fontsize=7, color="#0B3C6B")
    bracket(x0, xc - gap, yC, "c1–c8: replicate\n(not in the headline)")
    bracket(xc + GG, xd - gap, yC, "c9–c16: scored\n(8 samples, like the control)")

    # outcome boxes
    bx = 72.0
    for y, title, body, col in ((22.0, "broken", "the 8 are no longer\nall one wrong answer", "#D55E00"),
                                (8.5, "repaired", "the correct answer is the\nstrict plurality of the 8", "#009E73")):
        ax.add_patch(FancyBboxPatch((bx, y), 26, 8.5, boxstyle="round,pad=0.2,rounding_size=0.8", fc="white", ec=col, lw=1.0))
        ax.text(bx + 13, y + 6.3, title, ha="center", va="center", fontsize=8, weight="bold", color=col)
        ax.text(bx + 13, y + 2.8, body, ha="center", va="center", fontsize=7)
    for ys, ye in ((yT + 1.6, 26.0), (yC + 1.6, 26.0), (yT + 1.6, 12.5), (yC + 1.6, 12.5)):
        xs = xb + 0.3 if ys == yT + 1.6 else xd + 0.3
        ax.add_patch(FancyArrowPatch((xs, ys), (bx - 0.4, ye), arrowstyle="-|>", mutation_scale=7, lw=0.6, color="#555555",
                                     connectionstyle="arc3,rad=0.0"))
    ax.text(bx + 13, 3.0, "effect = share under CoT (c9–c16)\n− share under control (t9–t16)", ha="center", va="center", fontsize=7)
    save(fig, "fig1_design")
    SOURCES["Fig 1"] = [("schematic", "-", "no data", "design only (exp1._selected, exp1._fate, exp1.split_half_arrays)")]


# ------------------------------------------------------------------ Fig 2: Result 1
TASKS = [("Code", "code", "direct", "direct"), ("Strings", "strings", "direct", "direct"), ("Lists", "lists", "direct", "direct"),
         ("GSM8K", "GSM8K", "direct", "direct"), ("CRUXEval", "CRUXEval", "direct", "default"),
         ("LiveCodeBench", "LiveCodeBench execution", None, "direct"),
         ("TriviaQA", "TriviaQA", "direct", "direct"), ("2Wiki", "2Wiki (mixed)", "direct", "direct"), ("PopQA", "PopQA", "direct", "default")]
FACT = {"TriviaQA", "2Wiki", "PopQA"}
MODELS = {"Llama": "Llama-3.1-8B-Instruct", "Qwen2.5": "Qwen2.5-7B-Instruct"}


def lcb_values():
    for n, l in enumerate(lines_of(LCB), 1):
        if l.startswith("| Qwen2.5-7B-Instruct LiveCodeBench"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            return n, val_ci(c[4]), val_ci(c[7]), int(c[1]), l
    raise SystemExit("LCB_BREAK_EXPLORATORY.md: result row not found")


def fig2():
    data = []        # (task label, model, break tuple, repair tuple, v2 repair tuple or None)
    for lab, task, s_llama, s_qwen in TASKS:
        for fam, style in (("Llama", s_llama), ("Qwen2.5", s_qwen)):
            if style is None:
                continue
            if task.startswith("LiveCodeBench"):
                ln, b, r, n, text = lcb_values()
                note("Fig 2", f"{lab} {fam} ({style}) break", b, LCB, ln, text)
                note("Fig 2", f"{lab} {fam} ({style}) repair", r, LCB, ln, text)
                data.append((lab, fam, b, r, None))
                continue
            grader = "v2+judge (main)" if lab in FACT else "strict"
            ln, c, text = t1_row(MODELS[fam], task, style, grader)
            b, r = val_ci(c[7]), val_ci(c[10])
            note("Fig 2", f"{lab} {fam} ({style}) break [{grader}]", b, T1, ln, text)
            note("Fig 2", f"{lab} {fam} ({style}) repair [{grader}]", r, T1, ln, text)
            v2 = None
            if lab in FACT:
                ln2, c2, text2 = t1_row(MODELS[fam], task, style, "v2")
                v2 = val_ci(c2[10])
                note("Fig 2", f"{lab} {fam} ({style}) repair [v2]", v2, T1, ln2, text2)
            data.append((lab, fam, b, r, v2))

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.3), sharey=True)
    order = [t[0] for t in TASKS]
    ypos = {t: len(order) - 1 - i for i, t in enumerate(order)}
    off = {"Llama": +0.17, "Qwen2.5": -0.17}
    for ax, k, xl, lim in ((axes[0], 2, "Break: Δ share still unanimous-wrong (pp)", (-102, 0)),
                           (axes[1], 3, "Repair: Δ share majority-correct (pp)", (0, 102))):
        for lab, fam, b, r, v2 in data:
            v = (b, r)[k - 2]
            y = ypos[lab] + off[fam]
            err = None if v[1] is None else [[v[0] - v[1]], [v[2] - v[0]]]
            ax.errorbar(v[0], y, xerr=err, fmt="o", ms=3.6, color=C[fam], ecolor=C[fam], elinewidth=0.8, capsize=1.6, capthick=0.6, zorder=3)
            if k == 3 and v2 is not None:
                ax.errorbar(v2[0], y, xerr=[[v2[0] - v2[1]], [v2[2] - v2[0]]], fmt="o", ms=3.6, mfc="white", mec=C[fam], mew=0.8,
                            ecolor=C[fam], elinewidth=0.5, capsize=1.2, capthick=0.5, alpha=0.9, zorder=2)
        ax.axhline(ypos["TriviaQA"] + 0.5, color="#888888", lw=0.6, ls="--")
        ax.set_xlim(*lim)
        ax.set_xlabel(xl)
        value_grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([ypos[t] for t in order])
    axes[0].set_yticklabels(order)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    axes[0].text(-1, ypos["TriviaQA"] + 0.55, "computing ↑", fontsize=6.5, color="#555555", va="bottom", ha="right")
    axes[0].text(-1, ypos["TriviaQA"] + 0.45, "facts ↓", fontsize=6.5, color="#555555", va="top", ha="right")
    for lab, fam, b, r, v2 in data:
        if b[1] is None:
            axes[0].text(b[0] + 2.5, ypos[lab] + off[fam], "no CI", fontsize=6, color="#555555", va="center")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=C["Llama"], ms=4, label="Llama-3.1-8B"),
         Line2D([], [], marker="o", ls="", color=C["Qwen2.5"], ms=4, label="Qwen2.5-7B"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="#444444", ms=4, label="repair, v2 grader (facts)")]
    axes[1].legend(handles=h, loc="lower right", frameon=False, handletextpad=0.3)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig2_result1")



# ------------------------------------------------------------------ Fig 3 (main): number of correct CoT samples per selected item (EXPLORATORY counts)
CONV = os.path.join(PROJ, "runs_combined", "mechanism", "conversion_analysis.py")
RCONV = os.path.join(PROJ, "runs_combined", "mechanism", "RESULTS_CONVERSION.md")
COUNTS = os.path.join(HERE, "fig3_correct_counts_EXPLORATORY.json")


def compute_counts():
    """EXPLORATORY. Selected items of amendment 7 (cells and styles of conversion_analysis.STY, main grader: strict for computing, v2+judge for TriviaQA / PopQA,
    the same judge cache and roots as its main()), and for each selected item the number of correct stored CoT samples. Uses the frozen conversion_analysis.py
    read-only: its load_cells / build_cell supply the selection and reach; the count of correct keys is taken from the same graded keys (exp1._keys_for)."""
    sys.path.insert(0, os.path.dirname(CONV))
    sys.path.insert(0, PROJ)
    import exp1  # noqa
    import conversion_analysis as CA  # noqa  (frozen, read-only)
    roots = [os.path.join(PROJ, r) for r in open(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")).read().split()]
    jm = CA.load_judge(os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"))
    loaded = exp1._discover_runs(roots)
    pairs = {}
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
        pairs[(CA.FAM(m), t, s1)] = (cfg_t, rows_t, cfg_c, rows_c)
    out = {}
    for fam in CA.FAMS:
        for t in CA.TASKS:
            s1 = CA.STY[fam][t]
            cfg_t, rows_t, cfg_c, rows_c = pairs[(fam, t, s1)]
            j = jm if t in ("trivia", "popqa") else None                       # as conversion_analysis.load_cells
            kt = exp1._keys_for(rows_t, t, False, exp1._maybe_alias_map([("", "", cfg_t, rows_t)]), judge=j)
            kc = exp1._keys_for(rows_c, t, False, exp1._maybe_alias_map([("", "", cfg_c, rows_c)]), judge=j)
            A = CA.build_cell(rows_t, rows_c, kt, kc)
            truth = {r["id"]: r["truth"] for r in rows_t}
            ncor = [sum(1 for k in kc[i] if k is not None and k == truth[i]) for i in A["ids"]]
            sel = A["sel"].astype(bool)
            nc = [int(n) for n, s_ in zip(ncor, sel) if s_]
            assert all((n > 0) == bool(r) for n, r, s_ in zip(ncor, A["reach"], sel) if s_)   # count > 0  <=>  frozen 'reachable'
            out[f"{fam}|{t}|{s1}"] = {"n_selected": int(sel.sum()), "n_cot": sorted({int(x) for x in A["n_cot"][sel]}), "counts": nc,
                                      "reach_frozen_fn": CA.reach_share(A, np.ones(len(A["sel"])))}
            print("counted", fam, t, s1, int(sel.sum()), flush=True)
    with open(COUNTS, "w", encoding="utf-8") as fh:
        json.dump({"note": "EXPLORATORY: per selected item, number of correct stored CoT samples (amendment 7 selection, main grader). Made by make_figures.py --recompute.",
                   "cells": out}, fh, indent=1)


def fig3_counts():
    import numpy as _np
    D = json.load(open(COUNTS, encoding="utf-8"))["cells"]
    sys.path.insert(0, os.path.dirname(CONV))
    import conversion_analysis as CA  # noqa  (constants only)
    K = 16
    dist = {}       # pooled share (%) of selected items with k correct, k = 0..16; pooled as RESULTS_CONVERSION.md: computing = macro over 5 tasks per model, then mean of the models
    for dom, tasks in (("computing", CA.COMPUTING), ("trivia", ("trivia",)), ("popqa", ("popqa",))):
        per_fam = []
        for fam in CA.FAMS:
            per_task = []
            for t in tasks:
                c = D[f"{fam}|{t}|{CA.STY[fam][t]}"]
                assert c["n_cot"] == [K], (fam, t, c["n_cot"])
                h = _np.bincount(c["counts"], minlength=K + 1)[:K + 1] / len(c["counts"])
                per_task.append(h)
            per_fam.append(_np.mean(per_task, axis=0))
        dist[dom] = 100 * _np.mean(per_fam, axis=0)
    # checks against RESULTS_CONVERSION.md (reach) and the expected medians among reachable items
    R = lines_of(RCONV)
    names = {"computing": "computing", "trivia": "trivia", "popqa": "popqa"}
    want_med = {"computing": 13, "trivia": 5, "popqa": 3}   # frozen pooling (macro over tasks, then mean of models); user-confirmed 2026-12-11
    for dom in dist:
        ln = next(n for n, l in enumerate(R, 1) if re.match(rf"\|\s*{names[dom]}\s*\|", l))
        reach_src = val_ci([x.strip() for x in R[ln - 1].strip().strip("|").split("|")][1])[0]
        reach = 100 - dist[dom][0]
        h = dist[dom][1:] / dist[dom][1:].sum()
        med = int(1 + _np.searchsorted(_np.cumsum(h), 0.5))        # median of the pooled distribution among reachable items (k >= 1)
        print(f"check {dom}: reach {reach:.4f} vs {reach_src} ({rel(RCONV)}:{ln}); median among reachable {med} (expected {want_med[dom]})")
        if round(reach, 1) != reach_src or med != want_med[dom]:
            raise SystemExit(f"STOP: {dom} does not reproduce (reach {reach:.2f} vs {reach_src}; median {med} vs {want_med[dom]})")
        note("Fig 3", f"{dom}: reach (share >= 1 correct) = {reach:.1f}% (check)", reach_src, RCONV, ln, R[ln - 1])
        note("Fig 3", f"{dom}: median correct samples among reachable (pooled distribution)", med, COUNTS, "-", "computed")
        for k in range(K + 1):
            note("Fig 3", f"{dom}: share with {k} correct (%)", round(float(dist[dom][k]), 2), COUNTS, "-", "computed (EXPLORATORY)")

    labels = {"computing": "computing", "trivia": "TriviaQA", "popqa": "PopQA"}
    fig, axes = plt.subplots(3, 1, figsize=(SINGLE, 3.6), sharex=True)
    for ax, dom in zip(axes, ("computing", "trivia", "popqa")):
        y = dist[dom]
        ax.bar(range(1, K + 1), y[1:], width=0.8, color=C[dom], lw=0)
        ax.bar([0], [y[0]], width=0.8, color="white", edgecolor=C[dom], hatch="////", lw=0.8)
        ax.text(0.7, 30, f"0 correct\n(not reachable)\n{y[0]:.1f}%", fontsize=6.5, va="bottom", ha="left", color="#333333")
        ax.text(0.99, 0.95, labels[dom], transform=ax.transAxes, ha="right", va="top", fontsize=8, weight="bold", color=C[dom])
        ax.set_ylim(0, 80)
        ax.set_yticks([0, 25, 50, 75])
        value_grid(ax, "y")
    axes[1].set_ylabel("share of selected items (%)")
    axes[-1].set_xticks(range(0, K + 1, 2))
    axes[-1].set_xlim(-0.7, K + 0.7)
    axes[-1].set_xlabel("correct CoT samples (of 16)")
    fig.tight_layout(h_pad=0.4)
    save(fig, "fig3_correct_counts")

# ------------------------------------------------------------------ Fig 3 (appendix, old): conversion by bin
def fig3():
    L = lines_of(BINS)
    start = next(n for n, l in enumerate(L, 1) if l.startswith("## 4. Pooled: conversion rate inside each bin"))
    bins = ["1–2", "3–5", "6–9", "10–16"]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    dx = {"computing": -0.08, "trivia": 0.0, "popqa": +0.08}
    names = {"computing": "computing", "trivia": "TriviaQA", "popqa": "PopQA"}
    for dom in ("computing", "trivia", "popqa"):
        ln = next(n for n, l in enumerate(L, 1) if n > start and l.startswith(f"| {dom} | conversion |"))
        cells = [x.strip() for x in L[ln - 1].strip().strip("|").split("|")][2:6]
        vals = [val_ci(x) for x in cells]
        small = ["†" in x for x in cells]
        for b, v, s in zip(bins, vals, small):
            note("Fig 3 appendix (conversion bins)", f"{names[dom]} conversion bin {b}{' (†: <10 items)' if s else ''}", v, BINS, ln, L[ln - 1])
        xs = [i + dx[dom] for i in range(4)]
        ax.plot(xs, [v[0] for v in vals], color=C[dom], lw=0.9, label=names[dom], zorder=2)
        for x, v, s in zip(xs, vals, small):
            ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=3.4, color=C[dom], mfc="white" if s else C[dom],
                        mec=C[dom], mew=0.8, elinewidth=0.7, capsize=1.5, capthick=0.6, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(bins)
    ax.set_xlabel("correct CoT samples (of 16), reachable items")
    ax.set_ylabel("conversion (%)")
    ax.set_ylim(-3, 103)
    value_grid(ax, "y")
    ax.legend(frameon=False, loc="upper left", handlelength=1.4)
    ax.text(3.15, 4, "hollow: < 10 items", fontsize=6.5, ha="right", color="#555555")
    fig.tight_layout()
    save(fig, "fig3_conversion_bins")


# ------------------------------------------------------------------ Fig 4: d_t per task, frozen vs judge-only accepts removed
def fig4():
    L = lines_of(Q3)
    hdr = next(n for n, l in enumerate(L, 1) if l.startswith("| task | selected | d_t = repaired(think) - repaired(CoT)"))
    frozen = {}
    for task in ("code", "gsm8k", "trivia", "popqa"):
        ln = next(n for n, l in enumerate(L, 1) if n > hdr and l.startswith(f"| {task} |"))
        c = [x.strip() for x in L[ln - 1].strip().strip("|").split("|")]
        frozen[task] = val_ci(c[2])
        note("Fig 4", f"d_{task} frozen v2+judge (n sel {c[1]})", frozen[task], Q3, ln, L[ln - 1])
    R = lines_of(H8R)
    ln = next(n for n, l in enumerate(R, 1) if l.startswith("| judge-only accepts removed"))
    c = [x.strip() for x in R[ln - 1].strip().strip("|").split("|")]
    removed = {"trivia": val_ci(c[1]), "popqa": val_ci(c[2])}
    for t in removed:
        note("Fig 4", f"d_{t} judge-only accepts removed", removed[t], H8R, ln, R[ln - 1])
    note("Fig 4", "d_code, d_gsm8k judge-only accepts removed", "drawn at the frozen point (strict grading, no judge; pooled Computing on this line = frozen -4.7)", H8R, ln, R[ln - 1])

    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    tasks = ["code", "gsm8k", "trivia", "popqa"]
    labels = {"code": "Code", "gsm8k": "GSM8K", "trivia": "TriviaQA", "popqa": "PopQA"}
    for i, t in enumerate(tasks):
        v = frozen[t]
        ax.errorbar(i - 0.12, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=3.6, color=C["frozen"], elinewidth=0.8, capsize=1.6, capthick=0.6, zorder=3)
        v = removed[t] if t in removed else frozen[t]              # computing: strict grading, no judge -> removing judge accepts changes nothing
        ax.errorbar(i + 0.12, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="D", ms=3.2, color=C["removed"], elinewidth=0.8, capsize=1.6, capthick=0.6, zorder=3)
    ax.axhline(0, color="#444444", lw=0.6)
    ax.axvline(1.5, color="#888888", lw=0.6, ls="--")
    ax.set_xticks(range(4))
    ax.set_xticklabels([labels[t] for t in tasks])
    ax.set_ylabel("$d_t$: thinking − CoT repair (pp)")
    value_grid(ax, "y")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=C["frozen"], ms=4, label="frozen (v2+judge)"),
         Line2D([], [], marker="D", ls="", color=C["removed"], ms=3.6, label="judge-only accepts removed"),
         Line2D([], [], ls="", label="(computing: no judge)")]
    ax.legend(handles=h, frameon=False, loc="lower right", handletextpad=0.3)
    fig.tight_layout()
    save(fig, "fig4_think_vs_cot")


def main():
    if "--recompute" in sys.argv or not os.path.exists(COUNTS):
        compute_counts()
    fig1()
    fig2()
    fig3_counts()
    fig3()
    fig4()
    for figname, rows in SOURCES.items():
        print(f"\n=== {figname} sources ===")
        for label, value, where, _ in rows:
            print(f"  {label}: {value}  <- {where}")
    print("\nwrote:", ", ".join(sorted(f for f in os.listdir(HERE) if f.endswith((".pdf", ".png")))))


if __name__ == "__main__":
    sys.exit(main())
