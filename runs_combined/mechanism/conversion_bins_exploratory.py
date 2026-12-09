"""EXPLORATORY ONLY (not a frozen rule; amendment 7 and conversion_analysis.py are imported read-only and unchanged).
Among the REACHABLE selected items of amendment 7 (>= 1 correct stored CoT sample):
  1. how many of the 16 CoT samples are correct (median / quartiles, share of items in the bins 1-2, 3-5, 6-9, 10-16) and the conversion rate (amendment 7's `converted`) inside each bin;
  2. LOCK-IN: how many of the 16 CoT samples still give the ORIGINAL unanimous wrong answer (the one selected on terse samples 1-8): per bin, the median share of samples (count / 16) and the conversion rate;
  3. CONSERVATIVE COMPUTING: the same with "computing" = CRUXEval only, and = GSM8K only, against TriviaQA (per model and pooled);
  4. BROKEN WITHOUT PARSING FAILURES: the broken rate per model and task with the low_valid items excluded (control on the same items), next to the original.
Pooled as amendment 7 does (each model once, each task once, computing = macro-average of its five tasks; mean of the two models; bootstrap 2000 draws, seed 1, items resampled by group within each cell, 95% percentile).
A rung bin with fewer than 10 reachable items (in either model) is marked.
usage: python conversion_bins_exploratory.py [--judge_cache ...] [--roots_file ...] [--out_md RESULTS_CONVERSION_BINS_EXPLORATORY.md]"""
import argparse, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [PROJ, HERE]
import conversion_analysis as C  # noqa: E402  (read-only)

exp1 = C.exp1
BINS = ((1, 2), (3, 5), (6, 9), (10, 16))
BIN_NAMES = tuple(f"{a}-{b}" for a, b in BINS)
MIN_BIN = 10
RUNGS = ("computing", "trivia", "popqa")
RUNGDEFS = {"computing": C.COMPUTING, "trivia": ("trivia",), "popqa": ("popqa",), "CRUXEval only": ("cruxeval",), "GSM8K only": ("gsm8k",)}
COMP_DEFS = ("computing", "CRUXEval only", "GSM8K only")
GAPS = (("computing", "trivia"), ("trivia", "popqa"), ("CRUXEval only", "trivia"), ("GSM8K only", "trivia"))
RAW_KEYS = ("q25", "median", "q75")          # counts of samples (not shares)


def bin_of(n):
    for k, (a, b) in enumerate(BINS):
        if a <= n <= b:
            return k
    return -1


# ------------------------------------------------------------------ cells
def add_counts(cell, kt, kc):
    """Per item (aligned with the cell's ids): the number of correct CoT samples (all stored samples; reachable <=> >= 1) and the share of the stored CoT samples giving the ORIGINAL wrong
    answer (terse sample 1; for a selected item samples 1-8 are identical)."""
    truth = cell["truth"]
    cell["n_correct"] = np.array([sum(k == truth[i] for k in kc[i] if k is not None) for i in cell["ids"]], dtype=float)
    cell["orig_share"] = np.array([sum(k is not None and k == kt[i][0] for k in kc[i]) / len(kc[i]) for i in cell["ids"]], dtype=float)
    assert np.array_equal(cell["n_correct"] > 0, cell["reach"] > 0), "reachable and the count of correct samples disagree"
    return cell


def build_cell(rows_t, rows_c, kt, kc):
    A = C.build_cell(rows_t, rows_c, kt, kc)
    A["truth"] = {r["id"]: r["truth"] for r in rows_t}
    return add_counts(A, kt, kc)


def load_cells(roots, judge_map):
    """The cells of amendment 7's primary ladder, built exactly like conversion_analysis.load_cells, plus the per-item counts."""
    loaded = exp1._discover_runs(roots)
    pairs = {}
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
        pairs[(C.FAM(m), t, s1)] = (cfg_t, rows_t, cfg_c, rows_c)
    cells = {}
    for fam in C.FAMS:
        for t, s1 in C.STY[fam].items():
            cfg_t, rows_t, cfg_c, rows_c = pairs[(fam, t, s1)]
            j = judge_map if t in ("trivia", "popqa") else None
            kt = exp1._keys_for(rows_t, t, False, exp1._maybe_alias_map([("", "", cfg_t, rows_t)]), judge=j)
            kc = exp1._keys_for(rows_c, t, False, exp1._maybe_alias_map([("", "", cfg_c, rows_c)]), judge=j)
            cells[(fam, t, s1)] = build_cell(rows_t, rows_c, kt, kc)
    return cells


# ------------------------------------------------------------------ statistics of one cell under item weights w
def wpct(vals, w, q):
    """q-th percentile (linear, as numpy) of `vals` with integer weights w, i.e. of the array in which item k is repeated w[k] times (a bootstrap draw)."""
    w = np.asarray(w, dtype=int)
    keep = w > 0
    if not keep.any():
        return float("nan")
    v, w = np.asarray(vals, dtype=float)[keep], w[keep]
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    cum = np.cumsum(w)
    pos = (cum[-1] - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, int(cum[-1]) - 1)
    vl, vh = v[np.searchsorted(cum, lo, side="right")], v[np.searchsorted(cum, hi, side="right")]
    return float(vl + (vh - vl) * (pos - lo))


wmedian = lambda vals, w, q=50: wpct(vals, w, q)


def cell_stats(A, w):
    sel = A["sel"] > 0
    rs = sel & (A["reach"] > 0)
    n = float((w * rs).sum())
    nan = float("nan")
    out = {"n": n, "q25": wpct(A["n_correct"][rs], w[rs], 25), "median": wpct(A["n_correct"][rs], w[rs], 50), "q75": wpct(A["n_correct"][rs], w[rs], 75),
           "conv_all": nan if n == 0 else float((w * rs * A["conv"]).sum() / n)}
    for (a, b), name in zip(BINS, BIN_NAMES):
        bm = rs & (A["n_correct"] >= a) & (A["n_correct"] <= b)
        nb = float((w * bm).sum())
        out[f"n_{name}"] = nb
        out[f"share_{name}"] = nan if n == 0 else nb / n
        out[f"conv_{name}"] = nan if nb == 0 else float((w * bm * A["conv"]).sum() / nb)
        out[f"orig_{name}"] = wpct(A["orig_share"][bm], w[bm], 50)
    fin = C.finished_mask(A)
    out["broken_all"] = C.broken(A, w)
    out["broken_fin"] = C.broken(A, w, fin)
    out["n_sel"] = float((w * sel).sum())
    out["n_sel_fin"] = float((w * sel * fin).sum())
    out["n_low"] = float((w * sel * (A["cot"] == C.LOW)).sum())
    return out


def ci_of(key, d):
    d = np.asarray(d, dtype=float)
    if key in RAW_KEYS:
        d = d[~np.isnan(d)]
        return [float(x) for x in np.percentile(d, [2.5, 97.5])] if len(d) else [float("nan")] * 2
    return C.ci_pp(d)


def analyse(cells, boot=C.BOOT, seed=C.SEED):
    rng = np.random.default_rng(seed)
    first = cells[(C.FAMS[0], "code", C.STY[C.FAMS[0]]["code"])]
    names = list(cell_stats(first, np.ones(len(first["sel"]))))
    res = {"boot": boot, "seed": seed, "exploratory": True, "cells": {}, "cell_ci": {}, "pooled": {}, "gaps": {}, "rung_counts": {}}
    pt = {f: {} for f in C.FAMS}
    dr = {f: {t: {k: [] for k in names} for t in C.TASKS} for f in C.FAMS}
    for fam in C.FAMS:
        A = {t: cells[(fam, t, C.STY[fam][t])] for t in C.TASKS}
        pt[fam] = {t: cell_stats(A[t], np.ones(len(A[t]["sel"]))) for t in C.TASKS}
        for _ in range(boot):                                  # the weights are drawn exactly as in conversion_analysis.cell_draws (models, draws, tasks)
            for t in C.TASKS:
                s = cell_stats(A[t], C.boot_weights(A[t], rng))
                for k in names:
                    dr[fam][t][k].append(s[k])
        for t in C.TASKS:
            res["cells"][f"{fam}|{t}"] = pt[fam][t]
            res["cell_ci"][f"{fam}|{t}"] = {k: ci_of(k, dr[fam][t][k]) for k in names if not k.startswith("n_") and k != "n"}
    R = {}                                                     # R[fam][rung][key] = (point, draws): macro-average over the tasks of the rung
    for fam in C.FAMS:
        R[fam] = {}
        for rname, tasks in RUNGDEFS.items():
            R[fam][rname] = {k: (C._macro([pt[fam][t][k] for t in tasks]), C._macro_draws([np.array(dr[fam][t][k]) for t in tasks])) for k in names if not k.startswith("n_") and k != "n"}
    for rname in RUNGDEFS:
        for k in R[C.FAMS[0]][rname]:
            v = float(np.mean([R[f][rname][k][0] for f in C.FAMS]))
            d = np.mean([R[f][rname][k][1] for f in C.FAMS], axis=0)
            res["pooled"].setdefault(rname, {})[k] = {"value": v, "ci": ci_of(k, d), "defined_draws": float(np.mean(~np.isnan(d))),
                                                      "models": {f: {"value": R[f][rname][k][0], "ci": ci_of(k, R[f][rname][k][1])} for f in C.FAMS}}
    for hi, lo in GAPS:
        for k in R[C.FAMS[0]][hi]:
            if not (k.startswith(("conv_", "orig_", "broken_"))):
                continue
            d = np.mean([R[f][hi][k][1] for f in C.FAMS], axis=0) - np.mean([R[f][lo][k][1] for f in C.FAMS], axis=0)
            res["gaps"].setdefault(f"{hi} - {lo}", {})[k] = {
                "value": float(np.mean([R[f][hi][k][0] for f in C.FAMS]) - np.mean([R[f][lo][k][0] for f in C.FAMS])), "ci": ci_of(k, d), "defined_draws": float(np.mean(~np.isnan(d))),
                "models": {f: {"value": R[f][hi][k][0] - R[f][lo][k][0], "ci": ci_of(k, R[f][hi][k][1] - R[f][lo][k][1])} for f in C.FAMS}}
    for fam in C.FAMS:
        for rname, tasks in RUNGDEFS.items():
            res["rung_counts"][f"{fam}|{rname}"] = [int(sum(pt[fam][t][f"n_{b}"] for t in tasks)) for b in BIN_NAMES]
    return res


def marked(res, rname, k, fam=None):
    """True if the rung has fewer than 10 reachable items in bin k (in either model, or in the given model)."""
    fams = C.FAMS if fam is None else (fam,)
    return min(res["rung_counts"][f"{f}|{rname}"][k] for f in fams) < MIN_BIN


# ------------------------------------------------------------------ markdown
def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _p(x):
    return "nan" if _nan(x) else f"{100 * x:.1f}"


def _pc(x):
    return "nan" if _nan(x) else f"{x:+.1f}"


def _n(x):
    return "nan" if _nan(x) else f"{x:g}"


def _r2(x):
    return "nan" if _nan(x) else f"{x:.2f}"


def _vc(e, scale=True):
    """'value [lo, hi]' for a pooled entry; value is a fraction (x100) and the CI is already in pp."""
    return f"{_p(e['value'])} [{_pc(e['ci'][0])}, {_pc(e['ci'][1])}]"


def _gap(e):
    return f"{_pc(100 * e['value'])} [{_pc(e['ci'][0])}, {_pc(e['ci'][1])}]"


def to_md(r):
    dag = lambda n: "†" if n < MIN_BIN else ""
    L = ["# EXPLORATORY: correct samples, lock-in of the original wrong answer, conservative computing, broken without parsing failures", "",
         "**Exploratory only. Not a frozen rule; not part of amendment 7.** Reachable items = selected items with at least one correct CoT sample (amendment 7). Bins: correct samples out of 16. "
         "Conversion = amendment 7's `converted` / items in the bin. **Lock-in** = share of the 16 stored CoT samples equal to the ORIGINAL unanimous wrong answer (count / 16; an unparseable sample is not a match). "
         "Shares, conversion and broken in %; pooled = mean of the two models, computing = macro-average of its five tasks (a cell without items in a bin is skipped in the macro-average); "
         "bootstrap 2000 draws, seed 1, items resampled by group within each cell. † = fewer than 10 reachable items in this bin (for a pooled value: in either model).", "",
         "## 1. Per model and task: correct CoT samples and conversion by bin", "",
         "| model | task | reachable | correct samples: Q1 / median / Q3 | share 1-2 | 3-5 | 6-9 | 10-16 | conversion 1-2 | 3-5 | 6-9 | 10-16 | items 1-2 / 3-5 / 6-9 / 10-16 |", "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key, v in r["cells"].items():
        f, t = key.split("|")
        L.append(f"| {f} | {t} | {_n(v['n'])} | {_n(v['q25'])} / {_n(v['median'])} / {_n(v['q75'])} | " + " | ".join(_p(v[f"share_{b}"]) for b in BIN_NAMES) + " | "
                 + " | ".join(_p(v[f"conv_{b}"]) + dag(v[f"n_{b}"]) for b in BIN_NAMES) + " | " + " / ".join(_n(v[f"n_{b}"]) for b in BIN_NAMES) + " |")
    L += ["", "## 2. Per model and task: lock-in, median share of the 16 CoT samples still giving the original wrong answer (%), by bin of correct samples", "",
          "| model | task | bin 1-2 | 3-5 | 6-9 | 10-16 |", "|---|---|---:|---:|---:|---:|"]
    for key, v in r["cells"].items():
        f, t = key.split("|")
        L.append(f"| {f} | {t} | " + " | ".join(_p(v[f"orig_{b}"]) + dag(v[f"n_{b}"]) for b in BIN_NAMES) + " |")
    L += ["", "## 3. Pooled: correct samples per reachable item (each model once, each task once)", "",
          "| rung | median correct samples [CI] | Q1 / Q3 | " + " | ".join(f"share {b} [CI]" for b in BIN_NAMES) + " |", "|---|---|---|" + "---|" * 4]
    for rung in RUNGS:
        P = r["pooled"][rung]
        L.append(f"| {rung} | {_r2(P['median']['value'])} [{_r2(P['median']['ci'][0])}, {_r2(P['median']['ci'][1])}] | {_r2(P['q25']['value'])} / {_r2(P['q75']['value'])} | "
                 + " | ".join(_vc(P["share_" + b]) for b in BIN_NAMES) + " |")
    L += ["", "## 4. Pooled: conversion rate inside each bin (%), and lock-in (median share of samples still giving the original wrong answer, %)", "",
          "| rung | measure | " + " | ".join(f"bin {b} [CI]" for b in BIN_NAMES) + " |", "|---|---|" + "---|" * 4]
    for rung in RUNGS:
        P = r["pooled"][rung]
        for lab, pre in (("conversion", "conv_"), ("lock-in", "orig_")):
            L.append(f"| {rung} | {lab} | " + " | ".join(_vc(P[pre + b]) + ("†" if marked(r, rung, k) else "") for k, b in enumerate(BIN_NAMES)) + " |")
    L += ["", "## 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI]; per-model point values below)", "", "| measure | " + " | ".join(f"bin {b}" for b in BIN_NAMES) + " |", "|---|" + "---|" * 4]
    G = r["gaps"]["computing - trivia"]
    for lab, pre in (("conversion gap", "conv_"), ("lock-in gap (negative = the wrong answer persists LESS on computing)", "orig_")):
        L.append(f"| {lab} | " + " | ".join(_gap(G[pre + b]) + ("†" if marked(r, "computing", k) or marked(r, "trivia", k) else "") for k, b in enumerate(BIN_NAMES)) + " |")
    L += ["", "Per model, computing minus TriviaQA, point values (pp):", ""]
    for f in C.FAMS:
        for lab, pre in (("conversion", "conv_"), ("lock-in", "orig_")):
            L.append(f"* {f}, {lab}: " + ", ".join(f"{b} {_pc(100 * G[pre + b]['models'][f]['value'])}" for b in BIN_NAMES))
    L += ["", "## 6. Reachable items per rung and model in each bin (the number behind †)", "", "| model | rung | 1-2 | 3-5 | 6-9 | 10-16 |", "|---|---|---:|---:|---:|---:|"]
    for key, v in r["rung_counts"].items():
        f, rung = key.split("|")
        L.append(f"| {f} | {rung} | " + " | ".join(f"{n}{'†' if n < MIN_BIN else ''}" for n in v) + " |")
    L += ["", "## 7. Conservative computing check: computing = five tasks, CRUXEval only, GSM8K only, against TriviaQA", "",
          "### 7a. Overall conversion (converted / reachable, %)", "", "| rung | pooled [CI] | Qwen2.5 [CI] | Llama [CI] |", "|---|---|---|---|"]
    for rung in (*COMP_DEFS, "trivia"):
        P = r["pooled"][rung]["conv_all"]
        L.append(f"| {rung} | {_vc(P)} | " + " | ".join(_vc(P["models"][f]) for f in C.FAMS) + " |")
    L += ["", "### 7b. Overall conversion gap versus TriviaQA (pp)", "", "| gap | pooled [CI] | Qwen2.5 [CI] | Llama [CI] |", "|---|---|---|---|"]
    for hi in COMP_DEFS:
        g = r["gaps"][f"{hi} - trivia"]["conv_all"]
        L.append(f"| {hi} - trivia | {_gap(g)} | " + " | ".join(_gap(g["models"][f]) for f in C.FAMS) + " |")
    L += ["", "### 7c. By bin of correct samples: conversion (%) and lock-in (%), pooled and per model", "", "| rung | who | measure | " + " | ".join(f"bin {b}" for b in BIN_NAMES) + " |", "|---|---|---|" + "---|" * 4]
    for rung in (*COMP_DEFS, "trivia"):
        for who in ("pooled", *C.FAMS):
            for lab, pre in (("conversion", "conv_"), ("lock-in", "orig_")):
                cells = []
                for k, b in enumerate(BIN_NAMES):
                    e = r["pooled"][rung][pre + b]
                    e = e if who == "pooled" else e["models"][who]
                    cells.append(_vc(e) + ("†" if marked(r, rung, k, None if who == "pooled" else who) else ""))
                L.append(f"| {rung} | {who} | {lab} | " + " | ".join(cells) + " |")
    L += ["", "### 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and per-model point values", "", "| gap | who | measure | " + " | ".join(f"bin {b}" for b in BIN_NAMES) + " |", "|---|---|---|" + "---|" * 4]
    for hi in COMP_DEFS:
        G = r["gaps"][f"{hi} - trivia"]
        for who in ("pooled", *C.FAMS):
            for lab, pre in (("conversion", "conv_"), ("lock-in", "orig_")):
                cells = []
                for k, b in enumerate(BIN_NAMES):
                    e = G[pre + b]
                    mk = "†" if (marked(r, hi, k, None if who == "pooled" else who) or marked(r, "trivia", k, None if who == "pooled" else who)) else ""
                    cells.append((_gap(e) if who == "pooled" else _gap(e["models"][who])) + mk)
                L.append(f"| {hi} - trivia | {who} | {lab} | " + " | ".join(cells) + " |")
    L += ["", "## 8. Broken without parsing failures (positive = the wrong consensus broke; control on the same items; pp)", "",
          "Original = all selected items. Without low_valid = the selected items whose cot fate (samples 9-16) is not `low_valid`.", "",
          "| model | task | selected | low_valid items excluded | broken, original [CI] | broken, low_valid excluded [CI] |", "|---|---|---:|---:|---|---|"]
    for key, v in r["cells"].items():
        f, t = key.split("|")
        ci = r["cell_ci"][key]
        L.append(f"| {f} | {t} | {_n(v['n_sel'])} | {_n(v['n_low'])} | {_pc(100 * v['broken_all'])} [{_pc(ci['broken_all'][0])}, {_pc(ci['broken_all'][1])}] | "
                 f"{_pc(100 * v['broken_fin'])} [{_pc(ci['broken_fin'][0])}, {_pc(ci['broken_fin'][1])}] |")
    L += ["", "| pooled rung | broken, original [CI] | broken, low_valid excluded [CI] |", "|---|---|---|"]
    for rung in (*RUNGS, "CRUXEval only", "GSM8K only"):
        P = r["pooled"][rung]
        L.append(f"| {rung} | {_pc(100 * P['broken_all']['value'])} [{_pc(P['broken_all']['ci'][0])}, {_pc(P['broken_all']['ci'][1])}] | {_pc(100 * P['broken_fin']['value'])} [{_pc(P['broken_fin']['ci'][0])}, {_pc(P['broken_fin']['ci'][1])}] |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_cache", default=os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"))
    ap.add_argument("--roots_file", default=os.path.join(PROJ, "runs_combined", "phase2", "roots.txt"))
    ap.add_argument("--boot", type=int, default=C.BOOT)
    ap.add_argument("--out_md", default=os.path.join(HERE, "RESULTS_CONVERSION_BINS_EXPLORATORY.md"))
    a = ap.parse_args()
    roots = [os.path.join(PROJ, r) if not os.path.isabs(r) else r for r in open(a.roots_file).read().split()]
    r = analyse(load_cells(roots, C.load_judge(a.judge_cache)), boot=a.boot)
    md = to_md(r)
    print(md)
    open(a.out_md, "w", encoding="utf-8").write(md)
    json.dump(r, open(a.out_md.replace(".md", ".json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
