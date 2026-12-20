"""EXPLORATORY. Lock-in trace: among SELECTED items with 1-2 correct of the 16 stored CoT samples, the share of the 16 CoT samples equal to the ORIGINAL wrong answer (terse sample 1).
Paper method = conversion_bins_exploratory.py (median over items per cell, pooled like amendment 7: computing = macro-average of 5 tasks, mean of the two models, group bootstrap, rng order models -> draws -> tasks).
This script (a) replicates the paper numbers (2000 draws, seed 1), (b) gives mean and median variants at 10,000 draws, seed 0. argv[1] = output json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_EXPLORATORY as C
CA = C.CA
FAMS, TASKS, COMP = CA.FAMS, CA.TASKS, CA.COMPUTING
MN = {"Qwen2.5": "Qwen2.5-7B-Instruct", "Llama": "Llama-3.1-8B-Instruct"}


def build(grader_fact):
    cells = {}
    for f in FAMS:
        for t in TASKS:
            s = CA.STY[f][t]; m = MN[f]
            g = grader_fact if t in C.FACT else "strict"
            rows_t, rows_c = C.runs()[(m, t, s)][2], C.runs()[(m, t, "cot")][2]
            kt, kc = C.keys(m, t, s, g), C.keys(m, t, "cot", g)
            A = CA.build_cell(rows_t, rows_c, kt, kc)
            tr = {r["id"]: r["truth"] for r in rows_t}
            A["n_correct"] = np.array([sum(k == tr[i] for k in kc[i] if k is not None) for i in A["ids"]], float)
            A["orig"] = np.array([sum(k is not None and k == kt[i][0] for k in kc[i]) / len(kc[i]) for i in A["ids"]], float)
            A["bin12"] = (A["sel"] > 0) & (A["n_correct"] >= 1) & (A["n_correct"] <= 2)
            cells[(f, t)] = A
    return cells


def rep(v, w):
    return np.repeat(v, w.astype(int))


def stats(A, w):
    m = A["bin12"] & (w > 0)
    if not m.any():
        return np.nan, np.nan
    x = rep(A["orig"][m], w[m])
    return float(np.median(x)), float(x.mean())


def run(cells, boot, seed):
    rng = np.random.default_rng(seed)
    pt = {k: stats(A, np.ones(len(A["ids"]))) for k, A in cells.items()}
    dr = {k: [] for k in cells}
    pool = {d: {"med": [], "mean": []} for d in ("computing", "trivia", "popqa")}
    dom = lambda t: "computing" if t in COMP else t
    WB = {k: [] for k in cells}                       # weights of the 1-2-correct items only, per draw
    for f in FAMS:                                    # rng order as conversion_analysis.cell_draws: models, draws, tasks
        for _ in range(boot):
            for t in TASKS:
                A = cells[(f, t)]
                w = CA.boot_weights(A, rng)
                dr[(f, t)].append(stats(A, w))
                WB[(f, t)].append(w[A["bin12"]])
    for b_ in range(boot):
        for d in pool:
            x = np.concatenate([rep(cells[(f, t)]["orig"][cells[(f, t)]["bin12"]], WB[(f, t)][b_]) for f in FAMS for t in TASKS if dom(t) == d])
            pool[d]["med"].append(np.median(x) if len(x) else np.nan); pool[d]["mean"].append(x.mean() if len(x) else np.nan)
    dr = {k: np.array(v) for k, v in dr.items()}          # (boot, 2): median, mean
    out = {}
    for j, nm in ((0, "median"), (1, "mean")):
        def rung(f, d, draws=False):
            ts = COMP if d == "computing" else (d,)
            if draws:
                return np.mean([np.nanmean(dr[(f, t)][:, j]) if False else dr[(f, t)][:, j] for t in ts], axis=0) if len(ts) == 1 else np.nanmean(np.vstack([dr[(f, t)][:, j] for t in ts]), axis=0)
            return float(np.nanmean([pt[(f, t)][j] for t in ts]))
        R = {}
        for d in ("computing", "trivia", "popqa"):
            R[d] = (float(np.mean([rung(f, d) for f in FAMS])), np.mean([rung(f, d, True) for f in FAMS], axis=0))
        gap = R["trivia"][1] - R["computing"][1]
        gp = R["trivia"][0] - R["computing"][0]
        out[nm] = {"computing": R["computing"][0], "trivia": R["trivia"][0], "popqa": R["popqa"][0], "gap_trivia_minus_computing": [gp, *np.nanpercentile(gap, [2.5, 97.5]).tolist()],
                   "ci": {d: np.nanpercentile(R[d][1], [2.5, 97.5]).tolist() for d in R}}
    # plain item pooling (every selected 1-2-correct item once, no macro-average)
    plain = {}
    for nm, key, fn in (("median", "med", np.median), ("mean", "mean", np.mean)):
        v = {d: np.concatenate([cells[(f, t)]["orig"][cells[(f, t)]["bin12"]] for f in FAMS for t in TASKS if dom(t) == d]) for d in pool}
        g = np.array(pool["trivia"][key]) - np.array(pool["computing"][key])
        plain[nm] = {d: float(fn(v[d])) for d in v}
        plain[nm]["gap_trivia_minus_computing"] = [plain[nm]["trivia"] - plain[nm]["computing"], *np.nanpercentile(g, [2.5, 97.5]).tolist()]
        plain[nm]["ci"] = {d: np.nanpercentile(pool[d][key], [2.5, 97.5]).tolist() for d in pool}
    n = {d: int(sum(cells[(f, t)]["bin12"].sum() for f in FAMS for t in TASKS if dom(t) == d)) for d in pool}
    nsel = {d: int(sum((cells[(f, t)]["sel"] > 0).sum() for f in FAMS for t in TASKS if dom(t) == d)) for d in pool}
    ncell = {f"{f}|{t}": [int(cells[(f, t)]["bin12"].sum()), float(pt[(f, t)][0]), float(pt[(f, t)][1])] for f in FAMS for t in TASKS}
    return {"boot": boot, "seed": seed, "cell_macro": out, "item_pooled": plain, "n_items_1to2": n, "n_selected": nsel, "per_cell": ncell}


res = {}
for g in ("v2+judge", "v2"):
    cells = build(g)
    res[g] = {"paper_replication_2000_seed1": run(cells, 2000, 1), "tenk_seed0": run(cells, 10000, 0)}
    print(g, "done", flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
for g in res:
    for k, r in res[g].items():
        print(g, k, "n items 1-2:", r["n_items_1to2"], "| cell-macro median:", {d: round(100 * r["cell_macro"]["median"][d], 1) for d in ("computing", "trivia", "popqa")},
              "gap", [round(100 * x, 1) for x in r["cell_macro"]["median"]["gap_trivia_minus_computing"]])
