"""Reachability, abstention and settings audit of the repair ladder (DECISION_RULES_AMENDMENT_7.md). Zero GPU; reads stored runs only; changes none of them.
Written before any result: tested on synthetic data only (test_conversion_analysis.py). Applies the amendment mechanically.

  A  per cell (model x task): selected items; reachable = >= 1 stored CoT sample correct under the main grader; converted = reachable AND strict plurality (exp1._fate on ALL stored CoT samples,
     min_valid = 0.75 K); conversion = converted / reachable. Pooled computing / TriviaQA / PopQA: mean over the two models of (computing = macro-average of 5 tasks | the single cell).
     Bootstrap as the ordering test of paper_analysis.py: 2000 draws, seed 1, items resampled by `group` within each cell, 95% percentile.
  B  G_conv = computing - TriviaQA, G_tp = TriviaQA - PopQA (pooled conversion). Label "domain effect beyond reachability" iff the pooled CI lower bound > 0 AND the point estimate > 0 in
     Qwen2.5 and in Llama; else "reachability ladder (no extra domain effect shown)"; "NOT EVALUABLE" if undefined. Descriptive, not causal.
  C  abstention audit: among selected items whose consensus is broken (cot fate != still_uw) the share of CoT samples 9-16 the EXISTING parser maps to None (and truncated);
     repaired and broken recomputed on all / finished-only / fully-parsed items; flag if any ladder ordering changes.
  D  settings audit of every stored sample_config.json.
usage: python conversion_analysis.py [--judge_cache <judge_cache.json>] [--roots_file <roots.txt>] [--out_md RESULTS_CONVERSION.md]"""
import argparse, glob, hashlib, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1  # noqa: E402

FATES = exp1.FATES
UW, MW, MC, LOW = (FATES.index(f) for f in ("still_uw", "mixed_wrong", "maj_correct", "low_valid"))
BOOT, SEED, MIN_VALID_FRACTION = 2000, 1, 0.75
FAMS = ("Qwen2.5", "Llama")
COMPUTING = ("code", "strings", "lists", "gsm8k", "cruxeval")
TASKS = COMPUTING + ("trivia", "popqa")
STY = {"Qwen2.5": {"code": "direct", "strings": "direct", "lists": "direct", "gsm8k": "direct", "cruxeval": "default", "trivia": "direct", "popqa": "default"},
       "Llama": {t: "direct" for t in TASKS}}
STY_TRIVIA_DEFAULT = {**STY, "Qwen2.5": {**STY["Qwen2.5"], "trivia": "default"}}
DOMAIN = "domain effect beyond reachability"
LADDER = "reachability ladder (no extra domain effect shown)"
NOT_EVAL = "NOT EVALUABLE"
REF_TEMPERATURE, REF_K, REF_TOP_P = 0.7, 16, 0.95
AMENDMENT = "DECISION_RULES_AMENDMENT_7.md"
AMENDMENT_SHA = "DECISION_RULES_AMENDMENT_7.sha256.txt"


def FAM(m):
    return "Llama" if m.startswith("Llama") else ("Qwen3" if m.startswith("Qwen3") else "Qwen2.5")


# ------------------------------------------------------------------ one cell
def build_cell(rows_t, rows_c, kt, kc):
    """Arrays of one cell. rows_*: stored rows (id, truth, group, samples[{finish}]); kt / kc: {id: [key of each sample]} (None = invalid) under the main grader.
    Selected / control fate / cot fate (samples 9-16) are exp1.split_half_arrays; reachable / converted use ALL stored CoT samples."""
    truth = {r["id"]: r["truth"] for r in rows_t}
    grp = {r["id"]: r["group"] for r in rows_t}
    cmap = {r["id"]: r for r in rows_c}
    ids = [r["id"] for r in rows_t if r["id"] in cmap]
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    reach, conv, n_cot, n_valid, inv8, trunc8, n8, ctrl_inv8 = ([] for _ in range(8))
    for i in ids:
        keys, t = kc[i], truth[i]
        need = int(math.ceil(MIN_VALID_FRACTION * len(keys)))
        reach.append(any(k == t for k in keys if k is not None))
        conv.append(exp1._fate(keys, t, need) == "maj_correct")
        n_cot.append(len(keys))
        n_valid.append(sum(k is not None for k in keys))
        h = keys[8:16]
        n8.append(len(h))
        inv8.append(sum(k is None for k in h))
        trunc8.append(sum(1 for s in cmap[i]["samples"][8:16] if s.get("finish") == "length"))
        ctrl_inv8.append(sum(k is None for k in kt[i][8:16]))
    a = lambda x, dt=float: np.array(x, dtype=dt)
    return {"ids": ids, "sel": sel.astype(float), "ctrl": ctrl, "cot": cot, "reach": a(reach), "conv": a(conv), "n_cot": a(n_cot), "n_valid": a(n_valid),
            "n8": a(n8), "inv8": a(inv8), "trunc8": a(trunc8), "ctrl_inv8": a(ctrl_inv8),
            "g": np.unique([grp[i] for i in ids], return_inverse=True)[1] if ids else np.array([], dtype=int)}


def _s(A, w, mask=None):
    return w * A["sel"] * (1.0 if mask is None else mask)


def reach_share(A, w, mask=None):
    s = _s(A, w, mask)
    return float("nan") if s.sum() == 0 else float((s * A["reach"]).sum() / s.sum())


def conv_rate(A, w, mask=None):
    s = _s(A, w, mask)
    nr = (s * A["reach"]).sum()
    return float("nan") if nr == 0 else float((s * A["conv"]).sum() / nr)


def repaired(A, w, mask=None):
    s = _s(A, w, mask)
    n = s.sum()
    return float("nan") if n == 0 else float(((s * (A["cot"] == MC)).sum() - (s * (A["ctrl"] == MC)).sum()) / n)


def broken(A, w, mask=None):
    """Share still unanimous-wrong under the terse control minus under cot (positive = the wrong consensus broke)."""
    s = _s(A, w, mask)
    n = s.sum()
    return float("nan") if n == 0 else float(((s * (A["ctrl"] == UW)).sum() - (s * (A["cot"] == UW)).sum()) / n)


def finished_mask(A):
    return (A["cot"] != LOW).astype(float)


def parsed_mask(A):
    return ((A["inv8"] == 0) & (A["ctrl_inv8"] == 0)).astype(float)


def boot_weights(A, rng):
    ng = int(A["g"].max()) + 1
    return np.bincount(rng.integers(0, ng, ng), minlength=ng)[A["g"]].astype(float)


def ci_pp(draws):
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    return [float(100 * x) for x in np.percentile(d, [2.5, 97.5])] if len(d) else [float("nan")] * 2


def pp(x):
    return float("nan") if x is None or (isinstance(x, float) and math.isnan(x)) else 100 * x


# ------------------------------------------------------------------ A and B
STATS = {"reach": reach_share, "conv": conv_rate, "rep": repaired}


def cell_draws(cells, sty, boot, rng, mask_fn=None):
    """Per model: point values and bootstrap draws of reach / conv / rep for every task of the ladder. Cells: {(fam, task, style): cell arrays}.
    rng consumption order is fixed: models, then draws, then tasks."""
    out = {}
    for fam in FAMS:
        A = {t: cells[(fam, t, sty[fam][t])] for t in TASKS}
        M = {t: (None if mask_fn is None else mask_fn(A[t])) for t in TASKS}
        pt = {t: {k: f(A[t], np.ones(len(A[t]["sel"])), M[t]) for k, f in STATS.items()} for t in TASKS}
        dr = {t: {k: [] for k in STATS} for t in TASKS}
        for _ in range(boot):
            for t in TASKS:
                w = boot_weights(A[t], rng)
                for k, f in STATS.items():
                    dr[t][k].append(f(A[t], w, M[t]))
        out[fam] = {"point": pt, "draws": {t: {k: np.array(v) for k, v in d.items()} for t, d in dr.items()},
                    "n_selected": {t: int((A[t]["sel"] * (1.0 if M[t] is None else M[t])).sum()) for t in TASKS},
                    "n_reachable": {t: int((A[t]["sel"] * A[t]["reach"] * (1.0 if M[t] is None else M[t])).sum()) for t in TASKS},
                    "n_converted": {t: int((A[t]["sel"] * A[t]["conv"] * (1.0 if M[t] is None else M[t])).sum()) for t in TASKS}}
    return out


def _macro(vals):
    v = np.array(vals, dtype=float)
    return float("nan") if np.all(np.isnan(v)) else float(np.nanmean(v))


def _macro_draws(arrs):
    m = np.vstack(arrs)
    with np.errstate(all="ignore"):
        return np.array([np.nan if np.all(np.isnan(c)) else np.nanmean(c) for c in m.T])


def rung_values(R, stat):
    """{fam: {'computing', 'trivia', 'popqa'}: (point, draws)} and the pooled one (mean of the two models; each draw uses that draw of both models)."""
    out = {}
    for fam in FAMS:
        p, d = R[fam]["point"], R[fam]["draws"]
        out[fam] = {"computing": (_macro([p[t][stat] for t in COMPUTING]), _macro_draws([d[t][stat] for t in COMPUTING])),
                    "trivia": (p["trivia"][stat], d["trivia"][stat]), "popqa": (p["popqa"][stat], d["popqa"][stat])}
    out["pooled"] = {r: (float(np.mean([out[f][r][0] for f in FAMS])), np.mean([out[f][r][1] for f in FAMS], axis=0)) for r in ("computing", "trivia", "popqa")}
    return out


def gap(V, who, hi, lo):
    return V[who][hi][0] - V[who][lo][0], V[who][hi][1] - V[who][lo][1]


def label_gap(pooled_point, pooled_ci, fam_points):
    """Rule B. fam_points: {fam: point estimate of the gap}."""
    vals = [pooled_point, *pooled_ci, *fam_points.values()]
    if any(isinstance(v, float) and math.isnan(v) for v in vals):
        return NOT_EVAL
    return DOMAIN if (pooled_ci[0] > 0 and all(v > 0 for v in fam_points.values())) else LADDER


def decide(R):
    """The two B labels (conversion) with every number behind them."""
    V = rung_values(R, "conv")
    res = {}
    for name, (hi, lo) in {"G_conv (computing - TriviaQA)": ("computing", "trivia"), "G_tp (TriviaQA - PopQA)": ("trivia", "popqa")}.items():
        pt, dr = gap(V, "pooled", hi, lo)
        ci = ci_pp(dr)
        fam = {f: gap(V, f, hi, lo) for f in FAMS}
        res[name] = {"pooled": pp(pt), "pooled_ci": ci, "families": {f: {"point": pp(v[0]), "ci": ci_pp(v[1])} for f, v in fam.items()},
                     "label": label_gap(pp(pt), ci, {f: pp(v[0]) for f, v in fam.items()})}
    return res


def summary_A(R):
    """Per model x task and pooled rows of reach / conv with CIs (all in pp)."""
    rows = []
    for fam in FAMS:
        for t in TASKS:
            p, d = R[fam]["point"][t], R[fam]["draws"][t]
            rows.append({"model": fam, "task": t, "n_selected": R[fam]["n_selected"][t], "n_reachable": R[fam]["n_reachable"][t], "n_converted": R[fam]["n_converted"][t],
                         "reach": pp(p["reach"]), "reach_ci": ci_pp(d["reach"]), "conv": pp(p["conv"]), "conv_ci": ci_pp(d["conv"]), "repaired": pp(p["rep"])})
    pooled = {}
    for stat in ("reach", "conv", "rep"):
        V = rung_values(R, stat)
        for who in (*FAMS, "pooled"):
            for r in ("computing", "trivia", "popqa"):
                pooled.setdefault(who, {}).setdefault(r, {})[stat] = {"value": pp(V[who][r][0]), "ci": ci_pp(V[who][r][1])}
    return rows, pooled


def sample_counts(cells, sty):
    """Stored CoT samples per selected item, per model x task (min / median / max) and the total."""
    out = {}
    for fam in FAMS:
        for t in TASKS:
            A = cells[(fam, t, sty[fam][t])]
            n = A["n_cot"][A["sel"] > 0]
            out[f"{fam}|{t}"] = {"selected": int(len(n)), "min": int(n.min()) if len(n) else 0, "median": float(np.median(n)) if len(n) else 0.0, "max": int(n.max()) if len(n) else 0, "total": int(n.sum())}
    return out


# ------------------------------------------------------------------ C
def abstention_table(A):
    """Among the selected items whose consensus is broken (cot fate != still_uw): count, how many low_valid, and the share of their CoT samples 9-16 that are unparseable / truncated;
    the same shares for the selected items that are not broken."""
    sel = A["sel"] > 0
    out = {}
    for name, m in (("broken", sel & (A["cot"] != UW)), ("not_broken", sel & (A["cot"] == UW))):
        n8 = A["n8"][m].sum()
        out[name] = {"items": int(m.sum()), "low_valid_items": int((m & (A["cot"] == LOW)).sum()), "samples_9_16": int(n8),
                     "unparseable_share": pp(float(A["inv8"][m].sum() / n8)) if n8 else float("nan"),
                     "truncated_share": pp(float(A["trunc8"][m].sum() / n8)) if n8 else float("nan")}
    return out


SUBSETS = (("all selected", None), ("finished-only", finished_mask), ("fully parsed", parsed_mask))


def ladder_order(values):
    """Rungs ordered from highest to lowest (ties and NaN: fixed rung order after the valid ones)."""
    fixed = ("computing", "trivia", "popqa")
    return tuple(sorted(fixed, key=lambda r: (math.isnan(values[r]), -values[r] if not math.isnan(values[r]) else 0.0, fixed.index(r))))


def cell_order(values):
    return tuple(sorted(values, key=lambda t: (math.isnan(values[t]), -values[t] if not math.isnan(values[t]) else 0.0, TASKS.index(t))))


def exclusion_table(cells, sty):
    """Point values of repaired and broken per model x task on the three subsets, the ladder orders and the flags."""
    one = lambda A: np.ones(len(A["sel"]))
    res = {"values": {}, "ladder": {}, "flags": []}
    for fam in FAMS:
        for sname, mf in SUBSETS:
            A = {t: cells[(fam, t, sty[fam][t])] for t in TASKS}
            for meas, f in (("repaired", repaired), ("broken", broken)):
                v = {t: f(A[t], one(A[t]), None if mf is None else mf(A[t])) for t in TASKS}
                res["values"][f"{fam}|{sname}|{meas}"] = {t: pp(x) for t, x in v.items()}
                rung = {"computing": _macro([v[t] for t in COMPUTING]), "trivia": v["trivia"], "popqa": v["popqa"]}
                res["ladder"][f"{fam}|{sname}|{meas}"] = {"rungs": {r: pp(x) for r, x in rung.items()}, "order": list(ladder_order(rung)), "cell_order": list(cell_order(v))}
    for fam in FAMS:
        for meas in ("repaired", "broken"):
            base = res["ladder"][f"{fam}|all selected|{meas}"]
            for sname, _ in SUBSETS[1:]:
                other = res["ladder"][f"{fam}|{sname}|{meas}"]
                if other["order"] != base["order"]:
                    res["flags"].append(f"LADDER ORDER CHANGES: {fam}, {meas}, {sname}: {' > '.join(base['order'])} -> {' > '.join(other['order'])}")
                if other["cell_order"] != base["cell_order"]:
                    res["flags"].append(f"cell order changes: {fam}, {meas}, {sname}: {' > '.join(base['cell_order'])} -> {' > '.join(other['cell_order'])}")
    return res


# ------------------------------------------------------------------ D
def expected_max_tokens(cfg):
    return cfg.get("max_tokens") or exp1.STYLE_MAX_TOKENS.get(cfg.get("prompt_style")) or exp1.MAX_TOKENS[cfg["task"]]


def arm_of(cfg):
    s = cfg.get("prompt_style") or "default"
    return "CoT" if s == "cot" else "terse, thinking on" if s == "direct_think" else "terse, thinking off" if s == "direct_nothink" else "terse"


def settings_rows(paths_cfgs):
    """paths_cfgs: [(run_dir, cfg)]. One row per stored run."""
    rows = []
    for d, c in paths_cfgs:
        sha = c.get("exp1_sha256")
        style = c.get("prompt_style") or "default"
        rows.append({"run": d, "model": c["model"].split("/")[-1], "task": c["task"], "arm": arm_of(c), "prompt_style": style,
                     "temperature": c.get("temperature"), "top_p": c.get("top_p", "not stored"), "max_new_tokens": c.get("max_tokens_used"), "max_new_tokens_expected": expected_max_tokens(c),
                     "k": c.get("k"), "seed": c.get("seed"), "seed_mode": c.get("seed_mode", "not stored"), "backend": c.get("backend"), "exp1_sha256": sha or "not stored",
                     "template_id": f"{c['task']}/{style}" + (f"@{sha[:8]}" if sha else "")})
    return rows


def settings_flags(rows):
    """Run-level and group-level flags of rule D."""
    flags = []
    for r in rows:
        why = []
        if r["temperature"] != REF_TEMPERATURE:
            why.append(f"temperature {r['temperature']} != {REF_TEMPERATURE}")
        if r["k"] != REF_K:
            why.append(f"K {r['k']} != {REF_K}")
        if r["max_new_tokens"] != r["max_new_tokens_expected"]:
            why.append(f"max new tokens {r['max_new_tokens']} != expected {r['max_new_tokens_expected']}")
        if why:
            flags.append(f"RUN {r['model']} / {r['task']} / {r['prompt_style']} ({r['run']}): " + "; ".join(why))
    by = {}
    for r in rows:
        by.setdefault((r["model"], r["task"]), []).append(r)
    for (m, t), g in sorted(by.items()):
        terse, cot = [r for r in g if r["arm"] != "CoT"], [r for r in g if r["arm"] == "CoT"]
        for field in ("temperature", "k"):
            if terse and cot and {r[field] for r in terse} != {r[field] for r in cot} and len({r[field] for r in g}) > 1:
                flags.append(f"GROUP {m} / {t}: {field} differs between the terse and CoT arms ({sorted({str(r[field]) for r in terse})} vs {sorted({str(r[field]) for r in cot})})")
        hashes = {r["exp1_sha256"] for r in g if r["exp1_sha256"] != "not stored"}
        if len(hashes) > 1:
            flags.append(f"GROUP {m} / {t}: more than one exp1.py hash stored ({len(hashes)})")
        dup = {}
        for r in g:
            dup.setdefault(r["prompt_style"], []).append(r)
        for s, rs in dup.items():
            if len(rs) > 1:
                for field in ("temperature", "max_new_tokens", "k", "seed", "seed_mode", "backend"):
                    if len({str(r[field]) for r in rs}) > 1:
                        flags.append(f"GROUP {m} / {t} / {s}: stored in {len(rs)} roots with different {field} ({sorted({str(r[field]) for r in rs})})")
    for t in sorted({r["task"] for r in rows}):
        per = {}
        for r in rows:
            if r["task"] == t:
                per.setdefault(r["model"], set()).add((r["temperature"], r["k"]))
        names = [m for m in per if m.startswith(("Qwen2.5", "Llama"))]
        if len(names) == 2 and per[names[0]] != per[names[1]]:
            flags.append(f"GROUP {t}: the two models differ in (temperature, K): {names[0]} {sorted(per[names[0]], key=str)} vs {names[1]} {sorted(per[names[1]], key=str)}")
    return flags


def load_configs(roots):
    out = []
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "sample_config.json"), recursive=True)):
            out.append((os.path.relpath(os.path.dirname(p), PROJ), json.load(open(p, encoding="utf-8"))))
    return out


# ------------------------------------------------------------------ real data
def load_cells(roots, judge_map):
    """{(fam, task, style): cell} for every cell of both ladders, built like paper_analysis.arrays: strict for computing, v2+judge for trivia / PopQA."""
    loaded = exp1._discover_runs(roots)
    pairs = {}
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
        pairs[(FAM(m), t, s1)] = (cfg_t, rows_t, cfg_c, rows_c)
    need = {(f, t, s) for sty in (STY, STY_TRIVIA_DEFAULT) for f in FAMS for t, s in sty[f].items()}
    cells = {}
    for key in sorted(need):
        fam, t, s1 = key
        cfg_t, rows_t, cfg_c, rows_c = pairs[key]
        j = judge_map if t in ("trivia", "popqa") else None
        kt = exp1._keys_for(rows_t, t, False, exp1._maybe_alias_map([("", "", cfg_t, rows_t)]), judge=j)
        kc = exp1._keys_for(rows_c, t, False, exp1._maybe_alias_map([("", "", cfg_c, rows_c)]), judge=j)
        cells[key] = build_cell(rows_t, rows_c, kt, kc)
    return cells


def load_judge(path):
    return {q: {x for x, v in d.items() if v == "correct"} for q, d in json.load(open(path, encoding="utf-8"))["verdicts"].items()}


def analyse(cells, cfgs, boot=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    res = {"boot": boot, "seed": seed}
    R = cell_draws(cells, STY, boot, rng)
    res["A_rows"], res["A_pooled"] = summary_A(R)
    res["sample_counts"] = sample_counts(cells, STY)
    res["B"] = decide(R)
    Rf = cell_draws(cells, STY, boot, rng, finished_mask)
    res["A_finished_only"] = {"rows": summary_A(Rf)[0], "pooled": summary_A(Rf)[1], "B_labels_not_used": decide(Rf)}
    Rd = cell_draws(cells, STY_TRIVIA_DEFAULT, boot, rng)
    res["A_trivia_default"] = {"pooled": summary_A(Rd)[1], "B_labels_not_used": decide(Rd)}
    res["C_abstention"] = {f"{f}|{t}": abstention_table(cells[(f, t, STY[f][t])]) for f in FAMS for t in TASKS}
    res["C_exclusion"] = exclusion_table(cells, STY)
    rows = settings_rows(cfgs)
    res["D_rows"], res["D_flags"] = rows, settings_flags(rows)
    return res


# ------------------------------------------------------------------ markdown
def _f(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1f}"


def _c(c):
    return f"[{_f(c[0])}, {_f(c[1])}]"


def _u(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}"


def to_md(r):
    L = ["# Reachability, abstention and settings audit (amendment 7)", "",
         "All values in pp unless a count. Conversion = converted / reachable; reach = reachable / selected. Bootstrap: 2000 draws, seed 1, items resampled by group within each cell. Descriptive, not causal.", "",
         "## B. Decision (pooled conversion; each model once, each task once)", "", "| gap | pooled [95% CI] | Qwen2.5 point [CI] | Llama point [CI] | label |", "|---|---|---|---|---|"]
    for k, v in r["B"].items():
        q, l = v["families"]["Qwen2.5"], v["families"]["Llama"]
        L.append(f"| {k} | {_f(v['pooled'])} {_c(v['pooled_ci'])} | {_f(q['point'])} {_c(q['ci'])} | {_f(l['point'])} {_c(l['ci'])} | **{v['label']}** |")
    P = r["A_pooled"]
    L += ["", "## A. Pooled values", "", "| rung | reach, pooled [CI] | conversion, pooled [CI] | repaired, pooled [CI] |", "|---|---|---|---|"]
    for rung in ("computing", "trivia", "popqa"):
        L.append(f"| {rung} | " + " | ".join(f"{_u(P['pooled'][rung][s]['value'])} {_c(P['pooled'][rung][s]['ci'])}" for s in ("reach", "conv", "rep")) + " |")
    L += ["", "## A. Per model and task", "", "| model | task | selected | reachable | converted | share reachable [CI] | conversion rate [CI] | repaired |", "|---|---|---:|---:|---:|---|---|---:|"]
    for x in r["A_rows"]:
        L.append(f"| {x['model']} | {x['task']} | {x['n_selected']} | {x['n_reachable']} | {x['n_converted']} | {_u(x['reach'])} {_c(x['reach_ci'])} | {_u(x['conv'])} {_c(x['conv_ci'])} | {_f(x['repaired'])} |")
    L += ["", "## A. Stored CoT samples per selected item", "", "| model | task | selected items | min | median | max | total samples |", "|---|---|---:|---:|---:|---:|---:|"]
    for k, v in r["sample_counts"].items():
        m, t = k.split("|")
        L.append(f"| {m} | {t} | {v['selected']} | {v['min']} | {v['median']:.0f} | {v['max']} | {v['total']} |")
    for title, key in (("Sensitivity: finished-only (labels shown are NOT used by rule B)", "A_finished_only"), ("Sensitivity: Qwen2.5 TriviaQA from the `default` cell (labels NOT used by rule B)", "A_trivia_default")):
        S = r[key]
        L += ["", f"## {title}", "", "| rung | conversion, pooled [CI] |", "|---|---|"]
        for rung in ("computing", "trivia", "popqa"):
            L.append(f"| {rung} | {_u(S['pooled']['pooled'][rung]['conv']['value'])} {_c(S['pooled']['pooled'][rung]['conv']['ci'])} |")
        for k, v in S["B_labels_not_used"].items():
            L.append(f"* {k}: {_f(v['pooled'])} {_c(v['pooled_ci'])} -> {v['label']}")
    L += ["", "## C. Abstention audit: samples 9-16 of the CoT arm among selected items", "",
          "Unparseable = the existing parser returns None. A refusal or 'unknown' after an ANSWER line parses as an ordinary wrong answer and is not counted.", "",
          "| model | task | broken items | of which low_valid | unparseable share [%] | truncated share [%] | not-broken items | unparseable share [%] | truncated share [%] |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in r["C_abstention"].items():
        m, t = k.split("|")
        b, n = v["broken"], v["not_broken"]
        L.append(f"| {m} | {t} | {b['items']} | {b['low_valid_items']} | {_u(b['unparseable_share'])} | {_u(b['truncated_share'])} | {n['items']} | {_u(n['unparseable_share'])} | {_u(n['truncated_share'])} |")
    E = r["C_exclusion"]
    L += ["", "## C. Repaired and broken with the unparseable samples excluded (point values, pp)", "", "| model | subset | measure | computing (macro) | TriviaQA | PopQA | ladder order |", "|---|---|---|---:|---:|---:|---|"]
    for k, v in E["ladder"].items():
        f, s, m = k.split("|")
        L.append(f"| {f} | {s} | {m} | {_f(v['rungs']['computing'])} | {_f(v['rungs']['trivia'])} | {_f(v['rungs']['popqa'])} | {' > '.join(v['order'])} |")
    L += ["", "**Flags:** " + ("; ".join(E["flags"]) if E["flags"] else "none: excluding the unparseable samples changes no ladder ordering and no cell ordering."), ""]
    L += ["## D. Settings audit (every stored run)", "", "| run | model | task | arm | prompt style | T | top-p | max new tokens (expected) | K | seed / mode | backend | exp1.py hash | template id |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["D_rows"]:
        L.append(f"| {x['run']} | {x['model']} | {x['task']} | {x['arm']} | {x['prompt_style']} | {x['temperature']} | {x['top_p']} | {x['max_new_tokens']} ({x['max_new_tokens_expected']}) | {x['k']} | {x['seed']} / {x['seed_mode']} | "
                 f"{x['backend']} | {str(x['exp1_sha256'])[:12]} | {x['template_id']} |")
    L += ["", "top-p is not stored in the configs; `exp1.py` fixes top_p=0.95 in the sampler. **Flags:** " + ("; ".join(r["D_flags"]) if r["D_flags"] else "no mismatch."), ""]
    return "\n".join(L)


def check_amendment():
    md, tx = os.path.join(HERE, AMENDMENT), os.path.join(HERE, AMENDMENT_SHA)
    if not (os.path.exists(md) and os.path.exists(tx)):
        raise SystemExit(f"STOP: {AMENDMENT} and {AMENDMENT_SHA} must both exist (amendment 7 not frozen)")
    rec = next((l.split(":", 1)[1].strip() for l in open(tx, encoding="utf-8") if l.startswith("sha256:")), "")
    act = hashlib.sha256(open(md, "rb").read()).hexdigest()
    if act != rec:
        raise SystemExit(f"STOP: amendment 7 sha256 mismatch (content {act}, recorded {rec})")
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_cache", default=os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"))
    ap.add_argument("--roots_file", default=os.path.join(PROJ, "runs_combined", "phase2", "roots.txt"))
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out_md", default=os.path.join(HERE, "RESULTS_CONVERSION.md"))
    a = ap.parse_args()
    sha = check_amendment()
    print("amendment 7 sha256 matches the record:", sha)
    roots = [os.path.join(PROJ, r) if not os.path.isabs(r) else r for r in open(a.roots_file).read().split()]
    cells = load_cells(roots, load_judge(a.judge_cache))
    r = analyse(cells, load_configs(roots), boot=a.boot)
    r["amendment7_sha256"] = sha
    md = to_md(r)
    print(md)
    open(a.out_md, "w", encoding="utf-8").write(md)
    json.dump(r, open(a.out_md.replace(".md", ".json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
