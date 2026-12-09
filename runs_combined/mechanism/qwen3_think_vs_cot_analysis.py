"""Qwen3-8B: native thinking vs CoT prompting (DECISION_RULES_AMENDMENT_8.md). Zero GPU; reads stored and new runs only; changes none of them.
Written before any result: tested on synthetic data only (test_qwen3_think_vs_cot.py). Applies the amendment mechanically.

  Cells: per task t in (code, gsm8k, trivia, popqa) three arms on the SAME items: terse direct_nothink (selection on samples 1-8, control = samples 9-16), native thinking direct_think
  and CoT prompting cot_nothink (both: samples 9-16 of the arm). Grader: strict (code, gsm8k); v2 + Llama judge (trivia, popqa), exactly as conversion_analysis.load_cells.
  D  (H8)  d_t = repaired(direct_think) - repaired(cot_nothink) on the same selected items. Facts = mean(d_trivia, d_popqa); Computing = mean(d_code, d_gsm8k). Statistic = Facts - Computing.
     Bootstrap: 2000 draws, seed 1, items resampled by `group` within each task (one resample per task and draw, shared by both arms), 95% percentile.
     Label: CI lower bound > 0 -> "native thinking repairs facts beyond CoT prompting"; CI upper bound < 0 -> "reverse"; else "no extra effect shown".
  E  gates (checked first): every arm of every task: valid rate >= 90% and truncation <= 5% (all 16 samples of every item of the analysis set); every task >= 30 selected items.
     A failed gate -> label NOT EVALUABLE for H8, the failing gate is reported, nothing else is promoted to primary.
  F  sensitivities (no label): finished-only repaired, v2 grader (no judge) for trivia / popqa, d_t per task with CIs, pooled d_facts / d_computing with CIs,
     headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)); a task with headroom < 5 pp in the point estimate or in > 5% of draws is UNSTABLE and left out).
  G  exploratory (labelled exploratory): reachability, conversion, correct-sample bins and lock-in of the think and CoT arms (definitions of amendment 7 and conversion_bins_exploratory.py).
  Preconditions (the script refuses to run otherwise): amendment 8 and its sha256 file agree; every run was produced under the settings of the amendment (model, K, T, seed, seed mode, token cap, exp1.py hash).
usage: python qwen3_think_vs_cot_analysis.py [--roots ...] [--judge_cache ...] [--out_md RESULTS_QWEN3_THINK_VS_COT.md]"""
import argparse, glob, hashlib, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import conversion_analysis as CA  # noqa: E402  (frozen amendment-7 code, imported unchanged)

exp1 = CA.exp1
UW, MW, MC, LOW = CA.UW, CA.MW, CA.MC, CA.LOW
MODEL = "Qwen/Qwen3-8B"
TASKS = ("code", "gsm8k", "trivia", "popqa")
COMPUTING, FACTS = ("code", "gsm8k"), ("trivia", "popqa")
KNOWLEDGE = ("trivia", "popqa")
ARM_STYLE = {"terse": "direct_nothink", "think": "direct_think", "cot": "cot_nothink"}
ARM_TOKENS = {"terse": 96, "think": 2048, "cot": 2048}
STORED_ARMS = ("terse", "think")                        # for code, gsm8k, trivia the stored runs are used; everything else is new
STORED_TASKS = ("code", "gsm8k", "trivia")
DERIVED_EXP1_SHA = "c88ace49075abf6fdf49fa269a071730b4dadf69e0514a3b7af0412ce85c8afe"
STORED_EXP1_SHA = "e7be16abb16fe1a00721339442ac30e7ff8998633a5acfcc77aa30135a970ba4"
REF = {"k": 16, "temperature": 0.7, "seed": 0, "seed_mode": "engine"}
BOOT, SEED = 2000, 1
VALID_MIN, TRUNC_MAX, MIN_SELECTED = 0.90, 0.05, 30
BINS = ((1, 2), (3, 5), (6, 9), (10, 16))
MIN_BIN = 10
L_YES = "native thinking repairs facts beyond CoT prompting"
L_NO = "no extra effect shown"
L_REV = "reverse"
NOT_EVAL = "NOT EVALUABLE"
AMENDMENT = "DECISION_RULES_AMENDMENT_8.md"
AMENDMENT_SHA = "DECISION_RULES_AMENDMENT_8.sha256.txt"
STORED_DEFAULT = [os.path.join("run-pilot-results", "unzipped_S1", "runs_S1", "p2b"), os.path.join("run-pilot-results", "unzipped_S2", "runs_S2", "p2b")]
NEW_DEFAULT = [os.path.join("runs_combined", "qwen3_full")]


# ------------------------------------------------------------------ cells
def task_cells(rows, keys):
    """rows / keys: {'terse', 'think', 'cot'} -> stored rows / {id: [key per sample]} (None = invalid). Restricted to the items present in all three arms (the analysis set).
    Returns {'ids', 'arms': {'think': cell, 'cot': cell}, 'gate': {arm: {...}}}. Each cell = conversion_analysis.build_cell + n_correct / lock arrays."""
    common = set(r["id"] for r in rows["terse"]) & set(r["id"] for r in rows["think"]) & set(r["id"] for r in rows["cot"])
    sub = {a: [r for r in rows[a] if r["id"] in common] for a in rows}
    out = {"ids": [r["id"] for r in sub["terse"]], "arms": {}, "gate": {}}
    truth = {r["id"]: r["truth"] for r in sub["terse"]}
    for arm in ("think", "cot"):
        cell = CA.build_cell(sub["terse"], sub[arm], keys["terse"], keys[arm])
        nc, lock, lshare = [], [], []
        for i in cell["ids"]:
            ks = keys[arm][i]
            orig = keys["terse"][i][0]
            nc.append(sum(1 for k in ks if k is not None and k == truth[i]))
            lk = sum(1 for k in ks if k is not None and k == orig)
            lock.append(lk)
            lshare.append(lk / max(1, len(ks)))
        cell["n_correct"], cell["lock"], cell["lock_share"] = np.array(nc, dtype=float), np.array(lock, dtype=float), np.array(lshare, dtype=float)
        out["arms"][arm] = cell
    for arm in ("terse", "think", "cot"):
        n = sum(len(r["samples"]) for r in sub[arm])
        valid = sum(1 for r in sub[arm] for k in keys[arm][r["id"]] if k is not None)
        trunc = sum(1 for r in sub[arm] for s in r["samples"] if s.get("finish") == "length")
        out["gate"][arm] = {"n_items": len(sub[arm]), "n_samples": n, "valid_rate": valid / n if n else float("nan"), "truncation_rate": trunc / n if n else float("nan")}
    out["n_selected"] = int(out["arms"]["think"]["sel"].sum())
    return out


def gates(cells):
    """Rule E. Returns (table rows, failures)."""
    rows, fails = [], []
    for t in TASKS:
        for arm in ("terse", "think", "cot"):
            g = cells[t]["gate"][arm]
            ok_v = g["valid_rate"] >= VALID_MIN
            ok_t = g["truncation_rate"] <= TRUNC_MAX
            rows.append({"task": t, "arm": arm, "n_samples": g["n_samples"], "valid_rate": g["valid_rate"], "truncation_rate": g["truncation_rate"], "valid_ok": bool(ok_v), "trunc_ok": bool(ok_t)})
            if not ok_v:
                fails.append(f"{t}/{ARM_STYLE[arm]}: valid rate {100 * g['valid_rate']:.2f}% < {100 * VALID_MIN:.0f}%")
            if not ok_t:
                fails.append(f"{t}/{ARM_STYLE[arm]}: truncation {100 * g['truncation_rate']:.2f}% > {100 * TRUNC_MAX:.0f}%")
        if cells[t]["n_selected"] < MIN_SELECTED:
            fails.append(f"{t}: {cells[t]['n_selected']} selected items < {MIN_SELECTED}")
    return rows, fails


# ------------------------------------------------------------------ H8
def finished_both(cells_t):
    return ((cells_t["arms"]["think"]["cot"] != LOW) & (cells_t["arms"]["cot"]["cot"] != LOW)).astype(float)


def d_value(ct, w, mask=None):
    return CA.repaired(ct["arms"]["think"], w, mask) - CA.repaired(ct["arms"]["cot"], w, mask)


def combine(d):
    """d: {task: d_t}. Returns (facts, computing, facts - computing); NaN if any task is NaN."""
    if any(isinstance(v, float) and math.isnan(v) for v in d.values()):
        return float("nan"), float("nan"), float("nan")
    f = float(np.mean([d[t] for t in FACTS]))
    c = float(np.mean([d[t] for t in COMPUTING]))
    return f, c, f - c


def h8_run(cells, boot, rng, mask_fn=None):
    """Point values and bootstrap draws of d_t and of Facts / Computing / H8. rng use: draws, then tasks in TASKS order, one boot_weights call per task."""
    M = {t: (None if mask_fn is None else mask_fn(cells[t])) for t in TASKS}
    ones = {t: np.ones(len(cells[t]["arms"]["think"]["sel"])) for t in TASKS}
    point = {t: d_value(cells[t], ones[t], M[t]) for t in TASKS}
    rc_point = {t: CA.repaired(cells[t]["arms"]["cot"], ones[t], M[t]) for t in TASKS}         # repaired(cot_nothink), for the headroom sensitivity (no extra rng use)
    draws, rc_draws = {t: [] for t in TASKS}, {t: [] for t in TASKS}
    for _ in range(boot):
        for t in TASKS:
            w = CA.boot_weights(cells[t]["arms"]["think"], rng)
            draws[t].append(d_value(cells[t], w, M[t]))
            rc_draws[t].append(CA.repaired(cells[t]["arms"]["cot"], w, M[t]))
    draws = {t: np.array(v) for t, v in draws.items()}
    rc_draws = {t: np.array(v) for t, v in rc_draws.items()}
    f, c, h = combine(point)
    comb = [combine({t: draws[t][b] for t in TASKS}) for b in range(boot)]
    return {"point": point, "draws": draws, "rc_point": rc_point, "rc_draws": rc_draws, "facts": f, "computing": c, "h8": h,
            "facts_draws": np.array([x[0] for x in comb]), "computing_draws": np.array([x[1] for x in comb]), "h8_draws": np.array([x[2] for x in comb]),
            "n_selected": {t: int((cells[t]["arms"]["think"]["sel"] * (1.0 if M[t] is None else M[t])).sum()) for t in TASKS}}


HEADROOM_MIN_PP, UNSTABLE_DRAW_SHARE = 5.0, 0.05


def _pct_ci(d):
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    return [float(x) for x in np.percentile(d, [2.5, 97.5])] if len(d) else [float("nan")] * 2


def headroom_adjusted(R):
    """Sensitivity F (no label). Per task: headroom h_t = 100 - repaired(cot_nothink) (pp); adjusted a_t = d_t / h_t, reported as % of the headroom (100 * d_t[pp] / h_t[pp]).
    A task is UNSTABLE if h_t < 5 pp in the point estimate or in more than 5% of the bootstrap draws; Facts / Computing = mean of a_t over the group's STABLE tasks
    (NaN if none); adjusted H8 = Facts - Computing, CI from the same paired draws (a draw with h_t <= 0 for a stable task is dropped from that interval).
    The value with all tasks (unstable included) is given as well, for reference."""
    tasks = {}
    for t in TASKS:
        h_pt = 100.0 - 100.0 * R["rc_point"][t]
        h_dr = 100.0 - 100.0 * R["rc_draws"][t]
        d_pt, d_dr = 100.0 * R["point"][t], 100.0 * R["draws"][t]
        ok = ~np.isnan(h_dr)
        share_low = float(np.mean(h_dr[ok] < HEADROOM_MIN_PP)) if ok.any() else float("nan")
        unstable = bool(math.isnan(h_pt) or h_pt < HEADROOM_MIN_PP or math.isnan(share_low) or share_low > UNSTABLE_DRAW_SHARE)
        with np.errstate(all="ignore"):
            a_pt = 100.0 * d_pt / h_pt if (not math.isnan(h_pt) and h_pt > 0) else float("nan")
            a_dr = np.where(h_dr > 0, 100.0 * d_dr / np.where(h_dr > 0, h_dr, 1.0), np.nan)
        tasks[t] = {"headroom_pp": h_pt, "share_draws_headroom_below_5": share_low, "unstable": unstable, "adjusted": a_pt, "adjusted_ci": _pct_ci(a_dr), "_dr": a_dr}

    def group(names, only_stable):
        use = [t for t in names if not (only_stable and tasks[t]["unstable"])]
        if not use:
            return float("nan"), np.full(len(tasks[names[0]]["_dr"]), np.nan), use
        pt = float(np.mean([tasks[t]["adjusted"] for t in use]))
        dr = np.mean(np.vstack([tasks[t]["_dr"] for t in use]), axis=0)
        return pt, dr, use

    out = {"tasks": tasks, "unstable": [t for t in TASKS if tasks[t]["unstable"]]}
    for key, stable in (("stable_only", True), ("all_tasks", False)):
        fp, fd, fu = group(FACTS, stable)
        cp, cd, cu = group(COMPUTING, stable)
        out[key] = {"facts": fp, "facts_ci": _pct_ci(fd), "facts_tasks": fu, "computing": cp, "computing_ci": _pct_ci(cd), "computing_tasks": cu,
                    "h8_adjusted": fp - cp, "h8_adjusted_ci": _pct_ci(fd - cd)}
    for v in tasks.values():
        v.pop("_dr")
    return out


def label_h8(point, ci):
    """Rule D."""
    if any(isinstance(v, float) and math.isnan(v) for v in (point, *ci)):
        return NOT_EVAL
    if ci[0] > 0:
        return L_YES
    if ci[1] < 0:
        return L_REV
    return L_NO


def final_label(point_pp, ci_pp, gate_failures):
    """Rule E before rule D: any failed gate -> NOT EVALUABLE."""
    return NOT_EVAL if gate_failures else label_h8(point_pp, ci_pp)


def h8_summary(R):
    pp, ci = CA.pp, CA.ci_pp
    return {"h8": pp(R["h8"]), "h8_ci": ci(R["h8_draws"]), "facts": pp(R["facts"]), "facts_ci": ci(R["facts_draws"]), "computing": pp(R["computing"]), "computing_ci": ci(R["computing_draws"]),
            "d_t": {t: {"point": pp(R["point"][t]), "ci": ci(R["draws"][t]), "n_selected": R["n_selected"][t]} for t in TASKS}}


# ------------------------------------------------------------------ G (exploratory)
def bin_of(n):
    for lo, hi in BINS:
        if lo <= n <= hi:
            return f"{lo}-{hi}"
    return None


def exploratory_points(cells):
    """Per task and arm (selected items only): selected, reachable (>= 1 correct sample of the arm), converted, conversion; per correct-sample bin: items, share of reachable, conversion, median lock-in share.
    Lock-in share = samples giving the ORIGINAL unanimous wrong answer / number of samples of the arm."""
    out = {}
    for t in TASKS:
        for arm in ("think", "cot"):
            A = cells[t]["arms"][arm]
            sel = A["sel"] > 0
            reach = sel & (A["reach"] > 0)
            conv = reach & (A["conv"] > 0)
            row = {"selected": int(sel.sum()), "reachable": int(reach.sum()), "converted": int(conv.sum()),
                   "conversion": float(conv.sum() / reach.sum()) if reach.sum() else float("nan"),
                   "median_lock_in_reachable": float(np.median(A["lock_share"][reach])) if reach.sum() else float("nan"), "bins": {}}
            for lo, hi in BINS:
                m = reach & (A["n_correct"] >= lo) & (A["n_correct"] <= hi)
                row["bins"][f"{lo}-{hi}"] = {"items": int(m.sum()), "share_of_reachable": float(m.sum() / reach.sum()) if reach.sum() else float("nan"),
                                              "conversion": float(A["conv"][m].mean()) if m.sum() else float("nan"),
                                              "median_lock_in": float(np.median(A["lock_share"][m])) if m.sum() else float("nan"), "small": bool(m.sum() < MIN_BIN)}
            out[f"{t}|{arm}"] = row
    return out


def exploratory_boot(cells, boot, rng):
    """Bootstrap of reach / conversion per task and arm and of the pooled groups (Facts, Computing = mean of their two tasks) and of think - CoT."""
    stats = {"reach": CA.reach_share, "conv": CA.conv_rate}
    dr = {(t, a, s): [] for t in TASKS for a in ("think", "cot") for s in stats}
    for _ in range(boot):
        for t in TASKS:
            w = CA.boot_weights(cells[t]["arms"]["think"], rng)
            for a in ("think", "cot"):
                for s, f in stats.items():
                    dr[(t, a, s)].append(f(cells[t]["arms"][a], w))
    dr = {k: np.array(v) for k, v in dr.items()}
    ones = lambda t: np.ones(len(cells[t]["arms"]["think"]["sel"]))
    pt = {(t, a, s): f(cells[t]["arms"][a], ones(t)) for t in TASKS for a in ("think", "cot") for s, f in stats.items()}
    res = {"tasks": {}, "groups": {}}
    for t in TASKS:
        for a in ("think", "cot"):
            res["tasks"][f"{t}|{a}"] = {s: {"point": CA.pp(pt[(t, a, s)]), "ci": CA.ci_pp(dr[(t, a, s)])} for s in stats}
    for name, grp in (("facts", FACTS), ("computing", COMPUTING)):
        for s in stats:
            pv = {a: CA._macro([pt[(t, a, s)] for t in grp]) for a in ("think", "cot")}
            dv = {a: CA._macro_draws([dr[(t, a, s)] for t in grp]) for a in ("think", "cot")}
            res["groups"][f"{name}|{s}"] = {"think": {"point": CA.pp(pv["think"]), "ci": CA.ci_pp(dv["think"])}, "cot": {"point": CA.pp(pv["cot"]), "ci": CA.ci_pp(dv["cot"])},
                                            "think_minus_cot": {"point": CA.pp(pv["think"] - pv["cot"]), "ci": CA.ci_pp(dv["think"] - dv["cot"])}, "_pt": pv, "_dr": dv}
    for s in stats:
        g1, g2 = res["groups"][f"facts|{s}"], res["groups"][f"computing|{s}"]
        p = (g1["_pt"]["think"] - g1["_pt"]["cot"]) - (g2["_pt"]["think"] - g2["_pt"]["cot"])
        d = (g1["_dr"]["think"] - g1["_dr"]["cot"]) - (g2["_dr"]["think"] - g2["_dr"]["cot"])
        res["groups"][f"facts_minus_computing|{s}"] = {"think_minus_cot": {"point": CA.pp(p), "ci": CA.ci_pp(d)}}
    for g in res["groups"].values():
        g.pop("_pt", None)
        g.pop("_dr", None)
    return res


# ------------------------------------------------------------------ preconditions
def settings_problems(runs):
    """runs: {(task, arm): cfg}. Every run must have been produced under the settings of the amendment."""
    bad = []
    for (t, a), c in sorted(runs.items()):
        who = f"{t}/{ARM_STYLE[a]}"
        if c.get("model") != MODEL:
            bad.append(f"{who}: model {c.get('model')!r} != {MODEL!r}")
        for k, v in REF.items():
            if c.get(k) != v:
                bad.append(f"{who}: {k} {c.get(k)!r} != {v!r}")
        if c.get("max_tokens_used") != ARM_TOKENS[a]:
            bad.append(f"{who}: max new tokens {c.get('max_tokens_used')!r} != {ARM_TOKENS[a]}")
        want = STORED_EXP1_SHA if (t in STORED_TASKS and a in STORED_ARMS) else DERIVED_EXP1_SHA
        if c.get("exp1_sha256") != want:
            bad.append(f"{who}: exp1.py sha256 {str(c.get('exp1_sha256'))[:12]} != {want[:12]}")
        if c.get("prompt_style") != ARM_STYLE[a]:
            bad.append(f"{who}: prompt_style {c.get('prompt_style')!r} != {ARM_STYLE[a]!r}")
    return bad


def staging_problems(cells_ids, v2_selected):
    """cells_ids: {task: {'terse': set, 'think': set, 'cot': set}} item ids per arm; v2_selected: {task: set} items selected on terse 1-8 (v2, no judge). The CoT and think arms must contain
    every such item, and the analysis set must contain them (so the main-grader selection, a subset, is complete)."""
    bad = []
    for t, s in cells_ids.items():
        if not s["cot"] <= s["terse"]:
            bad.append(f"{t}: cot_nothink items not all in the terse run")
        miss = v2_selected[t] - (s["cot"] & s["think"])
        if miss:
            bad.append(f"{t}: {len(miss)} items selected on terse 1-8 are missing from the think or cot run (staging incomplete)")
    return bad


# ------------------------------------------------------------------ analysis
def analyse(cells, boot=BOOT, seed=SEED, extra=None):
    """cells: primary-grader cells. extra: {'v2': cells under the v2 grader} (optional)."""
    rng = np.random.default_rng(seed)
    res = {"boot": boot, "seed": seed}
    gate_rows, fails = gates(cells)
    res["gates"], res["gate_failures"] = gate_rows, fails
    R = h8_run(cells, boot, rng)
    S = h8_summary(R)
    res["H8"] = S
    res["label"] = final_label(S["h8"], S["h8_ci"], fails)
    res["F_pooled"] = {"d_facts": S["facts"], "d_facts_ci": S["facts_ci"], "d_computing": S["computing"], "d_computing_ci": S["computing_ci"]}    # same paired draws as H8
    res["F_headroom"] = headroom_adjusted(R)
    Rf = h8_run(cells, boot, rng, finished_both)
    res["F_finished_only"] = h8_summary(Rf)
    if extra and "v2" in extra:
        Rv = h8_run(extra["v2"], boot, rng)
        res["F_v2"] = h8_summary(Rv)
    res["G_points"] = exploratory_points(cells)
    res["G_boot"] = exploratory_boot(cells, boot, rng)
    return res


# ------------------------------------------------------------------ markdown
def _f(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1f}"


def _c(c):
    return f"[{_f(c[0])}, {_f(c[1])}]"


def _u(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}"


def _sum_table(S, title):
    L = [f"### {title}", "", "| quantity | value [95% CI], pp |", "|---|---|",
         f"| Facts = mean(d_trivia, d_popqa) | {_f(S['facts'])} {_c(S['facts_ci'])} |", f"| Computing = mean(d_code, d_gsm8k) | {_f(S['computing'])} {_c(S['computing_ci'])} |",
         f"| H8 = Facts - Computing | {_f(S['h8'])} {_c(S['h8_ci'])} |", "", "| task | selected | d_t = repaired(think) - repaired(CoT) [95% CI], pp |", "|---|---:|---|"]
    for t in TASKS:
        L.append(f"| {t} | {S['d_t'][t]['n_selected']} | {_f(S['d_t'][t]['point'])} {_c(S['d_t'][t]['ci'])} |")
    return L + [""]


def to_md(r):
    L = ["# Qwen3-8B: native thinking vs CoT prompting (amendment 8)", "",
         "All values in pp unless a count. Bootstrap: 2000 draws, seed 1, items resampled by group within each task. Descriptive, not causal.", "",
         f"## Label (H8): **{r['label']}**", ""]
    if r["gate_failures"]:
        L += ["**Gate failures (rule E), the label is NOT EVALUABLE:**", ""] + [f"* {x}" for x in r["gate_failures"]] + [""]
    L += ["## E. Gates", "", "| task | arm | samples | valid rate | truncation | valid >= 90% | truncation <= 5% |", "|---|---|---:|---:|---:|---|---|"]
    for g in r["gates"]:
        L.append(f"| {g['task']} | {ARM_STYLE[g['arm']]} | {g['n_samples']} | {100 * g['valid_rate']:.2f}% | {100 * g['truncation_rate']:.2f}% | {'yes' if g['valid_ok'] else 'NO'} | {'yes' if g['trunc_ok'] else 'NO'} |")
    L += ["", "Selected items per task: " + ", ".join(f"{t} {r['H8']['d_t'][t]['n_selected']}" for t in TASKS) + f" (gate: >= {MIN_SELECTED} each).", "", "## D. Primary: H8", ""]
    L += _sum_table(r["H8"], "Primary (main graders)")
    L += ["## F. Sensitivities (no label)", ""]
    P = r["F_pooled"]
    L += ["### Pooled d (same paired bootstrap as H8)", "", "| quantity | value [95% CI], pp |", "|---|---|",
          f"| d_facts = mean(d_trivia, d_popqa) | {_f(P['d_facts'])} {_c(P['d_facts_ci'])} |", f"| d_computing = mean(d_code, d_gsm8k) | {_f(P['d_computing'])} {_c(P['d_computing_ci'])} |", ""]
    Hd = r["F_headroom"]
    L += ["### Headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)), as % of the headroom)", "",
          "| task | headroom, pp | draws with headroom < 5 pp | stability | adjusted d_t [95% CI], % of headroom |", "|---|---:|---:|---|---|"]
    for t in TASKS:
        x = Hd["tasks"][t]
        L.append(f"| {t} | {_u(x['headroom_pp'])} | {_u(100 * x['share_draws_headroom_below_5'])}% | {'**UNSTABLE**' if x['unstable'] else 'stable'} | {_f(x['adjusted'])} {_c(x['adjusted_ci'])} |")
    for key, title in (("stable_only", "stable tasks only (the reported value)"), ("all_tasks", "all tasks, unstable included (reference)")):
        v = Hd[key]
        L += ["", f"{title}: Facts ({', '.join(v['facts_tasks']) or 'none'}) {_f(v['facts'])} {_c(v['facts_ci'])}; Computing ({', '.join(v['computing_tasks']) or 'none'}) {_f(v['computing'])} {_c(v['computing_ci'])}; "
              f"**adjusted H8 = {_f(v['h8_adjusted'])} {_c(v['h8_adjusted_ci'])}**"]
    L += ["", "Unstable tasks (headroom < 5 pp in the point estimate or in more than 5% of draws): " + (", ".join(Hd["unstable"]) or "none") + ".", ""]
    L += _sum_table(r["F_finished_only"], "Finished-only (items where both arms are not low-valid)")
    if "F_v2" in r:
        L += _sum_table(r["F_v2"], "v2 grader for trivia and popqa (no judge)")
    L += ["## G. EXPLORATORY: reachability, conversion, bins, lock-in (think vs CoT; not a frozen rule)", "",
          "Reachable = >= 1 correct sample of the arm among its 16; converted = strict plurality correct on all 16 with >= 12 valid; conversion = converted / reachable (amendment 7). Lock-in share = samples giving the original unanimous wrong answer / 16.", "",
          "| task | arm | selected | reachable | converted | reach [CI] | conversion [CI] | median lock-in (reachable) |", "|---|---|---:|---:|---:|---|---|---:|"]
    for t in TASKS:
        for a in ("think", "cot"):
            p, b = r["G_points"][f"{t}|{a}"], r["G_boot"]["tasks"][f"{t}|{a}"]
            L.append(f"| {t} | {ARM_STYLE[a]} | {p['selected']} | {p['reachable']} | {p['converted']} | {_u(b['reach']['point'])} {_c(b['reach']['ci'])} | {_u(b['conv']['point'])} {_c(b['conv']['ci'])} | {100 * p['median_lock_in_reachable']:.1f}% |")
    L += ["", "| group | measure | think [CI] | CoT [CI] | think - CoT [CI] |", "|---|---|---|---|---|"]
    for k, v in r["G_boot"]["groups"].items():
        if k.startswith("facts_minus"):
            L.append(f"| facts - computing | {k.split('|')[1]} | | | {_f(v['think_minus_cot']['point'])} {_c(v['think_minus_cot']['ci'])} |")
        else:
            L.append(f"| {k.split('|')[0]} | {k.split('|')[1]} | {_u(v['think']['point'])} {_c(v['think']['ci'])} | {_u(v['cot']['point'])} {_c(v['cot']['ci'])} | {_f(v['think_minus_cot']['point'])} {_c(v['think_minus_cot']['ci'])} |")
    L += ["", "Bins (reachable selected items by number of correct samples of 16; bins with fewer than 10 items are marked *small*):", "",
          "| task | arm | bin | items | share of reachable | conversion | median lock-in |", "|---|---|---|---:|---:|---:|---:|"]
    for t in TASKS:
        for a in ("think", "cot"):
            for bn, v in r["G_points"][f"{t}|{a}"]["bins"].items():
                L.append(f"| {t} | {ARM_STYLE[a]} | {bn} | {v['items']}{' *small*' if v['small'] else ''} | {_u(100 * v['share_of_reachable'])} | {_u(100 * v['conversion'])} | {_u(100 * v['median_lock_in'])} |")
    for k in ("settings", "judge_coverage"):
        if k in r:
            L += ["", f"## {'Run settings (vLLM version recorded per run)' if k == 'settings' else 'Judge coverage (diagnostic)'}", ""] + r[k]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ real data
def check_amendment():
    md, tx = os.path.join(HERE, AMENDMENT), os.path.join(HERE, AMENDMENT_SHA)
    if not (os.path.exists(md) and os.path.exists(tx)):
        raise SystemExit(f"STOP: {AMENDMENT} and {AMENDMENT_SHA} must both exist (amendment 8 not frozen)")
    rec = next((l.split(":", 1)[1].strip() for l in open(tx, encoding="utf-8") if l.startswith("sha256:")), "")
    act = hashlib.sha256(open(md, "rb").read()).hexdigest()
    if act != rec:
        raise SystemExit(f"STOP: amendment 8 sha256 mismatch (content {act}, recorded {rec})")
    return act


def find_runs(roots):
    """{(task, arm): (dir, cfg)} for the Qwen3-8B runs under the roots. Two different directories for the same (task, arm) -> SystemExit (ambiguous)."""
    inv = {v: k for k, v in ARM_STYLE.items()}
    found = {}
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "sample_config.json"), recursive=True)):
            c = json.load(open(p, encoding="utf-8"))
            if c.get("model") != MODEL or c.get("task") not in TASKS or c.get("prompt_style") not in inv:
                continue
            found.setdefault((c["task"], inv[c["prompt_style"]]), []).append((os.path.dirname(p), c))
    dup = {k: [d for d, _ in v] for k, v in found.items() if len(v) > 1}
    if dup:
        raise SystemExit("STOP: more than one run for the same (task, arm): " + "; ".join(f"{k}: {v}" for k, v in dup.items()))
    missing = [(t, a) for t in TASKS for a in ARM_STYLE if (t, a) not in found]
    if missing:
        raise SystemExit(f"STOP: missing runs {missing}")
    return {k: v[0] for k, v in found.items()}


def load_real(roots, judge_paths, use_judge=True):
    found = find_runs(roots)
    bad = settings_problems({k: c for k, (d, c) in found.items()})
    if bad:
        raise SystemExit("STOP: runs differ from the settings of amendment 8:\n  " + "\n  ".join(bad))
    jm = {}
    for p in judge_paths:
        if os.path.exists(p):
            for q, dct in json.load(open(p, encoding="utf-8"))["verdicts"].items():
                jm.setdefault(q, set()).update(a for a, v in dct.items() if v == "correct")
    cells, cells_v2, ids, v2sel, judged, cov = {}, {}, {}, {}, set(), []
    for p in judge_paths:
        if os.path.exists(p):
            for q, dct in json.load(open(p, encoding="utf-8"))["verdicts"].items():
                judged.update((q, a) for a in dct)
    for t in TASKS:
        rows, cfg = {}, {}
        for a in ARM_STYLE:
            d, c = found[(t, a)]
            rows[a] = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]
            cfg[a] = c
        ids[t] = {a: {r["id"] for r in rows[a]} for a in rows}
        amap = {a: exp1._maybe_alias_map([("", "", cfg[a], rows[a])]) for a in rows}
        keys_v2 = {a: exp1._keys_for(rows[a], t, False, amap[a]) for a in rows}
        v2sel[t] = {r["id"] for r in rows["terse"] if exp1._selected(keys_v2["terse"][r["id"]][:8], r["truth"])}
        j = jm if t in KNOWLEDGE else None
        keys = {a: exp1._keys_for(rows[a], t, False, amap[a], judge=j) for a in rows}
        cells[t] = task_cells(rows, keys)
        cells_v2[t] = task_cells(rows, keys_v2) if t in KNOWLEDGE else cells[t]
        if t in KNOWLEDGE:
            for a in rows:
                n_un = n_all = 0
                for r in rows[a]:
                    if r["id"] not in v2sel[t]:
                        continue
                    jk = exp1._knowledge_key(t, r.get("meta", {}))
                    for k in keys_v2[a][r["id"]]:
                        if k is not None and k != r["truth"]:
                            n_all += 1
                            n_un += (jk, k) not in judged
                cov.append(f"| {t} | {ARM_STYLE[a]} | {n_all} | {n_un} |")
    prob = staging_problems(ids, v2sel)
    if prob:
        raise SystemExit("STOP: staging incomplete:\n  " + "\n  ".join(prob))
    sett = ["| task | arm | exp1.py | vLLM | n_steps | sampling_seconds |", "|---|---|---|---|---:|---:|"]
    sett += [f"| {t} | {ARM_STYLE[a]} | {str(c.get('exp1_sha256'))[:12]} | {(c.get('versions') or {}).get('vllm', 'not stored')} | {c.get('n_steps')} | {round(c.get('sampling_seconds') or 0)} |"
             for (t, a), (d, c) in sorted(found.items())]
    covt = ["Wrong (item, answer) samples on the v2-selected items of the knowledge tasks that have NO judge verdict in the supplied caches (counted as wrong):", "",
            "| task | arm | wrong samples | without a verdict |", "|---|---|---:|---:|"] + cov
    return cells, cells_v2, sett, covt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="*", default=None)
    ap.add_argument("--judge_cache", nargs="*", default=None)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out_md", default=os.path.join(HERE, "RESULTS_QWEN3_THINK_VS_COT.md"))
    a = ap.parse_args()
    sha = check_amendment()
    print("amendment 8 sha256 matches the record:", sha)
    roots = [os.path.join(PROJ, r) if not os.path.isabs(r) else r for r in (a.roots or STORED_DEFAULT + NEW_DEFAULT)]
    jc = a.judge_cache or [os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"), os.path.join(PROJ, "runs_combined", "qwen3_full", "judge", "judge_cache.json")]
    cells, cells_v2, sett, covt = load_real(roots, jc)
    r = analyse(cells, boot=a.boot, extra={"v2": cells_v2})
    r["settings"], r["judge_coverage"], r["amendment8_sha256"] = sett, covt, sha
    md = to_md(r)
    print(md)
    open(a.out_md, "w", encoding="utf-8").write(md)
    json.dump(r, open(a.out_md.replace(".md", ".json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
