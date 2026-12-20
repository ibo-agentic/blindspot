"""Amendment 10 (third model family: one new model, GSM8K / TriviaQA / PopQA) - analysis script. Implements sections B-H of prereg/AMENDMENT_10_third_family.md.
CPU only. Read-only on the new runs and on every repository file; writes ONLY the new files named by --out (refuses to overwrite) and the .md next to it.
It imports the repository exp1.py, runs_combined/mechanism/third_family_analysis.py (Amendment 4 reasoning check) and runs_combined/mechanism/conversion_analysis.py
(reach / conversion definitions of amendment 7) read-only; none of them is changed.

Usage
  py -3.14 scripts/amend10_analysis.py --new-root <unzipped runs_AMEND10> --out <new results .json>

Layout of --new-root (written by kaggle/amendment10_third_family.ipynb):
  pick.json                                   the notebook's pick (candidates, pass flags, chosen_tag)
  smoke/<tag>/<tag>__<task>__direct|cot/      smoke runs (50 items per task, K = 16), one folder per candidate that was smoked
  full/<tag>__<task>__direct|cot/             full runs of the chosen model (terse on the whole pool; CoT on the staged items)
  stage_ids/<task>.json                       output of exp1.py stage_ids
  judge/judge_cache.json                      Llama-3.1-8B judge (new wrong pairs of TriviaQA / PopQA)

Refuses to run if: the amendment's sha256 differs from the one recorded in prereg/AMENDMENT_10_third_family.sha256.txt; this script's own sha256, third_family_analysis.py's,
conversion_analysis.py's or exp1.py's (or, when present in the repository, the notebook's) sha256 differs from the one recorded in that file OR from the `FROZEN-SHA256 <path> <hex>`
line of the amendment text (section L); the smoke decision recomputed here (frozen functions) differs from pick.json; a smoke or full run differs from the settings of section D
(model folder name, K, temperature, seeds, seed mode, token cap, prompt style, exp1_sha256, item counts); the staged ids differ from exp1.staged_ids recomputed from the terse run;
a selected item has no CoT run; two runs exist for one (task, arm)."""
import argparse, hashlib, json, math, os, re, sys
from collections import Counter
import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
for p in (PROJ, os.path.join(PROJ, "runs_combined", "mechanism")):
    if p not in sys.path:
        sys.path.insert(0, p)
import exp1  # noqa: E402  (repository exp1.py, read-only)
import third_family_analysis as TFA  # noqa: E402  (Amendment 4: reasoning_check; read-only)
import conversion_analysis as CA  # noqa: E402  (amendment 7: reach / conversion; read-only)

# ---------------------------------------------------------------- fixed by the amendment (section D / E)
CANDIDATES = (("allenai/OLMo-2-1124-7B-Instruct", "OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),
              ("microsoft/Phi-3.5-mini-instruct", "Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77"),
              ("tiiuae/Falcon3-7B-Instruct", "Falcon3-7B-Instruct", "1e57a0ecd176c7c139f289c60a74e57f887c3dfb"))
TASKS = ("gsm8k", "trivia", "popqa")                  # order of the bootstrap draws
FACT = ("trivia", "popqa")
POOL = {"gsm8k": 1319, "trivia": 2000, "popqa": 2000}  # item lists of Result 1 (seed 0)
K, TEMPERATURE, SEED, SMOKE_N, N_CONTROL = 16, 0.7, 0, 50, 200
CAP = {"direct": 96, "cot": 1024}
MAX_EMPTY, MAX_NAN = 0.05, 0.01                       # health (section E)
MIN_SELECTED = 30
H10A_MARGIN = 0.20                                    # margin of the primary hypothesis (section F)
BOOT, BSEED = 10000, 0
LEVEL_CONF, LEVEL_SEC = 97.5, 95.0                    # H10a / H10b: 97.5% intervals (Bonferroni, 2 tests); everything else 95%
# speed rule (section C, rule 5): projection of the full-run time from the smoke throughput
STARTUP_S, LOAD_S, JUDGE_H, STAGED_EST, MAX_PROJECTED_H = 66.0, 300.0, 0.3, 500, 8.0
FATES = exp1.FATES
UW, MW, MC, LOW = (FATES.index(f) for f in ("still_uw", "mixed_wrong", "maj_correct", "low_valid"))
MIN_VALID_CONV = int(math.ceil(CA.MIN_VALID_FRACTION * K))          # 12 of 16, as conversion_analysis
FROZEN_KEYS = ("scripts/amend10_analysis.py", "runs_combined/mechanism/third_family_analysis.py", "runs_combined/mechanism/conversion_analysis.py", "exp1.py")
NOTEBOOK_KEY = "kaggle/amendment10_third_family.ipynb"   # checked too when the file exists (it is not part of the Kaggle dataset)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def graders(task):
    return ("v2", "v2+judge", "v1") if task == "trivia" else ("v2", "v2+judge") if task == "popqa" else ("strict",)


# ---------------------------------------------------------------- frozen files
def check_frozen(amend_md, amend_sha_file):
    if not os.path.exists(amend_sha_file) or not os.path.exists(amend_md):
        raise SystemExit(f"REFUSED: {amend_md} or {amend_sha_file} not found")
    rec = {}
    for line in open(amend_sha_file, encoding="utf-8"):
        if ":" in line:
            k, v = line.split(":", 1)
            rec[k.strip()] = v.strip().split()[0] if v.strip() else ""
    text = open(amend_md, encoding="utf-8").read()
    in_text = dict(re.findall(r"^FROZEN-SHA256 (\S+) ([0-9a-f]{64})[ \t]*$", text, re.M))
    problems, out = [], {}
    a = sha256_file(amend_md)
    out["amendment_sha256"] = a
    if rec.get("sha256") != a:
        problems.append(f"amendment sha256 {a} != recorded {rec.get('sha256')}")
    keys = list(FROZEN_KEYS)
    nb = os.path.join(PROJ, *NOTEBOOK_KEY.split("/"))
    if os.path.exists(nb):
        keys.append(NOTEBOOK_KEY)
    for key in keys:
        p = os.path.join(PROJ, *key.split("/"))
        s = sha256_file(p)
        out[key] = s
        if rec.get(key) != s:
            problems.append(f"{key}: sha256 {s} != recorded {rec.get(key)}")
        if in_text.get(key) != s:
            problems.append(f"{key}: sha256 {s} != the FROZEN-SHA256 line of the amendment text ({in_text.get(key)})" + (" (this script's own hash differs from the amendment)" if key == FROZEN_KEYS[0] else ""))
    if problems:
        raise SystemExit("REFUSED:\n  " + "\n  ".join(problems))
    return out


REPO_EXP1_SHA = None  # set from the frozen check


# ---------------------------------------------------------------- run loading and checks
def load_run(d):
    cp = os.path.join(d, "sample_config.json")
    return (json.load(open(cp)), exp1.load_samples(d)) if os.path.exists(cp) and os.path.exists(os.path.join(d, "samples.jsonl")) else (None, None)


def output_health(rows):
    """Same definition as the notebook: empty = text without non-blank characters; NaN = mean log-prob missing (with tokens) or not finite."""
    s = [x for r in rows for x in r["samples"]]
    n = max(1, len(s))
    empty = sum(not (x.get("text") or "").strip() for x in s) / n
    bad = sum((x.get("mean_logprob") is None and int(x.get("n_tokens") or 0) > 0) or (isinstance(x.get("mean_logprob"), float) and not math.isfinite(x["mean_logprob"])) for x in s) / n
    return {"n_samples": len(s), "empty_share": round(empty, 4), "nan_logprob_share": round(bad, 4), "ok": bool(empty <= MAX_EMPTY and bad <= MAX_NAN)}


def check_cfg(label, cfg, want):
    bad = [f"{k}: run has {cfg.get(k)!r}, amendment requires {v!r}" for k, v in want.items() if cfg.get(k) != v]
    if bad:
        raise SystemExit(f"REFUSED: {label} differs from section D:\n  " + "\n  ".join(bad))


def model_leaf(cfg):
    return str(cfg.get("model", "")).replace("\\", "/").rstrip("/").split("/")[-1]


def speed_projection(cfgs, rows_by_run=None):
    """Section C rule 5. cfgs {(task, style): sample_config}. Per-item seconds = max(0, sampling_seconds - STARTUP_S) / n_steps of each smoke run.
    Projected full-run hours = sum over the three tasks of [LOAD_S + POOL x per-item(direct)] + [LOAD_S + STAGED_EST x per-item(cot)], plus the judge allowance JUDGE_H.
    Also logs tokens per second (all sampled tokens / (sampling_seconds - STARTUP_S)). A candidate whose speed cannot be measured has projected_hours None and fails."""
    per, tps = {}, {}
    try:
        for t in TASKS:
            for style in ("direct", "cot"):
                c = cfgs[(t, style)]
                dt = max(0.0, float(c["sampling_seconds"]) - STARTUP_S)
                per[f"{t}|{style}"] = dt / int(c["n_steps"])
                if rows_by_run is not None and dt > 0:
                    tps[f"{t}|{style}"] = sum(int(x.get("n_tokens") or 0) for r in rows_by_run[(t, style)] for x in r["samples"]) / dt
        secs = sum(2 * LOAD_S + POOL[t] * per[f"{t}|direct"] + STAGED_EST * per[f"{t}|cot"] for t in TASKS) + JUDGE_H * 3600
        hours = secs / 3600
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return {"per_item_s": per, "tokens_per_s": tps, "projected_hours": None, "too_slow": False, "speed_pass": False, "note": "speed not measurable (a smoke run or its sampling_seconds is missing)"}
    return {"per_item_s": per, "tokens_per_s": tps, "projected_hours": hours, "too_slow": bool(hours > MAX_PROJECTED_H), "speed_pass": bool(hours <= MAX_PROJECTED_H)}


def smoke_candidate(smoke_dir, tag):
    """Amendment 4 rules unchanged (exp1.smoke_decision + third_family_analysis.reasoning_check) on the three tasks, plus health. Returns a dict with `pass`."""
    rc, per_health, reas, cfgs, rowsd = {}, {}, {}, {}, {}
    for t in TASKS:
        for kind, style in (("terse", "direct"), ("cot", "cot")):
            cfg, rows = load_run(os.path.join(smoke_dir, f"{tag}__{t}__{style}"))
            rc[(t, kind)] = (cfg, rows)
            if cfg is not None:
                cfgs[(t, style)], rowsd[(t, style)] = cfg, rows
                check_cfg(f"smoke {tag} {t} {style}", cfg, {"k": K, "temperature": TEMPERATURE, "seed": SEED, "seed_mode": "engine", "n_steps": SMOKE_N, "pool_steps": POOL[t],
                                                            "prompt_style": style, "max_tokens_used": CAP[style], "exp1_sha256": REPO_EXP1_SHA})
                if model_leaf(cfg) != tag:
                    raise SystemExit(f"REFUSED: smoke {tag} {t} {style}: model folder {model_leaf(cfg)!r} is not {tag!r}")
                per_health[f"{t}|{kind}"] = output_health(rows)
    val_ok, val_per = exp1.smoke_decision(rc)
    for t in TASKS:
        rows = rc[(t, "cot")][1]
        reas[t] = TFA.reasoning_check(rows) if rows is not None else {"n_replies": 0, "pass": False}
    reas_ok = all(v["pass"] for v in reas.values())
    health_ok = len(per_health) == 2 * len(TASKS) and all(h["ok"] for h in per_health.values())
    ran = all(c is not None for c, _ in rc.values())
    sp = speed_projection(cfgs, rowsd) if ran else {"per_item_s": {}, "tokens_per_s": {}, "projected_hours": None, "too_slow": False, "speed_pass": False, "note": "not all smoke runs finished"}
    reasons = [name for name, ok in (("not all runs finished", ran), ("validity", val_ok), ("reasoning", reas_ok), ("health", health_ok)) if not ok]
    if sp["too_slow"]:
        reasons.append(f"too slow (projected {sp['projected_hours']:.2f} h > {MAX_PROJECTED_H} h)")
    elif not sp["speed_pass"] and ran:
        reasons.append("speed not measurable")
    return {"ran": ran, "validity_pass": bool(val_ok), "reasoning_pass": bool(reas_ok), "health_pass": bool(health_ok), "speed_pass": bool(sp["speed_pass"]), "too_slow": bool(sp["too_slow"]),
            "pass": bool(ran and val_ok and reas_ok and health_ok and sp["speed_pass"]), "fail_reasons": reasons, "speed": sp,
            "validity_per_run": val_per, "reasoning_per_task": reas, "health_per_run": per_health}


def smoke_section(root):
    res, chosen = {}, None
    for repo, tag, rev in CANDIDATES:
        d = os.path.join(root, "smoke", tag)
        if not os.path.isdir(d):
            res[tag] = {"ran": False, "pass": False, "note": "no smoke folder (not smoked: an earlier candidate passed, or the session ended)"}
            continue
        res[tag] = smoke_candidate(d, tag)
        res[tag]["repo"], res[tag]["revision"] = repo, rev
        if chosen is None and res[tag]["pass"]:
            chosen = tag
    pj = os.path.join(root, "pick.json")
    nb = json.load(open(pj)) if os.path.exists(pj) else None
    consistent = None
    if nb is not None:
        nb_chosen = nb.get("chosen_tag")
        consistent = (nb_chosen == chosen)
        for tag, r in res.items():
            nbc = (nb.get("candidates") or {}).get(tag)
            if nbc is not None and (nbc.get("pass") != r["pass"] or ("too_slow" in nbc and nbc["too_slow"] != r.get("too_slow"))):
                consistent = False
    if consistent is False:
        raise SystemExit(f"REFUSED: the smoke decision recomputed here (chosen {chosen}) differs from pick.json (chosen {nb.get('chosen_tag')}, per-candidate flags {({t: c.get('pass') for t, c in (nb.get('candidates') or {}).items()})})")
    return {"candidates": res, "chosen_tag": chosen, "notebook_pick_present": nb is not None, "consistent_with_notebook": consistent}


# ---------------------------------------------------------------- grading
def judge_map(*paths):
    jm = {}
    for p in paths:
        if p and os.path.exists(p):
            for q, dd in json.load(open(p, encoding="utf-8"))["verdicts"].items():
                jm.setdefault(q, set()).update(a for a, v in dd.items() if v == "correct")
    return jm


def keys_for(cfg, rows, task, grader, jm, v1_map=None):
    if grader == "v1":
        return exp1._keys_for(rows, task, False, v1_map, rule="v1")
    am = exp1._maybe_alias_map([("", "", cfg, rows)])
    return exp1._keys_for(rows, task, False, am, judge=jm if grader == "v2+judge" else None)


# ---------------------------------------------------------------- bootstrap (section G)
def draw_weights(groups_by_task, n_boot, seed):
    """{task: (n_boot, n_items) float32 weights}. ONE rng default_rng(seed); for every draw one rng.integers(0, ng, ng) per task in the order of TASKS (paired across tasks, graders, statistics)."""
    rng = np.random.default_rng(seed)
    ng = {t: int(g.max()) + 1 for t, g in groups_by_task.items()}
    W = {t: np.empty((n_boot, len(g)), dtype=np.float32) for t, g in groups_by_task.items()}
    for b in range(n_boot):
        for t in TASKS:
            if t in groups_by_task:
                W[t][b] = np.bincount(rng.integers(0, ng[t], size=ng[t]), minlength=ng[t])[groups_by_task[t]]
    return W


def pct(v, level=LEVEL_SEC):
    """Percentile interval of the draws: level 95 -> 2.5 / 97.5; level 97.5 -> 1.25 / 98.75."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    lo = (100.0 - level) / 2
    return [float("nan")] * 2 if len(v) == 0 else [float(np.percentile(v, lo)), float(np.percentile(v, 100.0 - lo))]


# ---------------------------------------------------------------- one cell (task x grader)
def build_cell(task, grader, rows_t, cfg_t, rows_c, cfg_c, jm, v1_map=None):
    """Arrays over the WHOLE terse pool (as Result 1: the selection is re-applied in every bootstrap draw). Items without CoT samples can only be non-selected."""
    ids = [r["id"] for r in rows_t]
    truth = {r["id"]: r["truth"] for r in rows_t}
    cmap = {r["id"]: r for r in rows_c}
    kt, kc = keys_for(cfg_t, rows_t, task, grader, jm, v1_map), keys_for(cfg_c, rows_c, task, grader, jm, v1_map)
    sel = np.array([exp1._selected(kt[i][:8], truth[i]) for i in ids])
    has = np.array([i in cmap for i in ids])
    n_unstaged = int((sel & ~has).sum())
    if n_unstaged and grader != "v1":
        raise SystemExit(f"REFUSED: {task} {grader}: {n_unstaged} selected items have no CoT run (the staged ids must contain every selected item)")
    sel = sel & has                      # v1 only: items selected under v1 but not staged under v2 are dropped (counted in the cell)
    ctrl = np.array([FATES.index(exp1._fate(kt[i][8:16], truth[i])) for i in ids])
    cot = np.array([FATES.index(exp1._fate(kc[i][8:16], truth[i])) if i in cmap else LOW for i in ids])
    reach = np.array([(i in cmap) and any(k == truth[i] for k in kc[i] if k is not None) for i in ids])
    conv = np.array([(i in cmap) and exp1._fate(kc[i], truth[i], MIN_VALID_CONV) == "maj_correct" for i in ids])
    grp = {r["id"]: r.get("group") for r in rows_t}
    g = np.arange(len(ids)) if task in FACT else np.unique([grp[i] for i in ids], return_inverse=True)[1]
    return {"task": task, "grader": grader, "ids": ids, "sel": sel, "ctrl": ctrl, "cot": cot, "reach": reach, "conv": conv, "g": g, "n_selected": int(sel.sum()),
            "n_pool": len(ids), "n_dropped_unstaged": n_unstaged, "evaluable": bool(sel.sum() >= MIN_SELECTED),
            "cot_n_items": len(cmap), "kc": {i: kc[i] for i in ids if i in cmap}, "rows_c": cmap}


def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r = np.where(den == 0, np.nan, r)
    return r


def cell_stats(cell, W):
    """Point estimates (weights = 1) and per-draw values of every statistic. `broken` is positive when the wrong consensus broke (conversion_analysis.broken);
    break_r1 = -broken is the sign printed in the Result 1 tables. All shares are among the SELECTED items."""
    sel, ctrl, cot = cell["sel"], cell["ctrl"], cell["cot"]
    masks = {"n": sel, "rep_cot": sel & (cot == MC), "rep_ctl": sel & (ctrl == MC), "uw_cot": sel & (cot == UW), "uw_ctl": sel & (ctrl == UW),
             "reach": sel & cell["reach"], "conv": sel & cell["reach"] & cell["conv"], "fin": sel & (cot != LOW),
             "fin_cot": sel & (cot != LOW) & (cot == MC), "fin_ctl": sel & (cot != LOW) & (ctrl == MC), "fin_uw_cot": sel & (cot != LOW) & (cot == UW),
             "fin_uw_ctl": sel & (cot != LOW) & (ctrl == UW), "low_cot": sel & (cot == LOW)}
    one = np.ones(len(sel))
    pt = {k: float(m.sum()) for k, m in masks.items()}
    dr = {k: (W @ m.astype(np.float32)).astype(np.float64) for k, m in masks.items()} if W is not None else None

    def build(c, n=None):
        n = c["n"] if n is None else n
        reach = _ratio(c["reach"], c["n"])
        return {"repaired": _ratio(c["rep_cot"] - c["rep_ctl"], c["n"]), "broken": _ratio(c["uw_ctl"] - c["uw_cot"], c["n"]), "reach": reach, "unreach": 1 - reach,
                "reach_unconv": _ratio(c["reach"] - c["conv"], c["n"]), "conversion": _ratio(c["conv"], c["reach"]),
                "repaired_finished_only": _ratio(c["fin_cot"] - c["fin_ctl"], c["fin"]), "broken_finished_only": _ratio(c["fin_uw_ctl"] - c["fin_uw_cot"], c["fin"]), "cot_low_valid": _ratio(c["low_cot"], c["n"]),
                "ctrl_uw": _ratio(c["uw_ctl"], c["n"]), "cot_uw": _ratio(c["uw_cot"], c["n"]), "ctrl_mc": _ratio(c["rep_ctl"], c["n"]), "cot_mc": _ratio(c["rep_cot"], c["n"])}
    point = {k: float(v) for k, v in build({k: np.float64(x) for k, x in pt.items()}).items()}
    draws = build(dr) if dr is not None else None
    return point, draws


# ---------------------------------------------------------------- hypotheses (pure functions; tested on every branch)
def decide_h10a(evaluable, point, ci):
    if not evaluable:
        return "NOT EVALUABLE (a fact cell has fewer than 30 selected items, or a run is missing)"
    if not (point == point):
        return "NOT EVALUABLE (undefined)"
    if ci[0] > H10A_MARGIN:
        return "SUPPORTED: CoT breaks the wrong consensus much more often than it repairs it on the fact tasks"
    if ci[1] < 0:
        return "CONTRADICTED: CoT repairs more often than it breaks on the fact tasks"
    if ci[0] > 0:
        return "NOT SUPPORTED at the registered margin (broken exceeds repaired, lower bound > 0 but not > 20 pp)"
    return "NOT SUPPORTED (no difference of the registered size shown)"


def decide_h10b(evaluable, d1, ci1, d2, ci2):
    """Reach ladder: d1 = reach(GSM8K) - reach(TriviaQA), d2 = reach(TriviaQA) - reach(PopQA); ci = interval of the registered level."""
    if not evaluable:
        return "NOT EVALUABLE (a cell has fewer than 30 selected items, or a run is missing)"
    if not (d1 == d1 and d2 == d2):
        return "NOT EVALUABLE (undefined)"
    if ci1[0] > 0 and ci2[0] > 0:
        return "SUPPORTED: the reach ladder GSM8K > TriviaQA > PopQA holds (both differences have a lower bound > 0)"
    if ci1[1] < 0 or ci2[1] < 0:
        return "CONTRADICTED: a step of the reach ladder is reversed (an upper bound < 0)"
    return "NOT SUPPORTED (not both steps of the ladder shown, none reversed)"


def label_gap(point, ci, evaluable=True):
    """Amendment 7 label for a conversion gap, one model: DOMAIN iff the CI lower bound > 0 (and the point > 0)."""
    if not evaluable or not (point == point):
        return CA.NOT_EVAL
    return CA.DOMAIN if (ci[0] > 0 and point > 0) else CA.LADDER


def combine(parts, f, level=LEVEL_SEC):
    """Mean over tasks of f(stat dict): point and per-draw mean. parts = [(point, draws)]. `ci` has the given level; `ci95` is always the 95% interval."""
    pt = float(np.mean([f(p) for p, _ in parts]))
    dr = np.mean([f(d) for _, d in parts], axis=0)
    return {"point": pt, "ci": pct(dr, level), "level": level, "ci95": pct(dr, LEVEL_SEC)}


def step(sa, sb, name, level):
    """Difference of one statistic between two cells (sa - sb): point and interval of the paired draws."""
    dr = sa[1][name] - sb[1][name]
    return {"point": float(sa[0][name] - sb[0][name]), "ci": pct(dr, level), "level": level, "ci95": pct(dr, LEVEL_SEC)}


# ---------------------------------------------------------------- main analysis
def load_full(root, tag, task):
    runs = {}
    for kind, style in (("terse", "direct"), ("cot", "cot")):
        d = os.path.join(root, "full", f"{tag}__{task}__{style}")
        runs[kind] = (d,) + load_run(d)
    return runs


def check_full(tag, task, runs, ids_doc):
    (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) = runs["terse"], runs["cot"]
    if cfg_t is None:
        return None
    base = {"k": K, "temperature": TEMPERATURE, "seed": SEED, "seed_mode": "engine", "exp1_sha256": REPO_EXP1_SHA}
    check_cfg(f"full {tag} {task} terse", cfg_t, {**base, "prompt_style": "direct", "max_tokens_used": CAP["direct"], "n_steps": POOL[task]})
    if model_leaf(cfg_t) != tag or len(rows_t) != POOL[task]:
        raise SystemExit(f"REFUSED: full {tag} {task} terse: model folder {model_leaf(cfg_t)!r} or item count {len(rows_t)} differs from section D")
    if cfg_c is None:
        return {"terse_only": True}
    ids = ids_doc["ids"]
    check_cfg(f"full {tag} {task} cot", cfg_c, {**base, "prompt_style": "cot", "max_tokens_used": CAP["cot"], "n_steps": len(ids), "n_steps_pool": POOL[task],
                                                "ids_sha256": hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()})
    if model_leaf(cfg_c) != tag or sorted(r["id"] for r in rows_c) != sorted(ids):
        raise SystemExit(f"REFUSED: full {tag} {task} cot: model folder or item ids differ from the staged ids")
    want, n_sel, n_ctl, ov = exp1.staged_ids(rows_t, task, N_CONTROL, SEED)
    if list(want) != list(ids):
        raise SystemExit(f"REFUSED: the staged ids of {task} differ from exp1.staged_ids recomputed from the terse run ({len(want)} vs {len(ids)} ids)")
    if any(len(r["samples"]) != K for r in rows_c) or any(len(r["samples"]) != K for r in rows_t):
        raise SystemExit(f"REFUSED: full {tag} {task}: every item must have {K} samples")
    return {"terse_only": False, "n_selected_v2": n_sel, "n_control": n_ctl, "overlap": ov, "n_staged": len(ids)}


def lens(rows, items=None):
    t = [int(s.get("n_tokens") or 0) for r in rows if items is None or r["id"] in items for s in r["samples"]]
    if not t:
        return {"n": 0}
    q = np.percentile(t, [25, 50, 75, 95])
    return {"n": len(t), "median": float(q[1]), "iqr": [float(q[0]), float(q[2])], "p95": float(q[3])}


def run(args):
    global REPO_EXP1_SHA
    frozen = check_frozen(args.amendment, args.amendment_sha_file)
    REPO_EXP1_SHA = frozen["exp1.py"]
    root = args.new_root
    results = {"frozen": frozen, "bootstrap": {"n_boot": args.boot, "seed": args.seed, "interval": "secondary results: percentile 2.5 / 97.5 (95%); H10a and H10b of the primary grader: percentile 1.25 / 98.75 (97.5%, Bonferroni for 2 tests); items resampled by group over the WHOLE terse pool, selection re-applied in every draw (as exp1.regress_stats); paired across tasks, graders and statistics"},
               "smoke": None, "cells": {}, "pooled": {}, "gates": {}, "hypotheses": {}, "secondary": {}, "notes": []}
    sm = smoke_section(root)
    results["smoke"] = sm
    chosen = sm["chosen_tag"]
    if chosen is None:
        results["hypotheses"] = {"decision": "NO FULL RUN: no candidate passed the smoke test; all smoke results are reported, nothing is analysed (section C, rule 9)"}
        return finish(results, args)
    nb_tag = (json.load(open(os.path.join(root, "pick.json"))) if os.path.exists(os.path.join(root, "pick.json")) else {}).get("chosen_tag")
    if nb_tag is not None and nb_tag != chosen:
        raise SystemExit("REFUSED: pick.json names another model than the smoke rule")
    new_judge = os.path.join(root, "judge", "judge_cache.json")
    have_new_judge = os.path.exists(new_judge)
    jm = judge_map(args.prev_judge_cache, new_judge)
    v1_map = None
    try:
        v1_map = exp1._trivia_info_map("v1")
    except Exception as e:                     # needs the dataset (Internet / datasets cache)
        results["notes"].append(f"v1 grader not computed: the TriviaQA dataset could not be loaded ({type(e).__name__})")
    built, health, info = {}, {}, {}
    for task in TASKS:
        idp = os.path.join(root, "stage_ids", f"{task}.json")
        runs = load_full(root, chosen, task)
        if runs["terse"][1] is None:
            results["gates"][f"{task}_terse_run_present"] = False
            continue
        ids_doc = json.load(open(idp)) if os.path.exists(idp) else None
        if ids_doc is None or runs["cot"][1] is None:
            results["gates"][f"{task}_cot_run_present"] = False
            health[f"{task}|terse"] = output_health(runs["terse"][2])
            continue
        info[task] = check_full(chosen, task, runs, ids_doc)
        _, cfg_t, rows_t = runs["terse"]
        _, cfg_c, rows_c = runs["cot"]
        health[f"{task}|terse"], health[f"{task}|cot"] = output_health(rows_t), output_health(rows_c)
        for g in graders(task):
            if g == "v2+judge" and not have_new_judge:
                results["cells"][f"{task}|{g}"] = {"status": "NOT COMPUTED (no new judge cache: new answers would count as wrong)"}
                continue
            if g == "v1" and v1_map is None:
                results["cells"][f"{task}|{g}"] = {"status": "NOT COMPUTED (dataset unavailable)"}
                continue
            built[(task, g)] = build_cell(task, g, rows_t, cfg_t, rows_c, cfg_c, jm, v1_map)
        sel_items = {i for i, s in zip(built[(task, graders(task)[0])]["ids"], built[(task, graders(task)[0])]["sel"]) if s}
        results["cells"][f"{task}|lengths"] = {"terse_all": lens(rows_t), "cot_all": lens(rows_c), "cot_selected": lens(rows_c, sel_items),
                                              "cot_truncated_share": float(np.mean([s.get("finish") == "length" for r in rows_c for s in r["samples"]])),
                                              "cot_reasoning_check_all_replies": TFA.reasoning_check(rows_c), "staging": info[task]}
    results["gates"]["health_every_full_run_ok"] = bool(health) and all(h["ok"] for h in health.values())
    results["health"] = health
    universes = {}
    for (task, g), cell in built.items():
        universes.setdefault(task, cell["g"])
    W = draw_weights(universes, args.boot, args.seed) if universes else {}
    stats = {}
    for (task, g), cell in built.items():
        point, draws = cell_stats(cell, W[task])
        stats[(task, g)] = (point, draws)
        out = {"n_selected": cell["n_selected"], "n_pool": cell["n_pool"], "n_dropped_unstaged": cell["n_dropped_unstaged"], "evaluable": cell["evaluable"],
               "shares_selected": {k: point[k] for k in ("ctrl_uw", "cot_uw", "ctrl_mc", "cot_mc", "cot_low_valid")}}
        for name in ("repaired", "broken", "reach", "unreach", "reach_unconv", "conversion", "repaired_finished_only", "broken_finished_only"):
            out[name] = {"point": point[name], "ci": pct(draws[name])}
        out["break_result1_sign"] = {"point": -point["broken"], "ci": [-x for x in pct(draws["broken"])[::-1]]}
        results["cells"][f"{task}|{g}"] = out
        results["gates"][f"G1_{task}_{g}_selected_ge_30"] = cell["evaluable"]

    def fact_parts(g):
        return [stats[(t, g)] for t in FACT if (t, g) in stats]

    def fact_ok(g):
        return all((t, g) in stats and built[(t, g)]["evaluable"] for t in FACT) and results["gates"]["health_every_full_run_ok"]

    hyp = {}
    for g, tag in (("v2", "primary"), ("v2+judge", "secondary"), ("v1", "secondary")):
        lvl = LEVEL_CONF if g == "v2" else LEVEL_SEC            # only the primary grader's H10a / H10b are confirmatory (97.5%); sensitivities are 95%
        tr_key, pq_key = (("trivia", "v1"), ("popqa", "v2")) if g == "v1" else (("trivia", g), ("popqa", g))   # v1 exists only for TriviaQA: TriviaQA(v1) with PopQA(v2)
        parts = [stats[k] for k in (tr_key, pq_key) if k in stats]
        gs_key = ("gsm8k", "strict")
        health_ok = results["gates"]["health_every_full_run_ok"]
        ok_fact = len(parts) == 2 and built[tr_key]["evaluable"] and built[pq_key]["evaluable"] and health_ok
        ok_ladder = ok_fact and gs_key in stats and built[gs_key]["evaluable"]
        if len(parts) < 2:
            hyp[g] = {"role": tag, "level": lvl, "H10a": {"decision": "NOT EVALUABLE (a fact cell is missing)"}, "H10b": {"decision": "NOT EVALUABLE (a cell is missing)"}}
            continue
        a_ = combine(parts, lambda s_: s_["broken"] - s_["repaired"], lvl)
        a_fin = combine(parts, lambda s_: s_["broken_finished_only"] - s_["repaired_finished_only"], LEVEL_SEC)
        u_v = combine(parts, lambda s_: s_["unreach"] - s_["reach_unconv"], LEVEL_SEC)
        hyp[g] = {"role": tag, "level": lvl, "evaluable_fact": ok_fact, "evaluable_ladder": ok_ladder,
                  "H10a": {"D = broken - repaired (mean of TriviaQA and PopQA)": a_, "broken_fact": combine(parts, lambda s_: s_["broken"], lvl), "repaired_fact": combine(parts, lambda s_: s_["repaired"], lvl),
                           "margin": H10A_MARGIN, "decision": decide_h10a(ok_fact, a_["point"], a_["ci"])},
                  "H10a_sensitivity_finished_only": {"D_finished_only (items with >= 6 valid CoT samples of 8; 95%)": a_fin, "decision_with_the_H10a_rule_at_95": decide_h10a(ok_fact, a_fin["point"], a_fin["ci"]),
                                                    "note": "secondary sensitivity; conversion_analysis.finished_mask"},
                  "descriptive_not_tested": {"U - V = unreachable - (reachable but not converted) (mean of TriviaQA and PopQA; 95%)": u_v, "unreachable_fact": combine(parts, lambda s_: s_["unreach"], LEVEL_SEC),
                                             "reach_unconverted_fact": combine(parts, lambda s_: s_["reach_unconv"], LEVEL_SEC)}}
        if gs_key in stats:
            st1 = step(stats[gs_key], stats[tr_key], "reach", lvl)
            st2 = step(stats[tr_key], stats[pq_key], "reach", lvl)
            hyp[g]["H10b"] = {"reach(GSM8K) - reach(TriviaQA)": st1, "reach(TriviaQA) - reach(PopQA)": st2,
                              "reach_points": {"GSM8K": stats[gs_key][0]["reach"], "TriviaQA": stats[tr_key][0]["reach"], "PopQA": stats[pq_key][0]["reach"]},
                              "decision": decide_h10b(ok_ladder, st1["point"], st1["ci"], st2["point"], st2["ci"])}
        else:
            hyp[g]["H10b"] = {"decision": "NOT EVALUABLE (the GSM8K cell is missing)"}
    results["hypotheses"] = {"confirmatory_primary_grader_v2": hyp.get("v2"), "sensitivity_v2+judge": hyp.get("v2+judge"), "sensitivity_v1_trivia": hyp.get("v1")}
    # secondary S1 (ordering) and S2 (conversion gaps, amendment 7 labels); registered as secondary, no confirmatory status
    sec = {}
    for g in ("v2", "v2+judge"):
        if ("gsm8k", "strict") in stats and len(fact_parts(g)) == 2:
            gs, fp = stats[("gsm8k", "strict")], fact_parts(g)
            ev = built[("gsm8k", "strict")]["evaluable"] and fact_ok(g)
            dr = gs[1]["repaired"] - np.mean([p[1]["repaired"] for p in fp], axis=0)
            pt = gs[0]["repaired"] - float(np.mean([p[0]["repaired"] for p in fp]))
            s1 = {"point": pt, "ci": pct(dr)}
            gc = gs[1]["conversion"] - fp[0][1]["conversion"]
            gp = fp[0][1]["conversion"] - fp[1][1]["conversion"]
            gcp, gpp = gs[0]["conversion"] - fp[0][0]["conversion"], fp[0][0]["conversion"] - fp[1][0]["conversion"]
            sec[g] = {"S1_repaired_gsm8k_minus_fact": {**s1, "label": ("ordering as in Result 1 (computing repairs more than facts)" if ev and s1["ci"][0] > 0 else "not shown" if ev else "NOT EVALUABLE")},
                      "S2_G_conv_gsm8k_minus_trivia": {"point": gcp, "ci": pct(gc), "label": label_gap(gcp, pct(gc), ev)},
                      "S2_G_tp_trivia_minus_popqa": {"point": gpp, "ci": pct(gp), "label": label_gap(gpp, pct(gp), ev)}}
    results["secondary"] = sec
    return finish(results, args)


def pp(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.1f}"


def pci(c):
    return f"{pp(c['point'])} [{pp(c['ci'][0])}, {pp(c['ci'][1])}]"


def finish(results, args):
    out = args.out
    md = out[:-5] + ".md" if out.endswith(".json") else out + ".md"
    if os.path.exists(out) or os.path.exists(md):
        raise SystemExit(f"REFUSED: {out} or {md} exists; results are written to NEW files only")
    json.dump(results, open(out, "w", encoding="utf-8"), indent=1, default=float)
    L = ["# Amendment 10 results (generated by scripts/amend10_analysis.py)", "",
         f"amendment sha256 {results['frozen']['amendment_sha256']}; script sha256 {results['frozen']['scripts/amend10_analysis.py']}; {args.boot} draws, seed {args.seed}", "",
         "## Smoke test (Amendment 4 rules on 3 tasks + health + speed rule)", "", "| candidate | ran | validity | reasoning | health | projected full-run hours | too slow | PASS | reasons |", "|---|---|---|---|---|---|---|---|---|"]
    for tag, r in results["smoke"]["candidates"].items():
        ph = (r.get("speed") or {}).get("projected_hours")
        L.append(f"| {tag} | {r.get('ran')} | {r.get('validity_pass')} | {r.get('reasoning_pass')} | {r.get('health_pass')} | {'-' if ph is None else f'{ph:.2f}'} | {r.get('too_slow')} | {r.get('pass')} | {'; '.join(r.get('fail_reasons') or [])} |")
    L += ["", f"chosen model: {results['smoke']['chosen_tag']}", ""]
    if results["cells"]:
        L += ["## Cells (pp; selected items; 95% intervals)", "", "| task | grader | n sel | repaired | broken (Result 1 sign) | reach | conversion | evaluable |", "|---|---|---|---|---|---|---|---|"]
        for k, c in results["cells"].items():
            if "status" in c or "lengths" in k:
                continue
            t, g = k.split("|")
            L.append(f"| {t} | {g} | {c['n_selected']} | {pci(c['repaired'])} | {pci(c['break_result1_sign'])} | {pci(c['reach'])} | {pci(c['conversion'])} | {c['evaluable']} |")
    L += ["", "## Gates and health", "", "```", json.dumps({"gates": results["gates"], "health": results.get("health")}, indent=1), "```", "", "## Hypotheses", "", "```", json.dumps(results["hypotheses"], indent=1, default=float), "```"]
    if results["secondary"]:
        L += ["", "## Secondary (registered, not confirmatory)", "", "```", json.dumps(results["secondary"], indent=1, default=float), "```"]
    if results["notes"]:
        L += ["", "## Notes", ""] + [f"* {n}" for n in results["notes"]]
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", out, "and", md)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-root", required=True, help="folder with the unzipped runs_AMEND10 (pick.json, smoke/, full/, stage_ids/, judge/)")
    ap.add_argument("--prev-judge-cache", default=os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"))
    ap.add_argument("--amendment", default=os.path.join(PROJ, "prereg", "AMENDMENT_10_third_family.md"))
    ap.add_argument("--amendment-sha-file", default=os.path.join(PROJ, "prereg", "AMENDMENT_10_third_family.sha256.txt"))
    ap.add_argument("--out", required=True, help="NEW results .json (a .md is written next to it)")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--seed", type=int, default=BSEED)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
