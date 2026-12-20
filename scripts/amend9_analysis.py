"""Amendment 9 (compute control: PAD and MORE-TERSE) - analysis script. Implements sections B-G and K of prereg/AMENDMENT_9_compute_control.md.
CPU only. Read-only on the stored runs and on the new runs; writes ONLY the new files named by --out (refuses to overwrite) / --make-manual-sample.
It imports the repository exp1.py read-only (grading, fates, selection: the same functions as Result 1).

Usage
  py -3.14 scripts/amend9_analysis.py --new-root <unzipped runs_AMEND9> --out <new results .json>  [--manual-labels <labels csv>]
  py -3.14 scripts/amend9_analysis.py --new-root <unzipped runs_AMEND9> --make-manual-sample <new dir>      (writes the BLIND sheet and the KEY of the 20 PAD outputs to check by hand)

Refuses to run if: the amendment's sha256 differs from the one recorded in prereg/AMENDMENT_9_compute_control.sha256.txt; this script's sha256 differs from the one recorded there;
the selection recomputed from the stored terse samples 1-8 differs from the id files; a new run differs from the settings of section A (k, temperature, seeds, sample_seed, token cap,
prompt style, exp1_sha256 of the derived exp1.py, items); there are two runs for one (model, task, arm); an id is missing from a run."""
import argparse, csv, glob, hashlib, json, math, os, random, re, sys
from collections import Counter
import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)
import exp1  # noqa: E402  (repository exp1.py, read-only)

DERIVED_EXP1_SHA = "256535a29da56dc407dedb85817f431fa7c53bc5fdfa5a4947c772806cf61683"
MODELS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
PRIMARY = "Qwen2.5-7B-Instruct"
TASKS = ("code", "gsm8k", "trivia", "popqa")              # order of the bootstrap draws
COMPUTING = ("code", "gsm8k")
FACT = ("trivia", "popqa")
FATES = exp1.FATES
UW, MW, MC, LOW = (FATES.index(f) for f in ("still_uw", "mixed_wrong", "maj_correct", "low_valid"))
BOOT, SEED = 10000, 0
SAMPLE_SEED, TEMPERATURE, K_PAD, K_MT, MINV_PAD, MINV_MT = 9, 0.7, 8, 32, 6, 24
CAP = {"pad": 1024}
# thresholds of the amendment (sections D, E)
MIN_SELECTED, MIN_VALID_RATE, MAX_TRUNC, MIN_LEN_RATIO, MAX_WORKING_OF_20 = 30, 0.90, 0.05, 0.50, 3
H9B_MAX_R_MT, H9B_MIN_D_MT = 0.30, 0.40
LABEL_A = "CoT repair is not explained by extra output tokens"
LABEL_B = "padding repairs more than CoT"
LABEL_C = "no difference shown"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sel_style(model, task):
    return "default" if (model.startswith("Qwen") and task == "popqa") else "direct"        # amendment 9, section A


def graders(task):
    return ("v2", "v2+judge") if task in FACT else ("strict",)


# ------------------------------------------------------------------ checks of the frozen files
def check_frozen(amend_md, amend_sha_file):
    problems = []
    recorded = {}
    if not os.path.exists(amend_sha_file) or not os.path.exists(amend_md):
        raise SystemExit(f"REFUSED: {amend_md} or {amend_sha_file} not found")
    for line in open(amend_sha_file, encoding="utf-8"):
        if ":" in line:
            k, v = line.split(":", 1)
            recorded[k.strip()] = v.strip()
    a = sha256_file(amend_md)
    if recorded.get("sha256") != a:
        problems.append(f"amendment sha256 {a} != recorded {recorded.get('sha256')}")
    me = sha256_file(os.path.abspath(__file__))
    rec_me = recorded.get("scripts/amend9_analysis.py", "").split()[0] if recorded.get("scripts/amend9_analysis.py") else ""
    if rec_me != me:
        problems.append(f"this script's sha256 {me} != recorded {rec_me or '(none)'}")
    if problems:
        raise SystemExit("REFUSED:\n  " + "\n  ".join(problems))
    return {"amendment_sha256": a, "script_sha256": me}


# ------------------------------------------------------------------ loading
def stored_runs(roots):
    runs = {}
    for root, d, cfg, rows in exp1._discover_runs(roots):
        key = (cfg["model"].split("/")[-1], cfg["task"], cfg.get("prompt_style") or "default")
        if key not in runs and cfg.get("k", 16) >= 16:                 # first root wins, as Result 1 (exp1.cmd_regress)
            runs[key] = (d, cfg, rows)
    return runs


def new_runs(root):
    runs = {}
    for _r, d, cfg, rows in exp1._discover_runs([root]):
        model = cfg["model"].split("/")[-1]
        arm = "pad" if cfg.get("prompt_style") == "pad" else "more_terse"
        key = (model, cfg["task"], arm)
        if key in runs:
            raise SystemExit(f"REFUSED: two new runs for {key}: {runs[key][0]} and {d}")
        runs[key] = (d, cfg, rows)
    return runs


def judge_map(*paths):
    jm = {}
    for p in paths:
        if p and os.path.exists(p):
            for q, dd in json.load(open(p, encoding="utf-8"))["verdicts"].items():
                jm.setdefault(q, set()).update(a for a, v in dd.items() if v == "correct")
    return jm


def keys_for(cfg, rows, task, jm):
    am = exp1._maybe_alias_map([("", "", cfg, rows)])
    return exp1._keys_for(rows, task, False, am, judge=jm)


def check_new_cfg(model, task, arm, cfg, rows, ids, stored_terse_cfg):
    want_style = "pad" if arm == "pad" else sel_style(model, task)
    k = K_PAD if arm == "pad" else K_MT
    mt = CAP["pad"] if arm == "pad" else stored_terse_cfg.get("max_tokens_used")
    bad = []
    chk = {"k": k, "temperature": TEMPERATURE, "seed": 0, "sample_seed": SAMPLE_SEED, "seed_mode": "engine", "exp1_sha256": DERIVED_EXP1_SHA,
           "max_tokens_used": mt, "n_steps": len(ids), "n_steps_pool": stored_terse_cfg.get("n_steps")}
    for kk, vv in chk.items():
        if cfg.get(kk) != vv:
            bad.append(f"{kk}: run has {cfg.get(kk)!r}, amendment requires {vv!r}")
    if (cfg.get("prompt_style") or "default") != want_style:
        bad.append(f"prompt_style: run has {cfg.get('prompt_style')!r}, amendment requires {want_style!r}")
    got = [r["id"] for r in rows]
    if set(got) != set(ids) or len(got) != len(ids):
        bad.append(f"items: {len(set(ids) - set(got))} ids missing, {len(set(got) - set(ids))} extra")
    if any(len(r["samples"]) != k for r in rows):
        bad.append(f"every item must have {k} samples")
    if bad:
        raise SystemExit(f"REFUSED: new run {model} {task} {arm} differs from section A:\n  " + "\n  ".join(bad))


# ------------------------------------------------------------------ bootstrap
def draw_weights(groups_by_task, n_boot, seed):
    """{task: (n_boot, n_items) float32 weights}. One rng per model (default_rng(seed)); for every draw one rng.integers(0, ng, ng) per task in the order of TASKS."""
    rng = np.random.default_rng(seed)
    ng = {t: int(g.max()) + 1 for t, g in groups_by_task.items()}
    W = {t: np.empty((n_boot, len(g)), dtype=np.float32) for t, g in groups_by_task.items()}
    for b in range(n_boot):
        for t in TASKS:
            if t in groups_by_task:
                W[t][b] = np.bincount(rng.integers(0, ng[t], size=ng[t]), minlength=ng[t])[groups_by_task[t]]
    return W


def pct(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    return [float("nan")] * 2 if len(v) == 0 else [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def wshare(W, mask, ind):
    """per-draw weighted share of `ind` among `mask` (NaN when the weighted mask is empty)."""
    mask = np.asarray(mask, dtype=np.float64)
    den = (W @ mask.astype(np.float32)).astype(np.float64)
    num = (W @ (mask * np.asarray(ind, dtype=np.float64)).astype(np.float32)).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r[den == 0] = np.nan
    return r


def pshare(mask, ind):
    mask = np.asarray(mask, dtype=float)
    return float((mask * np.asarray(ind, dtype=float)).sum() / mask.sum()) if mask.sum() > 0 else float("nan")


# ------------------------------------------------------------------ per cell
def question_key(task, row):
    if task == "code":
        return (row.get("meta") or {}).get("line", "")
    m = re.search(r"(?:Problem|Question): (.*?)(?:\n\n|$)", row["user"], re.S)
    return m.group(1) if m else ""


def squash(s):
    return " ".join(str(s).split())


def lens(samples_by_item, items):
    t = [int(s.get("n_tokens") or 0) for i in items for s in samples_by_item[i]]
    if not t:
        return {"n": 0}
    q = np.percentile(t, [25, 50, 75, 95])
    return {"n": len(t), "median": float(q[1]), "iqr": [float(q[0]), float(q[2])], "p95": float(q[3])}


def build_cell(model, task, grader, ids_doc, st_terse, st_cot, n_pad, n_mt, jm_all):
    """All arrays over the UNIVERSE = the v2 / strict selected ids (id file); mask = the grader's selection (v2+judge: subset)."""
    universe = ids_doc["ids"]
    jm = jm_all if grader == "v2+judge" else None
    (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) = st_terse, st_cot
    rt, rc = {r["id"]: r for r in rows_t}, {r["id"]: r for r in rows_c}
    kt, kc = keys_for(cfg_t, rows_t, task, jm), keys_for(cfg_c, rows_c, task, jm)
    truth = {r["id"]: r["truth"] for r in rows_t}
    sel_now = [r["id"] for r in rows_t if r["id"] in rc and exp1._selected(kt[r["id"]][:8], truth[r["id"]])]
    want = ids_doc["ids_v2_judge_subset"] if grader == "v2+judge" else ids_doc["ids"]
    if sel_now != list(want):
        raise SystemExit(f"REFUSED: the selection recomputed from the stored terse samples 1-8 ({model} {task} {grader}: {len(sel_now)} items) differs from the id file ({len(want)} items)")
    mask = np.array([i in set(want) for i in universe])
    cell = {"model": model, "task": task, "grader": grader, "n_universe": len(universe), "n_selected": int(mask.sum())}
    arrays = {"ctrl": np.array([FATES.index(exp1._fate(kt[i][8:16], truth[i])) for i in universe]),
              "cot": np.array([FATES.index(exp1._fate(kc[i][8:16], truth[i])) for i in universe])}
    groups = np.unique([rt[i]["group"] for i in universe], return_inverse=True)[1] if task not in FACT else np.arange(len(universe))
    if n_pad is not None:
        cfg_p, rows_p = n_pad[1], n_pad[2]
        rp = {r["id"]: r for r in rows_p}
        kp = keys_for(cfg_p, rows_p, task, jm)
        arrays["pad"] = np.array([FATES.index(exp1._fate(kp[i], truth[i], MINV_PAD)) for i in universe])
        sel_items = [i for i, m in zip(universe, mask) if m]
        samp_p = [(i, s, k) for i in sel_items for s, k in zip(rp[i]["samples"], kp[i])]
        cell["pad_valid_rate"] = float(np.mean([k is not None for _, _, k in samp_p])) if samp_p else float("nan")
        cell["pad_truncation_rate"] = float(np.mean([s.get("finish") == "length" for _, s, _ in samp_p])) if samp_p else float("nan")
        cell["pad_length"] = lens({i: rp[i]["samples"] for i in sel_items}, sel_items)
        cell["cot_length"] = lens({i: rc[i]["samples"][8:16] for i in sel_items}, sel_items)
        a, b = cell["pad_length"].get("median"), cell["cot_length"].get("median")
        cell["pad_over_cot_median"] = (a / b) if (a is not None and b) else float("nan")
        comp = Counter()
        for i in sel_items:
            q = squash(question_key(task, rp[i]))
            for s in rp[i]["samples"]:
                n = squash(s["text"]).count(q) if q else 0
                comp["ge3" if n >= 3 else "1-2" if n >= 1 else "0"] += 1
        tot = max(1, sum(comp.values()))
        cell["pad_copy_compliance"] = {k: comp[k] / tot for k in ("ge3", "1-2", "0")}
    if n_mt is not None:
        cfg_m, rows_m = n_mt[1], n_mt[2]
        rm = {r["id"]: r for r in rows_m}
        km = keys_for(cfg_m, rows_m, task, jm)
        arrays["mt32"] = np.array([FATES.index(exp1._fate(km[i], truth[i], MINV_MT)) for i in universe])
        arrays["mt8"] = np.array([FATES.index(exp1._fate(km[i][:8], truth[i], MINV_PAD)) for i in universe])
        sel_items = [i for i, m in zip(universe, mask) if m]
        cell["mt_valid_rate"] = float(np.mean([k is not None for i in sel_items for k in km[i]])) if sel_items else float("nan")
        cell["mt_length"] = lens({i: rm[i]["samples"] for i in sel_items}, sel_items)
    return cell, mask, arrays, groups


def cell_stats(cell, mask, arrays, W):
    """Point estimates and per-draw values for shares, repair, break and the differences; `draws` holds the arrays used for the computing aggregates."""
    ind = {a: {f: (arrays[a] == k) for k, f in enumerate(FATES)} for a in arrays}
    out, draws = {"shares": {}}, {}
    for a in arrays:
        out["shares"][a] = {f: pshare(mask, ind[a][f]) for f in FATES}
    d_ctrl = {f: wshare(W, mask, ind["ctrl"][f]) for f in ("maj_correct", "still_uw", "low_valid")}
    d_arm = {a: {f: wshare(W, mask, ind[a][f]) for f in ("maj_correct", "still_uw")} for a in arrays if a != "ctrl"}
    for a in d_arm:
        for name, f in (("repair", "maj_correct"), ("break", "still_uw")):
            pt = out["shares"][a][f] - out["shares"]["ctrl"][f]
            dr = d_arm[a][f] - d_ctrl[f]
            out[f"{name}_{a}"] = {"point": pt, "ci": pct(dr)}
            draws[f"{name}_{a}"] = dr
        # finished-only sensitivity: items where neither arm is low_valid
        fin = mask & (arrays["ctrl"] != LOW) & (arrays[a] != LOW)
        if fin.sum() > 0:
            dr = wshare(W, fin, ind[a]["maj_correct"]) - wshare(W, fin, ind["ctrl"]["maj_correct"])
            out[f"repair_finished_only_{a}"] = {"n": int(fin.sum()), "point": pshare(fin, ind[a]["maj_correct"]) - pshare(fin, ind["ctrl"]["maj_correct"]), "ci": pct(dr)}
    for a, nm in (("pad", "d_pad"), ("mt32", "d_mt"), ("mt8", "d_mt8")):
        if a in d_arm and "cot" in d_arm:
            pt = out["shares"]["cot"]["maj_correct"] - out["shares"][a]["maj_correct"]
            dr = d_arm["cot"]["maj_correct"] - d_arm[a]["maj_correct"]
            out[nm] = {"point": pt, "ci": pct(dr)}
            draws[nm] = dr
    # exploratory: reachability not computed here (needs stored samples); see section G (not frozen)
    return out, draws


def combine(parts, name):
    """Computing = mean over the computing tasks (code, gsm8k): point and per-draw mean."""
    if any(name not in p[1] or p[0].get(name) is None for p in parts):
        return None
    pt = float(np.mean([p[0][name]["point"] for p in parts]))
    dr = np.mean([p[1][name] for p in parts], axis=0)
    return {"point": pt, "ci": pct(dr)}


# ------------------------------------------------------------------ manual check
def manual_sample(new, ids_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pb, pk = os.path.join(out_dir, "pad_manual_check_BLIND.csv"), os.path.join(out_dir, "pad_manual_check_KEY.csv")
    if os.path.exists(pb) or os.path.exists(pk):
        raise SystemExit("REFUSED: manual-check files already exist")
    rnd = random.Random(0)
    pick = []
    for task in TASKS:
        if (PRIMARY, task, "pad") not in new:
            raise SystemExit(f"REFUSED: no Qwen2.5 PAD run for {task}")
        _d, cfg, rows = new[(PRIMARY, task, "pad")]
        ids = set(json.load(open(os.path.join(ids_dir, f"{PRIMARY}__{task}.json")))["ids"])
        keys = exp1._keys_for(rows, task, False, exp1._maybe_alias_map([("", "", cfg, rows)]), judge=None)
        pool = sorted((r["id"], j) for r in rows if r["id"] in ids for j, k in enumerate(keys[r["id"]]) if k is not None)
        pick += [(task,) + x for x in rnd.sample(pool, 5)]
    rnd.shuffle(pick)
    by = {t: {r["id"]: r for r in new[(PRIMARY, t, "pad")][2]} for t in TASKS}
    with open(pb, "w", newline="", encoding="utf-8-sig") as fb, open(pk, "w", newline="", encoding="utf-8-sig") as fk:
        wb, wk = csv.writer(fb), csv.writer(fk)
        wb.writerow(["row", "question_prompt", "pad_output", "shows_working"])
        wk.writerow(["row", "task", "item_id", "sample_index"])
        for n, (task, iid, j) in enumerate(pick, 1):
            r = by[task][iid]
            wb.writerow([n, r["user"], r["samples"][j]["text"], ""])
            wk.writerow([n, task, iid, j])
    print("wrote", pb, "and", pk, "(label the BLIND sheet by hand first; do not open the KEY before)")


def read_manual(path):
    if not path:
        return {"status": "PENDING", "n": 0, "n_working": None}
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    vals = [(r.get("shows_working") or "").strip().lower() for r in rows]
    if len(rows) != 20 or any(v not in ("yes", "no") for v in vals):
        raise SystemExit("REFUSED: the manual-check file needs exactly 20 rows with shows_working = yes / no")
    return {"status": "DONE", "n": 20, "n_working": sum(v == "yes" for v in vals)}


# ------------------------------------------------------------------ main
def run(args):
    frozen = check_frozen(args.amendment, args.amendment_sha_file)
    stored = stored_runs(args.stored_roots)
    new = new_runs(args.new_root)
    if args.make_manual_sample:
        return manual_sample(new, args.ids, args.make_manual_sample)
    if not args.out:
        raise SystemExit("REFUSED: --out is required")
    if os.path.exists(args.out):
        raise SystemExit(f"REFUSED: {args.out} exists; results are written to a NEW file only")
    new_judge = os.path.join(args.new_root, "judge", "judge_cache.json")
    jm_all = judge_map(args.prev_judge_cache, new_judge)
    have_new_judge = os.path.exists(new_judge)
    results = {"frozen": frozen, "bootstrap": {"n_boot": args.boot, "seed": args.seed, "interval": "percentile 2.5 / 97.5; items resampled by group within the selected items; paired across arms"},
               "cells": {}, "computing": {}, "gates": {}, "hypotheses": {}, "notes": []}
    per_model = {}
    for model in MODELS:
        built = {}
        for task in TASKS:
            idp = os.path.join(args.ids, f"{model}__{task}.json")
            if not os.path.exists(idp) or (model, task, "pad") not in new and (model, task, "more_terse") not in new:
                continue
            ids_doc = json.load(open(idp))
            st_terse, st_cot = stored.get((model, task, sel_style(model, task))), stored.get((model, task, "cot"))
            if st_terse is None or st_cot is None:
                raise SystemExit(f"REFUSED: stored runs for {model} {task} not found under --stored-roots")
            n_pad, n_mt = new.get((model, task, "pad")), new.get((model, task, "more_terse"))
            for arm, nr in (("pad", n_pad), ("more_terse", n_mt)):
                if nr is not None:
                    check_new_cfg(model, task, arm, nr[1], nr[2], ids_doc["ids"], st_terse[1])
            for g in graders(task):
                if g == "v2+judge" and not have_new_judge:
                    results["cells"][f"{model}|{task}|v2+judge"] = {"status": "NOT COMPUTED (no new judge cache: new answers would count as wrong)"}
                    continue
                built[(task, g)] = build_cell(model, task, g, ids_doc, st_terse, st_cot, n_pad, n_mt, jm_all)
        if not built:
            continue
        universes = {}
        for (task, g), (cell, mask, arrays, groups) in built.items():
            universes.setdefault(task, groups)
        W = draw_weights(universes, args.boot, args.seed)
        parts = {}
        for (task, g), (cell, mask, arrays, groups) in built.items():
            st, dr = cell_stats(cell, mask, arrays, W[task])
            cell.update(st)
            results["cells"][f"{model}|{task}|{g}"] = cell
            parts[(task, g)] = (st, dr)
        per_model[model] = (built, parts)
        comp = [parts[(t, "strict")] for t in COMPUTING if (t, "strict") in parts]
        if len(comp) == len(COMPUTING):
            results["computing"][model] = {n: combine(comp, n) for n in ("repair_cot", "repair_pad", "repair_mt32", "repair_mt8", "break_cot", "break_pad", "break_mt32", "d_pad", "d_mt", "d_mt8")}
    # ---- gates and hypotheses (primary model only)
    man = read_manual(args.manual_labels)
    results["manual_check"] = man
    if PRIMARY in per_model and all((t, "strict") in per_model[PRIMARY][0] for t in COMPUTING):
        cells = {t: per_model[PRIMARY][0][(t, "strict")][0] for t in COMPUTING}
        B = lambda f: {t: bool(f(cells[t])) for t in COMPUTING}
        nan = float("nan")
        gate = {"G1_selected_items_ge_30": B(lambda c: c["n_selected"] >= MIN_SELECTED),
                "G2_pad_valid_ge_90pct": B(lambda c: c.get("pad_valid_rate", nan) >= MIN_VALID_RATE),
                "G2_pad_truncation_le_5pct": B(lambda c: c.get("pad_truncation_rate", nan) <= MAX_TRUNC),
                "G3_more_terse_valid_ge_90pct": B(lambda c: c.get("mt_valid_rate", nan) >= MIN_VALID_RATE),
                "G4_length_pad_median_ge_50pct_of_cot_median": B(lambda c: c.get("pad_over_cot_median", nan) >= MIN_LEN_RATIO),
                "G5_manual_check_fewer_than_4_of_20_show_working": (None if man["status"] == "PENDING" else bool(man["n_working"] <= MAX_WORKING_OF_20))}
        results["gates"] = gate
        lens_rec = {t: {"pad_median_tokens": cells[t].get("pad_length", {}).get("median"), "cot_median_tokens": cells[t].get("cot_length", {}).get("median"),
                        "ratio": cells[t].get("pad_over_cot_median")} for t in COMPUTING}
        results["length_record"] = lens_rec
        comp = results["computing"].get(PRIMARY, {})
        # H9a
        fails_a = [k for k in ("G1_selected_items_ge_30", "G2_pad_valid_ge_90pct", "G2_pad_truncation_le_5pct", "G4_length_pad_median_ge_50pct_of_cot_median")
                   if not all(gate[k].values())]
        if "d_pad" not in comp or comp["d_pad"] is None:
            ha = {"decision": "NOT EVALUABLE", "reason": "no PAD results"}
        elif fails_a or gate["G5_manual_check_fewer_than_4_of_20_show_working"] is False:
            reason = list(fails_a) + (["G5_manual_check_fewer_than_4_of_20_show_working"] if gate["G5_manual_check_fewer_than_4_of_20_show_working"] is False else [])
            ha = {"decision": "NOT EVALUABLE" + (" as a length control" if "G4_length_pad_median_ge_50pct_of_cot_median" in reason else ""), "failed_gates": reason}
        elif gate["G5_manual_check_fewer_than_4_of_20_show_working"] is None:
            ha = {"decision": "PENDING (manual check not done)", "d_pad": comp["d_pad"]}
        else:
            lo, hi = comp["d_pad"]["ci"]
            lab = LABEL_A if lo > 0 else LABEL_B if hi < 0 else LABEL_C
            ha = {"decision": lab, "d_pad": comp["d_pad"]}
        results["hypotheses"]["H9a"] = ha
        # H9b
        fails_b = [k for k in ("G1_selected_items_ge_30", "G3_more_terse_valid_ge_90pct") if not all(gate[k].values())]
        if comp.get("repair_mt32") is None or comp.get("d_mt") is None:
            hb = {"decision": "NOT EVALUABLE", "reason": "no MORE-TERSE results"}
        elif fails_b:
            hb = {"decision": "NOT EVALUABLE", "failed_gates": fails_b}
        else:
            c1 = comp["repair_mt32"]["ci"][1] <= H9B_MAX_R_MT
            c2 = comp["d_mt"]["ci"][0] > H9B_MIN_D_MT
            hb = {"decision": "SUPPORTED" if (c1 and c2) else "NOT SUPPORTED", "i_upper_bound_of_R_mt_le_30pp": bool(c1), "ii_lower_bound_of_d_mt_gt_40pp": bool(c2),
                  "R_mt": comp["repair_mt32"], "d_mt": comp["d_mt"]}
        results["hypotheses"]["H9b"] = hb
    else:
        results["notes"].append("Qwen2.5 code and gsm8k results incomplete: no gates, no H9a / H9b decision")
    json.dump(results, open(args.out, "x"), indent=1, default=float)
    md = args.out.rsplit(".", 1)[0] + ".md"
    with open(md, "x", encoding="utf-8") as fh:
        fh.write("# Amendment 9 results (generated by scripts/amend9_analysis.py)\n\n")
        fh.write(f"amendment sha256 {frozen['amendment_sha256']}; script sha256 {frozen['script_sha256']}; {args.boot} draws, seed {args.seed}\n\n")
        fh.write("| model | task | grader | n sel | arm | still-UW | maj-correct | repair [95% CI] | break [95% CI] |\n|---|---|---|---|---|---|---|---|---|\n")
        for k, c in results["cells"].items():
            if "shares" not in c:
                continue
            for a in c["shares"]:
                rp, bk = c.get(f"repair_{a}"), c.get(f"break_{a}")
                f = lambda x: f"{100 * x['point']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]" if x else "-"
                fh.write(f"| {c['model'][:5]} | {c['task']} | {c['grader']} | {c['n_selected']} | {a} | {100 * c['shares'][a]['still_uw']:.1f} | {100 * c['shares'][a]['maj_correct']:.1f} | {f(rp)} | {f(bk)} |\n")
        fh.write("\n## Computing (mean of code and gsm8k), pp\n\n")
        for m, d in results["computing"].items():
            for n, x in d.items():
                if x:
                    fh.write(f"- {m} {n}: {100 * x['point']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]\n")
        fh.write("\n## Lengths (tokens, median) and gates\n\n" + json.dumps({"length_record": results.get("length_record"), "gates": results.get("gates"), "manual_check": man}, indent=1) + "\n")
        fh.write("\n## Hypotheses\n\n" + json.dumps(results["hypotheses"], indent=1, default=float) + "\n")
    print("wrote", args.out, "and", md)
    print(json.dumps({"hypotheses": results["hypotheses"], "gates": results.get("gates"), "length_record": results.get("length_record")}, indent=1, default=float))
    return results


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    roots = [os.path.join(PROJ, r) for r in open(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")).read().split()] if os.path.exists(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")) else []
    ap.add_argument("--new-root", required=True, help="folder with the unzipped runs_AMEND9 (pad/, more_terse/, judge/)")
    ap.add_argument("--stored-roots", nargs="+", default=roots, help="roots of the stored Result 1 runs (default: runs_combined/phase2/roots.txt)")
    ap.add_argument("--ids", default=os.path.join(PROJ, "kaggle_upload", "blindspot-amend9", "ids"))
    ap.add_argument("--prev-judge-cache", default=os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"))
    ap.add_argument("--amendment", default=os.path.join(PROJ, "prereg", "AMENDMENT_9_compute_control.md"))
    ap.add_argument("--amendment-sha-file", default=os.path.join(PROJ, "prereg", "AMENDMENT_9_compute_control.sha256.txt"))
    ap.add_argument("--out", default="", help="NEW results .json (a .md is written next to it)")
    ap.add_argument("--manual-labels", default="", help="the hand-labelled BLIND sheet (20 rows, shows_working yes/no)")
    ap.add_argument("--make-manual-sample", default="", help="write the BLIND sheet and KEY of the 20 PAD outputs to this NEW folder and stop")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
