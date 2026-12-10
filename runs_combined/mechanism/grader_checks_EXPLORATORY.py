"""EXPLORATORY grader checks (description only; changes no frozen file, label or result). Zero GPU; reads stored runs and judge caches only.

  1. Grader map: which grader produced each headline number, and the same number under v1 ('strict' alias match) and v2 where available.
     Re-uses the frozen code (conversion_analysis, qwen3_think_vs_cot_analysis) read-only; every recomputed main-grader number is checked against its source file.
  2. Abstention accepts: judge-accepted (item, answer) pairs whose answer is an abstention / non-answer; samples affected per run; items whose selection or
     repaired outcome changes when those accepts are dropped (headline cells: ladder, prompt test, 2Wiki, Qwen3).
  3. Correction size of the trivia audit (amendment 8): why the corrected d_trivia moves only part of the way to the v2-only value.
Writes GRADER_CHECKS_EXPLORATORY.md / .json next to this script.
usage: python grader_checks_EXPLORATORY.py [--boot 2000]"""
import argparse, collections, csv, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, PROJ)
import exp1  # noqa: E402
import conversion_analysis as CA  # noqa: E402  (frozen, imported unchanged)
import qwen3_think_vs_cot_analysis as QA  # noqa: E402  (frozen, imported unchanged)
import qwen3_trivia_audit as TA  # noqa: E402  (unchanged)

J = lambda *p: os.path.join(PROJ, *p)
CACHE = {"main": J("run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"),
         "prompt": J("run-pilot-results", "unzipped_PROMPT", "runs_PROMPT", "judge", "judge_cache.json"),
         "mixed": J("run-pilot-results", "unzipped_MIXED", "runs_MIXED", "judge", "judge_cache.json"),
         "qwen3": J("runs_combined", "qwen3_full", "A", "runs_QWEN3_FULL_A", "judge", "judge_cache.json")}
P2_ROOTS = [J(r) for r in open(J("runs_combined", "phase2", "roots.txt")).read().split()]
PROMPT_ROOT = J("run-pilot-results", "unzipped_PROMPT", "runs_PROMPT")
MIXED_ROOT = J("run-pilot-results", "unzipped_MIXED", "runs_MIXED")
Q3_ROOTS = TA._abs(TA.ROOTS_DEFAULT)
KNOW = ("trivia", "popqa")
MC, UW = CA.MC, CA.UW

# ------------------------------------------------------------------ abstention classifier (on the normalised answer)
ABST = re.compile(r"^(?:unknown|none|n a|na|null|nil|nothing|no answer|not sure|unsure|unclear|uncertain|not known|not applicable|not specified|not available|"
                  r"not found|not provided|not given|not mentioned|not listed|not stated|no data|no information|no record|insufficient information|not enough information|"
                  r"i dont know|i do not know|dont know|do not know|i m not sure|im not sure|i am not sure|i cannot (?:answer|determine|say|tell)|cannot (?:be )?determined?|"
                  r"can t (?:be )?determined?|unable to (?:determine|answer|find|say|identify)|answer not found|information not available|data not available|"
                  r"no definitive answer|varies|it varies|it depends|depends)$")
PREMISE = re.compile(r"^(?:there (?:is|are|was|were) no\b|no (?:such|known|record|information|data)\b|(?:this|that|the) (?:person|film|country|place|entity) (?:does not|doesn t) exist)")
ZEROISH = {"0", "zero", "none", "nothing", "no one", "nobody", "nil", "no"}


def classify(ans, question):
    a = (ans or "").strip()
    if not a:
        return "empty"
    if ABST.match(a):
        return "abstention phrase"
    if PREMISE.match(a):
        return "denies the premise"
    qt, at = set(exp1.normalize_answer(question).split()), a.split()
    if len(at) >= 4 and set(at) <= qt and len(set(at)) >= 0.6 * len(qt):
        return "restates the question"
    return None


# ------------------------------------------------------------------ helpers
def verdicts(path):
    return json.load(open(path, encoding="utf-8"))["verdicts"]


def jmap(paths, drop=frozenset()):
    jm = {}
    for p in paths:
        for q, d in verdicts(CACHE[p]).items():
            jm.setdefault(q, set()).update(a for a, v in d.items() if v == "correct" and (q, a) not in drop)
    return jm


def pct(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.1f}"


def ci_s(c):
    return f"[{c[0]:+.1f}, {c[1]:+.1f}]"


def boot_cell(cell, stat, boot, seed=1):
    rng = np.random.default_rng(seed)
    return CA.ci_pp([stat(cell, CA.boot_weights(cell, rng)) for _ in range(boot)])


def keys_of(rows, task, cfg, jm=None, rule=None, v1map=None):
    if rule == "v1" and task == "trivia":
        return exp1._keys_for(rows, task, False, v1map, rule="v1")
    return exp1._keys_for(rows, task, False, exp1._maybe_alias_map([("", "", cfg, rows)]) if task in KNOW else None, judge=jm if task in exp1.KNOWLEDGE_TASKS else None)


def outcome_change(cf, cd):
    """Compare two cells of the same pair (full judge map vs abstention accepts dropped)."""
    if cf["ids"] != cd["ids"]:
        raise SystemExit("STOP: cells differ in items")
    rf, rd = (cf["sel"] > 0) & (cf["cot"] == MC), (cd["sel"] > 0) & (cd["cot"] == MC)
    one = np.ones(len(cf["ids"]))
    return {"n_sel_full": int(cf["sel"].sum()), "n_sel_drop": int(cd["sel"].sum()), "sel_changed": int(((cf["sel"] > 0) != (cd["sel"] > 0)).sum()),
            "repaired_item_changed": int((rf != rd).sum()), "ctrl_mc_changed": int((((cf["sel"] > 0) & (cf["ctrl"] == MC)) != ((cd["sel"] > 0) & (cd["ctrl"] == MC))).sum()),
            "repaired_full": CA.pp(CA.repaired(cf, one)), "repaired_drop": CA.pp(CA.repaired(cd, one))}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    B = a.boot
    out, L = {}, []
    log = lambda *s: print(*s, flush=True)

    # ---------------- caches and abstention pairs
    allv = {k: verdicts(p) for k, p in CACHE.items()}
    conflicts = collections.Counter()
    seen = {}
    for k, v in allv.items():
        for q, d in v.items():
            for ans, ver in d.items():
                if (q, ans) in seen and seen[(q, ans)] != ver:
                    conflicts[(seen[(q, ans)], ver)] += 1
                seen.setdefault((q, ans), ver)
    log("loading runs ...")
    # question / gold per knowledge key, from every judge-graded run
    loaded_p2 = exp1._discover_runs(P2_ROOTS)
    loaded_pr = exp1._discover_runs([PROMPT_ROOT])
    loaded_mx = exp1._discover_runs([MIXED_ROOT])
    found_q3 = QA.find_runs(Q3_ROOTS)
    q3_runs = []
    for (t, arm), (d, c) in found_q3.items():
        if t in KNOW:
            q3_runs.append(("qwen3", d, c, [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]))
    all_runs = [("phase2", d, c, r) for _, d, c, r in loaded_p2 if c["task"] in exp1.KNOWLEDGE_TASKS] + \
               [("prompt", d, c, r) for _, d, c, r in loaded_pr if c["task"] in exp1.KNOWLEDGE_TASKS] + \
               [("mixed", d, c, r) for _, d, c, r in loaded_mx if c["task"] in exp1.KNOWLEDGE_TASKS] + q3_runs
    # the Qwen3 stored terse / think trivia runs are also under the phase-2 roots: keep each run directory once
    uniq, dirs = [], set()
    for src, d, c, r in all_runs:
        rp = os.path.realpath(d)
        if rp not in dirs:
            dirs.add(rp)
            uniq.append((src, d, c, r))
    all_runs = uniq
    qinfo = {}
    for src, d, c, rows in all_runs:
        for r in rows:
            jk = exp1._knowledge_key(c["task"], r.get("meta", {}))
            if jk is not None and jk not in qinfo:
                qinfo[jk] = (exp1.out_q(r), str(r.get("meta", {}).get("value", r["truth"])), r["truth"])
    flagged = {}
    for k, v in allv.items():
        for q, d in v.items():
            for ans, ver in d.items():
                if ver != "correct":
                    continue
                qs, gold, truth = qinfo.get(q, ("", "", ""))
                cat = classify(ans, qs)
                if cat:
                    flagged[(q, ans)] = {"category": cat, "question": qs, "gold": gold, "gold_zeroish": exp1.normalize_answer(gold) in ZEROISH or str(truth) in ZEROISH, "caches": flagged.get((q, ans), {}).get("caches", []) + [k]}
    drop = frozenset(flagged)
    log(f"flagged {len(flagged)} accepted pairs")

    # sample counts per run
    per_run = []
    jm_union = jmap(CACHE)
    for src, d, c, rows in all_runs:
        t = c["task"]
        kv = keys_of(rows, t, c)
        n_s = n_flag = 0
        pairs = set()
        for r in rows:
            jk = exp1._knowledge_key(t, r.get("meta", {}))
            for k in kv[r["id"]]:
                n_s += 1
                if k is not None and (jk, k) in drop:
                    n_flag += 1
                    pairs.add((jk, k))
        if n_flag:
            per_run.append({"source": src, "run": os.path.relpath(d, PROJ), "task": t, "model": c["model"].split("/")[-1], "style": c.get("prompt_style") or "default",
                            "samples": n_s, "flagged_samples": n_flag, "flagged_pairs": len(pairs)})
    log("per-run counts done")

    # ---------------- ladder cells (Result 1 / amendment 7) under several graders
    pairs = {}
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded_p2):
        pairs[(CA.FAM(m), t, s1)] = (cfg_t, rows_t, cfg_c, rows_c)
    need = sorted({(f, t, s) for sty in (CA.STY, CA.STY_TRIVIA_DEFAULT) for f in CA.FAMS for t, s in sty[f].items()})
    jm_main = jmap(["main"])
    jm_main_drop = jmap(["main"], drop)
    log("building v1 trivia alias map (local dataset cache) ...")
    v1map = exp1._trivia_info_map("v1")

    def ladder(grader):
        cells = {}
        for key in need:
            fam, t, s1 = key
            cfg_t, rows_t, cfg_c, rows_c = pairs[key]
            if t not in KNOW and grader != "v2+judge" and ("v2+judge", key) in cache_l:
                cells[key] = cache_l[("v2+judge", key)]
                continue
            jm = {"v2+judge": jm_main, "drop": jm_main_drop}.get(grader)
            rule = "v1" if grader == "v1" else None
            if grader == "v1" and t == "popqa":
                jm, rule = None, None          # no v1 alias set exists for PopQA: v2
            cells[key] = CA.build_cell(rows_t, rows_c, keys_of(rows_t, t, cfg_t, jm, rule, v1map), keys_of(rows_c, t, cfg_c, jm, rule, v1map))
            cache_l[(grader, key)] = cells[key]
        return cells

    cache_l = {}
    LC = {g: ladder(g) for g in ("v2+judge", "v2", "v1", "drop")}
    log("ladder cells done")
    conv = {}
    for g in ("v2+judge", "v2", "v1"):
        R = CA.cell_draws(LC[g], CA.STY, B, np.random.default_rng(CA.SEED))
        rows_, pooled = CA.summary_A(R)
        conv[g] = {"pooled": pooled, "B": CA.decide(R)}
    frozen7 = json.load(open(os.path.join(HERE, "RESULTS_CONVERSION.json"), encoding="utf-8"))
    ok7 = json.dumps(conv["v2+judge"]["B"], sort_keys=True, default=str) == json.dumps(frozen7["B"], sort_keys=True, default=str)
    log("amendment 7 recomputed; reproduces frozen:", ok7)

    # per-cell broken / repaired (Result 1 ladder cells)
    cell_tab = []
    for key in need:
        fam, t, s1 = key
        if t not in KNOW:
            c = LC["v2+judge"][key]
            one = np.ones(len(c["ids"]))
            cell_tab.append({"cell": key, "grader": "strict (exact)", "n_sel": int(c["sel"].sum()), "broken": -CA.pp(CA.broken(c, one)), "repaired": CA.pp(CA.repaired(c, one))})
            continue
        for g in ("v2+judge", "v2", "v1"):
            if g == "v1" and t == "popqa":
                continue
            c = LC[g][key]
            one = np.ones(len(c["ids"]))
            cell_tab.append({"cell": key, "grader": g, "n_sel": int(c["sel"].sum()), "broken": -CA.pp(CA.broken(c, one)), "repaired": CA.pp(CA.repaired(c, one)),
                             "repaired_ci": boot_cell(c, CA.repaired, B), "broken_ci": [-x for x in boot_cell(c, CA.broken, B)][::-1]})
    log("ladder cell table done")

    # ---------------- Qwen3 (amendment 8; Result 1 thinking on/off)
    cells8, cells8_v2, _, _ = QA.load_real(Q3_ROOTS, [CACHE["main"], CACHE["qwen3"]])
    jm8 = jmap(["main", "qwen3"])
    jm8_drop = jmap(["main", "qwen3"], drop)

    def q3_cells(t, jm=None, rule=None):
        rows, cfg = {}, {}
        for arm in QA.ARM_STYLE:
            d, c = found_q3[(t, arm)]
            rows[arm] = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]
            cfg[arm] = c
        return QA.task_cells(rows, {arm: keys_of(rows[arm], t, cfg[arm], jm, rule, v1map) for arm in rows}), rows

    c8_v1 = dict(cells8)
    c8_v1["trivia"], _ = q3_cells("trivia", rule="v1")
    c8_v1["popqa"] = cells8_v2["popqa"]
    H = {}
    for g, cc in (("v2+judge", cells8), ("v2", cells8_v2), ("v1 trivia / v2 popqa", c8_v1)):
        H[g] = QA.h8_summary(QA.h8_run(cc, B, np.random.default_rng(QA.SEED)))
    frozen8 = json.load(open(os.path.join(HERE, "RESULTS_QWEN3_THINK_VS_COT.json"), encoding="utf-8"))
    ok8 = abs(H["v2+judge"]["h8"] - frozen8["H8"]["h8"]) < 1e-9 and all(abs(x - y) < 1e-9 for x, y in zip(H["v2+judge"]["h8_ci"], frozen8["H8"]["h8_ci"]))
    log("amendment 8 recomputed; reproduces frozen:", ok8)
    q3_onoff = {}
    for g, cc in (("v2+judge", cells8), ("v2", cells8_v2), ("v1", c8_v1)):
        for t in ("code", "gsm8k", "trivia"):
            if g != "v2+judge" and t != "trivia":
                continue
            c = cc[t]["arms"]["think"]
            one = np.ones(len(c["ids"]))
            q3_onoff[(t, g)] = {"n_sel": int(c["sel"].sum()), "broken": -CA.pp(CA.broken(c, one)), "broken_ci": [-x for x in boot_cell(c, CA.broken, B)][::-1],
                                "repaired": CA.pp(CA.repaired(c, one)), "repaired_ci": boot_cell(c, CA.repaired, B)}
    log("qwen3 done")

    # ---------------- 2Wiki mixed (per model broken / repaired)
    jm_mx, jm_mx_drop = jmap(["mixed"]), jmap(["mixed"], drop)
    mx = {}
    runs_mx = {(c["model"].split("/")[-1], c["task"], c.get("prompt_style") or "default"): (d, c, r) for _, d, c, r in loaded_mx}
    for m in ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"):
        dt, ct, rt = runs_mx[(m, "mixed", "direct")]
        dc, cc_, rc = runs_mx[(m, "mixed", "cot")]
        for g, jm in (("v2+judge", jm_mx), ("v2", None), ("drop", jm_mx_drop)):
            c = CA.build_cell(rt, rc, exp1._keys_for(rt, "mixed", False, None, judge=jm), exp1._keys_for(rc, "mixed", False, None, judge=jm))
            mx[(m, g)] = c
    log("mixed done")

    # ---------------- outcome changes when abstention accepts are dropped
    oc = []
    for key in need:
        if key[1] in KNOW:
            oc.append({"group": "ladder (Result 1 / amendment 7)", "cell": f"{key[0]} {key[1]} ({key[2]} -> cot)", **outcome_change(LC["v2+judge"][key], LC["drop"][key])})
    # prompt test: each prompt arm against the ladder terse run of the same model / task
    jm_pr, jm_pr_drop = jmap(["main", "prompt"]), jmap(["main", "prompt"], drop)
    for _, d, c, rows in loaded_pr:
        t, fam = c["task"], CA.FAM(c["model"].split("/")[-1])
        cfg_t, rows_t, _, _ = pairs[(fam, t, CA.STY[fam][t])]
        cf = CA.build_cell(rows_t, rows, keys_of(rows_t, t, cfg_t, jm_pr), keys_of(rows, t, c, jm_pr))
        cd = CA.build_cell(rows_t, rows, keys_of(rows_t, t, cfg_t, jm_pr_drop), keys_of(rows, t, c, jm_pr_drop))
        oc.append({"group": "prompt test", "cell": f"{fam} {t} ({CA.STY[fam][t]} -> {c.get('prompt_style')})", **outcome_change(cf, cd)})
    for m in ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"):
        oc.append({"group": "2Wiki mixed", "cell": f"{m} mixed (direct -> cot)", **outcome_change(mx[(m, "v2+judge")], mx[(m, "drop")])})
    for t in KNOW:
        cf_, _ = q3_cells(t, jm8)
        cd_, _ = q3_cells(t, jm8_drop)
        for arm in ("think", "cot"):
            oc.append({"group": "Qwen3 (amendment 8)", "cell": f"Qwen3-8B {t} (direct_nothink -> {QA.ARM_STYLE[arm]})", **outcome_change(cf_["arms"][arm], cd_["arms"][arm])})
    log("outcome changes done")

    # ---------------- 3. correction size (amendment 8 trivia audit)
    rows_t, km, kv, cells_t, truth = TA.load_trivia(Q3_ROOTS, [CACHE["main"], CACHE["qwen3"]])
    T = TA.trivia_data(cells_t, km, kv, truth)
    sel = T["sel"] > 0
    one = np.ones(len(T["sel"]))
    corr = {"n_selected": int(sel.sum())}
    for arm in ("think", "cot"):
        P = T[arm]
        rep = sel & (P["base"] > 0)
        dep = np.array([x in P["flip"] for x in range(len(sel))]) & rep
        flip_all = int((dep & (TA.arm_mc(P, 0.0, np.random.default_rng(0)) == 0)).sum())
        n_js = sum(1 for x, (a8, b8, t, pairs_) in P["flip"].items() if sel[x] for u, v in zip(a8, b8) if TA.judge_only(u, v, t))
        exp_flip = {}
        for keep in (0.275, 0.30):
            rng = np.random.default_rng(1)
            sims = [int((dep & (TA.arm_mc(P, keep, rng) == 0)).sum()) for _ in range(B)]
            exp_flip[f"{100 * (1 - keep):.1f}% removed"] = float(np.mean(sims))
        corr[arm] = {"repaired_items": int(rep.sum()), "control_mc_items": int((sel & (T["ctrl_mc"] > 0)).sum()), "items_with_judge_only_on_9_16": int(sum(1 for x in P["flip"] if sel[x])),
                     "judge_only_samples": n_js, "repaired_depending_on_judge_only": int(dep.sum()), "flip_if_all_removed": flip_all, "expected_flips": exp_flip}
    rng = np.random.default_rng(1)
    corr["d_frozen"] = 100 * TA.d_corr(T, 1.0, 1.0, one, rng)
    corr["d_all_removed_213"] = 100 * TA.d_corr(T, 0.0, 0.0, one, rng)
    corr["d_audit_point"] = json.load(open(os.path.join(HERE, "AUDIT_QWEN3_TRIVIA_RESULTS.json"), encoding="utf-8"))["corrected"]["d_trivia"] * 100
    corr["d_v2_frozen_342"] = frozen8["F_v2"]["d_t"]["trivia"]["point"]
    cv = cells8_v2["trivia"]
    if cv["arms"]["think"]["ids"] != T["ids"]:
        raise SystemExit("STOP: v2 and main trivia cells differ in item order")
    selv = cv["arms"]["think"]["sel"] > 0
    extra = (selv & ~sel).astype(float)
    corr["n_v2_selected"], corr["n_v2_only_selected"], corr["main_subset_of_v2"] = int(selv.sum()), int(extra.sum()), bool(np.all(selv[sel]))
    corr["d_v2_on_213"] = CA.pp(QA.d_value(cv, one, sel.astype(float)))
    corr["d_v2_on_v2_only_items"] = CA.pp(QA.d_value(cv, one, extra))
    corr["d_v2_on_342_check"] = CA.pp(QA.d_value(cv, one))
    log("correction size done")

    # ================= markdown
    L += ["# EXPLORATORY grader checks (description only)", "",
          "Nothing here changes a frozen file, label or result. Zero GPU. Bootstrap CIs: 2000 draws, seed 1, items resampled by group (computed here only where marked *computed*).",
          "Graders: **strict** = exact match after parsing (execution tasks; there is no alias grader there). For TriviaQA the closest 'strict' alias grader is **v1** (dataset aliases, "
          "normalised exact match); **v2** = v1 + parenthetical / prefix / dataset-alias extensions; **v2+judge** = v2 plus every (item, answer) pair the Llama-3.1-8B judge "
          "called correct. PopQA and 2Wiki have no v1 alias set (their aliases were built with the v2 rule), so 'strict' is not defined there.", "",
          f"Reproduction checks: amendment 7 decision recomputed under v2+judge equals RESULTS_CONVERSION.json: **{ok7}**; amendment 8 H8 recomputed under v2+judge equals "
          f"RESULTS_QWEN3_THINK_VS_COT.json: **{ok8}**. Cache conflicts (same pair, different verdict in two Llama caches): {sum(conflicts.values())}.", ""]

    L += ["## 1. Grader map", "", "### 1a. Result 1, break vs repair per cell (Phase 2 ladder; terse -> cot split-half)", "",
          "Main paper grader: strict for computing, v2+judge for TriviaQA / PopQA (FACTS_FOR_HANDOFF §4.1; v2 rows §4.2). v1 is *computed* here. 'broken' = drop in still-unanimous-wrong (pp, shown negative as in FACTS).", "",
          "| cell | grader | n sel | broken | repaired [95% CI] |", "|---|---|---:|---:|---|"]
    for r in cell_tab:
        f, t, s = r["cell"]
        if s != CA.STY[f][t] and not (f == "Qwen2.5" and t == "trivia"):
            continue
        L.append(f"| {f} {t} ({s}) | {r['grader']} | {r['n_sel']} | {r['broken']:+.1f} | {r['repaired']:+.1f} {ci_s(r['repaired_ci']) if 'repaired_ci' in r else ''} |")
    L += ["", "Computing cells have one grader only (strict execution / exact match); v2 and v2+judge do not apply.", "",
          "### 1b. Result 1, Qwen3-8B thinking OFF -> ON (FACTS §4.3; terse direct_nothink -> direct_think)", "", "| task | grader | n sel | broken [CI] | repaired [CI] |", "|---|---|---:|---|---|"]
    for (t, g), r in q3_onoff.items():
        L.append(f"| {t} | {g if t == 'trivia' else 'strict'} | {r['n_sel']} | {r['broken']:+.1f} {ci_s(r['broken_ci'])} | {r['repaired']:+.1f} {ci_s(r['repaired_ci'])} |")
    L += ["", "### 1c. 2Wiki mixed task (RESULTS_MIXED.md; main grader v2+judge after the blind audit)", "",
          "| quantity | v2+judge (source) | v2 (source) | strict / v1 |", "|---|---|---|---|",
          "| H1 pooled difference (both known - not both known) | +27.0 [+13.8, +40.7] | +21.0 [+5.7, +38.0] | not defined (no v1 alias set) |",
          "| G_T (mixed - trivia) | -11.6 [-18.9, -4.2] | -8.8 [-13.4, -4.1] | not defined |",
          "| G_C (computing - mixed) | +55.4 [+49.1, +62.0] | +61.6 [+55.9, +67.8] | not defined |", "",
          "Per model, mixed direct -> cot over all paired items (*computed*; the H1 / H2 analysis restricts and splits items differently):", "",
          "| model | grader | n sel | broken | repaired [CI] |", "|---|---|---:|---:|---|"]
    for (m, g), c in mx.items():
        if g == "drop":
            continue
        one_ = np.ones(len(c["ids"]))
        L.append(f"| {m} | {g} | {int(c['sel'].sum())} | {CA.pp(CA.broken(c, one_)) * -1:+.1f} | {CA.pp(CA.repaired(c, one_)):+.1f} {ci_s(boot_cell(c, CA.repaired, B))} |")
    L += ["", "### 1d. Amendment 7 conversion (RESULTS_CONVERSION.md; main grader v2+judge, computing strict)", "",
          "v2 and v1 are *computed* with the frozen code (same bootstrap, seed 1). v1 replaces TriviaQA only; PopQA stays v2.", "",
          "| quantity | v2+judge (source = recomputed) | v2 | v1 TriviaQA / v2 PopQA |", "|---|---|---|---|"]
    for gap in conv["v2+judge"]["B"]:
        cells_ = [conv[g]["B"][gap] for g in ("v2+judge", "v2", "v1")]
        L.append(f"| {gap} | " + " | ".join(f"{x['pooled']:+.1f} {ci_s(x['pooled_ci'])} → **{x['label']}**" for x in cells_) + " |")
    for rung in ("computing", "trivia", "popqa"):
        for stat, nm in (("reach", "reach"), ("conv", "conversion"), ("rep", "repaired")):
            vals = [conv[g]["pooled"]["pooled"][rung][stat] for g in ("v2+judge", "v2", "v1")]
            L.append(f"| {rung} {nm} (pooled) | " + " | ".join(f"{v['value']:.1f} {ci_s(v['ci'])}" for v in vals) + " |")
    L += ["", "### 1e. Amendment 8 (RESULTS_QWEN3_THINK_VS_COT.md; main grader v2+judge for TriviaQA / PopQA, strict for code / GSM8K)", "",
          "v2+judge recomputed (= source). The v2 column is copied from the source (its CIs came from a later state of the same random generator). v1 is *computed*: "
          "TriviaQA v1, PopQA v2 (no v1), code / GSM8K strict; fresh generator, seed 1.", "",
          "| quantity | v2+judge (source) | v2 (source) | v1 TriviaQA / v2 PopQA |", "|---|---|---|---|"]
    srcv2 = frozen8["F_v2"]
    for t in QA.TASKS:
        L.append(f"| d_{t} (n sel) | {H['v2+judge']['d_t'][t]['point']:+.1f} {ci_s(H['v2+judge']['d_t'][t]['ci'])} ({H['v2+judge']['d_t'][t]['n_selected']}) | "
                 f"{srcv2['d_t'][t]['point']:+.1f} {ci_s(srcv2['d_t'][t]['ci'])} ({srcv2['d_t'][t]['n_selected']}) | "
                 f"{H['v1 trivia / v2 popqa']['d_t'][t]['point']:+.1f} {ci_s(H['v1 trivia / v2 popqa']['d_t'][t]['ci'])} ({H['v1 trivia / v2 popqa']['d_t'][t]['n_selected']}) |")
    for q in ("facts", "computing", "h8"):
        L.append(f"| {q if q != 'h8' else 'H8'} | {H['v2+judge'][q]:+.1f} {ci_s(H['v2+judge'][q + '_ci'])} | {srcv2[q]:+.1f} {ci_s(srcv2[q + '_ci'])} | "
                 f"{H['v1 trivia / v2 popqa'][q]:+.1f} {ci_s(H['v1 trivia / v2 popqa'][q + '_ci'])} |")

    # 2
    cats = collections.Counter(v["category"] for v in flagged.values())
    L += ["", "## 2. Judge accepts of abstentions / non-answers", "",
          "An accepted pair is flagged if its normalised answer is empty, an abstention phrase (unknown, none, not found, not available, not applicable, not specified, "
          "I don't know, not sure, unable to determine, ...), denies the premise (\"there is no ...\"), or restates the question (>= 4 words, all from the question, "
          ">= 60% of the question's words). \"none\" can be a right answer; the column 'gold zero-like' marks pairs whose gold is 0 / zero / none / nothing / no one.", "",
          "| cache | accepted pairs | flagged | empty | abstention phrase | denies the premise | restates the question | flagged with zero-like gold |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in allv.items():
        acc = {(q, x) for q, d in v.items() for x, ver in d.items() if ver == "correct"}
        fl = [flagged[p] for p in acc if p in flagged]
        cc = collections.Counter(f["category"] for f in fl)
        L.append(f"| {k} ({os.path.relpath(CACHE[k], PROJ)}) | {len(acc)} | {len(fl)} | {cc['empty']} | {cc['abstention phrase']} | {cc['denies the premise']} | {cc['restates the question']} | {sum(f['gold_zeroish'] for f in fl)} |")
    common = collections.Counter(x[1] for x in flagged)
    L += ["", "Most frequent flagged answers: " + ", ".join(f"\"{a}\" x{n}" for a, n in common.most_common(12)) + ".", "",
          "Examples (question → gold → accepted answer):", ""]
    ex = sorted(flagged.items(), key=lambda kv: (kv[1]["category"], kv[0]))
    shown = collections.Counter()
    for (q, ans), f in ex:
        if shown[f["category"]] >= 4:
            continue
        shown[f["category"]] += 1
        L.append(f"- [{f['category']}] {f['question'][:110]} → gold \"{f['gold'][:40]}\" → \"{ans[:80]}\"")
    L += ["", "### Samples affected per run (v2 key of the sample = a flagged accepted pair)", "",
          "| source | model | task | style | samples | flagged samples | flagged pairs |", "|---|---|---|---|---:|---:|---:|"]
    for r in sorted(per_run, key=lambda r: (r["source"], r["model"], r["task"], r["style"])):
        L.append(f"| {r['source']} | {r['model']} | {r['task']} | {r['style']} | {r['samples']} | {r['flagged_samples']} | {r['flagged_pairs']} |")
    L += ["", "### Outcome changes when the flagged accepts are dropped (everything else unchanged)", "",
          "'repaired item changed' = selected items whose arm fate (samples 9-16) moves into or out of maj_correct; 'selection changed' = items entering or leaving the selection "
          "(terse samples 1-8); 'control changed' = selected items whose terse-control fate moves into or out of maj_correct. Repaired values are point estimates (pp).", "",
          "| group | cell | n sel (full → dropped) | selection changed | repaired item changed | control changed | repaired full → dropped |", "|---|---|---|---:|---:|---:|---|"]
    for r in oc:
        L.append(f"| {r['group']} | {r['cell']} | {r['n_sel_full']} → {r['n_sel_drop']} | {r['sel_changed']} | {r['repaired_item_changed']} | {r['ctrl_mc_changed']} | "
                 f"{r['repaired_full']:+.1f} → {r['repaired_drop']:+.1f} |")

    # 3
    c3 = corr
    L += ["", "## 3. Why the audit correction moves d_trivia only part of the way", "",
          f"Selected items (main grader): {c3['n_selected']}. Repair is a per-item majority rule on 8 samples, and one judge verdict covers one (item, answer) pair.", "",
          "| arm | repaired items | items with >= 1 judge-only accept on samples 9-16 | judge-only samples | repaired items that depend on >= 1 judge-only accept | flip if ALL removed | expected flips, 72.5% removed | expected flips, 70% removed |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("think", "cot"):
        x = c3[arm]
        L.append(f"| {QA.ARM_STYLE[arm]} | {x['repaired_items']} | {x['items_with_judge_only_on_9_16']} | {x['judge_only_samples']} | {x['repaired_depending_on_judge_only']} | "
                 f"{x['flip_if_all_removed']} | {x['expected_flips']['72.5% removed']:.1f} | {x['expected_flips']['70.0% removed']:.1f} |")
    L += ["", f"Terse-control maj_correct items (same in both arms, cancels in d): {c3['think']['control_mc_items']}.", "",
          "| d_trivia (pp) | value |", "|---|---:|",
          f"| frozen, v2+judge, 213 items | {c3['d_frozen']:+.1f} |",
          f"| audit-corrected (think 72.5% / CoT 70% of judge-only accepts removed at random) | {c3['d_audit_point']:+.1f} |",
          f"| ALL judge-only accepts removed, same 213 items (= v2 grading of the two arms on the main selection) | {c3['d_all_removed_213']:+.1f} |",
          f"| v2 grader, its own selection ({c3['n_v2_selected']} items; source) | {c3['d_v2_frozen_342']:+.1f} |",
          f"| - of which the 213 main-selected items (check: = row above) | {c3['d_v2_on_213']:+.1f} |",
          f"| - of which the {c3['n_v2_only_selected']} items selected only under v2 | {c3['d_v2_on_v2_only_items']:+.1f} |", "",
          f"Main-selected items are a subset of the v2-selected items: {c3['main_subset_of_v2']}. Check: v2 d on all {c3['n_v2_selected']} items = {c3['d_v2_on_342_check']:+.1f}.", ""]
    md = "\n".join(L)
    out = {"reproduces_amendment7": ok7, "reproduces_amendment8": ok8, "cache_conflicts": {f"{a}->{b}": n for (a, b), n in conflicts.items()}, "conversion": conv, "H8": H,
           "q3_onoff": {f"{t}|{g}": v for (t, g), v in q3_onoff.items()}, "cells": [{**r, "cell": "|".join(r["cell"])} for r in cell_tab], "flagged_categories": dict(cats),
           "per_run": per_run, "outcome_changes": oc, "correction": corr,
           "flagged_pairs": [{"key": q, "answer": a_, **f} for (q, a_), f in sorted(flagged.items())]}
    open(os.path.join(HERE, "GRADER_CHECKS_EXPLORATORY.md"), "w", encoding="utf-8").write(md)
    json.dump(out, open(os.path.join(HERE, "GRADER_CHECKS_EXPLORATORY.json"), "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(md)


if __name__ == "__main__":
    main()
