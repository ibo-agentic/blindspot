"""LiveCodeBench code execution (DECISION_RULES_AMENDMENT_6.md, DRAFT until frozen): applies the amendment's rules mechanically. Written before any LiveCodeBench model result exists.

  pilot  : `pilot_section` -- per model, ONLY: valid % (terse, cot), the share of items unanimous-wrong on terse samples 1-8 (strict grader: the selection rate), and the amendment-4
           reasoning check on the cot replies. It never computes broken, repaired, or anything from the cot fates (a test checks the output has no such field).
  gates  : G1 reasoning check (amendment 4: median cot reply >= 40 tokens and >= 50% of replies with >= 40 tokens before the ANSWER line) per model on the LiveCodeBench cot run;
           G2 gold outputs: the grader accepted 100% of the 479 gold outputs and rejected the shuffled-wrong control (exp1.lcb_gold_check, saved as lcb_gold_check.json);
           G3 >= 30 selected items per model. G1 or G2 failing -> NOT INTERPRETED (the numbers are still reported). G3 failing -> the outcome carries the label UNDERPOWERED.
  H3     : the pooled repaired of LiveCodeBench code execution minus each model's OWN stored trivia repaired (v2+judge, terse `direct` cell). Per model G_m = repaired(LCB) -
           repaired(trivia); pooled gap = mean of the two models. repaired = share of selected items (unanimous-wrong on terse samples 1-8, strict) whose cot samples 9-16 are
           majority-correct (exp1._fate) minus the same share for terse samples 9-16 (the control). CI: unpaired bootstrap as the ordering test of paper_analysis.py: LiveCodeBench
           PROBLEMS (question_id) and trivia items are resampled independently in each draw, the SAME problems for both models, the selection re-applied, 2000 draws, seed 0,
           percentile. SUPPORTS: pooled gap CI lower bound > 0 AND gap > 0 in each model. PARTIAL: pooled gap > 0 but the CI crosses 0, or at least one model's gap <= 0.
           FAILS: pooled gap <= 0. (FAILS is decided first, then SUPPORTS, else PARTIAL.)
  interpretation (fixed in the amendment, applied only when G1 and G2 pass and G3 does not flag UNDERPOWERED): FAILS -> "slip vs missing capability (fact or skill), not computing vs
           facts" (worded "does not repair above trivia" instead if the pooled-gap CI upper bound is > 0); SUPPORTS -> "computing vs facts"; PARTIAL -> neither sentence.
  exploratory (no outcome label, not used by any rule): repaired by source difficulty (easy vs medium; HARD IS COUNTS ONLY, no repaired value), LiveCodeBench vs CRUXEval per model,
           the H3 gap without bool-valued answers, finished-only repair.
usage: python runs_combined/mechanism/lcb_analysis.py --lcb_root <unzipped runs_LCB> --gold_check <lcb_gold_check.json> [--stored_judge_cache <Llama judge_cache.json>] [--out_md lcb_results.md]
       python runs_combined/mechanism/lcb_analysis.py --pilot_root <unzipped runs_LCB_PILOT> [--out_md lcb_pilot.md]"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
sys.path.insert(0, HERE)
import exp1  # noqa: E402
import third_family_analysis as TF  # noqa: E402   (read-only, frozen: its load_run / judge_map / reasoning_check are the amendment-4 definitions)

MODELS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
MIN_SEL, BOOT, SEED = 30, 2000, 0
N_ITEMS = 479
MC = exp1.FATES.index("maj_correct")
STORED_STYLES = {"Qwen2.5": {"cruxeval": "default", "trivia": "direct"}, "Llama": {"cruxeval": "direct", "trivia": "direct"}}
FAM = {"Qwen2.5-7B-Instruct": "Qwen2.5", "Llama-3.1-8B-Instruct": "Llama"}
SENT_FAILS = "If LiveCodeBench execution repairs at or below the trivia level, we interpret the ladder as slip vs missing capability (fact or skill), not computing vs facts."
SENT_FAILS_SOFT = "LiveCodeBench execution does not repair above the trivia level (the pooled-gap CI upper bound is above 0, so 'at or below' is not claimed); we interpret the ladder as slip vs missing capability (fact or skill), not computing vs facts."
SENT_SUPPORTS = "If LiveCodeBench execution repairs clearly above the trivia level, we interpret the ladder as computing vs facts."


def load_run(d):
    return TF.load_run(d)


def judge_map(paths):
    return TF.judge_map(paths)


def ci_of(draws):
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    return np.percentile(d, [2.5, 97.5]).tolist() if len(d) else [float("nan")] * 2


# ------------------------------------------------------------------ pilot (no broken / repaired, by construction)
def pilot_section(pilot_root, models=MODELS):
    out = {}
    for tag in models:
        dt, dc = (os.path.join(pilot_root, f"{tag}__lcbexec__{s}") for s in ("direct", "cot"))
        (ct, rt), (cc, rc) = load_run(dt), load_run(dc)
        if ct is None or cc is None:
            out[tag] = {"ran": False}
            continue
        kt, kc = exp1._keys_for(rt, "lcbexec", False, None), exp1._keys_for(rc, "lcbexec", False, None)
        n_t, n_c = sum(len(v) for v in kt.values()), sum(len(v) for v in kc.values())
        uw = [r["id"] for r in rt if exp1._selected(kt[r["id"]][:8], r["truth"])]
        out[tag] = {"ran": True, "n_items": len(rt), "k": ct.get("k"), "valid_terse": round(sum(x is not None for v in kt.values() for x in v) / max(1, n_t), 4),
                    "valid_cot": round(sum(x is not None for v in kc.values() for x in v) / max(1, n_c), 4),
                    "n_unanimous_wrong_terse_1_8_strict": len(uw), "unanimous_wrong_rate_strict": round(len(uw) / max(1, len(rt)), 4),
                    "reasoning_check": TF.reasoning_check(rc), "canary": (ct.get("sampler") or {}).get("canary"),
                    "lcb_pool_sha256": ct.get("lcb_pool_sha256"), "exp1_sha256": ct.get("exp1_sha256")}
    return out


def pilot_md(p):
    L = ["# LiveCodeBench pilot (reported quantities only)", "",
         "Reported: valid %, the unanimous-wrong selection rate on terse samples 1-8 (strict grader), the amendment-4 reasoning check.",
         "**Not computed:** broken, repaired, or any fate under cot (by rule).", "",
         "| model | items | valid terse | valid cot | unanimous-wrong (terse 1-8, strict) | cot median tokens | cot >= 40 tokens before ANSWER | answer-only | reasoning check |", "|---|---|---|---|---|---|---|---|---|"]
    for tag, v in p.items():
        if not v.get("ran"):
            L.append(f"| {tag} | not run | | | | | | | |")
            continue
        r = v["reasoning_check"]
        L.append(f"| {tag} | {v['n_items']} | {100 * v['valid_terse']:.1f}% | {100 * v['valid_cot']:.1f}% | {v['n_unanimous_wrong_terse_1_8_strict']} ({100 * v['unanimous_wrong_rate_strict']:.1f}%) | "
                 f"{r.get('median_tokens')} | {100 * r.get('share_ge40_before_answer', 0):.1f}% | {100 * r.get('share_answer_only', 0):.1f}% | {'PASS' if r.get('pass') else 'FAIL'} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ arrays
def arrays_lcb(root, tag):
    """Split-half arrays of the LiveCodeBench run of one model (selected on terse 1-8; control = terse 9-16; cot = cot 9-16) plus the item attributes used by the exploratory rows."""
    ct, rt = load_run(os.path.join(root, f"{tag}__lcbexec__direct"))
    cc, rc = load_run(os.path.join(root, f"{tag}__lcbexec__cot"))
    if ct is None or cc is None:
        return None
    kt, kc = exp1._keys_for(rt, "lcbexec", False, None), exp1._keys_for(rc, "lcbexec", False, None)
    truth = {r["id"]: r["truth"] for r in rt}
    byt, byc = {r["id"]: r for r in rt}, {r["id"]: r for r in rc}
    ids = [r["id"] for r in rt if r["id"] in byc]
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    return {"ids": ids, "sel": sel.astype(float), "ctrl": ctrl, "cot": cot, "group": [byt[i]["group"] for i in ids],
            "difficulty": np.array([byt[i]["meta"]["difficulty"] for i in ids]), "is_bool": np.array([byt[i]["meta"].get("answer_type") == "bool" for i in ids]),
            "finished": np.array([all(x["finish"] != "length" for x in byc[i]["samples"][8:16]) for i in ids]), "n_terse": len(rt), "n_cot": len(rc),
            "cot_rows": rc, "lcb_pool_sha256": ct.get("lcb_pool_sha256"), "system_in_user": bool(ct.get("system_in_user") or cc.get("system_in_user"))}


def assign_problem_index(A):
    """gidx: index of each item's problem in ONE global list of problems, shared by the models, so a bootstrap draw resamples the same problems for both models."""
    groups = sorted({g for a in A.values() if a is not None for g in a["group"]})
    pos = {g: i for i, g in enumerate(groups)}
    for a in A.values():
        if a is not None:
            a["gidx"] = np.array([pos[g] for g in a["group"]])
    return len(groups)


def repaired(a, w, mask=None):
    s = w * a["sel"] * (1.0 if mask is None else mask)
    n = s.sum()
    return float("nan") if n == 0 else float(((s * (a["cot"] == MC)).sum() - (s * (a["ctrl"] == MC)).sum()) / n)


def boot_w(a, rng):
    ng = int(a["g"].max()) + 1
    return np.bincount(rng.integers(0, ng, ng), minlength=ng)[a["g"]].astype(float)


def lcb_w(a, counts):
    return counts[a["gidx"]].astype(float)


def masked(a, mask):
    return {**a, "sel": a["sel"] * mask}


# ------------------------------------------------------------------ H3
def h3_analysis(L, T, boot=BOOT, seed=SEED):
    """L: {model: LiveCodeBench arrays (with gidx)}; T: {model: stored trivia arrays (v2+judge, `direct`)}. Returns the gap numbers and the outcome (before the gates)."""
    rng = np.random.default_rng(seed)
    models = [m for m in L if L[m] is not None]
    G = int(max(a["gidx"].max() for a in L.values() if a is not None)) + 1
    one = lambda a: np.ones(len(a["sel"]))
    pt = {}
    for m in models:
        rl, rt = repaired(L[m], one(L[m])), repaired(T[m], one(T[m]))
        pt[m] = {"lcb": rl, "trivia": rt, "gap": rl - rt, "n_selected": int(L[m]["sel"].sum())}
    draws = {m: [] for m in models}
    for _ in range(boot):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        for m in models:
            draws[m].append(repaired(L[m], lcb_w(L[m], counts)) - repaired(T[m], boot_w(T[m], rng)))
    pooled = float(np.mean([pt[m]["gap"] for m in models]))
    ci = ci_of(np.mean([np.array(draws[m]) for m in models], axis=0))
    if np.isnan(pooled):
        outcome = "NOT EVALUABLE (a model has no selected items)"
    elif pooled <= 0:
        outcome = "FAILS (pooled gap <= 0)"
    elif ci[0] > 0 and all(pt[m]["gap"] > 0 for m in models):
        outcome = "SUPPORTS"
    else:
        why = (["the CI crosses 0"] if ci[0] <= 0 else []) + (["a model's gap is <= 0: " + ", ".join(m for m in models if not pt[m]["gap"] > 0)] if not all(pt[m]["gap"] > 0 for m in models) else [])
        outcome = "PARTIAL (pooled gap > 0; " + "; ".join(why) + ")"
    return {"outcome": outcome, "gap_pooled": pooled, "gap_ci": ci, "per_model": pt,
            "pooled": {"lcb": float(np.mean([pt[m]["lcb"] for m in models])), "trivia": float(np.mean([pt[m]["trivia"] for m in models]))}}


def interpretation(outcome, gap_ci):
    """The sentence fixed in the amendment for this outcome ('' when none applies)."""
    if outcome.startswith("FAILS"):
        return SENT_FAILS_SOFT if gap_ci[1] > 0 else SENT_FAILS
    if outcome == "SUPPORTS":
        return SENT_SUPPORTS
    return ""


# ------------------------------------------------------------------ exploratory (no outcome labels)
def explore(L, C, T, boot=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    models = [m for m in L if L[m] is not None]
    G = int(max(a["gidx"].max() for a in L.values() if a is not None)) + 1
    out = {"difficulty": {"counts": {}, "rows": {}}, "vs_cruxeval": {}, "no_bool_gap": None, "finished_only": {}}
    for d in ("easy", "medium", "hard"):                                              # counts for all three; repaired for easy and medium ONLY
        out["difficulty"]["counts"][d] = {m: {"items": int((L[m]["difficulty"] == d).sum()), "problems": len({g for g, x in zip(L[m]["group"], L[m]["difficulty"]) if x == d}),
                                              "selected": int((L[m]["sel"] * (L[m]["difficulty"] == d)).sum())} for m in models}
    masks = {m: {d: (L[m]["difficulty"] == d).astype(float) for d in ("easy", "medium")} for m in models}
    pt = {m: {d: repaired(L[m], np.ones(len(L[m]["sel"])), masks[m][d]) for d in ("easy", "medium")} for m in models}
    dr = {m: {"easy": [], "medium": []} for m in models}
    cr = {m: [] for m in models}
    for _ in range(boot):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        for m in models:
            w = lcb_w(L[m], counts)
            for d in ("easy", "medium"):
                dr[m][d].append(repaired(L[m], w, masks[m][d]))
            cr[m].append(repaired(L[m], w) - repaired(C[m], boot_w(C[m], rng)))
    for m in models:
        out["difficulty"]["rows"][m] = {d: {"repaired": pt[m][d], "ci": ci_of(dr[m][d])} for d in ("easy", "medium")}
        rl, rc_ = repaired(L[m], np.ones(len(L[m]["sel"]))), repaired(C[m], np.ones(len(C[m]["sel"])))
        out["vs_cruxeval"][m] = {"lcb": rl, "cruxeval": rc_, "gap": rl - rc_, "gap_ci": ci_of(cr[m])}
    diff = np.mean([np.array(dr[m]["easy"]) - np.array(dr[m]["medium"]) for m in models], axis=0)
    out["difficulty"]["easy_minus_medium_pooled"] = {"value": float(np.mean([pt[m]["easy"] - pt[m]["medium"] for m in models])), "ci": ci_of(diff)}
    nb = {m: masked(L[m], (~L[m]["is_bool"]).astype(float)) for m in models}
    out["no_bool_gap"] = h3_analysis(nb, T, boot, seed)
    out["finished_only"] = {m: repaired(L[m], np.ones(len(L[m]["sel"])), L[m]["finished"].astype(float)) for m in models}
    return out


# ------------------------------------------------------------------ stored runs (trivia v2+judge direct; CRUXEval strict) for H3 and the exploratory row
def stored_arrays(roots, jm):
    """{model: (trivia arrays, cruxeval arrays)} from the stored runs, built exactly like paper_analysis.arrays: trivia graded v2+judge (`direct` cell), CRUXEval strict."""
    loaded = exp1._discover_runs([os.path.join(PROJ, r) if not os.path.isabs(r) else r for r in roots])
    pairs = {}
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
        fam = "Llama" if "llama" in m.lower() else "Qwen2.5" if "qwen2.5" in m.lower() else None
        if fam:
            pairs.setdefault((fam, t, s1), (cfg_t, rows_t, cfg_c, rows_c))

    def arr(fam, t):
        cfg_t, rows_t, cfg_c, rows_c = pairs[(fam, t, STORED_STYLES[fam][t])]
        j = jm if t == "trivia" else None
        kt = exp1._keys_for(rows_t, t, False, exp1._maybe_alias_map([("", "", cfg_t, rows_t)]), judge=j)
        kc = exp1._keys_for(rows_c, t, False, exp1._maybe_alias_map([("", "", cfg_c, rows_c)]), judge=j)
        cm = {r["id"] for r in rows_c}
        ids = [r["id"] for r in rows_t if r["id"] in cm]
        truth = {r["id"]: r["truth"] for r in rows_t}
        grp = {r["id"]: r["group"] for r in rows_t}
        sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
        return {"ids": ids, "sel": sel.astype(float), "ctrl": ctrl, "cot": cot, "g": np.unique([grp[i] for i in ids], return_inverse=True)[1]}

    return {tag: (arr(fam, "trivia"), arr(fam, "cruxeval")) for tag, fam in FAM.items()}


# ------------------------------------------------------------------ gates and the full analysis
def gates(A, gold_check):
    g = {"G1_reasoning": {}, "G3_selected": {}}
    for m in MODELS:
        a = A.get(m)
        g["G1_reasoning"][m] = TF.reasoning_check(a["cot_rows"]) if a is not None else {"pass": False, "n_replies": 0}
        g["G3_selected"][m] = int(a["sel"].sum()) if a is not None else 0
    g["G1_pass"] = all(v.get("pass") for v in g["G1_reasoning"].values())
    g["G3_underpowered_models"] = [m for m, n in g["G3_selected"].items() if n < MIN_SEL]
    gc = gold_check or {}
    g["G2_pass"] = bool(gc.get("passed")) and gc.get("gold_accepted") == gc.get("n_items") == N_ITEMS and not gc.get("control_accepted") and gc.get("control_n") == N_ITEMS
    g["G2_note"] = ("no gold-check result given" if not gold_check else
                    f"gold accepted {gc.get('gold_accepted')} of {gc.get('n_items')}, shuffled-wrong control rejected {gc.get('control_rejected')} of {gc.get('control_n')}")
    return g


def analyse(lcb_root, gold_check, stored_loader, boot=BOOT, seed=SEED):
    """stored_loader() -> stored_arrays() result."""
    A = {m: arrays_lcb(lcb_root, m) for m in MODELS}
    gt = gates(A, gold_check)
    res = {"gates": gt, "n_selected": {m: gt["G3_selected"][m] for m in MODELS}}
    if not all(A[m] is not None for m in MODELS):
        res["h3"] = {"outcome": "NOT EVALUABLE (runs missing)"}
        res["outcome"] = "NOT EVALUABLE (runs missing)"
        res["interpretation"] = ""
        return res
    assign_problem_index(A)
    S = stored_loader()
    T = {m: S[m][0] for m in MODELS}
    C = {m: S[m][1] for m in MODELS}
    res["h3"] = h3_analysis(A, T, boot, seed)
    res["exploratory"] = explore(A, C, T, boot, seed)
    o = res["h3"]["outcome"]
    if not gt["G2_pass"]:
        o = f"NOT INTERPRETED (G2 failed: {gt['G2_note']})"
    elif not gt["G1_pass"]:
        o = "NOT INTERPRETED (reasoning check failed: " + ", ".join(m for m, v in gt["G1_reasoning"].items() if not v.get("pass")) + ")"
    elif gt["G3_underpowered_models"]:
        o += f" - UNDERPOWERED (< {MIN_SEL} selected: {', '.join(gt['G3_underpowered_models'])})"
    res["outcome"] = o
    res["interpretation"] = interpretation(o, res["h3"]["gap_ci"]) if gt["G2_pass"] and gt["G1_pass"] and not gt["G3_underpowered_models"] else ""
    res["items"] = {m: {"n_terse": A[m]["n_terse"], "n_cot": A[m]["n_cot"], "pool_sha256": A[m]["lcb_pool_sha256"], "system_in_user": A[m]["system_in_user"]} for m in MODELS}
    return res


def to_md(r):
    p = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.1f}"
    gt = r["gates"]
    L = ["# LiveCodeBench code execution: results (amendment 6)", "", f"* **H3: {r['outcome']}**", f"* Interpretation sentence: {r['interpretation'] or '(none applies)'}", "",
         "## Gates", f"* G1 reasoning check (amendment 4): {'PASS' if gt['G1_pass'] else 'FAIL'}"]
    L += [f"  * {m}: {v}" for m, v in gt["G1_reasoning"].items()]
    L += [f"* G2 gold outputs: {'PASS' if gt['G2_pass'] else 'FAIL'} ({gt['G2_note']})",
          f"* G3 selected items per model: {gt['G3_selected']}" + (f" -> UNDERPOWERED: {gt['G3_underpowered_models']}" if gt["G3_underpowered_models"] else "")]
    h = r.get("h3", {})
    if "gap_pooled" in h:
        L += ["", "## H3 numbers", f"* pooled gap (LiveCodeBench minus own stored trivia, v2+judge, `direct`): {p(h['gap_pooled'])} pp [{p(h['gap_ci'][0])}, {p(h['gap_ci'][1])}]",
              f"* pooled repaired: LiveCodeBench {p(h['pooled']['lcb'])}, trivia {p(h['pooled']['trivia'])} pp"]
        L += [f"  * {m}: LiveCodeBench {p(x['lcb'])}, trivia {p(x['trivia'])}, gap {p(x['gap'])} pp (selected {x['n_selected']})" for m, x in h["per_model"].items()]
    e = r.get("exploratory")
    if e:
        L += ["", "## Exploratory only (no outcome label; not used by any rule)", "", "**By source difficulty** (hard: counts only)", "",
              "| difficulty | model | items | problems | selected | repaired [95% CI] |", "|---|---|---:|---:|---:|---|"]
        for d in ("easy", "medium", "hard"):
            for m, c in e["difficulty"]["counts"][d].items():
                row = e["difficulty"]["rows"].get(m, {}).get(d)
                L.append(f"| {d} | {m} | {c['items']} | {c['problems']} | {c['selected']} | " + (f"{p(row['repaired'])} [{p(row['ci'][0])}, {p(row['ci'][1])}]" if row else "(counts only)") + " |")
        em = e["difficulty"]["easy_minus_medium_pooled"]
        L += ["", f"* easy minus medium, pooled: {p(em['value'])} pp [{p(em['ci'][0])}, {p(em['ci'][1])}]", "", "**LiveCodeBench vs CRUXEval (stored, strict)**"]
        L += [f"* {m}: LiveCodeBench {p(x['lcb'])}, CRUXEval {p(x['cruxeval'])}, gap {p(x['gap'])} pp [{p(x['gap_ci'][0])}, {p(x['gap_ci'][1])}]" for m, x in e["vs_cruxeval"].items()]
        nb = e["no_bool_gap"]
        L += ["", f"**H3 gap without bool-valued answers:** {nb['outcome']}; pooled gap {p(nb['gap_pooled'])} pp [{p(nb['gap_ci'][0])}, {p(nb['gap_ci'][1])}]",
              "", "**Finished-only repair** (cot samples 9-16 all finished): " + "; ".join(f"{m} {p(v)} pp" for m, v in e["finished_only"].items())]
    L += ["", "## Items", json.dumps(r.get("items"), indent=1)]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcb_root", default="")
    ap.add_argument("--pilot_root", default="")
    ap.add_argument("--gold_check", default="", help="lcb_gold_check.json (output of exp1.lcb_gold_check / lcb_gold_check.py)")
    ap.add_argument("--stored_judge_cache", default=os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"))
    ap.add_argument("--stored_roots_file", default=os.path.join(PROJ, "runs_combined", "phase2", "roots.txt"))
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out_md", default="")
    a = ap.parse_args()
    if a.pilot_root:
        p = pilot_section(a.pilot_root)
        md = pilot_md(p)
        print(md)
        out = a.out_md or os.path.join(HERE, "lcb_pilot.md")
        open(out, "w", encoding="utf-8").write(md)
        json.dump(p, open(out.replace(".md", ".json"), "w"), indent=1)
        return
    if not a.lcb_root:
        raise SystemExit("give --lcb_root (the full run) or --pilot_root")
    gold = json.load(open(a.gold_check)) if a.gold_check else None
    sjm = judge_map([a.stored_judge_cache])
    roots = open(a.stored_roots_file).read().split()
    r = analyse(a.lcb_root, gold, lambda: stored_arrays(roots, sjm), boot=a.boot)
    md = to_md(r)
    print(md)
    out = a.out_md or os.path.join(HERE, "lcb_results.md")
    open(out, "w", encoding="utf-8").write(md)
    json.dump(r, open(out.replace(".md", ".json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
