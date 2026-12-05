"""LiveCodeBench code execution (DECISION_RULES_AMENDMENT_6.md, frozen 2026-12-05): applies the amendment's rules mechanically. Written before any LiveCodeBench full-run result.

  pilot  : `pilot_section` -- per model, ONLY: valid % (terse, cot), the share of items unanimous-wrong on terse samples 1-8 (strict grader: the selection rate), and the amendment-4
           reasoning check on the cot replies. It never computes broken, repaired, or anything from the cot fates (a test checks the output has no such field).
  model  : the full run is Qwen2.5-7B-Instruct ONLY (Llama had 1 of 100 selected in the pilot).
  gates  : G1 reasoning check (amendment 4: median cot reply >= 40 tokens and >= 50% of replies with >= 40 tokens before the ANSWER line) on the LiveCodeBench cot run;
           G2 gold outputs: the grader accepted 100% of the 479 gold outputs and rejected the shuffled-wrong control (exp1.lcb_gold_check, saved as lcb_gold_check.json);
           G3 >= 30 selected items. G1 or G2 failing -> NOT INTERPRETED. G3 failing -> UNDERPOWERED (replaces the outcome). The numbers are always reported.
  H3     : gap = repaired(LiveCodeBench) - repaired(own stored trivia, v2+judge, terse `direct` cell). repaired = share of selected items (unanimous-wrong on terse samples 1-8,
           strict) whose cot samples 9-16 are majority-correct (exp1._fate) minus the same share for terse samples 9-16 (the control). CI: unpaired bootstrap as the ordering test of
           paper_analysis.py: LiveCodeBench PROBLEMS (question_id) and trivia items resampled independently, the selection re-applied, 2000 draws, seed 0, percentile.
           FAILS: gap <= 0. PARTIAL (single-model): CI lower bound > 0. INCONCLUSIVE: gap > 0 and CI lower bound <= 0. Never SUPPORTS.
  sensitivity (pre-specified): finished-only repaired = selected items whose cot fate is not low_valid, control on the same items (amendment 5 / main paper), LiveCodeBench and trivia.
  interpretation (fixed in the amendment; only when G1, G2, G3 pass): PARTIAL (single-model) -> "single-model evidence consistent with computing vs facts"; FAILS -> "slip vs missing
           capability (fact or skill)"; otherwise neither.
  exploratory (no outcome label): repaired by source difficulty (easy vs medium; HARD IS COUNTS ONLY), LiveCodeBench vs CRUXEval, the gap without bool-valued answers.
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

MODELS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")          # the pilot ran both
MODEL = "Qwen2.5-7B-Instruct"                                     # the full run and H3: this model only
MIN_SEL, BOOT, SEED = 30, 2000, 0
N_ITEMS = 479
MC = exp1.FATES.index("maj_correct")
STORED_STYLES = {"Qwen2.5": {"cruxeval": "default", "trivia": "direct"}, "Llama": {"cruxeval": "direct", "trivia": "direct"}}
FAM = {"Qwen2.5-7B-Instruct": "Qwen2.5", "Llama-3.1-8B-Instruct": "Llama"}
SENT_PARTIAL = "single-model evidence consistent with computing vs facts"
SENT_FAILS = "slip vs missing capability (fact or skill)"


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
            "n_terse": len(rt), "n_cot": len(rc),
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
def finished_only(a):
    """The definition of amendment 5 and the main paper: keep the selected items whose cot fate is not low_valid; the terse control is then read on the same items."""
    return {**a, "sel": a["sel"] * (a["cot"] != exp1.FATES.index("low_valid"))}


def h3_analysis(L, T, boot=BOOT, seed=SEED):
    """L: LiveCodeBench arrays of the one model (with gidx); T: its stored trivia arrays (v2+judge, `direct`). Returns the gap, its CI and the outcome (before the gates)."""
    rng = np.random.default_rng(seed)
    G = int(L["gidx"].max()) + 1
    one = lambda a: np.ones(len(a["sel"]))
    rl, rt = repaired(L, one(L)), repaired(T, one(T))
    draws = []
    for _ in range(boot):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        draws.append(repaired(L, lcb_w(L, counts)) - repaired(T, boot_w(T, rng)))
    gap = float(rl - rt)
    ci = ci_of(draws)
    if np.isnan(gap):
        outcome = "NOT EVALUABLE (no selected items)"
    elif gap <= 0:
        outcome = "FAILS (gap <= 0)"
    elif ci[0] > 0:
        outcome = "PARTIAL (single-model)"
    else:
        outcome = "INCONCLUSIVE (gap > 0 but the CI crosses 0)"
    return {"outcome": outcome, "gap": gap, "gap_ci": ci, "lcb": rl, "trivia": rt, "n_selected": int(L["sel"].sum()), "n_selected_trivia": int(T["sel"].sum())}


def apply_gates(raw, gt):
    """The verdict from a raw outcome under the gates: G2, then G1, then G3 (< 30 selected replaces the outcome)."""
    if not gt["G2_pass"]:
        return f"NOT INTERPRETED (G2 failed: {gt['G2_note']})"
    if not gt["G1_pass"]:
        return "NOT INTERPRETED (reasoning check failed)"
    if gt["G3_underpowered"]:
        return f"UNDERPOWERED ({gt['G3_selected']} < {MIN_SEL} selected)"
    return raw


def interpretation(outcome):
    """The phrase fixed in the amendment for this verdict ('' when none applies)."""
    if outcome.startswith("FAILS"):
        return SENT_FAILS
    if outcome == "PARTIAL (single-model)":
        return SENT_PARTIAL
    return ""


# ------------------------------------------------------------------ exploratory (no outcome labels)
def explore(L, C, T, boot=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    G = int(L["gidx"].max()) + 1
    out = {"difficulty": {"counts": {}, "rows": {}}}
    for d in ("easy", "medium", "hard"):                                              # counts for all three; repaired for easy and medium ONLY
        m_ = L["difficulty"] == d
        out["difficulty"]["counts"][d] = {"items": int(m_.sum()), "problems": len({g for g, x in zip(L["group"], m_) if x}), "selected": int((L["sel"] * m_).sum())}
    masks = {d: (L["difficulty"] == d).astype(float) for d in ("easy", "medium")}
    one = np.ones(len(L["sel"]))
    pt = {d: repaired(L, one, masks[d]) for d in masks}
    dr = {d: [] for d in masks}
    cr = []
    for _ in range(boot):
        w = lcb_w(L, np.bincount(rng.integers(0, G, G), minlength=G))
        for d in masks:
            dr[d].append(repaired(L, w, masks[d]))
        cr.append(repaired(L, w) - repaired(C, boot_w(C, rng)))
    out["difficulty"]["rows"] = {d: {"repaired": pt[d], "ci": ci_of(dr[d])} for d in masks}
    out["difficulty"]["easy_minus_medium"] = {"value": float(pt["easy"] - pt["medium"]), "ci": ci_of(np.array(dr["easy"]) - np.array(dr["medium"]))}
    rc_ = repaired(C, np.ones(len(C["sel"])))
    out["vs_cruxeval"] = {"lcb": repaired(L, one), "cruxeval": rc_, "gap": repaired(L, one) - rc_, "gap_ci": ci_of(cr)}
    nb = h3_analysis(masked(L, (~L["is_bool"]).astype(float)), T, boot, seed)
    nb.pop("outcome")                                                                 # exploratory: numbers only
    out["no_bool_gap"] = nb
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
def gates(a, gold_check):
    g = {"G1_reasoning": TF.reasoning_check(a["cot_rows"]) if a is not None else {"pass": False, "n_replies": 0}, "G3_selected": int(a["sel"].sum()) if a is not None else 0}
    g["G1_pass"] = bool(g["G1_reasoning"].get("pass"))
    g["G3_underpowered"] = g["G3_selected"] < MIN_SEL
    gc = gold_check or {}
    g["G2_pass"] = bool(gc.get("passed")) and gc.get("gold_accepted") == gc.get("n_items") == N_ITEMS and not gc.get("control_accepted") and gc.get("control_n") == N_ITEMS
    g["G2_note"] = ("no gold-check result given" if not gold_check else
                    f"gold accepted {gc.get('gold_accepted')} of {gc.get('n_items')}, shuffled-wrong control rejected {gc.get('control_rejected')} of {gc.get('control_n')}")
    return g


def analyse(lcb_root, gold_check, stored_loader, boot=BOOT, seed=SEED):
    """stored_loader() -> stored_arrays() result. Only MODEL is read; any other model's runs under lcb_root are ignored."""
    a = arrays_lcb(lcb_root, MODEL)
    gt = gates(a, gold_check)
    res = {"model": MODEL, "gates": gt}
    if a is None:
        res.update(h3={"outcome": "NOT EVALUABLE (runs missing)"}, outcome="NOT EVALUABLE (runs missing)", interpretation="")
        return res
    assign_problem_index({MODEL: a})
    T, C = stored_loader()[MODEL]
    res["h3"] = h3_analysis(a, T, boot, seed)
    res["outcome"] = apply_gates(res["h3"]["outcome"], gt)
    res["interpretation"] = interpretation(res["outcome"])
    fin = h3_analysis(finished_only(a), finished_only(T), boot, seed)
    fin["verdict"] = apply_gates(fin["outcome"], gt)
    res["finished_only"] = fin
    res["exploratory"] = explore(a, C, T, boot, seed)
    res["items"] = {"n_terse": a["n_terse"], "n_cot": a["n_cot"], "pool_sha256": a["lcb_pool_sha256"], "system_in_user": a["system_in_user"]}
    return res


def to_md(r):
    p = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.1f}"
    ci = lambda c: f"[{p(c[0])}, {p(c[1])}]"
    gt = r["gates"]
    L = ["# LiveCodeBench code execution: results (amendment 6)", "", f"* **H3 ({r['model']} only): {r['outcome']}**", f"* Interpretation: {r['interpretation'] or '(none applies)'}", "",
         "## Gates", f"* G1 reasoning check (amendment 4): {'PASS' if gt['G1_pass'] else 'FAIL'} {gt['G1_reasoning']}",
         f"* G2 gold outputs: {'PASS' if gt['G2_pass'] else 'FAIL'} ({gt['G2_note']})",
         f"* G3 selected items: {gt['G3_selected']}" + (" -> UNDERPOWERED" if gt["G3_underpowered"] else "")]
    h = r.get("h3", {})
    if "gap" in h:
        L += ["", "## H3 numbers", f"* gap (LiveCodeBench minus own stored trivia, v2+judge, `direct`): {p(h['gap'])} pp {ci(h['gap_ci'])}",
              f"* repaired: LiveCodeBench {p(h['lcb'])} pp (selected {h['n_selected']}), trivia {p(h['trivia'])} pp (selected {h['n_selected_trivia']})"]
    f = r.get("finished_only")
    if f:
        L += ["", "## Sensitivity: finished-only repaired (selected items whose cot fate is not low_valid; control on the same items)",
              f"* verdict after the gates: {f['verdict']}", f"* gap {p(f['gap'])} pp {ci(f['gap_ci'])}; LiveCodeBench {p(f['lcb'])} (selected {f['n_selected']}), trivia {p(f['trivia'])} (selected {f['n_selected_trivia']})"]
    e = r.get("exploratory")
    if e:
        L += ["", "## Exploratory only (no outcome label; not used by any rule)", "", "**By source difficulty** (hard: counts only)", "",
              "| difficulty | items | problems | selected | repaired [95% CI] |", "|---|---:|---:|---:|---|"]
        for d in ("easy", "medium", "hard"):
            c, row = e["difficulty"]["counts"][d], e["difficulty"]["rows"].get(d)
            L.append(f"| {d} | {c['items']} | {c['problems']} | {c['selected']} | " + (f"{p(row['repaired'])} {ci(row['ci'])}" if row else "(counts only)") + " |")
        em, x, nb = e["difficulty"]["easy_minus_medium"], e["vs_cruxeval"], e["no_bool_gap"]
        L += ["", f"* easy minus medium: {p(em['value'])} pp {ci(em['ci'])}",
              f"* LiveCodeBench vs CRUXEval (stored, strict): {p(x['lcb'])} vs {p(x['cruxeval'])}, gap {p(x['gap'])} pp {ci(x['gap_ci'])}",
              f"* gap without bool-valued answers: {p(nb['gap'])} pp {ci(nb['gap_ci'])}"]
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
