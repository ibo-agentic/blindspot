"""Mixed task (DECISION_RULES_AMENDMENT_5.md, frozen 2026-12-05): applies the amendment's rules mechanically. Written before any mixed-task result exists.

  pilot  : `pilot_section` -- per model, ONLY: valid % (terse, cot), the share of items unanimous-wrong on terse samples 1-8 (strict / v2; no judge), and the amendment-4
           reasoning check on the cot replies. It never computes broken, repaired, or anything from the cot fates (a test checks the output has no such field).
  gates  : G1 reasoning check (amendment 4: median cot reply >= 40 tokens and >= 50% of replies with >= 40 tokens before the ANSWER line) per model on the mixed cot
           run; G2 judge audit (mixed_audit.py: weighted false-accept > 10% -> v2 is the MAIN grader, v2+judge the sensitivity row); G3 >= 30 selected items per model (main grader).
           G1 failing (either model) -> NOT INTERPRETED. G3: if ONE model has < 30 selected items, H1 and H2 are evaluated on the OTHER model only, labelled 'single-model', and the
           outcome is capped at PARTIAL (never SUPPORTS; FAILS and UNDERPOWERED stay). If BOTH models have < 30, the outcome is UNDERPOWERED.
  rows   : primary grading is STRICT parsing, as registered. Pre-specified sensitivity rows: the other grader, and FINISHED-ONLY repaired (selected items whose cot fate is not
           low_valid; the control on the same items; applied to the mixed items and, for H2, to the stored trivia and computing arrays too). Exploratory (no outcome label): LENIENT
           parsing of the stored replies (fates and single-hop tags only; the SELECTION stays the registered strict one, because lenient-selected items have no cot run).
           Valid terse / cot % are printed beside every Llama number.
  H1     : within-task, format held fixed. Among the selected unanimous-wrong mixed items (terse samples 1-8, main grader), repaired is higher when BOTH single-hop facts
           are known than when at least one is not. Known = the hop's gold is the STRICT-PLURALITY answer of 16 terse samples of the single-hop question (exp1._fate with
           min_valid 12 = 'maj_correct'; a hop with < 12 valid samples is not known). Single-hop questions were asked only for the selected items (v2-strict superset).
           repaired = share maj_correct under cot (samples 9-16) minus the share under the terse control (samples 9-16), among the items of the group.
           Difference D = repaired(both known) - repaired(not both known), pooled = mean of the two models' D; CI: item bootstrap per model (selection re-applied), 2000 draws,
           seed 0, percentile. SUPPORTS: pooled D > 0, CI lower > 0, D > 0 in each model. PARTIAL: pooled D > 0 otherwise. FAILS: pooled D <= 0.
           UNDERPOWERED (replaces the outcome): fewer than 20 items pooled in either group. Items whose first-fact subject is not the entity the question names
           (template_ok false) or without both single-hop runs are untagged and excluded; they are counted.
  H2     : trivia < mixed < computing, each model against its OWN stored trivia (terse `direct`, same grader as the mixed main grader) and its own computing mean
           (gsm8k, CRUXEval; strict). Unpaired item bootstrap per task and model as the ordering test of paper_analysis.py. G_T = repaired(mixed) - repaired(trivia), G_C =
           repaired(computing) - repaired(mixed), pooled = mean over the two models. SUPPORTS: both pooled gaps > 0 with CI lower > 0 and trivia < mixed < computing in each
           model; PARTIAL: both pooled gaps > 0 otherwise; FAILS: either pooled gap <= 0.
usage: python runs_combined/mechanism/mixed_analysis.py --mixed_root <unzipped runs_MIXED> --judge_cache <runs_MIXED/judge/judge_cache.json> [--audit <audit_score.json>]
                                                        [--stored_judge_cache <earlier Llama judge_cache.json>] [--out_md mixed_results.md]
       python runs_combined/mechanism/mixed_analysis.py --pilot_root <unzipped runs_MIXED_PILOT> [--out_md mixed_pilot.md]"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
sys.path.insert(0, HERE)
import exp1  # noqa: E402
import third_family_analysis as TF  # noqa: E402   (read-only: its reasoning_check is the amendment-4 definition)

MODELS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
MIN_SEL, MIN_GROUP, BOOT, SEED, FA_MAX = 30, 20, 2000, 0, 0.10
MC = exp1.FATES.index("maj_correct")
HOP_MIN_VALID = 12
STORED_STYLES = {"Qwen2.5": {"gsm8k": "direct", "cruxeval": "default", "trivia": "direct"}, "Llama": {"gsm8k": "direct", "cruxeval": "direct", "trivia": "direct"}}
FAM = {"Qwen2.5-7B-Instruct": "Qwen2.5", "Llama-3.1-8B-Instruct": "Llama"}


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
        dt, dc = (os.path.join(pilot_root, f"{tag}__mixed__{s}") for s in ("direct", "cot"))
        (ct, rt), (cc, rc) = load_run(dt), load_run(dc)
        if ct is None or cc is None:
            out[tag] = {"ran": False}
            continue
        kt, kc = exp1._keys_for(rt, "mixed", False, None), exp1._keys_for(rc, "mixed", False, None)
        n_t = sum(len(v) for v in kt.values())
        n_c = sum(len(v) for v in kc.values())
        uw = [r["id"] for r in rt if exp1._selected(kt[r["id"]][:8], r["truth"])]
        out[tag] = {"ran": True, "n_items": len(rt), "k": ct.get("k"), "valid_terse": round(sum(x is not None for v in kt.values() for x in v) / max(1, n_t), 4),
                    "valid_cot": round(sum(x is not None for v in kc.values() for x in v) / max(1, n_c), 4),
                    "n_unanimous_wrong_terse_1_8_strict": len(uw), "unanimous_wrong_rate_strict": round(len(uw) / max(1, len(rt)), 4),
                    "reasoning_check": TF.reasoning_check(rc), "canary": (ct.get("sampler") or {}).get("canary"),
                    "mixed_pool_sha256": ct.get("mixed_pool_sha256"), "exp1_sha256": ct.get("exp1_sha256")}
    return out


def pilot_md(p):
    L = ["# Mixed task pilot (reported quantities only)", "",
         "Reported: valid %, the unanimous-wrong selection rate on terse samples 1-8 (strict / v2 grader, no judge: an UPPER bound of the v2+judge rate), the amendment-4 reasoning check.",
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
def arrays_mixed(root, tag, grader, jm, lenient=False):
    """Split-half arrays of the mixed task of one model (selected on terse 1-8; control = terse 9-16; cot = cot 9-16) plus the single-hop tag per item
    (1 both facts known, 0 at least one not known, -1 untagged). grader: 'v2' | 'v2+judge'."""
    ct, rt = load_run(os.path.join(root, f"{tag}__mixed__direct"))
    cc, rc = load_run(os.path.join(root, f"{tag}__mixed__cot"))
    if ct is None or cc is None:
        return None
    j = jm if grader == "v2+judge" else None
    kt, kc = exp1._keys_for(rt, "mixed", False, None, judge=j), exp1._keys_for(rc, "mixed", False, None, judge=j)
    truth = {r["id"]: r["truth"] for r in rt}
    ids = [r["id"] for r in rt if r["id"] in kc]
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")                   # selection: always the registered (strict) parsing
    valid = {"terse": _valid_share(kt), "cot": _valid_share(kc)}
    if lenient:                                                                       # exploratory: control / cot fates and hop tags re-read with lenient parsing
        kt_l, kc_l = exp1._keys_for(rt, "mixed", True, None, judge=j), exp1._keys_for(rc, "mixed", True, None, judge=j)
        _, ctrl, cot = exp1.split_half_arrays(kt_l, kc_l, truth, ids, "b")
        valid = {"terse": _valid_share(kt_l), "cot": _valid_share(kc_l)}
    tags = np.full(len(ids), -1)
    ch, rh = load_run(os.path.join(root, f"{tag}__mixedhop__direct"))
    n_untag_template = 0
    if ch is not None:
        kh = exp1._keys_for(rh, "mixedhop", lenient, None, judge=j)
        hop = {r["id"]: r for r in rh}
        for n, i in enumerate(ids):
            q = i[len("mixed_"):]
            h1, h2 = hop.get(f"mixedhop_{q}_h1"), hop.get(f"mixedhop_{q}_h2")
            if h1 is None or h2 is None:
                continue
            if not (h1["meta"].get("template_ok") and h2["meta"].get("template_ok")):
                n_untag_template += 1
                continue
            known = [exp1._fate(kh[h["id"]], h["truth"], min_valid=HOP_MIN_VALID) == "maj_correct" for h in (h1, h2)]
            tags[n] = 1 if all(known) else 0
    sc = [r for r in rc]
    return {"ids": ids, "sel": sel.astype(float), "ctrl": ctrl, "cot": cot, "g": np.arange(len(ids)), "tag": tags, "n_terse": len(rt), "n_cot": len(rc),
            "n_untagged_template": n_untag_template, "system_in_user": bool(ct.get("system_in_user") or cc.get("system_in_user")),
            "cot_rows": sc, "mixed_pool_sha256": ct.get("mixed_pool_sha256"), "valid": valid}


def _valid_share(keys):
    n = sum(len(v) for v in keys.values())
    return float(sum(x is not None for v in keys.values() for x in v) / n) if n else float("nan")


def finished_only(a):
    """The main paper's definition: keep the selected items whose cot fate is not low_valid; the terse control is then read on the same items."""
    return {**a, "sel": a["sel"] * (a["cot"] != exp1.FATES.index("low_valid"))}


def repaired(a, w, mask=None):
    s = w * a["sel"] * (1.0 if mask is None else mask)
    n = s.sum()
    return float("nan") if n == 0 else float(((s * (a["cot"] == MC)).sum() - (s * (a["ctrl"] == MC)).sum()) / n)


def boot_w(a, rng):
    ng = int(a["g"].max()) + 1
    return np.bincount(rng.integers(0, ng, ng), minlength=ng)[a["g"]].astype(float)


# ------------------------------------------------------------------ H1
def h1_analysis(A, boot=BOOT, seed=SEED):
    """A: {model: arrays with 'tag'}. Returns the H1 numbers and outcome (before the gates)."""
    rng = np.random.default_rng(seed)
    tags = {m: a for m, a in A.items() if a is not None}
    pt, counts = {}, {}
    for m, a in tags.items():
        one = np.ones(len(a["sel"]))
        g1, g0 = (a["tag"] == 1).astype(float), (a["tag"] == 0).astype(float)
        counts[m] = {"both_known": int((a["sel"] * g1).sum()), "not_both_known": int((a["sel"] * g0).sum()), "untagged_selected": int((a["sel"] * (a["tag"] < 0)).sum()),
                     "selected": int(a["sel"].sum())}
        pt[m] = {"both_known": repaired(a, one, g1), "not_both_known": repaired(a, one, g0)}
        pt[m]["D"] = pt[m]["both_known"] - pt[m]["not_both_known"]
    pooled_counts = {k: sum(c[k] for c in counts.values()) for k in ("both_known", "not_both_known", "untagged_selected", "selected")}
    D = float(np.mean([pt[m]["D"] for m in tags]))
    dm = {m: [] for m in tags}
    for _ in range(boot):
        for m, a in tags.items():
            w = boot_w(a, rng)
            dm[m].append(repaired(a, w, (a["tag"] == 1).astype(float)) - repaired(a, w, (a["tag"] == 0).astype(float)))
    pooled = np.mean([np.array(dm[m]) for m in tags], axis=0)
    ci = ci_of(pooled)
    under = pooled_counts["both_known"] < MIN_GROUP or pooled_counts["not_both_known"] < MIN_GROUP
    if np.isnan(D):
        outcome = "UNDERPOWERED (a group is empty in a model)" if under else "NOT EVALUABLE"
    elif under:
        outcome = f"UNDERPOWERED (a group has < {MIN_GROUP} items pooled: both known {pooled_counts['both_known']}, not both known {pooled_counts['not_both_known']})"
    elif D <= 0:
        outcome = "FAILS (pooled difference <= 0)"
    elif ci[0] > 0 and all(pt[m]["D"] > 0 for m in tags):
        outcome = "SUPPORTS"
    else:
        why = (["the CI lower bound is <= 0"] if ci[0] <= 0 else []) + (["a model is not positive: " + ", ".join(m for m in tags if not pt[m]["D"] > 0)] if not all(pt[m]["D"] > 0 for m in tags) else [])
        outcome = "PARTIAL (pooled difference > 0; " + "; ".join(why) + ")"
    return {"outcome": outcome, "D_pooled": D, "D_ci": ci, "per_model": pt, "counts": counts, "counts_pooled": pooled_counts, "underpowered": bool(under)}


# ------------------------------------------------------------------ H2
def h2_analysis(M, T, C, boot=BOOT, seed=SEED):
    """M: {model: mixed arrays}; T: {model: stored trivia arrays}; C: {model: {'gsm8k': arrays, 'cruxeval': arrays}} (each model against its OWN stored runs)."""
    rng = np.random.default_rng(seed)
    models = [m for m in M if M[m] is not None]
    pt, draws = {}, {}
    for m in models:
        one = lambda a: np.ones(len(a["sel"]))
        rm, rt = repaired(M[m], one(M[m])), repaired(T[m], one(T[m]))
        rc = float(np.mean([repaired(C[m][t], one(C[m][t])) for t in ("gsm8k", "cruxeval")]))
        pt[m] = {"mixed": rm, "trivia": rt, "computing": rc, "G_T": rm - rt, "G_C": rc - rm, "order_ok": bool(rt < rm < rc)}
        d = {"mixed": [], "trivia": [], "computing": []}
        for _ in range(boot):
            d["mixed"].append(repaired(M[m], boot_w(M[m], rng)))
            d["trivia"].append(repaired(T[m], boot_w(T[m], rng)))
            d["computing"].append(np.mean([repaired(C[m][t], boot_w(C[m][t], rng)) for t in ("gsm8k", "cruxeval")]))
        draws[m] = {k: np.array(v) for k, v in d.items()}
    gT, gC = float(np.mean([pt[m]["G_T"] for m in models])), float(np.mean([pt[m]["G_C"] for m in models]))
    gT_ci = ci_of(np.mean([draws[m]["mixed"] - draws[m]["trivia"] for m in models], axis=0))
    gC_ci = ci_of(np.mean([draws[m]["computing"] - draws[m]["mixed"] for m in models], axis=0))
    if gT <= 0:
        outcome = "FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)"
    elif gC <= 0:
        outcome = "FAILS-high (G_C <= 0: mixed is at least as repairable as computing)"
    elif gT_ci[0] > 0 and gC_ci[0] > 0 and all(pt[m]["order_ok"] for m in models):
        outcome = "SUPPORTS"
    else:
        why = (["a gap CI lower bound is <= 0"] if gT_ci[0] <= 0 or gC_ci[0] <= 0 else []) + (["a model breaks the order: " + ", ".join(m for m in models if not pt[m]["order_ok"])] if not all(pt[m]["order_ok"] for m in models) else [])
        outcome = "PARTIAL (order holds in the pooled point estimates; " + "; ".join(why) + ")"
    return {"outcome": outcome, "G_T": gT, "G_T_ci": gT_ci, "G_C": gC, "G_C_ci": gC_ci, "per_model": pt,
            "pooled": {k: float(np.mean([pt[m][k] for m in models])) for k in ("mixed", "trivia", "computing")}}


# ------------------------------------------------------------------ stored runs (trivia, gsm8k, CRUXEval) for H2
def stored_arrays(roots, jm, grader):
    """{model: (trivia arrays, {'gsm8k': ..., 'cruxeval': ...})} from the stored runs, built exactly like paper_analysis.arrays (trivia graded with `grader`, computing strict)."""
    loaded = exp1._discover_runs([os.path.join(PROJ, r) if not os.path.isabs(r) else r for r in roots])
    pairs = {}
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
        fam = "Llama" if "llama" in m.lower() else "Qwen2.5" if "qwen2.5" in m.lower() else None
        if fam:
            pairs.setdefault((fam, t, s1), (cfg_t, rows_t, cfg_c, rows_c))

    def arr(fam, t):
        cfg_t, rows_t, cfg_c, rows_c = pairs[(fam, t, STORED_STYLES[fam][t])]
        j = jm if (t == "trivia" and grader == "v2+judge") else None
        am = exp1._maybe_alias_map([("", "", cfg_t, rows_t)])
        kt = exp1._keys_for(rows_t, t, False, am, judge=j)
        kc = exp1._keys_for(rows_c, t, False, exp1._maybe_alias_map([("", "", cfg_c, rows_c)]), judge=j)
        cm = {r["id"] for r in rows_c}
        ids = [r["id"] for r in rows_t if r["id"] in cm]
        truth = {r["id"]: r["truth"] for r in rows_t}
        grp = {r["id"]: r["group"] for r in rows_t}
        sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
        return {"ids": ids, "sel": sel.astype(float), "ctrl": ctrl, "cot": cot, "g": np.unique([grp[i] for i in ids], return_inverse=True)[1]}

    out = {}
    for tag, fam in FAM.items():
        out[tag] = (arr(fam, "trivia"), {"gsm8k": arr(fam, "gsm8k"), "cruxeval": arr(fam, "cruxeval")})
    return out


# ------------------------------------------------------------------ gates and the full analysis
def gates(A, audit=None):
    """A: {model: arrays under the grader whose selection is counted}."""
    g = {"G1_reasoning": {}, "G3_selected": {}}
    for m, a in A.items():
        g["G1_reasoning"][m] = TF.reasoning_check(a["cot_rows"]) if a is not None else {"pass": False, "n_replies": 0}
        g["G3_selected"][m] = int(a["sel"].sum()) if a is not None else 0
    g["G1_pass"] = all(v.get("pass") for v in g["G1_reasoning"].values()) and len(g["G1_reasoning"]) == len(MODELS)
    g["G3_underpowered_models"] = [m for m, n in g["G3_selected"].items() if n < MIN_SEL]
    n_under = len(g["G3_underpowered_models"])
    g["G3_mode"] = "both-models" if n_under == 0 else ("single-model" if n_under == 1 else "underpowered")
    g["evaluated_models"] = [m for m in A if m not in g["G3_underpowered_models"]] if n_under < 2 else list(A)
    fa = None if audit is None else audit.get("weighted_false_accept")
    g["G2_false_accept"] = fa
    g["main_grader"] = main_grader(audit)
    g["G2_note"] = ("no audit result given: the main grader is v2+judge PROVISIONALLY" if fa is None else
                    f"weighted false-accept {100 * fa:.1f}% {'>' if fa > FA_MAX else '<='} {100 * FA_MAX:.0f}%: main grader {g['main_grader']}")
    return g


def main_grader(audit):
    fa = None if audit is None else audit.get("weighted_false_accept")
    return "v2" if (fa is not None and fa > FA_MAX) else "v2+judge"


def apply_gates(raw, gt):
    """The verdict that follows from a raw H1 / H2 outcome under the gates (G1, then the single-model / both-underpowered rule of G3)."""
    if not gt["G1_pass"]:
        return "NOT INTERPRETED (reasoning check failed: " + ", ".join(m for m, v in gt["G1_reasoning"].items() if not v.get("pass")) + ")"
    if gt["G3_mode"] == "underpowered":
        return f"UNDERPOWERED (both models have < {MIN_SEL} selected: " + ", ".join(f"{m} {gt['G3_selected'][m]}" for m in gt["G3_underpowered_models"]) + ")"
    if gt["G3_mode"] == "single-model":
        m, out = gt["evaluated_models"][0], gt["G3_underpowered_models"][0]
        if raw.startswith("SUPPORTS"):
            raw = "PARTIAL (capped: the rule gives SUPPORTS on one model only)"
        return f"{raw} - single-model: {m} only ({out} has {gt['G3_selected'][out]} < {MIN_SEL} selected)"
    return raw


def evaluate(A, S, models, boot=BOOT, seed=SEED):
    """H1 (and H2 if the stored arrays S are given) on `models` only."""
    r = {"h1": h1_analysis({m: A[m] for m in models}, boot, seed)}
    if S is not None:
        r["h2"] = h2_analysis({m: A[m] for m in models}, {m: S[m][0] for m in models}, {m: S[m][1] for m in models}, boot, seed)
    return r


def analyse(mixed_root, jm, audit=None, stored_loader=None, boot=BOOT, seed=SEED):
    """Both graders are computed; the MAIN one (gate G2) decides the outcome, the other is a sensitivity row. stored_loader(grader) -> stored_arrays() result."""
    res = {"graders": {}}
    A = {g: {m: arrays_mixed(mixed_root, m, g, jm) for m in MODELS} for g in ("v2", "v2+judge")}
    main = main_grader(audit)
    gt = gates(A[main], audit)
    complete = all(A[main][m] is not None for m in MODELS)
    models = [m for m in gt["evaluated_models"] if A[main][m] is not None]
    for g in ("v2", "v2+judge"):
        r = {"h1": {"outcome": "NOT EVALUABLE (runs missing)"}}
        if complete:
            r = evaluate(A[g], stored_loader(g) if stored_loader is not None else None, models, boot, seed)
        r["n_selected"] = {m: (int(A[g][m]["sel"].sum()) if A[g][m] is not None else 0) for m in MODELS}
        res["graders"][g] = r
    res["gates"] = gt
    res["main_grader"] = main
    res["outcome"] = {h: apply_gates(res["graders"][main].get(h, {}).get("outcome", "NOT RUN"), gt) for h in ("h1", "h2")}
    if complete:
        S = stored_loader(main) if stored_loader is not None else None
        FA = {m: finished_only(A[main][m]) for m in MODELS}
        FS = None if S is None else {m: (finished_only(S[m][0]), {t: finished_only(a) for t, a in S[m][1].items()}) for m in MODELS}
        fin = evaluate(FA, FS, models, boot, seed)
        fin["n_selected"] = {m: int(FA[m]["sel"].sum()) for m in MODELS}
        fin["outcome"] = {h: apply_gates(fin[h]["outcome"], gt) for h in ("h1", "h2") if h in fin}
        res["finished_only"] = fin
        LA_ = {m: arrays_mixed(mixed_root, m, main, jm, lenient=True) for m in MODELS}
        h1l = h1_analysis({m: LA_[m] for m in models}, boot, seed)
        h1l.pop("outcome")                                                              # exploratory: numbers only, no verdict
        res["lenient_exploratory"] = {"h1": h1l, "valid": {m: LA_[m]["valid"] for m in MODELS},
                                      "repaired": {m: repaired(LA_[m], np.ones(len(LA_[m]["sel"]))) for m in MODELS}}
    res["valid"] = {m: (A[main][m]["valid"] if A[main][m] is not None else None) for m in MODELS}
    res["items"] = {m: {"n_terse": A[main][m]["n_terse"], "n_cot": A[main][m]["n_cot"], "untagged_template": A[main][m]["n_untagged_template"],
                        "pool_sha256": A[main][m]["mixed_pool_sha256"], "system_in_user": A[main][m]["system_in_user"]} if A[main][m] is not None else None for m in MODELS}
    return res


def to_md(r):
    p = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.1f}"
    gt = r["gates"]
    llama = next(m for m in MODELS if m.startswith("Llama"))
    v = (r.get("valid") or {}).get(llama)
    note = f"Llama valid: terse {100 * v['terse']:.1f}%, cot {100 * v['cot']:.1f}%" if v else "Llama valid: not run"

    def rows(block, label):
        out = []
        h1, h2 = block.get("h1", {}), block.get("h2")
        if "D_pooled" in h1:
            if "outcome" in h1:
                out.append(f"* H1 {label}: {h1['outcome']}")
            out += [f"  * difference both-known minus not-both-known: pooled {p(h1['D_pooled'])} pp [{p(h1['D_ci'][0])}, {p(h1['D_ci'][1])}]", f"  * counts pooled: {h1['counts_pooled']}"]
            out += [f"  * {m}: {h1['counts'][m]}; repaired both known {p(x['both_known'])}, not both known {p(x['not_both_known'])}, D {p(x['D'])} pp" for m, x in h1["per_model"].items()]
        if h2:
            out += [f"* H2 {label}: {h2['outcome']}", f"  * pooled repaired: trivia {p(h2['pooled']['trivia'])}, mixed {p(h2['pooled']['mixed'])}, computing {p(h2['pooled']['computing'])} pp",
                    f"  * G_T = mixed - trivia: {p(h2['G_T'])} pp [{p(h2['G_T_ci'][0])}, {p(h2['G_T_ci'][1])}]; G_C = computing - mixed: {p(h2['G_C'])} pp [{p(h2['G_C_ci'][0])}, {p(h2['G_C_ci'][1])}]"]
            out += [f"  * {m}: trivia {p(x['trivia'])}, mixed {p(x['mixed'])}, computing {p(x['computing'])}; order {'holds' if x['order_ok'] else 'BROKEN'}" for m, x in h2["per_model"].items()]
        return out

    L = ["# Mixed task: results (amendment 5)", "", f"* **H1 (primary): {r['outcome']['h1']}**", f"* **H2 (secondary): {r['outcome']['h2']}**",
         f"* Main grader: **{r['main_grader']}** ({gt['G2_note']}), strict parsing; the other grader is a sensitivity row.",
         f"* Models evaluated: {', '.join(gt['evaluated_models'])} ({gt['G3_mode']}).", "", "## Valid samples (strict parsing)"]
    L += [f"* {m}: terse {100 * x['terse']:.1f}%, cot {100 * x['cot']:.1f}%" if x else f"* {m}: not run" for m, x in (r.get("valid") or {}).items()]
    L += ["", "## Gates", f"* G1 reasoning check (amendment 4): {'PASS' if gt['G1_pass'] else 'FAIL'}"]
    L += [f"  * {m}: {x}" for m, x in gt["G1_reasoning"].items()]
    L += [f"* G3 selected items per model (>= {MIN_SEL} needed): " + "; ".join(f"{m} {n}" for m, n in gt["G3_selected"].items())]
    for g, block in r["graders"].items():
        L += ["", f"## Grader {g} ({'MAIN' if g == r['main_grader'] else 'sensitivity'}); raw rule outcomes before the gates", "* selected per model: " + "; ".join(f"{m} {n}" for m, n in block["n_selected"].items())]
        L += rows(block, f"(grader {g})")
    if "finished_only" in r:
        f = r["finished_only"]
        L += ["", "## Sensitivity: finished-only repaired (selected items whose cot fate is not low_valid; control on the same items)", "* selected per model: " + "; ".join(f"{m} {n}" for m, n in f["n_selected"].items())]
        L += [f"* {h.upper()} verdict after the gates: {o}" for h, o in f["outcome"].items()] + rows(f, "(finished-only, raw)")
    if "lenient_exploratory" in r:
        e = r["lenient_exploratory"]
        L += ["", "## Exploratory: lenient parsing of the stored replies (no outcome; selection unchanged)"]
        L += [f"* {m}: lenient valid terse {100 * e['valid'][m]['terse']:.1f}%, cot {100 * e['valid'][m]['cot']:.1f}%; repaired {p(e['repaired'][m])} pp" for m in e["repaired"]]
        L += rows({"h1": e["h1"]}, "(lenient)")
    L += ["", "## Items"] + [f"* {m}: {x}" for m, x in r["items"].items()]
    # valid terse / cot % beside every Llama number: every line that names Llama, and every pooled line that includes Llama
    with_llama = llama in gt["evaluated_models"]
    out = []
    for line in L:
        names_llama = llama in line
        pooled = with_llama and (" pp" in line or "pooled" in line or line.startswith(("* **H1", "* **H2")))
        out.append(f"{line} ({note})" if (names_llama or pooled) and note not in line and f"* {llama}: terse" not in line else line)
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixed_root", default="")
    ap.add_argument("--pilot_root", default="")
    ap.add_argument("--judge_cache", default="")
    ap.add_argument("--audit", default="", help="mixed_audit.py score output (JSON with weighted_false_accept)")
    ap.add_argument("--stored_judge_cache", default=os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"))
    ap.add_argument("--stored_roots_file", default=os.path.join(PROJ, "runs_combined", "phase2", "roots.txt"))
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out_md", default="")
    a = ap.parse_args()
    if a.pilot_root:
        p = pilot_section(a.pilot_root)
        md = pilot_md(p)
        print(md)
        open(a.out_md or os.path.join(HERE, "mixed_pilot.md"), "w", encoding="utf-8").write(md)
        json.dump(p, open((a.out_md or os.path.join(HERE, "mixed_pilot.md")).replace(".md", ".json"), "w"), indent=1)
        return
    if not a.mixed_root:
        raise SystemExit("give --mixed_root (the full run) or --pilot_root")
    jm = judge_map([a.judge_cache])
    sjm = judge_map([a.stored_judge_cache])
    audit = json.load(open(a.audit)) if a.audit else None
    roots = open(a.stored_roots_file).read().split()
    r = analyse(a.mixed_root, jm, audit, lambda g: stored_arrays(roots, sjm, g), boot=a.boot)
    md = to_md(r)
    print(md)
    out = a.out_md or os.path.join(HERE, "mixed_results.md")
    open(out, "w", encoding="utf-8").write(md)
    json.dump(r, open(out.replace(".md", ".json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
