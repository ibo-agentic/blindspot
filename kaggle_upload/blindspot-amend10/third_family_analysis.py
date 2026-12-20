"""Third model family: applies DECISION_RULES.md section 2 mechanically (written before the THIRD results exist).

  smoke  : exp1.smoke_decision on every candidate's smoke runs (canary passes in every run; per task >= 90% valid terse and >= 80% valid cot
           samples); the chosen model = the first candidate (Mistral-7B-Instruct-v0.3, then Granite-3.1-8B-Instruct) that passes; checked against
           the notebook's smoke_decision.json when present.
  main   : per task (gsm8k, CRUXEval: strict; trivia, PopQA: v2+judge, v2 also reported) the split-half control exactly as in the master table:
           selected = unanimous-wrong on terse samples 1-8 (exp1._selected), control fate = terse samples 9-16, cot fate = cot samples 9-16 (exp1._fate),
           repaired = share maj_correct (cot) - share maj_correct (control) among the selected items; broken = the same for still_uw; finished-only too.
  rule   : repaired(computing) = mean(repaired gsm8k, repaired CRUXEval); G1 = computing - trivia, G2 = trivia - PopQA; 95% CIs by item bootstrap
           within each task (selection re-applied in every draw), 2000 draws, seed 0, percentile.
           REPLICATES: G1 > 0, G2 > 0 and both CI lower bounds > 0;  PARTIAL: G1 > 0 and G2 > 0, a CI lower bound <= 0;  FAILS: G1 <= 0 or G2 <= 0.
           A task with < 30 selected items is UNDERPOWERED (flagged everywhere; if trivia or PopQA is underpowered the outcome carries that label).
usage: python runs_combined/mechanism/third_family_analysis.py --third_root <unzipped runs_THIRD> [--smoke_root <unzipped runs_THIRD_SMOKE>]
           --judge_cache <earlier Llama judge_cache.json> [--judge_cache_new <runs_THIRD/judge/judge_cache.json>] [--out_md third_family_results.md]"""
import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1  # noqa: E402

CANDIDATES = ["mistralai/Mistral-7B-Instruct-v0.3", "ibm-granite/granite-3.1-8b-instruct"]
TASKS = ("gsm8k", "cruxeval", "trivia", "popqa")
COMPUTING = ("gsm8k", "cruxeval")
MIN_SEL, BOOT, SEED = 30, 2000, 0
MC, SU, LV = exp1.FATES.index("maj_correct"), exp1.FATES.index("still_uw"), exp1.FATES.index("low_valid")


def load_run(d):
    cp = os.path.join(d, "sample_config.json")
    return (json.load(open(cp)), exp1.load_samples(d)) if os.path.exists(cp) else (None, None)


def judge_map(paths):
    jm = {}
    for p in paths:
        if p and os.path.exists(p):
            for q, d in json.load(open(p, encoding="utf-8"))["verdicts"].items():
                jm.setdefault(q, set()).update(a for a, v in d.items() if v == "correct")
    return jm


# ---------------- smoke ----------------
def smoke_section(smoke_root):
    res, chosen = {}, None
    for m in CANDIDATES:
        tag = exp1.model_tag(m)
        mo = os.path.join(smoke_root, f"smoke_{tag}")
        if not os.path.isdir(mo):
            res[tag] = {"ran": False}
            continue
        rc = {}
        for t in TASKS:
            for kind, style in (("terse", "direct"), ("cot", "cot")):
                rc[(t, kind)] = load_run(os.path.join(mo, f"{tag}__{t}__{style}"))
        ok, per = exp1.smoke_decision(rc)
        nb = os.path.join(mo, f"smoke_decision_{tag}.json")
        nb_pass = json.load(open(nb)).get("pass") if os.path.exists(nb) else None
        res[tag] = {"ran": True, "pass": ok, "per_run": per, "notebook_says": nb_pass, "consistent": nb_pass is None or nb_pass == ok}
        if ok and chosen is None:
            chosen = m
    sd = os.path.join(smoke_root, "smoke_decision.json")
    nb_chosen = json.load(open(sd)).get("chosen_model") if os.path.exists(sd) else "(no smoke_decision.json)"
    return {"candidates": res, "chosen_model": chosen, "notebook_chosen_model": nb_chosen,
            "consistent": nb_chosen == "(no smoke_decision.json)" or nb_chosen == chosen}


# ---------------- main ----------------
def task_arrays(third_root, tag, task, jm, grader):
    """(sel, ctrl, cot) arrays over the items present in both runs, plus counts. grader: 'strict' | 'v2' | 'v2+judge'."""
    ct, rt = load_run(os.path.join(third_root, f"{tag}__{task}__direct"))
    cc, rc = load_run(os.path.join(third_root, f"{tag}__{task}__cot"))
    if ct is None or cc is None:
        return None
    j = jm if grader == "v2+judge" else None
    kt, kc = exp1._keys_for(rt, task, False, None, judge=j), exp1._keys_for(rc, task, False, None, judge=j)
    truth = {r["id"]: r["truth"] for r in rt}
    cot_ids = set(kc)
    sel_all = [r["id"] for r in rt if exp1._selected(kt[r["id"]][:8], r["truth"])]
    ids = [r["id"] for r in rt if r["id"] in cot_ids]
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    return {"sel": sel, "ctrl": ctrl, "cot": cot, "n_terse": len(rt), "n_cot": len(cot_ids), "n_selected_all": len(sel_all),
            "n_selected_without_cot": len(set(sel_all) - cot_ids), "system_in_user": bool(ct.get("system_in_user") or cc.get("system_in_user"))}


def effect(a, w, fate):
    s = w * a["sel"]
    n = s.sum()
    if n == 0:
        return float("nan")
    return float((s * (a["cot"] == fate)).sum() / n - (s * (a["ctrl"] == fate)).sum() / n)


def finished_only(a, w):
    return effect({**a, "sel": a["sel"] & (a["cot"] != LV)}, w, MC)


def ci_of(draws):
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    return np.percentile(d, [2.5, 97.5]).tolist() if len(d) else [float("nan")] * 2


def analyse(third_root, tag, jm, grader_know="v2+judge", boot=BOOT, seed=SEED):
    A = {t: task_arrays(third_root, tag, t, jm, "strict" if t in COMPUTING else grader_know) for t in TASKS}
    missing = [t for t, a in A.items() if a is None]
    if missing:
        return {"outcome": f"NOT EVALUABLE (runs missing for: {', '.join(missing)})", "tasks": {}}
    rng = np.random.default_rng(seed)
    one = {t: np.ones(len(a["sel"])) for t, a in A.items()}
    rep = {t: effect(a, one[t], MC) for t, a in A.items()}
    draws = {t: [] for t in TASKS}
    for _ in range(boot):
        for t, a in A.items():
            w = np.bincount(rng.integers(0, len(a["sel"]), len(a["sel"])), minlength=len(a["sel"])).astype(float)
            draws[t].append(effect(a, w, MC))
    dr = {t: np.array(v) for t, v in draws.items()}
    comp, comp_d = np.mean([rep[t] for t in COMPUTING]), np.mean([dr[t] for t in COMPUTING], axis=0)
    g1, g2 = comp - rep["trivia"], rep["trivia"] - rep["popqa"]
    g1_ci, g2_ci = ci_of(comp_d - dr["trivia"]), ci_of(dr["trivia"] - dr["popqa"])
    under = [t for t, a in A.items() if int(a["sel"].sum()) < MIN_SEL]
    if g1 <= 0 or g2 <= 0:
        outcome = "FAILS (order flips)"
    elif g1_ci[0] > 0 and g2_ci[0] > 0:
        outcome = "REPLICATES"
    else:
        outcome = "PARTIAL (order holds, a gap CI crosses 0)"
    if any(t in under for t in ("trivia", "popqa")):
        outcome += " - UNDERPOWERED (" + ", ".join(t for t in under if t in ("trivia", "popqa")) + " < 30 selected)"
    tasks = {}
    for t, a in A.items():
        tasks[t] = {"n_selected": int(a["sel"].sum()), "underpowered": t in under, "repaired": rep[t], "repaired_ci": ci_of(dr[t]),
                    "broken": effect(a, one[t], SU), "repaired_finished_only": finished_only(a, one[t]), "cot_low_valid": float((a["cot"][a["sel"]] == LV).mean()) if a["sel"].any() else float("nan"),
                    "n_terse": a["n_terse"], "n_cot": a["n_cot"], "n_selected_without_cot": a["n_selected_without_cot"], "system_in_user": a["system_in_user"]}
    return {"outcome": outcome, "G1_computing_minus_trivia": g1, "G1_ci": g1_ci, "G2_trivia_minus_popqa": g2, "G2_ci": g2_ci,
            "repaired_computing": comp, "underpowered": under, "grader_knowledge": grader_know, "tasks": tasks}


def model_tag_of(third_root):
    tags = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(os.path.join(third_root, "*__*__direct"))})
    if len(tags) != 1:
        raise SystemExit(f"{third_root}: expected runs of exactly one model, found {tags}")
    return tags[0]


def to_md(smoke, main, v2):
    p = lambda x: f"{100 * x:+.1f}"
    L = ["# Third model family: results", "", f"**Outcome (DECISION_RULES.md section 2, main grader v2+judge): {main['outcome']}**", ""]
    if smoke:
        L += ["## Smoke test", "", f"chosen model: {smoke['chosen_model']} (notebook: {smoke['notebook_chosen_model']}; consistent: {smoke['consistent']})", ""]
        for tag, r in smoke["candidates"].items():
            L.append(f"* {tag}: " + ("not run" if not r["ran"] else f"{'PASS' if r['pass'] else 'FAIL'} (notebook: {r['notebook_says']})"))
            for k, x in (r.get("per_run") or {}).items():
                if x.get("ran"):
                    L.append(f"    * {k}: valid {100 * x['valid_share']:.1f}% (need {100 * x['need']:.0f}%), canary {x['canary']} -> {'ok' if x['pass'] else 'FAIL'}")
        L.append("")
    if main.get("tasks"):
        L += [f"G1 = computing - trivia {p(main['G1_computing_minus_trivia'])} pp [{p(main['G1_ci'][0])}, {p(main['G1_ci'][1])}]; "
              f"G2 = trivia - PopQA {p(main['G2_trivia_minus_popqa'])} pp [{p(main['G2_ci'][0])}, {p(main['G2_ci'][1])}]; repaired(computing) {p(main['repaired_computing'])} pp", "",
              "| task | grader | n selected | repaired [95% CI] | broken | repaired, finished only | cot low-valid | underpowered | system_in_user |", "|---|---|---|---|---|---|---|---|---|"]
        for res, lab in ((main, "main"), (v2, "v2 (reported only)")):
            if not res or not res.get("tasks"):
                continue
            for t, x in res["tasks"].items():
                if lab != "main" and t in COMPUTING:
                    continue
                g = "strict" if t in COMPUTING else res["grader_knowledge"]
                L.append(f"| {t} | {g} | {x['n_selected']} | {p(x['repaired'])} [{p(x['repaired_ci'][0])}, {p(x['repaired_ci'][1])}] | {p(x['broken'])} | "
                         f"{p(x['repaired_finished_only'])} | {100 * x['cot_low_valid']:.0f}% | {'YES' if x['underpowered'] else 'no'} | {x['system_in_user']} |")
        if v2 and v2.get("tasks"):
            L += ["", f"v2 only (reported): outcome would be {v2['outcome']}"]
    return "\n".join(L) + "\n"


# ---------------- AMENDMENT 4 (DECISION_RULES_AMENDMENT_4.md): reasoning check of the smoke runs; the functions above are unchanged ----------------
import re as _re
REASON_MIN_MEDIAN_TOKENS, REASON_MIN_TOKENS_BEFORE, REASON_MIN_SHARE = 40, 40, 0.50
AMENDMENT4_CANDIDATES = ["ibm-granite/granite-3.1-8b-instruct"]          # Mistral-7B-Instruct-v0.3 failed the reasoning check (amendment 4)
_ANSWER_RE = _re.compile(r"(?i)ANSWER\s*:")


def tokens_before_answer(sample):
    """Estimated tokens before the LAST 'ANSWER:' of a reply: n_tokens x (characters before it / characters of the reply), rounded down;
    a reply without an ANSWER line counts all its n_tokens."""
    t = sample.get("text") or ""
    n = int(sample.get("n_tokens") or 0)
    m = list(_ANSWER_RE.finditer(t))
    return n if not m else int(n * m[-1].start() / max(1, len(t)))


def answer_only(sample):
    lines = [l for l in (sample.get("text") or "").strip().splitlines() if l.strip()]
    return len(lines) == 1 and bool(_ANSWER_RE.match(lines[0].strip().strip("*`")))


def reasoning_check(rows):
    """Amendment-4 reasoning check of ONE cot run (all samples of all items): pass iff median n_tokens >= 40 AND >= 50% of the replies have
    >= 40 tokens before the ANSWER line."""
    s = [x for r in rows for x in r["samples"]]
    if not s:
        return {"n_replies": 0, "pass": False}
    med = float(np.median([int(x.get("n_tokens") or 0) for x in s]))
    share = float(np.mean([tokens_before_answer(x) >= REASON_MIN_TOKENS_BEFORE for x in s]))
    return {"n_replies": len(s), "median_tokens": med, "share_ge40_before_answer": round(share, 4), "share_answer_only": round(float(np.mean([answer_only(x) for x in s])), 4),
            "pass": bool(med >= REASON_MIN_MEDIAN_TOKENS and share >= REASON_MIN_SHARE)}


def reasoning_section(smoke_root, candidates=None):
    """Amendment 4: per smoke candidate, the validity check (exp1.smoke_decision, unchanged) AND the reasoning check on the cot run of every task.
    Eligible candidates: AMENDMENT4_CANDIDATES (Granite); other smoke folders found (Mistral) are reported for the record. chosen = the first eligible
    candidate that passes both; None = no third-family result."""
    candidates = AMENDMENT4_CANDIDATES if candidates is None else candidates
    res, chosen = {}, None
    for m in CANDIDATES + [c for c in candidates if c not in CANDIDATES]:
        tag = exp1.model_tag(m)
        mo = os.path.join(smoke_root, f"smoke_{tag}")
        if not os.path.isdir(mo):
            res[tag] = {"ran": False, "eligible": m in candidates}
            continue
        rc = {(t, kind): load_run(os.path.join(mo, f"{tag}__{t}__{style}")) for t in TASKS for kind, style in (("terse", "direct"), ("cot", "cot"))}
        val_ok, val_per = exp1.smoke_decision(rc)
        reas = {t: (reasoning_check(rc[(t, "cot")][1]) if rc[(t, "cot")][1] is not None else {"n_replies": 0, "pass": False}) for t in TASKS}
        reas_ok = all(v["pass"] for v in reas.values())
        res[tag] = {"ran": True, "eligible": m in candidates, "validity_pass": val_ok, "reasoning_pass": reas_ok, "pass_both": val_ok and reas_ok,
                    "validity_per_run": val_per, "reasoning_per_task": reas}
        if chosen is None and m in candidates and val_ok and reas_ok:
            chosen = m
    sd = os.path.join(smoke_root, "smoke_decision.json")
    nb = json.load(open(sd)) if os.path.exists(sd) else {}
    nb_ok = nb.get("chosen_model") == chosen and bool(nb.get("validity_pass")) == (chosen is not None) and bool(nb.get("reasoning_pass")) == (chosen is not None)
    return {"candidates": res, "chosen_model": chosen, "notebook_decision": nb or "(no smoke_decision.json)", "consistent": (not nb and chosen is None) or nb_ok}


def reasoning_md(r):
    L = ["## Amendment 4: validity + reasoning check of the smoke runs", "",
         f"chosen model (amendment 4): {r['chosen_model'] or 'NONE - no third-family result'}; consistent with smoke_decision.json: {r['consistent']}", "",
         "| model | eligible | task | cot median tokens | share >= 40 tokens before ANSWER | share ANSWER-only | reasoning | validity (model) |", "|---|---|---|---|---|---|---|---|"]
    for tag, x in r["candidates"].items():
        if not x.get("ran"):
            L.append(f"| {tag} | {x['eligible']} | – | not run | | | | |")
            continue
        for t, v in x["reasoning_per_task"].items():
            L.append(f"| {tag} | {x['eligible']} | {t} | {v.get('median_tokens', float('nan')):.0f} | {100 * v.get('share_ge40_before_answer', 0):.1f}% | "
                     f"{100 * v.get('share_answer_only', 0):.1f}% | {'pass' if v['pass'] else 'FAIL'} | {'pass' if x['validity_pass'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--third_root", required=True)
    ap.add_argument("--smoke_root", default="")
    ap.add_argument("--judge_cache", default="")
    ap.add_argument("--judge_cache_new", default="")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out_md", default=os.path.join(HERE, "third_family_results.md"))
    a = ap.parse_args()
    jm = judge_map([a.judge_cache, a.judge_cache_new or os.path.join(a.third_root, "judge", "judge_cache.json")])
    smoke = smoke_section(a.smoke_root) if a.smoke_root else None
    tag = model_tag_of(a.third_root)
    main = analyse(a.third_root, tag, jm, "v2+judge", a.boot)
    v2 = analyse(a.third_root, tag, jm, "v2", a.boot)
    md = to_md(smoke, main, v2)
    if a.smoke_root:                     # amendment 4: reasoning check (added; the outcome above is computed exactly as before)
        md += "\n" + reasoning_md(reasoning_section(a.smoke_root))
    open(a.out_md, "w", encoding="utf-8").write(md)
    json.dump({"smoke": smoke, "main": main, "v2": v2, "model_tag": tag}, open(a.out_md.replace(".md", ".json"), "w"), indent=1, default=str)
    print(md)
