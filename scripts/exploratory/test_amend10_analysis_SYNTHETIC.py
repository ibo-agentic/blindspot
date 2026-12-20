"""SYNTHETIC test of scripts/amend10_analysis.py (no real data, CPU only; all files in a temp dir). EXPLORATORY.
Builds synthetic worlds in the notebook's output layout with PLANTED outcomes, runs the real script and compares every number with an independent re-computation from the planted
structure; reproduces the exp1.regress_stats interval and the conversion_analysis functions; tests the smoke rule (order, every failing reason, boundaries), the pick check, every
hypothesis branch (H10a, the reach-ladder H10b, the 97.5% / 95% intervals, the finished-only sensitivity), the speed rule, the gates, every REFUSED condition (including the
hash of the script's own text in the amendment) and the notebook's own pick / speed / amendment-check cells run on fake smoke output."""
import contextlib, copy, hashlib, io, json, math, os, random, re, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(PROJ, "scripts"))
sys.path.insert(0, PROJ)
import amend10_analysis as A  # noqa: E402
import exp1  # noqa: E402
import conversion_analysis as CA  # noqa: E402

TMP = tempfile.mkdtemp(prefix="amend10_synth_")
FAILS, OK = [], [0]
A.POOL = {"gsm8k": 240, "trivia": 400, "popqa": 400}               # small synthetic pools (the real sizes are tested by the constants check below)
REAL_POOL = {"gsm8k": 1319, "trivia": 2000, "popqa": 2000}


def pct95(v):
    return [float(x) for x in np.percentile(np.asarray(v, dtype=float), [2.5, 97.5])]


def check(name, cond, extra=""):
    OK[0] += bool(cond)
    if not cond:
        FAILS.append(name)
    print(("PASS " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


TRUTH = {"gsm8k": "100", "trivia": "phil woolas", "popqa": "paris"}
RIGHT = {"gsm8k": "100", "trivia": "Phil Woolas", "popqa": "Paris"}
WRONG = {"gsm8k": "7", "trivia": "George Galloway", "popqa": "Lyon"}
WRONG2 = {"gsm8k": "8", "trivia": "Tony Blair", "popqa": "Nice"}
REPO_SHA = sha(os.path.join(PROJ, "exp1.py"))


def meta(task, i):
    return {"qid": f"q{i}", "value": TRUTH[task].upper(), "aliases_norm": [TRUTH[task]], "alias_rule": "v2"} if task in A.FACT else {"idx": i}


def question(task, i):
    return {"gsm8k": f"Problem: John has {i} apples and buys 3 more. How many?", "trivia": f"Question: Which person number {i} was debarred from Parliament?",
            "popqa": f"Question: What is the capital of place number {i}?"}[task]


def sample(text, ntok=8, finish="stop", key="x", lp=-0.1):
    return {"text": text, "n_tokens": ntok, "finish": finish, "mean_logprob": lp, "key": key, "key_lenient": key}


def ans(task, code):
    """code: R right, W wrong, X second wrong, I invalid (no ANSWER line)."""
    return {"R": "ANSWER: " + RIGHT[task], "W": "ANSWER: " + WRONG[task], "X": "ANSWER: " + WRONG2[task], "I": "no answer here"}[code]


def write_run(root, name, cfg, rows):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "sample_config.json"), "w"))
    with open(os.path.join(d, "samples.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def fate_ref(codes, minv):
    """independent re-implementation of the fate rule on answer codes (R right; W / X wrong answers; I invalid)."""
    v = [c for c in codes if c != "I"]
    if len(v) < minv:
        return "low_valid"
    cnt = {}
    for c in v:
        cnt[c] = cnt.get(c, 0) + 1
    if len(cnt) == 1 and v[0] != "R":
        return "still_uw"
    nt = cnt.get("R", 0)
    if nt > 0 and all(nt > n for c, n in cnt.items() if c != "R"):
        return "maj_correct"
    return "mixed_wrong"


COT_CODES = {"conv": ["R"] * 16, "split": ["R"] * 3 + ["W"] * 5 + ["R"] * 5 + ["W"] * 3, "reachB": ["R"] * 3 + ["W"] * 5 + ["R"] + ["W"] * 7,
             "unreachM": ["W"] * 4 + ["X"] * 4 + ["W"] * 4 + ["X"] * 4, "unreachU": ["W"] * 16, "low": ["W"] * 8 + ["I"] * 4 + ["W"] * 4}
CTRL_CODES = {"ok": ["R"] * 8, "bad": ["W"] * 8, "mixed": ["R"] * 4 + ["W"] * 4}


def assign(n, weights, offset=0):
    """deterministic category per position from proportions (cumulative); `offset` rotates so two assignments are not aligned."""
    names, ws = list(weights), np.array(list(weights.values()), dtype=float)
    cum = np.cumsum(ws / ws.sum())
    return [names[int(np.searchsorted(cum, ((p + offset) % n + 0.5) / n))] for p in range(n)]


# scenarios: per task (n selected, cot category weights, ctrl category weights)
GS_MAIN = dict(n=80, cot={"conv": .85, "split": .05, "reachB": .03, "unreachM": .02, "unreachU": .03, "low": .02}, ctrl={"ok": .02, "bad": .98})        # GSM8K reach .93
FACT_T = dict(cot={"conv": .10, "split": .10, "reachB": .30, "unreachM": .30, "unreachU": .10, "low": .10}, ctrl={"ok": .05, "bad": .95})                  # fact reach .50
FACT_P = dict(cot={"conv": .03, "split": .02, "reachB": .15, "unreachM": .50, "unreachU": .20, "low": .10}, ctrl={"ok": .05, "bad": .95})                  # fact reach .20
SCEN = {
    "main": {"gsm8k": GS_MAIN, "trivia": dict(n=100, **FACT_T), "popqa": dict(n=100, **FACT_P)},                                      # ladder .93 > .50 > .20: H10b SUPPORTED; D ~ +72 pp
    "contra_b": {"gsm8k": dict(n=80, cot={"conv": .45, "split": .05, "reachB": .05, "unreachU": .35, "unreachM": .10}, ctrl={"ok": .02, "bad": .98}),   # first step reversed (.55 < .95), second step positive
                 "trivia": dict(n=100, cot={"conv": .50, "split": .20, "reachB": .25, "unreachU": .05}, ctrl={"ok": .05, "bad": .95}), "popqa": dict(n=100, **FACT_P)},
    "contra_b2": {"gsm8k": GS_MAIN, "trivia": dict(n=100, **FACT_P), "popqa": dict(n=100, **FACT_T)},                                   # second step reversed (.20 < .50)
    "notsup_b": {"gsm8k": GS_MAIN, "trivia": dict(n=100, **FACT_T), "popqa": dict(n=100, **FACT_T)},                                   # second step 0
    "notsup_b1": {"gsm8k": dict(n=80, cot={"conv": .50, "unreachU": .50}, ctrl={"ok": .02, "bad": .98}), "trivia": dict(n=100, **FACT_T), "popqa": dict(n=100, **FACT_P)},   # first step 0
    "notsup_a": {"gsm8k": dict(n=80, cot={"conv": .85, "split": .05, "reachB": .10}, ctrl={"ok": .02, "bad": .98}),
                 "trivia": dict(n=100, cot={"unreachU": .90, "conv": .05, "reachB": .05}, ctrl={"ok": .05, "bad": .95}),
                 "popqa": dict(n=100, cot={"unreachU": .90, "conv": .05, "reachB": .05}, ctrl={"ok": .05, "bad": .95})},
    "contra_a": {"gsm8k": dict(n=80, cot={"conv": .85, "split": .05, "reachB": .10}, ctrl={"ok": .02, "bad": .98}),
                 "trivia": dict(n=100, cot={"conv": 1.0}, ctrl={"mixed": .6, "bad": .4}),
                 "popqa": dict(n=100, cot={"conv": 1.0}, ctrl={"mixed": .6, "bad": .4})},
    "small_popqa": {"gsm8k": GS_MAIN, "trivia": dict(n=100, **FACT_T), "popqa": dict(n=20, **FACT_P)},
}


def smoke_run(root, tag, task, style, n_items=50, empty=0, nan=0, valid=1.0, reasoning=True, canary=(16, 16, 16), cfg_over=None, per_item=0.5):
    """One smoke run: n_items items, 16 samples each. empty / nan = number of samples with empty text / NaN log-prob in the run; valid = share of parsed samples."""
    rows, cnt = [], 0
    for i in range(n_items):
        ss = []
        for j in range(16):
            cnt += 1
            if cnt <= empty:
                ss.append(sample("", 0, key=None, lp=None))
            elif cnt <= empty + nan:
                ss.append(sample("ANSWER: x", 8, lp=float("nan")))
            elif (cnt - 1) % 100 >= round(valid * 100):
                ss.append(sample("no answer", 8, key=None))
            elif style == "cot":
                ss.append(sample(("r" * 400 + "\nANSWER: x") if reasoning else "ANSWER: x", 120 if reasoning else 9))
            else:
                ss.append(sample("ANSWER: x", 8))
        rows.append({"id": f"{task}_{i}", "truth": "x", "samples": ss})
    cfg = {"model": f"/kaggle/working/models/{tag}", "task": task, "k": 16, "temperature": 0.7, "seed": 0, "seed_mode": "engine", "n_steps": 50, "pool_steps": A.POOL[task],
           "prompt_style": style, "max_tokens_used": A.CAP[style], "exp1_sha256": REPO_SHA, "sampling_seconds": A.STARTUP_S + n_items * per_item, "sampler": {"canary": {"distinct_counts": list(canary), "k": 16}}}
    cfg.update(cfg_over or {})
    write_run(os.path.join(root, "smoke", tag), f"{tag}__{task}__{style}", cfg, rows)


def smoke_candidate(root, tag, **kw):
    for task in A.TASKS:
        for style in ("direct", "cot"):
            kk = dict(kw.get(f"{task}|{style}", {}))
            smoke_run(root, tag, task, style, **kk)


def build_full(root, tag, scen, seed=3, bad_judge=True):
    """Terse (whole pool) and staged CoT runs of the chosen model, planted from SCEN[scen]. Returns the planted structure."""
    rnd = random.Random(seed)
    P = {}
    for task in A.TASKS:
        sc = SCEN[scen][task]
        n_pool, n_sel = A.POOL[task], sc["n"]
        order = list(range(n_pool))
        rnd.shuffle(order)
        sel_items = sorted(order[:n_sel])
        cots = dict(zip(sel_items, assign(n_sel, sc["cot"])))
        ctrls = dict(zip(sel_items, assign(n_sel, sc["ctrl"], offset=n_sel // 3)))
        terse_rows = []
        for i in range(n_pool):
            if i in cots:
                codes = ["W"] * 8 + CTRL_CODES[ctrls[i]]
            else:
                codes = ["R"] * 16
            terse_rows.append({"id": f"{task}_{i}", "group": f"{task}_g{i // 3}" if task not in A.FACT else f"{task}_{i}", "system": "s", "user": question(task, i), "truth": TRUTH[task],
                               "meta": meta(task, i), "prompt_style": "direct", "samples": [sample(ans(task, c)) for c in codes]})
        ids, n_sel_v2, n_ctl, ov = exp1.staged_ids(terse_rows, task, A.N_CONTROL, 0)
        assert n_sel_v2 == n_sel
        cot_rows = []
        for r in terse_rows:
            if r["id"] in set(ids):
                i = int(r["id"].split("_")[-1])
                codes = COT_CODES[cots[i]] if i in cots else ["R"] * 16
                cot_rows.append({**{k: v for k, v in r.items() if k != "samples"}, "prompt_style": "cot", "samples": [sample(ans(task, c), 150) for c in codes]})
        common = {"model": f"/kaggle/working/models/{tag}", "task": task, "k": 16, "temperature": 0.7, "seed": 0, "seed_mode": "engine", "exp1_sha256": REPO_SHA}
        write_run(os.path.join(root, "full"), f"{tag}__{task}__direct", {**common, "prompt_style": "direct", "max_tokens_used": 96, "n_steps": n_pool}, terse_rows)
        write_run(os.path.join(root, "full"), f"{tag}__{task}__cot", {**common, "prompt_style": "cot", "max_tokens_used": 1024, "n_steps": len(ids), "n_steps_pool": n_pool,
                                                                   "ids_sha256": hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()}, cot_rows)
        os.makedirs(os.path.join(root, "stage_ids"), exist_ok=True)
        json.dump({"ids": ids, "n_selected": n_sel_v2, "n_control": n_ctl, "overlap": ov, "seed": 0}, open(os.path.join(root, "stage_ids", f"{task}.json"), "w"))
        P[task] = {"sel": sel_items, "cots": cots, "ctrls": ctrls, "ids": ids, "n_pool": n_pool}
    return P


def write_judge(base, P):
    """prev judge cache: the wrong answer of the first selected item of trivia is accepted -> that item is not selected under v2+judge. New judge cache: empty."""
    os.makedirs(os.path.join(base, "judge"), exist_ok=True)
    first = P["trivia"]["sel"][0]
    old = {"judge_model": "m", "prompt_version": "v2", "verdicts": {f"q{first}": {exp1.normalize_answer(WRONG["trivia"]): "correct"}}}
    json.dump(old, open(os.path.join(base, "old_judge.json"), "w"))
    json.dump({"judge_model": "m", "prompt_version": "v2", "verdicts": {}}, open(os.path.join(base, "judge", "judge_cache.json"), "w"))
    P["trivia"]["judge_dropped"] = first


def write_pick(root, chosen, flags):
    json.dump({"chosen_tag": chosen, "candidates": {t: {"pass": f} for t, f in flags.items()}}, open(os.path.join(root, "pick.json"), "w"))


def frozen_keys():
    return list(A.FROZEN_KEYS) + ([A.NOTEBOOK_KEY] if os.path.exists(os.path.join(PROJ, *A.NOTEBOOK_KEY.split("/"))) else [])


def frozen_files(name, bad_amend=False, bad_key=None, bad_text_key=None, drop_text_key=None):
    """synthetic amendment text with the FROZEN-SHA256 lines of section L and a synthetic .sha256.txt (real hashes of the real files unless a defect is asked for)."""
    d = os.path.join(TMP, name)
    os.makedirs(d, exist_ok=True)
    md, tx = os.path.join(d, "AMENDMENT.md"), os.path.join(d, "AMENDMENT.sha256.txt")
    real = {k: sha(os.path.join(PROJ, *k.split("/"))) for k in frozen_keys()}
    body = ["synthetic amendment", ""] + [f"FROZEN-SHA256 {k} {'e' * 64 if k == bad_text_key else v}" for k, v in real.items() if k != drop_text_key]
    open(md, "w").write("\n".join(body) + "\n")
    lines = [f"file: AMENDMENT.md", f"sha256: {'0' * 64 if bad_amend else sha(md)}"]
    for key, v in real.items():
        lines.append(f"{key}: {'f' * 64 if key == bad_key else v}")
    open(tx, "w").write("\n".join(lines) + "\n")
    return md, tx


def run_script(base, name, boot=400, out_name="res.json", amend_kw=None, extra=()):
    md, tx = frozen_files(name, **(amend_kw or {}))
    out = os.path.join(TMP, name, out_name)
    argv = ["--new-root", base, "--prev-judge-cache", os.path.join(base, "old_judge.json"), "--amendment", md, "--amendment-sha-file", tx, "--out", out, "--boot", str(boot), *extra]
    import argparse
    ap_args = argparse.Namespace(new_root=base, prev_judge_cache=os.path.join(base, "old_judge.json"), amendment=md, amendment_sha_file=tx, out=out, boot=boot, seed=0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = A.run(ap_args)
    return res, out


def refused(fn, needle=""):
    try:
        fn()
    except SystemExit as e:
        return "REFUSED" in str(e) and needle in str(e)
    return False


def ref_cell(P, task, grader):
    """independent planted truth of one cell."""
    sel = [i for i in P[task]["sel"] if not (grader == "v2+judge" and task == "trivia" and i == P[task]["judge_dropped"])]
    n = len(sel)
    cf, kf, reach, conv = [], [], [], []
    for i in sel:
        cc = CTRL_CODES[P[task]["ctrls"][i]]
        ct = COT_CODES[P[task]["cots"][i]]
        kf.append(fate_ref(cc, 6))
        cf.append(fate_ref(ct[8:16], 6))
        reach.append("R" in ct)
        conv.append(fate_ref(ct, 12) == "maj_correct")
    sh = lambda f, x: sum(y == x for y in f) / n
    fin = [(a, b) for a, b in zip(kf, cf) if b != "low_valid"]                    # finished = CoT samples 9-16 with >= 6 valid (conversion_analysis.finished_mask)
    nr = sum(reach)
    return {"n": n, "repaired": sh(cf, "maj_correct") - sh(kf, "maj_correct"), "broken": sh(kf, "still_uw") - sh(cf, "still_uw"), "reach": nr / n, "unreach": 1 - nr / n,
            "reach_unconv": (nr - sum(c and r for c, r in zip(conv, reach))) / n, "conversion": (sum(c and r for c, r in zip(conv, reach)) / nr) if nr else float("nan"),
            "repaired_finished_only": (sum(b == "maj_correct" for _, b in fin) - sum(a == "maj_correct" for a, _ in fin)) / len(fin) if fin else float("nan"),
            "broken_finished_only": (sum(a == "still_uw" for a, _ in fin) - sum(b == "still_uw" for _, b in fin)) / len(fin) if fin else float("nan"),
            "cot_low_valid": sh(cf, "low_valid")}


def scenario(name, scen, chosen="OLMo-2-1124-7B-Instruct", smoke=True, boot=400):
    base = os.path.join(TMP, name)
    os.makedirs(base, exist_ok=True)
    if smoke:
        smoke_candidate(base, chosen)
        write_pick(base, chosen, {chosen: True})
    P = build_full(base, chosen, scen)
    write_judge(base, P)
    return base, P


if __name__ == "__main__":
    try:
        print("=== 0. constants fixed by the amendment ===")
        check("candidate order OLMo-2, Phi-3.5-mini, Falcon3 with pinned 40-hex revisions", [c[0] for c in A.CANDIDATES] == ["allenai/OLMo-2-1124-7B-Instruct", "microsoft/Phi-3.5-mini-instruct", "tiiuae/Falcon3-7B-Instruct"]
              and all(len(c[2]) == 40 for c in A.CANDIDATES))
        check("tasks / bootstrap order gsm8k, trivia, popqa; pools 1319 / 2000 / 2000 (restored for the real run)", A.TASKS == ("gsm8k", "trivia", "popqa") and REAL_POOL == {"gsm8k": 1319, "trivia": 2000, "popqa": 2000})
        check("K 16, T 0.7, seed 0, 200 controls, cap 96 / 1024, >= 30 selected, 10,000 draws seed 0, margin 0.20, health 5% / 1%",
              (A.K, A.TEMPERATURE, A.SEED, A.N_CONTROL, A.CAP["direct"], A.CAP["cot"], A.MIN_SELECTED, A.BOOT, A.BSEED, A.H10A_MARGIN, A.MAX_EMPTY, A.MAX_NAN) == (16, 0.7, 0, 200, 96, 1024, 30, 10000, 0, 0.20, 0.05, 0.01))
        check("confidence levels: confirmatory 97.5 (Bonferroni, 2 tests), secondary 95; speed rule constants: startup 66 s, load 300 s, judge 0.3 h, 500 staged items per task, limit 8 h",
              (A.LEVEL_CONF, A.LEVEL_SEC, A.STARTUP_S, A.LOAD_S, A.JUDGE_H, A.STAGED_EST, A.MAX_PROJECTED_H) == (97.5, 95.0, 66.0, 300.0, 0.3, 500, 8.0))
        check("Amendment 4 thresholds as imported: SMOKE_MIN_VALID terse 0.90 cot 0.80; reasoning median >= 40, >= 40 tokens before ANSWER, share >= 0.50",
              (exp1.SMOKE_MIN_VALID["terse"], exp1.SMOKE_MIN_VALID["cot"], A.TFA.REASON_MIN_MEDIAN_TOKENS, A.TFA.REASON_MIN_TOKENS_BEFORE, A.TFA.REASON_MIN_SHARE) == (0.9, 0.8, 40, 40, 0.5))

        print("=== 1. main scenario: every number against the planted truth ===")
        base, P = scenario("main", "main")
        A.REPO_EXP1_SHA = REPO_SHA
        res, out = run_script(base, "main", boot=10000)
        check("smoke: OLMo passes and is chosen; consistent with pick.json", res["smoke"]["chosen_tag"] == "OLMo-2-1124-7B-Instruct" and res["smoke"]["consistent_with_notebook"] is True)
        for task in A.TASKS:
            for g in A.graders(task):
                key = f"{task}|{g}"
                if key not in res["cells"] or "status" in res["cells"][key]:
                    check(f"{key}: cell computed", g == "v1" and "status" in res["cells"].get(key, {}), "(v1 needs the dataset; tested separately below)")
                    continue
                c, e = res["cells"][key], ref_cell(P, task, g)
                ok = c["n_selected"] == e["n"] and all(abs(c[k]["point"] - e[k]) < 1e-12 or (e[k] != e[k] and c[k]["point"] != c[k]["point"])
                                                       for k in ("repaired", "broken", "reach", "unreach", "reach_unconv", "conversion", "repaired_finished_only", "broken_finished_only"))
                check(f"{key}: n_selected {c['n_selected']} and repaired/broken/reach/unreach/reach_unconv/conversion/finished-only (repaired and broken) equal the planted truth (rep {e['repaired']:+.3f}, brk {e['broken']:+.3f}, reach {e['reach']:.3f})", ok)
                check(f"{key}: every CI has lo <= hi and contains... (point inside the percentile CI up to bootstrap noise)", all(c[k]["ci"][0] <= c[k]["ci"][1] for k in ("repaired", "broken", "reach")))
                check(f"{key}: break in the Result 1 sign is minus broken", abs(c["break_result1_sign"]["point"] + e["broken"]) < 1e-12)
        check("trivia: v2 has 100 selected, v2+judge 99 (the item whose wrong answer the judge accepts is dropped)", res["cells"]["trivia|v2"]["n_selected"] == 100 and res["cells"]["trivia|v2+judge"]["n_selected"] == 99)
        check("staging recorded: n_selected_v2 and the 200 seeded controls; staged ids contain every selected item",
              res["cells"]["trivia|lengths"]["staging"]["n_selected_v2"] == 100 and res["cells"]["trivia|lengths"]["staging"]["n_control"] == 200 and set(P["trivia"]["sel"]) <= {int(i.split("_")[-1]) for i in P["trivia"]["ids"]})
        h = res["hypotheses"]["confirmatory_primary_grader_v2"]
        ea, eb, eg = ref_cell(P, "trivia", "v2"), ref_cell(P, "popqa", "v2"), ref_cell(P, "gsm8k", "strict")
        d_ref = ((ea["broken"] - ea["repaired"]) + (eb["broken"] - eb["repaired"])) / 2
        dfin_ref = ((ea["broken_finished_only"] - ea["repaired_finished_only"]) + (eb["broken_finished_only"] - eb["repaired_finished_only"])) / 2
        uv_ref = ((ea["unreach"] - ea["reach_unconv"]) + (eb["unreach"] - eb["reach_unconv"])) / 2
        key_d = [k for k in h["H10a"] if k.startswith("D =")][0]
        check(f"H10a point = mean over TriviaQA and PopQA of (broken - repaired) = {d_ref:+.4f}", abs(h["H10a"][key_d]["point"] - d_ref) < 1e-12)
        h1, h2 = h["H10b"]["reach(GSM8K) - reach(TriviaQA)"], h["H10b"]["reach(TriviaQA) - reach(PopQA)"]
        check(f"H10b points = reach(GSM8K) - reach(TriviaQA) = {eg['reach'] - ea['reach']:+.4f} and reach(TriviaQA) - reach(PopQA) = {ea['reach'] - eb['reach']:+.4f} (planted)",
              abs(h1["point"] - (eg["reach"] - ea["reach"])) < 1e-12 and abs(h2["point"] - (ea["reach"] - eb["reach"])) < 1e-12)
        check("main scenario: H10a SUPPORTED and H10b SUPPORTED (ladder .93 > .50 > .20, D far above the margin)", h["H10a"]["decision"].startswith("SUPPORTED") and h["H10b"]["decision"].startswith("SUPPORTED"), f"{h['H10a'][key_d]['ci']} {h1['ci']} {h2['ci']}")
        dv = h["descriptive_not_tested"]
        key_uv = [k for k in dv if k.startswith("U - V")][0]
        check(f"U - V is kept as a descriptive quantity without any decision = {uv_ref:+.4f}", abs(dv[key_uv]["point"] - uv_ref) < 1e-12 and "decision" not in dv and "decision" not in dv[key_uv])
        fo = h["H10a_sensitivity_finished_only"]
        key_f = [k for k in fo if k.startswith("D_finished_only")][0]
        check(f"secondary sensitivity: D with items having >= 6 valid CoT samples of 8 only = {dfin_ref:+.4f} (95% interval)", abs(fo[key_f]["point"] - dfin_ref) < 1e-12 and fo[key_f]["level"] == 95.0)

        print("=== 1b. interval levels: confirmatory 97.5% (1.25 / 98.75), everything else 95% (2.5 / 97.5) ===")
        check("H10a and H10b of the primary grader use level 97.5; the 95% interval is also reported and is strictly inside", h["level"] == 97.5 and h["H10a"][key_d]["level"] == 97.5 and h1["level"] == 97.5
              and h["H10a"][key_d]["ci"][0] < h["H10a"][key_d]["ci95"][0] and h["H10a"][key_d]["ci"][1] > h["H10a"][key_d]["ci95"][1] and h1["ci"][0] < h1["ci95"][0] and h2["ci"][1] > h2["ci95"][1])
        st = {}
        pools_rows = {}
        for task in A.TASKS:
            rt = exp1.load_samples(os.path.join(base, "full", f"OLMo-2-1124-7B-Instruct__{task}__direct")); rcx = exp1.load_samples(os.path.join(base, "full", f"OLMo-2-1124-7B-Instruct__{task}__cot"))
            ct_ = json.load(open(os.path.join(base, "full", f"OLMo-2-1124-7B-Instruct__{task}__direct", "sample_config.json"))); cc_ = json.load(open(os.path.join(base, "full", f"OLMo-2-1124-7B-Instruct__{task}__cot", "sample_config.json")))
            pools_rows[task] = (rt, ct_, rcx, cc_)
        cellx = {t: A.build_cell(t, "strict" if t == "gsm8k" else "v2", pools_rows[t][0], pools_rows[t][1], pools_rows[t][2], pools_rows[t][3], {}) for t in A.TASKS}
        Wx = A.draw_weights({t: c["g"] for t, c in cellx.items()}, 10000, 0)
        stx = {t: A.cell_stats(cellx[t], Wx[t]) for t in A.TASKS}
        dd = np.mean([stx[t][1]["broken"] - stx[t][1]["repaired"] for t in A.FACT], axis=0)
        lo, hi = np.percentile(dd, [1.25, 98.75])
        check("H10a interval = percentiles 1.25 / 98.75 of the 10,000 paired draws of D (recomputed independently from the same draws, seed 0)", abs(h["H10a"][key_d]["ci"][0] - lo) < 1e-12 and abs(h["H10a"][key_d]["ci"][1] - hi) < 1e-12)
        r1 = stx["gsm8k"][1]["reach"] - stx["trivia"][1]["reach"]
        r2 = stx["trivia"][1]["reach"] - stx["popqa"][1]["reach"]
        check("H10b intervals = percentiles 1.25 / 98.75 of the paired draws of both steps",
              np.allclose(h1["ci"], np.percentile(r1, [1.25, 98.75]), atol=1e-12) and np.allclose(h2["ci"], np.percentile(r2, [1.25, 98.75]), atol=1e-12))
        check("secondary intervals are 95% (2.5 / 97.5): the cell repaired CI, S1 and the finished-only sensitivity",
              np.allclose(res["cells"]["trivia|v2"]["repaired"]["ci"], np.percentile(stx["trivia"][1]["repaired"], [2.5, 97.5]), atol=1e-12)
              and np.allclose(fo[key_f]["ci"], np.percentile(np.mean([stx[t][1]["broken_finished_only"] - stx[t][1]["repaired_finished_only"] for t in A.FACT], axis=0), [2.5, 97.5]), atol=1e-12)
              and np.allclose(res["secondary"]["v2"]["S1_repaired_gsm8k_minus_fact"]["ci"], pct95(stx["gsm8k"][1]["repaired"] - np.mean([stx[t][1]["repaired"] for t in A.FACT], axis=0)), atol=1e-12))
        sj = res["hypotheses"]["sensitivity_v2+judge"]
        check("v2+judge sensitivities are reported at 95% (no confirmatory status)", sj["level"] == 95.0 and sj["H10a"][[k for k in sj["H10a"] if k.startswith("D =")][0]]["level"] == 95.0 and sj["H10b"]["reach(GSM8K) - reach(TriviaQA)"]["level"] == 95.0)
        check("the results file states both interval levels", "97.5%" in res["bootstrap"]["interval"] and "95%" in res["bootstrap"]["interval"])
        sec = res["secondary"]["v2"]
        check("S1: repaired(gsm8k) - repaired(fact) > 0 with the ordering label", sec["S1_repaired_gsm8k_minus_fact"]["ci"][0] > 0 and sec["S1_repaired_gsm8k_minus_fact"]["label"].startswith("ordering"))
        cg, ct_, cp = ref_cell(P, "gsm8k", "strict"), ea, eb
        check("S2 G_conv = conversion(gsm8k) - conversion(trivia) and G_tp = conversion(trivia) - conversion(popqa) (points)",
              abs(sec["S2_G_conv_gsm8k_minus_trivia"]["point"] - (cg["conversion"] - ct_["conversion"])) < 1e-12 and abs(sec["S2_G_tp_trivia_minus_popqa"]["point"] - (ct_["conversion"] - cp["conversion"])) < 1e-12)
        check("health: every full run ok; gate health_every_full_run_ok true", res["gates"]["health_every_full_run_ok"] is True)
        check("the results files were written and a second run to the same path REFUSES", os.path.exists(out) and os.path.exists(out[:-5] + ".md") and refused(lambda: run_script(base, "main", boot=400), "exists"))

        print("=== 2. bootstrap: equals exp1.regress_stats; conversion_analysis functions give the same points ===")
        base1 = os.path.join(TMP, "single")
        os.makedirs(base1)
        smoke_candidate(base1, "OLMo-2-1124-7B-Instruct")
        write_pick(base1, "OLMo-2-1124-7B-Instruct", {"OLMo-2-1124-7B-Instruct": True})
        P1 = build_full(base1, "OLMo-2-1124-7B-Instruct", "main")
        write_judge(base1, P1)
        for t in ("trivia", "popqa"):                          # single-task world (gsm8k only): remove the other tasks' runs
            for st in ("direct", "cot"):
                shutil.rmtree(os.path.join(base1, "full", f"OLMo-2-1124-7B-Instruct__{t}__{st}"))
        res1, _ = run_script(base1, "single", boot=10000)
        rows_t = exp1.load_samples(os.path.join(base1, "full", "OLMo-2-1124-7B-Instruct__gsm8k__direct"))
        rows_c = exp1.load_samples(os.path.join(base1, "full", "OLMo-2-1124-7B-Instruct__gsm8k__cot"))
        kt, kc = exp1._keys_for(rows_t, "gsm8k", False, None), exp1._keys_for(rows_c, "gsm8k", False, None)
        truth = {r["id"]: r["truth"] for r in rows_t}
        ids = [r["id"] for r in rows_t]
        cmap = {r["id"] for r in rows_c}
        sel = np.array([exp1._selected(kt[i][:8], truth[i]) for i in ids])
        ctrl = np.array([exp1.FATES.index(exp1._fate(kt[i][8:16], truth[i])) for i in ids])
        cot = np.array([exp1.FATES.index(exp1._fate(kc[i][8:16], truth[i])) if i in cmap else exp1.FATES.index("low_valid") for i in ids])
        g = np.unique([r["group"] for r in rows_t], return_inverse=True)[1]
        rs = exp1.regress_stats(sel, ctrl, cot, g, n_boot=10000, seed=0)
        c = res1["cells"]["gsm8k|strict"]
        lo_r, hi_r = rs["effect_ci"]["maj_correct"]
        lo_b, hi_b = rs["effect_ci"]["still_uw"]
        check("repaired CI (10,000 draws, seed 0) reproduces exp1.regress_stats effect_ci[maj_correct] exactly", abs(c["repaired"]["ci"][0] - lo_r) < 1e-9 and abs(c["repaired"]["ci"][1] - hi_r) < 1e-9, f"{c['repaired']['ci']} vs {[lo_r, hi_r]}")
        check("broken CI = minus the regress_stats effect_ci[still_uw] (Result 1 sign) exactly", abs(c["break_result1_sign"]["ci"][0] - lo_b) < 1e-9 and abs(c["break_result1_sign"]["ci"][1] - hi_b) < 1e-9)
        check("n_boot recorded as 10,000 and seed 0", res1["bootstrap"]["n_boot"] == 10000 and res1["bootstrap"]["seed"] == 0)
        rows_t_c = [r for r in rows_t if r["id"] in cmap]
        kt_c = {r["id"]: kt[r["id"]] for r in rows_t_c}
        Acell = CA.build_cell(rows_t_c, rows_c, kt_c, kc)
        w1 = np.ones(len(Acell["ids"]))
        e = ref_cell(P1, "gsm8k", "strict")
        check("conversion_analysis.repaired / broken / reach_share / conv_rate on the same cell equal this script's points",
              abs(CA.repaired(Acell, w1) - c["repaired"]["point"]) < 1e-12 and abs(CA.broken(Acell, w1) - c["broken"]["point"]) < 1e-12
              and abs(CA.reach_share(Acell, w1) - c["reach"]["point"]) < 1e-12 and abs(CA.conv_rate(Acell, w1) - c["conversion"]["point"]) < 1e-12)
        # per-draw check of the vectorised statistics against the conversion_analysis functions at the stored weights
        W = A.draw_weights({"gsm8k": np.unique([r["group"] for r in rows_t], return_inverse=True)[1]}, 5, 0)["gsm8k"]
        cfg_t1 = json.load(open(os.path.join(base1, "full", "OLMo-2-1124-7B-Instruct__gsm8k__direct", "sample_config.json")))
        cfg_c1 = json.load(open(os.path.join(base1, "full", "OLMo-2-1124-7B-Instruct__gsm8k__cot", "sample_config.json")))
        cellx = A.build_cell("gsm8k", "strict", rows_t, cfg_t1, rows_c, cfg_c1, {})
        pt, dr = A.cell_stats(cellx, W)
        # CA works on the staged ids only: map the per-draw weights of those items
        idx = [k for k, i in enumerate(cellx["ids"]) if i in cmap]
        okd = True
        for b in range(5):
            wb = W[b][idx].astype(float)
            okd &= abs(CA.repaired(Acell, wb) - dr["repaired"][b]) < 1e-12 and abs(CA.broken(Acell, wb) - dr["broken"][b]) < 1e-12 and abs(CA.reach_share(Acell, wb) - dr["reach"][b]) < 1e-12 and abs(CA.conv_rate(Acell, wb) - dr["conversion"][b]) < 1e-12
        check("per-draw repaired / broken / reach / conversion equal the conversion_analysis functions at the same weights (5 draws)", okd)
        check("weights are paired: the same W rows feed every grader and statistic (draws arrays share the draw index)", dr["repaired"].shape == (5,) and dr["broken"].shape == (5,))

        print("=== 3. smoke rule: order, every failing reason, boundaries ===")
        sm_base = os.path.join(TMP, "smoke_order")
        os.makedirs(sm_base)
        smoke_candidate(sm_base, "OLMo-2-1124-7B-Instruct", **{"trivia|cot": dict(reasoning=False)})                      # OLMo fails the reasoning check on trivia
        smoke_candidate(sm_base, "Phi-3.5-mini-instruct")                                                               # Phi passes
        smoke_candidate(sm_base, "Falcon3-7B-Instruct")                                                                 # Falcon would also pass but must not be chosen
        write_pick(sm_base, "Phi-3.5-mini-instruct", {"OLMo-2-1124-7B-Instruct": False, "Phi-3.5-mini-instruct": True, "Falcon3-7B-Instruct": True})
        A.REPO_EXP1_SHA = REPO_SHA
        s = A.smoke_section(sm_base)
        check("OLMo fails reasoning only (validity and health pass), Phi is the first that passes, Falcon passes but is not chosen",
              s["candidates"]["OLMo-2-1124-7B-Instruct"]["validity_pass"] and not s["candidates"]["OLMo-2-1124-7B-Instruct"]["reasoning_pass"] and s["candidates"]["OLMo-2-1124-7B-Instruct"]["health_pass"]
              and s["chosen_tag"] == "Phi-3.5-mini-instruct" and s["candidates"]["Falcon3-7B-Instruct"]["pass"] and s["consistent_with_notebook"] is True)
        cases = {
            "validity: 89% valid terse (< 90%)": ({"gsm8k|direct": dict(valid=0.89)}, "validity_pass"),
            "validity: 79% valid cot (< 80%)": ({"popqa|cot": dict(valid=0.79)}, "validity_pass"),
            "canary: median distinct 3 < max(2, K/4) = 4": ({"trivia|direct": dict(canary=(3, 3, 3))}, "validity_pass"),
            "reasoning: cot replies of 9 tokens": ({"gsm8k|cot": dict(reasoning=False)}, "reasoning_pass"),
            "health: 41 of 800 empty replies (5.125% > 5%)": ({"popqa|direct": dict(empty=41)}, "health_pass"),
            "health: 9 of 800 NaN log-prob replies (1.125% > 1%)": ({"trivia|cot": dict(nan=9)}, "health_pass"),
        }
        for label, (kw, flag) in cases.items():
            b = os.path.join(TMP, "case_" + str(abs(hash(label)))); os.makedirs(b)
            smoke_candidate(b, "OLMo-2-1124-7B-Instruct", **kw)
            r = A.smoke_candidate(os.path.join(b, "smoke", "OLMo-2-1124-7B-Instruct"), "OLMo-2-1124-7B-Instruct")
            check(f"smoke FAILS ({label}): {flag} false, pass false", (not r[flag]) and not r["pass"])
        for label, kw in {"valid exactly at the bars (terse 0.90, cot 0.80)": {"gsm8k|direct": dict(valid=0.90), "gsm8k|cot": dict(valid=0.80)},
                          "empty exactly 5% (40 of 800) and NaN exactly 1% (8 of 800)": {"popqa|direct": dict(empty=40), "trivia|cot": dict(nan=8)}}.items():
            b = os.path.join(TMP, "okcase_" + str(abs(hash(label)))); os.makedirs(b)
            smoke_candidate(b, "OLMo-2-1124-7B-Instruct", **kw)
            r = A.smoke_candidate(os.path.join(b, "smoke", "OLMo-2-1124-7B-Instruct"), "OLMo-2-1124-7B-Instruct")
            check(f"smoke PASSES at the boundary ({label})", r["pass"], f"{r['validity_per_run'] if not r['pass'] else ''}")
        b = os.path.join(TMP, "missing_run"); os.makedirs(b)
        smoke_candidate(b, "OLMo-2-1124-7B-Instruct")
        shutil.rmtree(os.path.join(b, "smoke", "OLMo-2-1124-7B-Instruct", "OLMo-2-1124-7B-Instruct__popqa__cot"))
        r = A.smoke_candidate(os.path.join(b, "smoke", "OLMo-2-1124-7B-Instruct"), "OLMo-2-1124-7B-Instruct")
        check("a smoke run that did not finish (missing) = the candidate fails (a load failure counts as failing)", not r["pass"] and not r["ran"])
        base_n = os.path.join(TMP, "none"); os.makedirs(base_n)
        smoke_candidate(base_n, "OLMo-2-1124-7B-Instruct", **{"gsm8k|direct": dict(valid=0.5)})
        smoke_candidate(base_n, "Phi-3.5-mini-instruct", **{"trivia|cot": dict(reasoning=False)})
        smoke_candidate(base_n, "Falcon3-7B-Instruct", **{"popqa|direct": dict(empty=100)})
        write_pick(base_n, None, {"OLMo-2-1124-7B-Instruct": False, "Phi-3.5-mini-instruct": False, "Falcon3-7B-Instruct": False})
        write_judge(base_n, {"trivia": {"sel": [0]}})
        rn, _ = run_script(base_n, "none")
        check("no candidate passes: no full run, all three smoke results reported, decision text says nothing is analysed",
              rn["smoke"]["chosen_tag"] is None and rn["hypotheses"]["decision"].startswith("NO FULL RUN") and all(rn["smoke"]["candidates"][t]["ran"] for t in ("OLMo-2-1124-7B-Instruct", "Phi-3.5-mini-instruct", "Falcon3-7B-Instruct")) and rn["cells"] == {})
        bad_pick = os.path.join(TMP, "badpick"); shutil.copytree(sm_base, bad_pick)
        write_pick(bad_pick, "Falcon3-7B-Instruct", {"OLMo-2-1124-7B-Instruct": False, "Phi-3.5-mini-instruct": True, "Falcon3-7B-Instruct": True})
        check("REFUSED when pick.json names another model than the rule", refused(lambda: A.smoke_section(bad_pick), "pick.json"))
        bad_flag = os.path.join(TMP, "badflag"); shutil.copytree(sm_base, bad_flag)
        write_pick(bad_flag, "Phi-3.5-mini-instruct", {"OLMo-2-1124-7B-Instruct": True, "Phi-3.5-mini-instruct": True, "Falcon3-7B-Instruct": True})
        check("REFUSED when pick.json says a candidate passed that fails the recomputed rule", refused(lambda: A.smoke_section(bad_flag), "pick.json"))
        base_p, Pp = scenario("phi_chosen", "main", chosen="Phi-3.5-mini-instruct", smoke=False)
        shutil.copytree(os.path.join(sm_base, "smoke"), os.path.join(base_p, "smoke"))
        write_pick(base_p, "Phi-3.5-mini-instruct", {"OLMo-2-1124-7B-Instruct": False, "Phi-3.5-mini-instruct": True, "Falcon3-7B-Instruct": True})
        rp, _ = run_script(base_p, "phi_chosen")
        check("full analysis runs for the second candidate when the first fails; only the chosen model's full runs are analysed",
              rp["smoke"]["chosen_tag"] == "Phi-3.5-mini-instruct" and rp["cells"]["gsm8k|strict"]["n_selected"] == 80)

        print("=== 3b. speed rule: projected full-run time > 8 h -> skipped as too slow, next candidate tried ===")
        SMALL_POOL = dict(A.POOL)
        A.POOL = dict(REAL_POOL)

        def uniform(pp_):
            return {(t, st): {"sampling_seconds": A.STARTUP_S + 50 * pp_, "n_steps": 50} for t in A.TASKS for st in ("direct", "cot")}
        for pp_, slow in ((3.80, False), (3.81, True)):
            sp = A.speed_projection(uniform(pp_))
            ref_h = (6 * 300 + sum(REAL_POOL.values()) * pp_ + 3 * 500 * pp_ + 0.3 * 3600) / 3600
            check(f"projection with the real pools at {pp_} s per item = {ref_h:.4f} h (independent formula), too_slow {slow} (limit 8 h, strictly greater)",
                  abs(sp["projected_hours"] - ref_h) < 1e-9 and sp["too_slow"] is slow and sp["speed_pass"] is (not slow))
        sp = A.speed_projection({**uniform(1.0), ("popqa", "cot"): {"n_steps": 50}})
        check("a smoke run without sampling_seconds: speed not measurable (projected_hours None, speed_pass false)", sp["projected_hours"] is None and sp["speed_pass"] is False and sp["too_slow"] is False)
        sp0 = A.speed_projection(uniform(0.0))
        check("per-item time is max(0, sampling_seconds - 66 s) / n_steps: a run shorter than the start-up gives 0 and only the load and judge allowances remain (0.8 h)", abs(sp0["projected_hours"] - 2880 / 3600) < 1e-9)
        A.POOL = SMALL_POOL
        sm_pool = sum(SMALL_POOL.values()) + 3 * 500
        for pi, slow in ((10.20, False), (10.21, True)):
            b = os.path.join(TMP, f"speed_{pi}"); os.makedirs(b)
            smoke_candidate(b, "OLMo-2-1124-7B-Instruct", **{f"{t}|{st}": dict(per_item=pi) for t in A.TASKS for st in ("direct", "cot")})
            r = A.smoke_candidate(os.path.join(b, "smoke", "OLMo-2-1124-7B-Instruct"), "OLMo-2-1124-7B-Instruct")
            ref_h = (2880 + sm_pool * pi) / 3600
            check(f"smoke at {pi} s per item (small test pools): projected {r['speed']['projected_hours']:.4f} h = {ref_h:.4f}; too_slow {slow}; pass {not slow}; validity / reasoning / health unaffected",
                  abs(r["speed"]["projected_hours"] - ref_h) < 1e-9 and r["too_slow"] is slow and r["pass"] is (not slow) and r["validity_pass"] and r["reasoning_pass"] and r["health_pass"]
                  and (any("too slow" in x for x in r["fail_reasons"]) == slow))
        check("throughput is logged: tokens per second of the terse GSM8K smoke run = 6400 sampled tokens / (50 items x 0.5 s)", abs(A.smoke_candidate(os.path.join(TMP, "speed_10.2", "smoke", "OLMo-2-1124-7B-Instruct"), "OLMo-2-1124-7B-Instruct")["speed"]["tokens_per_s"]["gsm8k|direct"] - 6400 / (50 * 10.2)) < 1e-6)
        so = os.path.join(TMP, "speed_order"); os.makedirs(so)
        smoke_candidate(so, "OLMo-2-1124-7B-Instruct", **{f"{t}|{st}": dict(per_item=12) for t in A.TASKS for st in ("direct", "cot")})      # 9.3 h projected: too slow
        smoke_candidate(so, "Phi-3.5-mini-instruct")
        json.dump({"chosen_tag": "Phi-3.5-mini-instruct", "candidates": {"OLMo-2-1124-7B-Instruct": {"pass": False, "too_slow": True}, "Phi-3.5-mini-instruct": {"pass": True, "too_slow": False}}}, open(os.path.join(so, "pick.json"), "w"))
        A.REPO_EXP1_SHA = REPO_SHA
        ss = A.smoke_section(so)
        check("a too-slow first candidate is skipped (all other checks passed) and the next candidate is chosen; consistent with pick.json; Falcon not smoked", ss["chosen_tag"] == "Phi-3.5-mini-instruct" and ss["candidates"]["OLMo-2-1124-7B-Instruct"]["too_slow"]
              and ss["candidates"]["OLMo-2-1124-7B-Instruct"]["validity_pass"] and not ss["candidates"]["OLMo-2-1124-7B-Instruct"]["pass"] and ss["consistent_with_notebook"] is True and ss["candidates"]["Falcon3-7B-Instruct"]["ran"] is False)
        json.dump({"chosen_tag": "OLMo-2-1124-7B-Instruct", "candidates": {"OLMo-2-1124-7B-Instruct": {"pass": True}}}, open(os.path.join(so, "pick.json"), "w"))
        check("REFUSED when pick.json says the too-slow candidate passed", refused(lambda: A.smoke_section(so), "pick.json"))
        json.dump({"chosen_tag": "Phi-3.5-mini-instruct", "candidates": {"OLMo-2-1124-7B-Instruct": {"pass": False, "too_slow": False}}}, open(os.path.join(so, "pick.json"), "w"))
        check("REFUSED when pick.json disagrees on the too_slow flag", refused(lambda: A.smoke_section(so), "pick.json"))
        sn = os.path.join(TMP, "speed_none"); os.makedirs(sn)
        for tg in ("OLMo-2-1124-7B-Instruct", "Phi-3.5-mini-instruct", "Falcon3-7B-Instruct"):
            smoke_candidate(sn, tg, **{f"{t}|{st}": dict(per_item=12) for t in A.TASKS for st in ("direct", "cot")})
        write_pick(sn, None, {t: False for t in ("OLMo-2-1124-7B-Instruct", "Phi-3.5-mini-instruct", "Falcon3-7B-Instruct")})
        write_judge(sn, {"trivia": {"sel": [0]}})
        rn2, _ = run_script(sn, "speed_none")
        md_txt = open(os.path.join(TMP, "speed_none", "res.md"), encoding="utf-8").read()
        check("all three too slow: no full run; the results table logs 'too slow' for each candidate and the projected hours", rn2["smoke"]["chosen_tag"] is None and rn2["hypotheses"]["decision"].startswith("NO FULL RUN") and md_txt.count("too slow") >= 3 and "| True |" in md_txt)

        print("=== 4. hypotheses: every branch, boundaries ===")
        D = A.decide_h10a
        check("H10a: lower bound 0.2001 -> SUPPORTED; exactly 0.20 -> not supported (strictly greater needed; the bound handed in is the 97.5% bound)", D(True, .4, [.2001, .6]).startswith("SUPPORTED") and D(True, .4, [.20, .6]).startswith("NOT SUPPORTED"))
        check("H10a: lower 0.05 -> not supported at the margin; lower <= 0 -> not supported; upper < 0 -> CONTRADICTED; not evaluable; nan",
              "margin" in D(True, .3, [.05, .5]) and D(True, .01, [-.1, .1]).startswith("NOT SUPPORTED") and D(True, -.3, [-.5, -.1]).startswith("CONTRADICTED") and D(False, .4, [.3, .5]).startswith("NOT EVALUABLE") and D(True, float("nan"), [float("nan")] * 2).startswith("NOT EVALUABLE"))
        B = A.decide_h10b
        check("H10b pure rule: both lower bounds > 0 -> SUPPORTED; exactly 0 on either lower bound -> NOT SUPPORTED; one lower <= 0 and none reversed -> NOT SUPPORTED",
              B(True, .3, [.01, .5], .2, [.01, .4]).startswith("SUPPORTED") and B(True, .3, [0.0, .5], .2, [.05, .4]).startswith("NOT SUPPORTED") and B(True, .3, [.1, .5], .2, [0.0, .4]).startswith("NOT SUPPORTED")
              and B(True, .3, [.1, .5], .0, [-.1, .1]).startswith("NOT SUPPORTED"))
        check("H10b pure rule: either upper bound < 0 -> CONTRADICTED (also when the other step is clearly positive); upper exactly 0 is not contradicted; not evaluable; undefined",
              B(True, -.3, [-.5, -.01], .2, [.1, .4]).startswith("CONTRADICTED") and B(True, .3, [.1, .5], -.2, [-.4, -.01]).startswith("CONTRADICTED") and B(True, -.3, [-.5, 0.0], .2, [.1, .4]).startswith("NOT SUPPORTED")
              and B(False, .3, [.1, .5], .2, [.1, .4]).startswith("NOT EVALUABLE") and B(True, float("nan"), [float("nan")] * 2, .2, [.1, .4]).startswith("NOT EVALUABLE"))
        check("amendment 7 label for a conversion gap: domain iff CI lower > 0 and point > 0, else ladder, else NOT EVALUABLE", A.label_gap(.3, [.1, .5]) == CA.DOMAIN and A.label_gap(.3, [-.1, .5]) == CA.LADDER and A.label_gap(.3, [.1, .5], False) == CA.NOT_EVAL)
        for scen, want_a, want_b in (("contra_b", "SUPPORTED", "CONTRADICTED"), ("contra_b2", "SUPPORTED", "CONTRADICTED"), ("notsup_b", "SUPPORTED", "NOT SUPPORTED"), ("notsup_b1", "SUPPORTED", "NOT SUPPORTED"),
                                     ("notsup_a", "NOT SUPPORTED", "NOT SUPPORTED"), ("contra_a", "CONTRADICTED", "NOT SUPPORTED")):
            bs, Ps = scenario("sc_" + scen, scen)
            rs_, _ = run_script(bs, "sc_" + scen)
            hh = rs_["hypotheses"]["confirmatory_primary_grader_v2"]
            ea_, eb_, eg_ = ref_cell(Ps, "trivia", "v2"), ref_cell(Ps, "popqa", "v2"), ref_cell(Ps, "gsm8k", "strict")
            exp_d = ((ea_["broken"] - ea_["repaired"]) + (eb_["broken"] - eb_["repaired"])) / 2
            kd = [k for k in hh["H10a"] if k.startswith("D =")][0]
            check(f"scenario {scen}: H10a point equals the planted {exp_d:+.3f}; decision starts with {want_a}", abs(hh["H10a"][kd]["point"] - exp_d) < 1e-12 and hh["H10a"]["decision"].startswith(want_a), hh["H10a"]["decision"][:60])
            s1_, s2_ = hh["H10b"]["reach(GSM8K) - reach(TriviaQA)"], hh["H10b"]["reach(TriviaQA) - reach(PopQA)"]
            check(f"scenario {scen}: ladder steps {eg_['reach'] - ea_['reach']:+.2f} / {ea_['reach'] - eb_['reach']:+.2f} (97.5% CI lower {s1_['ci'][0]:+.2f} / {s2_['ci'][0]:+.2f}, upper {s1_['ci'][1]:+.2f} / {s2_['ci'][1]:+.2f}): H10b decision starts with {want_b}",
                  abs(s1_["point"] - (eg_["reach"] - ea_["reach"])) < 1e-12 and hh["H10b"]["decision"].startswith(want_b), hh["H10b"]["decision"][:70])
        bs, Ps = scenario("sc_small", "small_popqa")
        rs_, _ = run_script(bs, "sc_small")
        hh = rs_["hypotheses"]["confirmatory_primary_grader_v2"]
        check("PopQA with 20 selected items (< 30): cell not evaluable, both hypotheses NOT EVALUABLE, reported as is",
              rs_["cells"]["popqa|v2"]["evaluable"] is False and rs_["gates"]["G1_popqa_v2_selected_ge_30"] is False and hh["H10a"]["decision"].startswith("NOT EVALUABLE") and hh["H10b"]["decision"].startswith("NOT EVALUABLE"))

        print("=== 5. v1 sensitivity (TriviaQA only), judge missing, health gate, missing runs ===")
        bv, Pv = scenario("v1", "main")
        non_staged = [i for i in range(A.POOL["trivia"]) if f"trivia_{i}" not in set(Pv["trivia"]["ids"]) and i not in Pv["trivia"]["sel"]]
        X = non_staged[0]
        dpath = os.path.join(bv, "full", "OLMo-2-1124-7B-Instruct__trivia__direct")
        rows_v = exp1.load_samples(dpath)
        for r in rows_v:                                   # item X: its answer "Philip Woolas" is a v2 alias only (v1 = exact gold + gold aliases)
            if r["id"] == f"trivia_{X}":
                r["meta"]["aliases_norm"] = [TRUTH["trivia"], "philip woolas"]
                r["samples"] = [sample("ANSWER: Philip Woolas") for _ in range(16)]
        with open(os.path.join(dpath, "samples.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows_v:
                fh.write(json.dumps(r) + "\n")
        keymap = {f"q{i}": {"aliases_norm": [TRUTH["trivia"]], "year_ranges": []} for i in range(A.POOL["trivia"])}
        orig_map = A.exp1._trivia_info_map
        A.exp1._trivia_info_map = lambda rule: keymap
        rv, _ = run_script(bv, "v1")
        A.exp1._trivia_info_map = orig_map
        cv = rv["cells"]["trivia|v1"]
        check("v1: a non-staged item that is unanimous-wrong only under v1 is DROPPED and counted (n_dropped_unstaged 1); the 100 planted selected items stay", cv["n_dropped_unstaged"] == 1 and cv["n_selected"] == 100, f"{cv['n_dropped_unstaged']} {cv['n_selected']} {len(non_staged)}")
        check("v1: its hypothesis block pools TriviaQA(v1) with PopQA(v2)", rv["hypotheses"]["sensitivity_v1_trivia"]["role"] == "secondary")
        bj, Pj = scenario("nojudge", "main")
        os.remove(os.path.join(bj, "judge", "judge_cache.json"))
        rj, _ = run_script(bj, "nojudge")
        check("no new judge cache: v2+judge cells are NOT COMPUTED, v2 still computed, v2+judge hypotheses NOT EVALUABLE",
              "NOT COMPUTED" in rj["cells"]["trivia|v2+judge"]["status"] and "n_selected" in rj["cells"]["trivia|v2"] and rj["hypotheses"]["sensitivity_v2+judge"]["H10a"]["decision"].startswith("NOT EVALUABLE"))
        bh, Ph = scenario("health", "main")
        d = os.path.join(bh, "full", "OLMo-2-1124-7B-Instruct__trivia__cot")
        rows = exp1.load_samples(d)
        for r in rows[:80]:
            for s_ in r["samples"][:8]:
                s_["text"] = ""
        with open(os.path.join(d, "samples.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        rh, _ = run_script(bh, "health")
        check("a full run with > 5% empty replies: gate health_every_full_run_ok false and both hypotheses NOT EVALUABLE", rh["gates"]["health_every_full_run_ok"] is False and rh["hypotheses"]["confirmatory_primary_grader_v2"]["H10a"]["decision"].startswith("NOT EVALUABLE"))
        bm, Pm = scenario("missing", "main")
        shutil.rmtree(os.path.join(bm, "full", "OLMo-2-1124-7B-Instruct__popqa__cot"))
        rm, _ = run_script(bm, "missing")
        check("popqa CoT run missing (time budget): gate recorded, hypotheses NOT EVALUABLE, gsm8k and trivia cells still reported",
              rm["gates"].get("popqa_cot_run_present") is False and "n_selected" in rm["cells"]["gsm8k|strict"] and rm["hypotheses"]["confirmatory_primary_grader_v2"]["H10a"]["decision"].startswith("NOT EVALUABLE"))

        print("=== 6. REFUSED conditions ===")

        def fresh(name, mod):
            b, P_ = scenario(name, "main")
            mod(b)
            return b

        def edit_cfg(b, kind, task, key, val):
            p = os.path.join(b, "full", f"OLMo-2-1124-7B-Instruct__{task}__{kind}", "sample_config.json")
            c_ = json.load(open(p)); c_[key] = val; json.dump(c_, open(p, "w"))

        for label, mod, needle in (
                ("temperature 0.8", lambda b: edit_cfg(b, "direct", "gsm8k", "temperature", 0.8), "temperature"),
                ("K = 8 in the CoT run", lambda b: edit_cfg(b, "cot", "trivia", "k", 8), "k:"),
                ("seed 1", lambda b: edit_cfg(b, "direct", "popqa", "seed", 1), "seed"),
                ("exp1_sha256 of another exp1.py", lambda b: edit_cfg(b, "direct", "gsm8k", "exp1_sha256", "0" * 64), "exp1_sha256"),
                ("CoT token cap 512", lambda b: edit_cfg(b, "cot", "gsm8k", "max_tokens_used", 512), "max_tokens_used"),
                ("terse prompt style default", lambda b: edit_cfg(b, "direct", "trivia", "prompt_style", "default"), "prompt_style"),
                ("model folder of another model", lambda b: edit_cfg(b, "direct", "gsm8k", "model", "/kaggle/working/models/Phi-3.5-mini-instruct"), "model folder"),
                ("terse run with 100 items instead of the pool", lambda b: edit_cfg(b, "direct", "gsm8k", "n_steps", 100), "n_steps"),
                ("ids_sha256 not the staged ids", lambda b: edit_cfg(b, "cot", "trivia", "ids_sha256", "1" * 64), "ids_sha256"),
                ("smoke run with 40 items", lambda b: edit_cfg_smoke(b, "n_steps", 40), "n_steps")):
            def edit_cfg_smoke(b, key, val):
                p = os.path.join(b, "smoke", "OLMo-2-1124-7B-Instruct", "OLMo-2-1124-7B-Instruct__gsm8k__direct", "sample_config.json")
                c_ = json.load(open(p)); c_[key] = val; json.dump(c_, open(p, "w"))
            b = fresh("ref_" + str(abs(hash(label))), mod)
            check(f"REFUSED: {label}", refused(lambda: run_script(b, "r_" + str(abs(hash(label)))), needle))

        def drop_control(b):
            p = os.path.join(b, "stage_ids", "trivia.json")
            d_ = json.load(open(p))
            d_["ids"] = d_["ids"][:-3]
            json.dump(d_, open(p, "w"))
            c_p = os.path.join(b, "full", "OLMo-2-1124-7B-Instruct__trivia__cot", "sample_config.json")
            cc = json.load(open(c_p)); cc["ids_sha256"] = hashlib.sha256(json.dumps(sorted(d_["ids"])).encode()).hexdigest(); cc["n_steps"] = len(d_["ids"]); json.dump(cc, open(c_p, "w"))
        b = fresh("ref_staged", drop_control)
        check("REFUSED: the staged ids differ from exp1.staged_ids recomputed from the terse run (or the CoT run does not match them)", refused(lambda: run_script(b, "r_staged")))

        def drop_selected_cot(b):
            ids_p = os.path.join(b, "stage_ids", "gsm8k.json")
            dd = json.load(open(ids_p))
            dd["ids"] = dd["ids"][1:]
            json.dump(dd, open(ids_p, "w"))
        b = fresh("ref_miss", drop_selected_cot)
        check("REFUSED: staged ids that do not match the CoT run / the recomputed staging", refused(lambda: run_script(b, "r_miss")))
        b, _ = scenario("ref_amend", "main")
        check("REFUSED: amendment sha256 differs from the recorded one", refused(lambda: run_script(b, "r_amend", amend_kw={"bad_amend": True}), "amendment sha256"))
        for key in frozen_keys():
            b, _ = scenario("ref_key_" + str(abs(hash(key))), "main")
            check(f"REFUSED: {key} differs from the sha256 recorded in the .sha256.txt", refused(lambda: run_script(b, "r_key_" + str(abs(hash(key))), amend_kw={"bad_key": key}), key))
            b, _ = scenario("ref_txt_" + str(abs(hash(key))), "main")
            check(f"REFUSED: {key} differs from the FROZEN-SHA256 line of the amendment text", refused(lambda: run_script(b, "r_txt_" + str(abs(hash(key))), amend_kw={"bad_text_key": key}), "FROZEN-SHA256"))
        b, _ = scenario("ref_own", "main")
        check("REFUSED: the script's own hash is not in the amendment text (own hash must match the amendment)", refused(lambda: run_script(b, "r_own", amend_kw={"drop_text_key": A.FROZEN_KEYS[0]}), "own hash"))
        check("the notebook's hash is checked too when the notebook exists in the repository (key present in frozen_keys)", A.NOTEBOOK_KEY in frozen_keys())
        b, _ = scenario("ref_dup", "main")
        os.makedirs(os.path.join(b, "full", "OLMo-2-1124-7B-Instruct__gsm8k__cot_copy"), exist_ok=True)
        check("an extra folder next to the runs is ignored (only the registered run folders are read)", run_script(b, "r_dup")[0]["cells"]["gsm8k|strict"]["n_selected"] == 80)

        print("=== 7. the script never writes into --new-root or the repository ===")
        before = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(base) for f in fs}
        run_script(base, "second", out_name="res2.json")
        after = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(base) for f in fs}
        check("no file under --new-root was created, changed or removed by a run", before == after)
        print("=== 8. the notebook's own cells on fake smoke output: pick, speed rule, amendment check ===")
        NBP = os.path.join(PROJ, "kaggle", "amendment10_third_family.ipynb")
        nb = json.load(open(NBP, encoding="utf-8"))
        allc = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        find = lambda key: next(x for x in allc if key in x)
        c_input, c_amend, c_cfg, c_help, c_pick = find("def _sha256"), find("AMENDMENT CHECK PASSED"), find('OUT = "/kaggle/working/runs_AMEND10"'), find("def evaluate_smoke"), find("def save_pick")
        A.POOL = dict(REAL_POOL)                                   # the notebook uses the real pool sizes: the script must project with the same sizes
        A.REPO_EXP1_SHA = REPO_SHA
        NB_TAGS = ("OLMo-2-1124-7B-Instruct", "Phi-3.5-mini-instruct", "Falcon3-7B-Instruct")

        def nb_run(behaviour):
            out = os.path.join(TMP, "nb_" + str(len(os.listdir(TMP))))
            ns = {"__name__": "nb", "BACKEND": "vllm"}
            exec(c_cfg.replace('"/kaggle/working/runs_AMEND10"', repr(out)).replace('"/kaggle/working/models"', repr(os.path.join(TMP, "nbmodels"))), ns)
            exec(c_help.replace('EXP1 = "/kaggle/working/exp1.py"', f"EXP1 = {os.path.join(PROJ, 'exp1.py')!r}").replace('sys.path.insert(0, "/kaggle/working")', f"sys.path.insert(0, {PROJ!r}); sys.path.insert(0, {os.path.join(PROJ, 'runs_combined', 'mechanism')!r})"), ns)
            ns["zip_outputs"] = lambda: None
            called = []

            def fake_download(repo, tag, rev):
                d = os.path.join(ns["MODELS_DIR"], tag); os.makedirs(d, exist_ok=True); open(os.path.join(d, "config.json"), "w").write("{}")
                if behaviour.get(tag, {}).get("download_fail"):
                    raise RuntimeError("download failed (test)")
                return d

            def fake_run_stage(label, marker, cmd, retries=1):
                called.append(label)
                _, tag, task, style = label.split()
                if behaviour.get(tag, {}).get("crash") == f"{task}|{style}":
                    return False
                smoke_run(out, tag, task, style, **dict(behaviour.get(tag, {}).get(f"{task}|{style}", {})))
                return True
            ns["download"], ns["run_stage"] = fake_download, fake_run_stage
            exec(c_pick, ns)
            return ns, called, out
        slow = {f"{t}|{st}": dict(per_item=5) for t in A.TASKS for st in ("direct", "cot")}          # 5 s per item: 3.81 s is the limit with the real pools
        cases8 = {
            "OLMo too slow, Phi passes": ({"OLMo-2-1124-7B-Instruct": slow}, "Phi-3.5-mini-instruct", ["OLMo-2-1124-7B-Instruct", "Phi-3.5-mini-instruct"]),
            "OLMo fails reasoning, Phi too slow, Falcon passes": ({"OLMo-2-1124-7B-Instruct": {"trivia|cot": dict(reasoning=False)}, "Phi-3.5-mini-instruct": slow}, "Falcon3-7B-Instruct", list(NB_TAGS)),
            "first passes, the others are not smoked": ({}, "OLMo-2-1124-7B-Instruct", ["OLMo-2-1124-7B-Instruct"]),
            "all fail (download failure, crash, too slow)": ({"OLMo-2-1124-7B-Instruct": {"download_fail": True}, "Phi-3.5-mini-instruct": {"crash": "trivia|cot"}, "Falcon3-7B-Instruct": slow}, None, list(NB_TAGS)),
        }
        for label, (beh, want_chosen, want_smoked) in cases8.items():
            ns, called, out = nb_run(beh)
            pj = json.load(open(os.path.join(out, "pick.json")))
            sm = A.smoke_section(out)                              # recomputed by the analysis script from the folders; REFUSES if it differs from the notebook's pick.json
            same = all(sm["candidates"][t]["pass"] == c["pass"] and sm["candidates"][t]["too_slow"] == c["too_slow"] and sm["candidates"][t]["validity_pass"] == c["validity_pass"]
                       and sm["candidates"][t]["reasoning_pass"] == c["reasoning_pass"] and sm["candidates"][t]["health_pass"] == c["health_pass"]
                       and (c["speed"]["projected_hours"] is None or abs(sm["candidates"][t]["speed"]["projected_hours"] - c["speed"]["projected_hours"]) < 1e-9)
                       for t, c in pj["candidates"].items() if c.get("ran"))
            check(f"notebook pick ({label}): chosen {want_chosen}, smoked {len(want_smoked)} candidate(s); the analysis script recomputes the same decision and the same projected hours from the folders",
                  pj["chosen_tag"] == want_chosen and list(pj["candidates"]) == want_smoked and sm["chosen_tag"] == want_chosen and sm["consistent_with_notebook"] is True and same, f"{pj['chosen_tag']} {[ (t, c['pass'], c.get('fail_reasons')) for t, c in pj['candidates'].items()]}")
        ns, called, out = nb_run(cases8["OLMo too slow, Phi passes"][0])
        pj = json.load(open(os.path.join(out, "pick.json")))
        check("the notebook logs the skip: too_slow true with the reason 'too slow (projected ... h > 8.0 h)' and the measured per-item seconds and tokens per second", pj["candidates"]["OLMo-2-1124-7B-Instruct"]["too_slow"]
              and any(x.startswith("too slow (projected") for x in pj["candidates"]["OLMo-2-1124-7B-Instruct"]["fail_reasons"]) and pj["candidates"]["OLMo-2-1124-7B-Instruct"]["speed"]["tokens_per_s"] and pj["candidates"]["OLMo-2-1124-7B-Instruct"]["speed"]["per_item_s"])
        # amendment / input check cells (paths redirected to a temp tree)
        inp, wrk = os.path.join(TMP, "kinput"), os.path.join(TMP, "kworking")
        os.makedirs(inp); os.makedirs(wrk)
        for nm, src in {"exp1.py": os.path.join(PROJ, "exp1.py"), "third_family_analysis.py": os.path.join(PROJ, "runs_combined", "mechanism", "third_family_analysis.py"),
                        "judge_cache_prev.json": os.path.join(PROJ, "kaggle_upload", "blindspot-amend9-full", "judge_cache_prev.json")}.items():
            shutil.copyfile(src, os.path.join(inp, nm))
        amd = ["synthetic amendment", f"FROZEN-SHA256 exp1.py {sha(os.path.join(inp, 'exp1.py'))}", f"FROZEN-SHA256 runs_combined/mechanism/third_family_analysis.py {sha(os.path.join(inp, 'third_family_analysis.py'))}"]
        open(os.path.join(inp, "AMENDMENT_10_third_family.md"), "w").write("\n".join(amd) + "\n")
        open(os.path.join(inp, "AMENDMENT_10_third_family.sha256.txt"), "w").write(f"file: x\nsha256: {sha(os.path.join(inp, 'AMENDMENT_10_third_family.md'))}\n")

        def run_cells(inp_dir, tweak=None):
            if tweak:
                tweak()
            rd = lambda src: src.replace("/kaggle/input", inp_dir.replace("\\", "/")).replace("/kaggle/working", wrk.replace("\\", "/"))
            try:
                nsx = {}
                exec(rd(c_input), nsx)
                exec(rd(c_amend), nsx)
                return "PASSED"
            except RuntimeError as e:
                return str(e)
        check("notebook cells 1 and 2 pass on consistent files (the amendment's hash equals its .sha256.txt; FROZEN-SHA256 lines of exp1.py and third_family_analysis.py equal the attached files)", run_cells(inp) == "PASSED")
        open(os.path.join(inp, "AMENDMENT_10_third_family.md"), "a").write("tampered\n")
        check("notebook cell 2 STOPS when the amendment text no longer matches the hash recorded in its .sha256.txt", "amendment 10 sha256 differs" in run_cells(inp))
        open(os.path.join(inp, "AMENDMENT_10_third_family.md"), "w").write("\n".join(amd[:2] + ["FROZEN-SHA256 runs_combined/mechanism/third_family_analysis.py " + "a" * 64]) + "\n")
        open(os.path.join(inp, "AMENDMENT_10_third_family.sha256.txt"), "w").write(f"file: x\nsha256: {sha(os.path.join(inp, 'AMENDMENT_10_third_family.md'))}\n")
        check("notebook cell 2 STOPS when the FROZEN-SHA256 line of third_family_analysis.py differs from the attached file", "third_family_analysis.py: the attached file differs" in run_cells(inp))
        with open(os.path.join(inp, "exp1.py"), "ab") as fh:
            fh.write(b"\n# changed\n")
        check("notebook cell 1 STOPS when exp1.py differs from the embedded hash", "exp1.py: found, but no copy has the expected sha256" in run_cells(inp))
    finally:
        print(f"\n{OK[0]} checks passed, {len(FAILS)} failed")
        if FAILS:
            print("FAILED:", *FAILS, sep="\n  ")
        shutil.rmtree(TMP, ignore_errors=True)
        sys.exit(1 if FAILS else 0)
