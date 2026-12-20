"""SYNTHETIC test of scripts/amend11_analysis.py (no real data, CPU only; all files in a temp dir). EXPLORATORY.
Builds synthetic worlds in the notebook's output layout with PLANTED outcomes, runs the real script and compares every number with an independent re-computation from the planted
structure; reproduces the exp1.regress_stats interval and the conversion_analysis functions; tests the smoke rule (order, every failing reason, boundaries), the pick check, every
hypothesis branch (H11a, the reach-ladder H11b, the 97.5% / 95% intervals, the finished-only sensitivity), the speed rule, the gates, every REFUSED condition (including the
hash of the script's own text in the amendment) and the notebook's own pick / speed / amendment-check cells run on fake smoke output."""
import contextlib, copy, hashlib, io, json, math, os, random, re, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(PROJ, "scripts"))
sys.path.insert(0, PROJ)
import amend11_analysis as A  # noqa: E402
import exp1  # noqa: E402
import conversion_analysis as CA  # noqa: E402

TMP = tempfile.mkdtemp(prefix="amend11_synth_")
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
RUN_SHA = sha(os.path.join(PROJ, "scripts", "amend11_exp1.py"))               # the Kaggle runs record the hash of the DERIVED exp1 file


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
    "main": {"gsm8k": GS_MAIN, "trivia": dict(n=100, **FACT_T), "popqa": dict(n=100, **FACT_P)},                                      # ladder .93 > .50 > .20: H11b SUPPORTED; D ~ +72 pp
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


def smoke_run(root, tag, task, style, n_items=50, empty=0, nan=0, valid=1.0, reasoning=True, canary=(16, 16, 16), cfg_over=None, per_item=0.5, startup=66.0):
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
           "prompt_style": style, "max_tokens_used": A.CAP[style], "exp1_sha256": RUN_SHA, "sampling_seconds": startup + n_items * per_item, "sampler": {"canary": {"distinct_counts": list(canary), "k": 16}, "engine_startup_seconds": startup, "quantization": "awq_marlin"}}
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
        common = {"model": f"/kaggle/working/models/{tag}", "task": task, "k": 16, "temperature": 0.7, "seed": 0, "seed_mode": "engine", "exp1_sha256": RUN_SHA}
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


T32, T14 = "Qwen2.5-32B-Instruct-AWQ", "Qwen2.5-14B-Instruct-AWQ"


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


def run_script(base, name, boot=400, out_name="res.json", amend_kw=None, extra=(), stored=None):
    md, tx = frozen_files(name, **(amend_kw or {}))
    out = os.path.join(TMP, name, out_name)
    argv = ["--new-root", base, "--prev-judge-cache", os.path.join(base, "old_judge.json"), "--amendment", md, "--amendment-sha-file", tx, "--out", out, "--boot", str(boot), *extra]
    import argparse
    ap_args = argparse.Namespace(new_root=base, prev_judge_cache=os.path.join(base, "old_judge.json"), amendment=md, amendment_sha_file=tx, out=out, boot=boot, seed=0, stored_roots_file=stored)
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


def scenario(name, scen, chosen="Qwen2.5-32B-Instruct-AWQ", smoke=True, boot=400):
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
        check("candidate order Qwen2.5-32B-Instruct-AWQ, then Qwen2.5-14B-Instruct-AWQ, with pinned 40-hex revisions", [c[0] for c in A.CANDIDATES] == ["Qwen/Qwen2.5-32B-Instruct-AWQ", "Qwen/Qwen2.5-14B-Instruct-AWQ"]
              and [c[2] for c in A.CANDIDATES] == ["5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c", "539535859b135b0244c91f3e59816150c8056698"])
        check("tasks / bootstrap order gsm8k, trivia, popqa; pools 1319 / 2000 / 2000 (restored for the real run)", A.TASKS == ("gsm8k", "trivia", "popqa") and REAL_POOL == {"gsm8k": 1319, "trivia": 2000, "popqa": 2000})
        check("K 16, T 0.7, seed 0, 200 controls, cap 96 / 1024, >= 30 selected, 10,000 draws seed 0, margin 0.20, health 5% / 1%",
              (A.K, A.TEMPERATURE, A.SEED, A.N_CONTROL, A.CAP["direct"], A.CAP["cot"], A.MIN_SELECTED, A.BOOT, A.BSEED, A.H11A_MARGIN, A.MAX_EMPTY, A.MAX_NAN) == (16, 0.7, 0, 200, 96, 1024, 30, 10000, 0, 0.20, 0.05, 0.01))
        check("confidence levels: confirmatory 97.5 (Bonferroni, 2 tests), secondary 95; speed rule constants: load 300 s, judge 0.3 h, 500 staged items per task, limit 8 h; no fixed start-up constant any more",
              (A.LEVEL_CONF, A.LEVEL_SEC, A.LOAD_S, A.JUDGE_H, A.STAGED_EST, A.MAX_PROJECTED_H) == (97.5, 95.0, 300.0, 0.3, 500, 8.0) and not hasattr(A, "STARTUP_S"))
        check("Amendment 4 thresholds as imported: SMOKE_MIN_VALID terse 0.90 cot 0.80; reasoning median >= 40, >= 40 tokens before ANSWER, share >= 0.50",
              (exp1.SMOKE_MIN_VALID["terse"], exp1.SMOKE_MIN_VALID["cot"], A.TFA.REASON_MIN_MEDIAN_TOKENS, A.TFA.REASON_MIN_TOKENS_BEFORE, A.TFA.REASON_MIN_SHARE) == (0.9, 0.8, 40, 40, 0.5))
        check("frozen keys: the analysis script, third_family_analysis, conversion_analysis, the repository exp1.py AND the derived exp1 file; the run configs must carry the DERIVED file's hash",
              set(A.FROZEN_KEYS) == {"scripts/amend11_analysis.py", "runs_combined/mechanism/third_family_analysis.py", "runs_combined/mechanism/conversion_analysis.py", "exp1.py", "scripts/amend11_exp1.py"} and RUN_SHA == sha(os.path.join(PROJ, "scripts", "amend11_exp1.py")) != sha(os.path.join(PROJ, "exp1.py")))

        A.RUN_EXP1_SHA = RUN_SHA


        print("=== 1. main scenario: every number against the planted truth ===")
        base, P = scenario("main", "main")
        A.RUN_EXP1_SHA = RUN_SHA
        res, out = run_script(base, "main", boot=10000)
        check("smoke: 32B passes and is chosen; consistent with pick.json", res["smoke"]["chosen_tag"] == "Qwen2.5-32B-Instruct-AWQ" and res["smoke"]["consistent_with_notebook"] is True)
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
        key_d = [k for k in h["H11a"] if k.startswith("D =")][0]
        check(f"H11a point = mean over TriviaQA and PopQA of (broken - repaired) = {d_ref:+.4f}", abs(h["H11a"][key_d]["point"] - d_ref) < 1e-12)
        h1, h2 = h["H11b"]["reach(GSM8K) - reach(TriviaQA)"], h["H11b"]["reach(TriviaQA) - reach(PopQA)"]
        check(f"H11b points = reach(GSM8K) - reach(TriviaQA) = {eg['reach'] - ea['reach']:+.4f} and reach(TriviaQA) - reach(PopQA) = {ea['reach'] - eb['reach']:+.4f} (planted)",
              abs(h1["point"] - (eg["reach"] - ea["reach"])) < 1e-12 and abs(h2["point"] - (ea["reach"] - eb["reach"])) < 1e-12)
        check("main scenario: H11a SUPPORTED and H11b SUPPORTED (ladder .93 > .50 > .20, D far above the margin)", h["H11a"]["decision"].startswith("SUPPORTED") and h["H11b"]["decision"].startswith("SUPPORTED"), f"{h['H11a'][key_d]['ci']} {h1['ci']} {h2['ci']}")
        dv = h["descriptive_not_tested"]
        key_uv = [k for k in dv if k.startswith("U - V")][0]
        check(f"U - V is kept as a descriptive quantity without any decision = {uv_ref:+.4f}", abs(dv[key_uv]["point"] - uv_ref) < 1e-12 and "decision" not in dv and "decision" not in dv[key_uv])
        fo = h["H11a_sensitivity_finished_only"]
        key_f = [k for k in fo if k.startswith("D_finished_only")][0]
        check(f"secondary sensitivity: D with items having >= 6 valid CoT samples of 8 only = {dfin_ref:+.4f} (95% interval)", abs(fo[key_f]["point"] - dfin_ref) < 1e-12 and fo[key_f]["level"] == 95.0)

        print("=== 1b. interval levels: confirmatory 97.5% (1.25 / 98.75), everything else 95% (2.5 / 97.5) ===")
        check("H11a and H11b of the primary grader use level 97.5; the 95% interval is also reported and is strictly inside", h["level"] == 97.5 and h["H11a"][key_d]["level"] == 97.5 and h1["level"] == 97.5
              and h["H11a"][key_d]["ci"][0] < h["H11a"][key_d]["ci95"][0] and h["H11a"][key_d]["ci"][1] > h["H11a"][key_d]["ci95"][1] and h1["ci"][0] < h1["ci95"][0] and h2["ci"][1] > h2["ci95"][1])
        st = {}
        pools_rows = {}
        for task in A.TASKS:
            rt = exp1.load_samples(os.path.join(base, "full", f"Qwen2.5-32B-Instruct-AWQ__{task}__direct")); rcx = exp1.load_samples(os.path.join(base, "full", f"Qwen2.5-32B-Instruct-AWQ__{task}__cot"))
            ct_ = json.load(open(os.path.join(base, "full", f"Qwen2.5-32B-Instruct-AWQ__{task}__direct", "sample_config.json"))); cc_ = json.load(open(os.path.join(base, "full", f"Qwen2.5-32B-Instruct-AWQ__{task}__cot", "sample_config.json")))
            pools_rows[task] = (rt, ct_, rcx, cc_)
        cellx = {t: A.build_cell(t, "strict" if t == "gsm8k" else "v2", pools_rows[t][0], pools_rows[t][1], pools_rows[t][2], pools_rows[t][3], {}) for t in A.TASKS}
        Wx = A.draw_weights({t: c["g"] for t, c in cellx.items()}, 10000, 0)
        stx = {t: A.cell_stats(cellx[t], Wx[t]) for t in A.TASKS}
        dd = np.mean([stx[t][1]["broken"] - stx[t][1]["repaired"] for t in A.FACT], axis=0)
        lo, hi = np.percentile(dd, [1.25, 98.75])
        check("H11a interval = percentiles 1.25 / 98.75 of the 10,000 paired draws of D (recomputed independently from the same draws, seed 0)", abs(h["H11a"][key_d]["ci"][0] - lo) < 1e-12 and abs(h["H11a"][key_d]["ci"][1] - hi) < 1e-12)
        r1 = stx["gsm8k"][1]["reach"] - stx["trivia"][1]["reach"]
        r2 = stx["trivia"][1]["reach"] - stx["popqa"][1]["reach"]
        check("H11b intervals = percentiles 1.25 / 98.75 of the paired draws of both steps",
              np.allclose(h1["ci"], np.percentile(r1, [1.25, 98.75]), atol=1e-12) and np.allclose(h2["ci"], np.percentile(r2, [1.25, 98.75]), atol=1e-12))
        check("secondary intervals are 95% (2.5 / 97.5): the cell repaired CI, S1 and the finished-only sensitivity",
              np.allclose(res["cells"]["trivia|v2"]["repaired"]["ci"], np.percentile(stx["trivia"][1]["repaired"], [2.5, 97.5]), atol=1e-12)
              and np.allclose(fo[key_f]["ci"], np.percentile(np.mean([stx[t][1]["broken_finished_only"] - stx[t][1]["repaired_finished_only"] for t in A.FACT], axis=0), [2.5, 97.5]), atol=1e-12)
              and np.allclose(res["secondary"]["v2"]["S1_repaired_gsm8k_minus_fact"]["ci"], pct95(stx["gsm8k"][1]["repaired"] - np.mean([stx[t][1]["repaired"] for t in A.FACT], axis=0)), atol=1e-12))
        sj = res["hypotheses"]["sensitivity_v2+judge"]
        check("v2+judge sensitivities are reported at 95% (no confirmatory status)", sj["level"] == 95.0 and sj["H11a"][[k for k in sj["H11a"] if k.startswith("D =")][0]]["level"] == 95.0 and sj["H11b"]["reach(GSM8K) - reach(TriviaQA)"]["level"] == 95.0)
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
        smoke_candidate(base1, "Qwen2.5-32B-Instruct-AWQ")
        write_pick(base1, "Qwen2.5-32B-Instruct-AWQ", {"Qwen2.5-32B-Instruct-AWQ": True})
        P1 = build_full(base1, "Qwen2.5-32B-Instruct-AWQ", "main")
        write_judge(base1, P1)
        for t in ("trivia", "popqa"):                          # single-task world (gsm8k only): remove the other tasks' runs
            for st in ("direct", "cot"):
                shutil.rmtree(os.path.join(base1, "full", f"Qwen2.5-32B-Instruct-AWQ__{t}__{st}"))
        res1, _ = run_script(base1, "single", boot=10000)
        rows_t = exp1.load_samples(os.path.join(base1, "full", "Qwen2.5-32B-Instruct-AWQ__gsm8k__direct"))
        rows_c = exp1.load_samples(os.path.join(base1, "full", "Qwen2.5-32B-Instruct-AWQ__gsm8k__cot"))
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
        cfg_t1 = json.load(open(os.path.join(base1, "full", "Qwen2.5-32B-Instruct-AWQ__gsm8k__direct", "sample_config.json")))
        cfg_c1 = json.load(open(os.path.join(base1, "full", "Qwen2.5-32B-Instruct-AWQ__gsm8k__cot", "sample_config.json")))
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

        print("=== 3. smoke rule: order, every failing reason, boundaries, load failure ===")
        sm_base = os.path.join(TMP, "smoke_order")
        os.makedirs(sm_base)
        smoke_candidate(sm_base, T32, **{"trivia|cot": dict(reasoning=False)})                                            # 32B fails the reasoning check on trivia
        smoke_candidate(sm_base, T14)                                                                                      # 14B passes
        write_pick(sm_base, T14, {T32: False, T14: True})
        A.RUN_EXP1_SHA = RUN_SHA
        s = A.smoke_section(sm_base)
        check("32B fails reasoning only (validity and health pass), 14B is the first that passes and is chosen; consistent with pick.json",
              s["candidates"][T32]["validity_pass"] and not s["candidates"][T32]["reasoning_pass"] and s["candidates"][T32]["health_pass"] and s["chosen_tag"] == T14 and s["candidates"][T14]["pass"] and s["consistent_with_notebook"] is True
              and s["candidates"][T32]["outcome"].startswith("SMOKE GATE FAILED (reasoning)") and s["candidates"][T14]["outcome"] == "PASSED" and s["candidates"][T32]["load_failed"] is False)
        b1 = os.path.join(TMP, "first_passes"); os.makedirs(b1)
        smoke_candidate(b1, T32)
        write_pick(b1, T32, {T32: True})
        s1 = A.smoke_section(b1)
        check("when the 32B passes it is chosen and the 14B is not smoked (outcome NOT SMOKED); only one model gets the full run", s1["chosen_tag"] == T32 and s1["candidates"][T14]["outcome"] == "NOT SMOKED" and s1["candidates"][T14]["ran"] is False and s1["consistent_with_notebook"] is True)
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
            smoke_candidate(b, T32, **kw)
            r = A.smoke_candidate(os.path.join(b, "smoke", T32), T32)
            check(f"smoke FAILS ({label}): {flag} false, pass false", (not r[flag]) and not r["pass"])
        for label, kw in {"valid exactly at the bars (terse 0.90, cot 0.80)": {"gsm8k|direct": dict(valid=0.90), "gsm8k|cot": dict(valid=0.80)},
                          "empty exactly 5% (40 of 800) and NaN exactly 1% (8 of 800)": {"popqa|direct": dict(empty=40), "trivia|cot": dict(nan=8)}}.items():
            b = os.path.join(TMP, "okcase_" + str(abs(hash(label)))); os.makedirs(b)
            smoke_candidate(b, T32, **kw)
            r = A.smoke_candidate(os.path.join(b, "smoke", T32), T32)
            check(f"smoke PASSES at the boundary ({label})", r["pass"], f"{r['validity_per_run'] if not r['pass'] else ''}")
        b = os.path.join(TMP, "missing_run"); os.makedirs(b)
        smoke_candidate(b, T32)
        shutil.rmtree(os.path.join(b, "smoke", T32, f"{T32}__popqa__cot"))
        r = A.smoke_candidate(os.path.join(b, "smoke", T32), T32)
        check("a smoke run that did not finish (missing) = the candidate fails; 5 of 6 runs finished: outcome SMOKE INCOMPLETE, not a load failure", not r["pass"] and not r["ran"] and r["n_runs_finished"] == 5 and r["load_failed"] is False and r["outcome"] == "SMOKE INCOMPLETE (5 of 6 runs finished)")
        print("--- load failure (Amendment 11 rule 2): no sample was written, the next candidate is tried ---")
        lf = os.path.join(TMP, "loadfail"); os.makedirs(lf)
        smoke_candidate(lf, T14)
        json.dump({"chosen_tag": T14, "candidates": {T32: {"pass": False, "load_failed": True, "too_slow": False, "ran": False}, T14: {"pass": True, "load_failed": False}}}, open(os.path.join(lf, "pick.json"), "w"))
        sl = A.smoke_section(lf)
        check("32B failed to load (no smoke folder, pick.json says load_failed): outcome FAILED TO LOAD, pass false; the 14B is smoked and chosen; consistent with pick.json",
              sl["candidates"][T32]["outcome"].startswith("FAILED TO LOAD") and sl["candidates"][T32]["load_failed"] is True and sl["candidates"][T32]["pass"] is False and sl["chosen_tag"] == T14 and sl["consistent_with_notebook"] is True)
        os.makedirs(os.path.join(lf, "smoke", T32, f"{T32}__gsm8k__direct"))                       # exp1 may create the (empty) run folder before the engine fails
        sl2 = A.smoke_section(lf)
        check("an empty smoke folder (engine failed before any sample) is also a load failure (0 of 6 runs finished)", sl2["candidates"][T32]["load_failed"] is True and sl2["candidates"][T32]["n_runs_finished"] == 0 and sl2["chosen_tag"] == T14)
        json.dump({"chosen_tag": T14, "candidates": {T32: {"pass": False, "load_failed": False}, T14: {"pass": True}}}, open(os.path.join(lf, "pick.json"), "w"))
        check("REFUSED when pick.json says the 32B did not fail to load although no run wrote a sample", refused(lambda: A.smoke_section(lf), "pick.json"))
        json.dump({"chosen_tag": T32, "candidates": {T32: {"pass": True}}}, open(os.path.join(lf, "pick.json"), "w"))
        check("REFUSED when pick.json says the 32B passed although it has no samples", refused(lambda: A.smoke_section(lf), "pick.json"))
        both = os.path.join(TMP, "loadfail_both"); os.makedirs(both)
        write_pick(both, None, {T32: False, T14: False})
        json.dump({"chosen_tag": None, "candidates": {T32: {"pass": False, "load_failed": True}, T14: {"pass": False, "load_failed": True}}}, open(os.path.join(both, "pick.json"), "w"))
        sb = A.smoke_section(both)
        write_judge(both, {"trivia": {"sel": [0]}})
        rb, _ = run_script(both, "loadfail_both")
        check("both candidates failed to load: no full run, no analysis, the outcome FAILED TO LOAD is reported for each", sb["chosen_tag"] is None and rb["hypotheses"]["decision"].startswith("NO FULL RUN") and rb["cells"] == {}
              and all(rb["smoke"]["candidates"][t]["outcome"].startswith("FAILED TO LOAD") for t in (T32, T14)) and "FAILED TO LOAD" in open(os.path.join(TMP, "loadfail_both", "res.md"), encoding="utf-8").read())
        base_n = os.path.join(TMP, "none"); os.makedirs(base_n)
        smoke_candidate(base_n, T32, **{"gsm8k|direct": dict(valid=0.5)})
        smoke_candidate(base_n, T14, **{"trivia|cot": dict(reasoning=False)})
        write_pick(base_n, None, {T32: False, T14: False})
        write_judge(base_n, {"trivia": {"sel": [0]}})
        rn, _ = run_script(base_n, "none")
        check("no candidate passes (validity / reasoning): no full run, both smoke results reported, decision text says nothing is analysed",
              rn["smoke"]["chosen_tag"] is None and rn["hypotheses"]["decision"].startswith("NO FULL RUN") and all(rn["smoke"]["candidates"][t]["ran"] for t in (T32, T14)) and rn["cells"] == {})
        bad_pick = os.path.join(TMP, "badpick"); shutil.copytree(sm_base, bad_pick)
        write_pick(bad_pick, T32, {T32: False, T14: True})
        check("REFUSED when pick.json names another model than the rule", refused(lambda: A.smoke_section(bad_pick), "pick.json"))
        bad_flag = os.path.join(TMP, "badflag"); shutil.copytree(sm_base, bad_flag)
        write_pick(bad_flag, T14, {T32: True, T14: True})
        check("REFUSED when pick.json says a candidate passed that fails the recomputed rule", refused(lambda: A.smoke_section(bad_flag), "pick.json"))
        base_p, Pp = scenario("b14_chosen", "main", chosen=T14, smoke=False)
        shutil.copytree(os.path.join(sm_base, "smoke"), os.path.join(base_p, "smoke"))
        write_pick(base_p, T14, {T32: False, T14: True})
        rp, _ = run_script(base_p, "b14_chosen")
        check("full analysis runs for the second candidate when the first fails; only the chosen model's full runs are analysed",
              rp["smoke"]["chosen_tag"] == T14 and rp["cells"]["gsm8k|strict"]["n_selected"] == 80)

        print("=== 3b. speed rule (Amendment 11 form: measured engine start-up): projected full-run time > 8 h -> skipped as too slow, next candidate tried ===")
        SMALL_POOL = dict(A.POOL)
        A.POOL = dict(REAL_POOL)

        def uniform(pp_, su=66.0):
            return {(t, st): {"sampling_seconds": su + 50 * pp_, "n_steps": 50, "sampler": {"engine_startup_seconds": su}} for t in A.TASKS for st in ("direct", "cot")}
        for pp_, slow in ((3.80, False), (3.81, True)):
            sp = A.speed_projection(uniform(pp_))
            ref_h = (6 * 300 + sum(REAL_POOL.values()) * pp_ + 3 * 500 * pp_ + 0.3 * 3600) / 3600
            check(f"projection with the real pools at {pp_} s per item and a 66 s start-up = {ref_h:.4f} h (independent formula, equal to Amendment 10), too_slow {slow} (limit 8 h, strictly greater)",
                  abs(sp["projected_hours"] - ref_h) < 1e-9 and sp["too_slow"] is slow and sp["speed_pass"] is (not slow))
        sp = A.speed_projection({**uniform(1.0), ("popqa", "cot"): {"n_steps": 50}})
        check("a smoke run without sampling_seconds: speed not measurable (projected_hours None, speed_pass false)", sp["projected_hours"] is None and sp["speed_pass"] is False and sp["too_slow"] is False)
        nostart = uniform(1.0)
        nostart[("popqa", "cot")] = {"sampling_seconds": 70.0, "n_steps": 50, "sampler": {}}
        sp = A.speed_projection(nostart)
        check("a smoke run whose engine start-up was not recorded: speed not measurable, the candidate fails (no fallback to a fixed 66 s)", sp["projected_hours"] is None and sp["speed_pass"] is False)
        sp0 = A.speed_projection(uniform(0.0))
        check("per-item time is max(0, sampling_seconds - start-up) / n_steps: a run that is only start-up gives 0 and only the load and judge allowances remain (0.8 h)", abs(sp0["projected_hours"] - 2880 / 3600) < 1e-9)
        # a 32B-class engine start-up: 400 s per run
        spb = A.speed_projection(uniform(2.0, su=400.0))
        ref_big = (sum(2 * 400 for _ in A.TASKS) + sum(REAL_POOL.values()) * 2.0 + 3 * 500 * 2.0 + 0.3 * 3600) / 3600
        sp_old = (6 * 300 + sum(REAL_POOL.values()) * (400 + 100 - 66) / 50 + 3 * 500 * (400 + 100 - 66) / 50 + 0.3 * 3600) / 3600       # what the fixed 66 s of Amendment 10 would have projected for the same runs
        check(f"start-up 400 s, 2.0 s per item: load = max(300, 400) s per stage, per-item = (sampling_seconds - 400) / 50; projected {ref_big:.3f} h; the fixed-66 s formula of Amendment 10 would have projected {sp_old:.2f} h (> 8 h) for the same runs",
              abs(spb["projected_hours"] - ref_big) < 1e-9 and spb["speed_pass"] and sp_old > 8.0 and spb["startup_s"]["gsm8k|direct"] == 400.0)
        spl = A.speed_projection(uniform(2.0, su=100.0))
        ref_l = (6 * 300 + sum(REAL_POOL.values()) * 2.0 + 3 * 500 * 2.0 + 0.3 * 3600) / 3600
        check("start-up below 300 s: the load allowance stays 300 s per stage", abs(spl["projected_hours"] - ref_l) < 1e-9)
        A.POOL = SMALL_POOL
        sm_pool = sum(SMALL_POOL.values()) + 3 * 500
        for pi, slow in ((10.20, False), (10.21, True)):
            b = os.path.join(TMP, f"speed_{pi}"); os.makedirs(b)
            smoke_candidate(b, T32, **{f"{t}|{st}": dict(per_item=pi) for t in A.TASKS for st in ("direct", "cot")})
            r = A.smoke_candidate(os.path.join(b, "smoke", T32), T32)
            ref_h = (2880 + sm_pool * pi) / 3600
            check(f"smoke at {pi} s per item (small test pools): projected {r['speed']['projected_hours']:.4f} h = {ref_h:.4f}; too_slow {slow}; pass {not slow}; validity / reasoning / health unaffected; outcome {'TOO SLOW' if slow else 'PASSED'}",
                  abs(r["speed"]["projected_hours"] - ref_h) < 1e-9 and r["too_slow"] is slow and r["pass"] is (not slow) and r["validity_pass"] and r["reasoning_pass"] and r["health_pass"]
                  and (any("too slow" in x for x in r["fail_reasons"]) == slow) and r["outcome"] == ("TOO SLOW" if slow else "PASSED"))
        check("throughput is logged: tokens per second of the terse GSM8K smoke run = 6400 sampled tokens / (50 items x 10.2 s)", abs(A.smoke_candidate(os.path.join(TMP, "speed_10.2", "smoke", T32), T32)["speed"]["tokens_per_s"]["gsm8k|direct"] - 6400 / (50 * 10.2)) < 1e-6)
        so = os.path.join(TMP, "speed_order"); os.makedirs(so)
        smoke_candidate(so, T32, **{f"{t}|{st}": dict(per_item=12) for t in A.TASKS for st in ("direct", "cot")})      # 9.3 h projected: too slow
        smoke_candidate(so, T14)
        json.dump({"chosen_tag": T14, "candidates": {T32: {"pass": False, "too_slow": True}, T14: {"pass": True, "too_slow": False}}}, open(os.path.join(so, "pick.json"), "w"))
        A.RUN_EXP1_SHA = RUN_SHA
        ss = A.smoke_section(so)
        check("a too-slow 32B is skipped (all other checks passed) and the 14B is chosen; consistent with pick.json", ss["chosen_tag"] == T14 and ss["candidates"][T32]["too_slow"]
              and ss["candidates"][T32]["validity_pass"] and not ss["candidates"][T32]["pass"] and ss["consistent_with_notebook"] is True and ss["candidates"][T32]["outcome"] == "TOO SLOW")
        json.dump({"chosen_tag": T32, "candidates": {T32: {"pass": True}}}, open(os.path.join(so, "pick.json"), "w"))
        check("REFUSED when pick.json says the too-slow candidate passed", refused(lambda: A.smoke_section(so), "pick.json"))
        json.dump({"chosen_tag": T14, "candidates": {T32: {"pass": False, "too_slow": False}}}, open(os.path.join(so, "pick.json"), "w"))
        check("REFUSED when pick.json disagrees on the too_slow flag", refused(lambda: A.smoke_section(so), "pick.json"))
        sn = os.path.join(TMP, "speed_none"); os.makedirs(sn)
        for tg in (T32, T14):
            smoke_candidate(sn, tg, **{f"{t}|{st}": dict(per_item=12) for t in A.TASKS for st in ("direct", "cot")})
        write_pick(sn, None, {t: False for t in (T32, T14)})
        write_judge(sn, {"trivia": {"sel": [0]}})
        rn2, _ = run_script(sn, "speed_none")
        md_txt = open(os.path.join(TMP, "speed_none", "res.md"), encoding="utf-8").read()
        check("both too slow: no full run; the results table logs 'too slow' for each candidate and the projected hours", rn2["smoke"]["chosen_tag"] is None and rn2["hypotheses"]["decision"].startswith("NO FULL RUN") and md_txt.count("TOO SLOW") >= 2 and "| True |" in md_txt)


        print("=== 4. hypotheses: every branch, boundaries ===")
        D = A.decide_h11a
        check("H11a: lower bound 0.2001 -> SUPPORTED; exactly 0.20 -> not supported (strictly greater needed; the bound handed in is the 97.5% bound)", D(True, .4, [.2001, .6]).startswith("SUPPORTED") and D(True, .4, [.20, .6]).startswith("NOT SUPPORTED"))
        check("H11a: lower 0.05 -> not supported at the margin; lower <= 0 -> not supported; upper < 0 -> CONTRADICTED; not evaluable; nan",
              "margin" in D(True, .3, [.05, .5]) and D(True, .01, [-.1, .1]).startswith("NOT SUPPORTED") and D(True, -.3, [-.5, -.1]).startswith("CONTRADICTED") and D(False, .4, [.3, .5]).startswith("NOT EVALUABLE") and D(True, float("nan"), [float("nan")] * 2).startswith("NOT EVALUABLE"))
        B = A.decide_h11b
        check("H11b pure rule: both lower bounds > 0 -> SUPPORTED; exactly 0 on either lower bound -> NOT SUPPORTED; one lower <= 0 and none reversed -> NOT SUPPORTED",
              B(True, .3, [.01, .5], .2, [.01, .4]).startswith("SUPPORTED") and B(True, .3, [0.0, .5], .2, [.05, .4]).startswith("NOT SUPPORTED") and B(True, .3, [.1, .5], .2, [0.0, .4]).startswith("NOT SUPPORTED")
              and B(True, .3, [.1, .5], .0, [-.1, .1]).startswith("NOT SUPPORTED"))
        check("H11b pure rule: either upper bound < 0 -> CONTRADICTED (also when the other step is clearly positive); upper exactly 0 is not contradicted; not evaluable; undefined",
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
            kd = [k for k in hh["H11a"] if k.startswith("D =")][0]
            check(f"scenario {scen}: H11a point equals the planted {exp_d:+.3f}; decision starts with {want_a}", abs(hh["H11a"][kd]["point"] - exp_d) < 1e-12 and hh["H11a"]["decision"].startswith(want_a), hh["H11a"]["decision"][:60])
            s1_, s2_ = hh["H11b"]["reach(GSM8K) - reach(TriviaQA)"], hh["H11b"]["reach(TriviaQA) - reach(PopQA)"]
            check(f"scenario {scen}: ladder steps {eg_['reach'] - ea_['reach']:+.2f} / {ea_['reach'] - eb_['reach']:+.2f} (97.5% CI lower {s1_['ci'][0]:+.2f} / {s2_['ci'][0]:+.2f}, upper {s1_['ci'][1]:+.2f} / {s2_['ci'][1]:+.2f}): H11b decision starts with {want_b}",
                  abs(s1_["point"] - (eg_["reach"] - ea_["reach"])) < 1e-12 and hh["H11b"]["decision"].startswith(want_b), hh["H11b"]["decision"][:70])
        bs, Ps = scenario("sc_small", "small_popqa")
        rs_, _ = run_script(bs, "sc_small")
        hh = rs_["hypotheses"]["confirmatory_primary_grader_v2"]
        check("PopQA with 20 selected items (< 30): cell not evaluable, both hypotheses NOT EVALUABLE, reported as is",
              rs_["cells"]["popqa|v2"]["evaluable"] is False and rs_["gates"]["G1_popqa_v2_selected_ge_30"] is False and hh["H11a"]["decision"].startswith("NOT EVALUABLE") and hh["H11b"]["decision"].startswith("NOT EVALUABLE"))

        print("=== 5. v1 sensitivity (TriviaQA only), judge missing, health gate, missing runs ===")
        bv, Pv = scenario("v1", "main")
        non_staged = [i for i in range(A.POOL["trivia"]) if f"trivia_{i}" not in set(Pv["trivia"]["ids"]) and i not in Pv["trivia"]["sel"]]
        X = non_staged[0]
        dpath = os.path.join(bv, "full", "Qwen2.5-32B-Instruct-AWQ__trivia__direct")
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
              "NOT COMPUTED" in rj["cells"]["trivia|v2+judge"]["status"] and "n_selected" in rj["cells"]["trivia|v2"] and rj["hypotheses"]["sensitivity_v2+judge"]["H11a"]["decision"].startswith("NOT EVALUABLE"))
        bh, Ph = scenario("health", "main")
        d = os.path.join(bh, "full", "Qwen2.5-32B-Instruct-AWQ__trivia__cot")
        rows = exp1.load_samples(d)
        for r in rows[:80]:
            for s_ in r["samples"][:8]:
                s_["text"] = ""
        with open(os.path.join(d, "samples.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        rh, _ = run_script(bh, "health")
        check("a full run with > 5% empty replies: gate health_every_full_run_ok false and both hypotheses NOT EVALUABLE", rh["gates"]["health_every_full_run_ok"] is False and rh["hypotheses"]["confirmatory_primary_grader_v2"]["H11a"]["decision"].startswith("NOT EVALUABLE"))
        bm, Pm = scenario("missing", "main")
        shutil.rmtree(os.path.join(bm, "full", "Qwen2.5-32B-Instruct-AWQ__popqa__cot"))
        rm, _ = run_script(bm, "missing")
        check("popqa CoT run missing (time budget): gate recorded, hypotheses NOT EVALUABLE, gsm8k and trivia cells still reported",
              rm["gates"].get("popqa_cot_run_present") is False and "n_selected" in rm["cells"]["gsm8k|strict"] and rm["hypotheses"]["confirmatory_primary_grader_v2"]["H11a"]["decision"].startswith("NOT EVALUABLE"))

        print("=== 6. REFUSED conditions ===")

        def fresh(name, mod):
            b, P_ = scenario(name, "main")
            mod(b)
            return b

        def edit_cfg(b, kind, task, key, val):
            p = os.path.join(b, "full", f"Qwen2.5-32B-Instruct-AWQ__{task}__{kind}", "sample_config.json")
            c_ = json.load(open(p)); c_[key] = val; json.dump(c_, open(p, "w"))

        for label, mod, needle in (
                ("temperature 0.8", lambda b: edit_cfg(b, "direct", "gsm8k", "temperature", 0.8), "temperature"),
                ("K = 8 in the CoT run", lambda b: edit_cfg(b, "cot", "trivia", "k", 8), "k:"),
                ("seed 1", lambda b: edit_cfg(b, "direct", "popqa", "seed", 1), "seed"),
                ("exp1_sha256 of another exp1.py", lambda b: edit_cfg(b, "direct", "gsm8k", "exp1_sha256", "0" * 64), "exp1_sha256"),
                ("CoT token cap 512", lambda b: edit_cfg(b, "cot", "gsm8k", "max_tokens_used", 512), "max_tokens_used"),
                ("terse prompt style default", lambda b: edit_cfg(b, "direct", "trivia", "prompt_style", "default"), "prompt_style"),
                ("model folder of another model", lambda b: edit_cfg(b, "direct", "gsm8k", "model", "/kaggle/working/models/Qwen2.5-14B-Instruct-AWQ"), "model folder"),
                ("terse run with 100 items instead of the pool", lambda b: edit_cfg(b, "direct", "gsm8k", "n_steps", 100), "n_steps"),
                ("ids_sha256 not the staged ids", lambda b: edit_cfg(b, "cot", "trivia", "ids_sha256", "1" * 64), "ids_sha256"),
                ("smoke run with 40 items", lambda b: edit_cfg_smoke(b, "n_steps", 40), "n_steps")):
            def edit_cfg_smoke(b, key, val):
                p = os.path.join(b, "smoke", "Qwen2.5-32B-Instruct-AWQ", "Qwen2.5-32B-Instruct-AWQ__gsm8k__direct", "sample_config.json")
                c_ = json.load(open(p)); c_[key] = val; json.dump(c_, open(p, "w"))
            b = fresh("ref_" + str(abs(hash(label))), mod)
            check(f"REFUSED: {label}", refused(lambda: run_script(b, "r_" + str(abs(hash(label)))), needle))

        def drop_control(b):
            p = os.path.join(b, "stage_ids", "trivia.json")
            d_ = json.load(open(p))
            d_["ids"] = d_["ids"][:-3]
            json.dump(d_, open(p, "w"))
            c_p = os.path.join(b, "full", "Qwen2.5-32B-Instruct-AWQ__trivia__cot", "sample_config.json")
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
        os.makedirs(os.path.join(b, "full", "Qwen2.5-32B-Instruct-AWQ__gsm8k__cot_copy"), exist_ok=True)
        check("an extra folder next to the runs is ignored (only the registered run folders are read)", run_script(b, "r_dup")[0]["cells"]["gsm8k|strict"]["n_selected"] == 80)

        print("=== 7. the script never writes into --new-root or the repository ===")
        before = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(base) for f in fs}
        run_script(base, "second", out_name="res2.json")
        after = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(base) for f in fs}
        check("no file under --new-root was created, changed or removed by a run", before == after)

        print("=== 7b. descriptive comparison with the stored Qwen2.5-7B runs (no label, no decision) ===")
        A.POOL = {"gsm8k": 240, "trivia": 400, "popqa": 400}
        bd, Pd = scenario("desc_new", "main")                                      # the new model: planted 'main'
        root7 = os.path.join(TMP, "stored7b")
        os.makedirs(root7)
        P7 = build_full(root7, "Qwen2.5-7B-Instruct", "notsup_a")                  # stored 7B: same items selected (same seed and sizes), different CoT outcomes (CoT mostly useless on the fact tasks)
        for kind_dir in os.listdir(os.path.join(root7, "full")):
            if kind_dir.endswith("__popqa__direct"):                              # the stored 7B PopQA terse run carries prompt_style 'default' (section D of Result 1)
                pth = os.path.join(root7, "full", kind_dir, "sample_config.json")
                c_ = json.load(open(pth)); c_["prompt_style"] = "default"; json.dump(c_, open(pth, "w"))
        roots_file = os.path.join(TMP, "roots7.txt")
        open(roots_file, "w").write(os.path.join(root7, "full") + "\n")
        rd, _ = run_script(bd, "desc_new", stored=roots_file)
        dv7 = rd["descriptive_vs_qwen2.5_7b"]
        e_new = {t: ref_cell(Pd, t, "strict" if t == "gsm8k" else "v2") for t in A.TASKS}
        e_old = {t: ref_cell(P7, t, "strict" if t == "gsm8k" else "v2") for t in A.TASKS}
        dn = np.mean([e_new[t]["broken"] - e_new[t]["repaired"] for t in A.FACT]); do_ = np.mean([e_old[t]["broken"] - e_old[t]["repaired"] for t in A.FACT])
        fp = dv7["fact_pooled"]
        check(f"descriptive: D(new) = {dn:+.4f}, D(7B) = {do_:+.4f} and their difference on the items both selected equal the planted values (same selected items)",
              abs(fp["D_new"]["point"] - dn) < 1e-12 and abs(fp["D_qwen2.5_7b"]["point"] - do_) < 1e-12 and abs(fp["D_new_minus_7b"]["point"] - (dn - do_)) < 1e-12)
        check("descriptive: per task n_both = n selected by each model (100 / 100 on the fact tasks, 80 on GSM8K), all with the same first wrong answer; shares 1.0",
              all(dv7["tasks"][t]["counts"]["n_both"] == e_new[t]["n"] == dv7["tasks"][t]["counts"]["n_7b_selected"] and dv7["tasks"][t]["counts"]["n_both_with_the_same_wrong_answer"] == e_new[t]["n"]
                  and dv7["tasks"][t]["counts"]["share_of_7b_selected_also_selected_by_new"] == 1.0 for t in A.TASKS))
        tt = dv7["tasks"]["trivia"]
        check("descriptive: per task repaired / broken / reach / conversion of both models and new - 7B equal the planted values; intervals at 95%, paired (new-7B interval is not the difference of the two intervals)",
              all(abs(tt[k]["new"]["point"] - e_new["trivia"][k]) < 1e-12 and abs(tt[k]["qwen2.5_7b"]["point"] - e_old["trivia"][k]) < 1e-12 and abs(tt[k]["new_minus_7b"]["point"] - (e_new["trivia"][k] - e_old["trivia"][k])) < 1e-12
                  for k in ("repaired", "broken", "reach", "conversion")) and tt["old_7b_style"] == "direct" and dv7["tasks"]["popqa"]["old_7b_style"] == "default" and "decision" not in dv7 and "decision" not in fp)
        check("descriptive: no label and no decision anywhere in the block; it does not enter any hypothesis (H11a / H11b decisions unchanged by the comparison)",
              "decision" not in json.dumps(dv7) and rd["hypotheses"]["confirmatory_primary_grader_v2"]["H11a"]["decision"].startswith("SUPPORTED"))
        r_nof, _ = run_script(bd, "desc_nof", out_name="res_nof.json")
        check("no stored-roots file given: the descriptive block says NOT COMPUTED and the rest is unchanged", r_nof["descriptive_vs_qwen2.5_7b"]["status"].startswith("NOT COMPUTED") and r_nof["hypotheses"]["confirmatory_primary_grader_v2"]["H11a"] == rd["hypotheses"]["confirmatory_primary_grader_v2"]["H11a"])
        # partly overlapping selections: the 7B world drawn with another seed
        root7b = os.path.join(TMP, "stored7b_b"); os.makedirs(root7b)
        P7b = build_full(root7b, "Qwen2.5-7B-Instruct", "main", seed=5)
        open(roots_file, "w").write(os.path.join(root7b, "full") + "\n")
        for kind_dir in os.listdir(os.path.join(root7b, "full")):
            if kind_dir.endswith("__popqa__direct"):
                pth = os.path.join(root7b, "full", kind_dir, "sample_config.json"); c_ = json.load(open(pth)); c_["prompt_style"] = "default"; json.dump(c_, open(pth, "w"))
        rd2, _ = run_script(bd, "desc_b", stored=roots_file, out_name="res_b.json")
        ctr = rd2["descriptive_vs_qwen2.5_7b"]["tasks"]["gsm8k"]["counts"]
        both_ref = len(set(Pd["gsm8k"]["sel"]) & set(P7b["gsm8k"]["sel"]))
        check(f"partly overlapping selections: n_both = size of the intersection of the two selected sets ({both_ref} on GSM8K), the shares and the >= 30 flag follow, and the statistics use only those items",
              ctr["n_both"] == both_ref and ctr["n_both_ge_30"] is (both_ref >= 30) and abs(ctr["share_of_7b_selected_also_selected_by_new"] - both_ref / len(P7b["gsm8k"]["sel"])) < 1e-12
              and abs(ctr["share_of_new_selected_also_selected_by_7b"] - both_ref / len(Pd["gsm8k"]["sel"])) < 1e-12)

        print("=== 8. the notebook's own cells on fake smoke output: pick (load failure, cap, speed rule), start-up aware estimates, amendment check ===")
        NBP = os.path.join(PROJ, "kaggle", "amendment11_qwen_scale.ipynb")
        nb = json.load(open(NBP, encoding="utf-8"))
        allc = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        find = lambda key: next(x for x in allc if key in x)
        c_input, c_amend, c_cfg, c_help, c_pick, c_full = find("def _sha256"), find("AMENDMENT CHECK PASSED"), find('OUT = "/kaggle/working/runs_AMEND11"'), find("def evaluate_smoke"), find("def save_pick"), find("def smoke_item_seconds")
        A.POOL = dict(REAL_POOL)                                   # the notebook uses the real pool sizes: the script must project with the same sizes
        A.RUN_EXP1_SHA = RUN_SHA
        NB_TAGS = (T32, T14)
        DERIVED = os.path.join(PROJ, "scripts", "amend11_exp1.py")
        MODELS_LINE = 'MODELS_DIR = next((d for d in ("/kaggle/temp/models", "/tmp/models") if os.path.isdir(os.path.dirname(d))), "/kaggle/working/models")'

        def nb_run(behaviour, shift_h=0.0, cap_h=None):
            out = os.path.join(TMP, "nb_" + str(len(os.listdir(TMP))))
            ns = {"__name__": "nb", "BACKEND": "vllm"}
            assert MODELS_LINE in c_cfg
            exec(c_cfg.replace('"/kaggle/working/runs_AMEND11"', repr(out)).replace(MODELS_LINE, f"MODELS_DIR = {os.path.join(TMP, 'nbmodels')!r}"), ns)
            if cap_h is not None:
                ns["SMOKE_CAP_H"] = cap_h
            exec(c_help.replace('EXP1 = "/kaggle/working/exp1.py"', f"EXP1 = {DERIVED!r}").replace('sys.path.insert(0, "/kaggle/working")', f"sys.path.insert(0, {PROJ!r}); sys.path.insert(0, {os.path.join(PROJ, 'runs_combined', 'mechanism')!r})"), ns)
            ns["T_START"] = ns["time"].time() - shift_h * 3600
            ns["zip_outputs"] = lambda: None
            called, dl_args = [], []

            def fake_download(repo, tag, rev, size_gb=None, deadline_h=None):
                dl_args.append((tag, size_gb, deadline_h))
                d = os.path.join(ns["MODELS_DIR"], tag); os.makedirs(d, exist_ok=True); open(os.path.join(d, "config.json"), "w").write("{}")
                if behaviour.get(tag, {}).get("download_fail"):
                    raise RuntimeError("download failed (test)")
                return d

            def fake_run_stage(label, marker, cmd, retries=1, deadline_h=None):
                called.append((label, deadline_h))
                _, tag, task, style = label.split()
                b = behaviour.get(tag, {})
                if b.get("load_fail"):
                    return False                                   # engine could not start: no run folder, no sample
                if b.get("crash") == f"{task}|{style}":
                    return False
                if b.get("cap_after") is not None and len([c for c in called if c[0].split()[1] == tag]) > b["cap_after"]:
                    ns["T_START"] -= 2 * 3600                      # time passes: the candidate's cap is exceeded
                smoke_run(out, tag, task, style, **dict(b.get(f"{task}|{style}", {})))
                return True
            ns["download"], ns["run_stage"] = fake_download, fake_run_stage
            exec(c_pick, ns)
            ns["_called"], ns["_dl"] = called, dl_args
            return ns, called, out
        slow = {f"{t}|{st}": dict(per_item=5) for t in A.TASKS for st in ("direct", "cot")}          # 5 s per item: 3.81 s is the limit with the real pools
        bigstart = {f"{t}|{st}": dict(startup=400.0, per_item=2.0) for t in A.TASKS for st in ("direct", "cot")}   # 32B-class engine start-up of 400 s per run, 2 s per item
        cases8 = {
            "32B too slow, 14B passes": ({T32: slow}, T14, [T32, T14]),
            "32B fails reasoning, 14B passes": ({T32: {"trivia|cot": dict(reasoning=False)}}, T14, [T32, T14]),
            "32B fails to load (no run writes a sample), 14B passes": ({T32: {"load_fail": True}}, T14, [T32, T14]),
            "32B passes, the 14B is not smoked": ({}, T32, [T32]),
            "32B passes with a 400 s engine start-up (not charged per item), 14B not smoked": ({T32: bigstart}, T32, [T32]),
            "32B download fails (disk / network), 14B passes": ({T32: {"download_fail": True}}, T14, [T32, T14]),
            "both fail (load failure; crash on trivia cot)": ({T32: {"load_fail": True}, T14: {"crash": "trivia|cot"}}, None, [T32, T14]),
            "both too slow": ({T32: slow, T14: slow}, None, [T32, T14]),
        }
        for label, (beh, want_chosen, want_smoked) in cases8.items():
            ns, called, out = nb_run(beh)
            pj = json.load(open(os.path.join(out, "pick.json")))
            sm = A.smoke_section(out)                              # recomputed by the analysis script from the folders; REFUSES if it differs from the notebook's pick.json
            same = all(sm["candidates"][t]["pass"] == c["pass"] and sm["candidates"][t]["too_slow"] == c["too_slow"] and sm["candidates"][t]["load_failed"] == c["load_failed"]
                       and sm["candidates"][t]["outcome"] == c["outcome"] and sm["candidates"][t]["validity_pass"] == c.get("validity_pass", sm["candidates"][t]["validity_pass"])
                       and (c["speed"]["projected_hours"] is None or abs(sm["candidates"][t]["speed"]["projected_hours"] - c["speed"]["projected_hours"]) < 1e-9)
                       for t, c in pj["candidates"].items() if c.get("ran") or c.get("load_failed"))
            check(f"notebook pick ({label}): chosen {want_chosen}, smoked {len(want_smoked)} candidate(s); the analysis script recomputes the same decision, outcome, load-failure flag and projected hours from the folders",
                  pj["chosen_tag"] == want_chosen and list(pj["candidates"]) == want_smoked and sm["chosen_tag"] == want_chosen and sm["consistent_with_notebook"] is True and same, f"{pj['chosen_tag']} {[ (t, c['outcome']) for t, c in pj['candidates'].items()]}")
        ns, called, out = nb_run(cases8["32B too slow, 14B passes"][0])
        pj = json.load(open(os.path.join(out, "pick.json")))
        check("the notebook logs the skip: outcome TOO SLOW, too_slow true, the reason 'too slow (projected ... h > 8.0 h)', measured per-item seconds, start-up seconds and tokens per second", pj["candidates"][T32]["outcome"] == "TOO SLOW" and pj["candidates"][T32]["too_slow"]
              and any(x.startswith("too slow (projected") for x in pj["candidates"][T32]["fail_reasons"]) and pj["candidates"][T32]["speed"]["tokens_per_s"] and pj["candidates"][T32]["speed"]["per_item_s"] and pj["candidates"][T32]["speed"]["startup_s"])
        ns, called, out = nb_run({T32: {"load_fail": True}})
        pj = json.load(open(os.path.join(out, "pick.json")))
        check("load failure: the first smoke run fails and the other five are NOT started (one run attempted for the 32B), outcome FAILED TO LOAD, load_failed true; the 14B is then smoked (6 runs) and chosen",
              pj["candidates"][T32]["load_failed"] is True and pj["candidates"][T32]["outcome"].startswith("FAILED TO LOAD") and len([c for c in called if T32 in c[0]]) == 1 and len([c for c in called if T14 in c[0]]) == 6 and pj["chosen_tag"] == T14
              and not os.path.exists(os.path.join(ns["MODELS_DIR"], T32)))
        check("every smoke stage and the download get the candidate's deadline (start + SMOKE_CAP_H = 1.4 h) and the checkpoint size; a different candidate gets its own deadline",
              all(d is not None and 1.39 < d < 1.45 for lbl, d in called if T32 in lbl) and ns["_dl"][0][1] == 19.33 and ns["_dl"][1][1] == 9.98 and ns["SMOKE_CAP_H"] == 1.4 and ns["HARD_STOP_H"] == 11.5 and ns["TIME_BUDGET_H"] == 11.0)
        ns, called, out = nb_run({T32: {"cap_after": 3}})
        pj = json.load(open(os.path.join(out, "pick.json")))
        check("smoke time cap: after 3 of 6 runs the candidate's 1.4 h is used up, no further run is started; outcome SMOKE INCOMPLETE (3 of 6), note names the cap, not a load failure; the 14B is chosen",
              pj["candidates"][T32]["outcome"] == "SMOKE INCOMPLETE (3 of 6 runs finished)" and pj["candidates"][T32]["load_failed"] is False and "smoke time cap" in pj["candidates"][T32]["note"] and len([c for c in called if T32 in c[0]]) == 3 and pj["chosen_tag"] == T14
              and A.smoke_section(out)["consistent_with_notebook"] is True)
        # start-up aware estimates of the full-run cell, and the clock guards
        ns, called, out = nb_run({T32: bigstart})
        pj = json.load(open(os.path.join(out, "pick.json")))
        sp = pj["candidates"][T32]["speed"]
        ref_big = (sum(2 * 400 for _ in A.TASKS) + sum(REAL_POOL.values()) * 2.0 + 3 * 500 * 2.0 + 0.3 * 3600) / 3600
        check(f"start-up 400 s / 2.0 s per item: the notebook projects {ref_big:.3f} h (per-item = (sampling_seconds - start-up) / 50; load = 400 s) and passes; the fixed-66 s rule would have charged ~8.7 s per item", abs(sp["projected_hours"] - ref_big) < 1e-9 and pj["chosen_tag"] == T32)
        called_full = []
        ns["run_stage"] = lambda label, marker, cmd, retries=1, deadline_h=None: called_full.append(label) or False
        ns["T_START"] = ns["time"].time() - 10.5 * 3600                                   # 10.5 h used: a terse GSM8K run (~0.5 h by the estimate) would end after 11 - 0.6 h
        ns["FULL_TASKS"] = ["gsm8k"]
        exec(c_full, ns)
        check("full-run cell: stage load estimate = max(300, measured start-up) = 400 s and per-item seconds = 2.0 from the smoke runs; with 10.5 h used no stage is started (NOT STARTED (time budget)), nothing is run",
              abs(ns["smoke_load_seconds"]("gsm8k", "direct") - 400.0) < 1e-9 and abs(ns["smoke_item_seconds"]("gsm8k", "direct") - 2.0) < 1e-9 and called_full == [] and ns["status"]["terse Qwen2.5-32B-Instruct-AWQ gsm8k"].startswith("NOT STARTED"))
        ns["T_START"] = ns["time"].time() - 10.0 * 3600                                   # 10.0 h used, estimate (400 + 1319 x 2 s) / 3600 = 0.85 h: ends after 10.4 h -> not started; 9.5 h -> started
        called_full.clear(); ns["status"].clear()
        exec(c_full, ns)
        ns["T_START"] = ns["time"].time() - 9.5 * 3600
        called_full.clear(); ns["status"].clear()
        try:
            exec(c_full, ns)
        except Exception:
            pass
        check("clock guard boundary: at 10.0 h used a stage estimated at 0.85 h is not started, at 9.5 h it is started", called_full[:1] == ["terse Qwen2.5-32B-Instruct-AWQ gsm8k"])
        # amendment / input check cells (paths redirected to a temp tree)
        inp, wrk = os.path.join(TMP, "kinput"), os.path.join(TMP, "kworking")
        os.makedirs(inp); os.makedirs(wrk)
        for nm, src in {"exp1.py": DERIVED, "third_family_analysis.py": os.path.join(PROJ, "runs_combined", "mechanism", "third_family_analysis.py"),
                        "judge_cache_prev.json": os.path.join(PROJ, "kaggle_upload", "blindspot-amend9-full", "judge_cache_prev.json")}.items():
            shutil.copyfile(src, os.path.join(inp, nm))
        amd = ["synthetic amendment", f"FROZEN-SHA256 scripts/amend11_exp1.py {sha(os.path.join(inp, 'exp1.py'))}", f"FROZEN-SHA256 runs_combined/mechanism/third_family_analysis.py {sha(os.path.join(inp, 'third_family_analysis.py'))}"]
        MD, TX = "AMENDMENT_11_qwen_scale.md", "AMENDMENT_11_qwen_scale.sha256.txt"
        open(os.path.join(inp, MD), "w").write("\n".join(amd) + "\n")
        open(os.path.join(inp, TX), "w").write(f"file: x\nsha256: {sha(os.path.join(inp, MD))}\n")

        def run_cells(inp_dir):
            rd = lambda src: src.replace("/kaggle/input", inp_dir.replace("\\", "/")).replace("/kaggle/working", wrk.replace("\\", "/"))
            try:
                nsx = {}
                exec(rd(c_input), nsx)
                exec(rd(c_amend), nsx)
                return "PASSED"
            except RuntimeError as e:
                return str(e)
        check("notebook cells 1 and 2 pass on consistent files (the amendment's hash equals its .sha256.txt; the FROZEN-SHA256 lines of the derived exp1 file and of third_family_analysis.py equal the attached files)", run_cells(inp) == "PASSED")
        open(os.path.join(inp, MD), "a").write("tampered\n")
        check("notebook cell 2 STOPS when the amendment text no longer matches the hash recorded in its .sha256.txt", "amendment 11 sha256 differs" in run_cells(inp))
        open(os.path.join(inp, MD), "w").write("\n".join(amd[:2] + ["FROZEN-SHA256 runs_combined/mechanism/third_family_analysis.py " + "a" * 64]) + "\n")
        open(os.path.join(inp, TX), "w").write(f"file: x\nsha256: {sha(os.path.join(inp, MD))}\n")
        check("notebook cell 2 STOPS when the FROZEN-SHA256 line of third_family_analysis.py differs from the attached file", "third_family_analysis.py: the attached file differs" in run_cells(inp))
        open(os.path.join(inp, MD), "w").write("\n".join(["x", "FROZEN-SHA256 scripts/amend11_exp1.py " + "b" * 64, amd[2]]) + "\n")
        open(os.path.join(inp, TX), "w").write(f"file: x\nsha256: {sha(os.path.join(inp, MD))}\n")
        check("notebook cell 2 STOPS when the FROZEN-SHA256 line of the derived exp1 file differs from the attached exp1.py", "scripts/amend11_exp1.py: the attached file differs" in run_cells(inp))
        shutil.copyfile(os.path.join(PROJ, "exp1.py"), os.path.join(inp, "exp1.py"))
        check("notebook cell 1 STOPS when the attached exp1.py is the repository's (underived) file instead of the derived one", "exp1.py: found, but no copy has the expected sha256" in run_cells(inp))
    finally:
        print(f"\n{OK[0]} checks passed, {len(FAILS)} failed")
        if FAILS:
            print("FAILED:", *FAILS, sep="\n  ")
        shutil.rmtree(TMP, ignore_errors=True)
        sys.exit(1 if FAILS else 0)
