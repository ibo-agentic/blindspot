"""SYNTHETIC test of scripts/amend9_analysis.py (no real data, CPU only; all files in a temp dir). EXPLORATORY.
Builds a synthetic world in the stored-run / new-run formats with PLANTED outcomes, runs the real script on it and compares every number it must compute with an independent
re-computation from the planted structure; also tests every gate, every H9a / H9b branch and every REFUSED condition."""
import contextlib, hashlib, io, json, os, random, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(PROJ, "scripts"))
sys.path.insert(0, PROJ)
import amend9_analysis as A  # noqa: E402
import exp1  # noqa: E402

TMP = tempfile.mkdtemp(prefix="amend9_synth_")
FAILS, OK = [], [0]


def check(name, cond, extra=""):
    OK[0] += bool(cond)
    if not cond:
        FAILS.append(name)
    print(("PASS " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------ synthetic world
SIZES = {"code": 60, "gsm8k": 60, "trivia": 50, "popqa": 40}          # selected items per task (Qwen2.5)
EXTRA = 15                                                              # not selected (correct on terse 1-8)
NOCOT = 5                                                               # selected-looking items WITHOUT stored CoT (must be excluded)
TRUTH = {"code": "100", "gsm8k": "100", "trivia": "phil woolas", "popqa": "paris"}
WRONG = {"code": "7", "gsm8k": "7", "trivia": "George Galloway", "popqa": "Lyon"}
RIGHT = {"code": "100", "gsm8k": "100", "trivia": "Phil Woolas", "popqa": "Paris"}


def meta(task, i):
    if task in A.FACT:
        return {"qid": f"q{i}", "value": TRUTH[task].upper(), "aliases_norm": [TRUTH[task]], "alias_rule": "v2"}
    return {"line": f"b = c % 3 + e + {i}"} if task == "code" else {"idx": i}


def question(task, i):
    return {"code": f"Execute exactly this one Python statement:\nb = c % 3 + e + {i}", "gsm8k": f"Problem: John has {i} apples and buys 3 more. How many?",
            "trivia": f"Question: Which person number {i} was debarred from Parliament?", "popqa": f"Question: What is the capital of place number {i}?"}[task]


def user_text(task, i, style):
    lead = "Your entire response must be exactly ONE line in this format:" if style == "direct" else "End your response with a final line in this EXACT format:"
    return f"{question(task, i)}\n\nDo NOT explain. {lead}\nANSWER: <x>"


def sample(text, ntok=8, finish="stop"):
    return {"text": text, "n_tokens": ntok, "finish": finish, "mean_logprob": -0.1, "key": None, "key_lenient": None}


def ans(task, ok):
    return "ANSWER: " + (RIGHT[task] if ok else WRONG[task])


def write_run(root, name, cfg, rows):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "sample_config.json"), "w"))
    with open(os.path.join(d, "samples.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def fate_ref(valid_answers, truth, minv):
    """independent re-implementation of the fate rule (None = invalid)."""
    v = [a for a in valid_answers if a is not None]
    if len(v) < minv:
        return "low_valid"
    cnt = {}
    for a in v:
        cnt[a] = cnt.get(a, 0) + 1
    if len(cnt) == 1 and v[0] != truth:
        return "still_uw"
    nt = cnt.get(truth, 0)
    if nt > 0 and all(nt > c for a, c in cnt.items() if a != truth):
        return "maj_correct"
    return "mixed_wrong"


def build_world(sc, model="Qwen2.5-7B-Instruct", tasks=A.TASKS, sizes=None, seed=1):
    """Writes stored runs, id files, new runs, judge caches under TMP/<sc['name']>/ and returns the planted structure."""
    sizes = sizes or SIZES
    base = os.path.join(TMP, sc["name"], model)
    rnd = random.Random(seed)
    W = {"plan": {}, "base": base}
    for task in tasks:
        n_sel = sizes[task]
        style = A.sel_style(model, task)
        items = list(range(n_sel + EXTRA + NOCOT))
        rnd.shuffle(items)
        sel_items, extra_items, nocot_items = [], [], []
        for k, i in enumerate(items):
            (sel_items if k < n_sel else extra_items if k < n_sel + EXTRA else nocot_items).append(i)
        # planted fates per arm over the selected items (index in `sel_items`)
        plan = {"ctrl": {}, "cot": {}, "pad": {}, "mt": {}}
        for pos, i in enumerate(sel_items):
            plan["ctrl"][i] = "ok" if pos % 10 == 0 else "bad"                                                    # 10% repaired in the control
            plan["cot"][i] = "ok" if pos % 10 != 9 else ("mixed" if pos % 20 == 9 else "bad")                     # 90% ok, 5% mixed, 5% bad
            plan["pad"][i] = "ok" if (pos * 7919 % 100) < sc["pad_ok"] else ("lowvalid" if pos % 25 == 3 else "bad")
            plan["mt"][i] = "ok" if (pos * 104729 % 100) < sc["mt_ok"] else "bad"
        # judge: the wrong answer of the first selected item of trivia is accepted by the judge -> not selected under v2+judge
        W["plan"][task] = {"sel": sel_items, "extra": extra_items, "nocot": nocot_items, "arms": plan, "style": style}
        terse_rows, cot_rows = [], []
        for i in sel_items + extra_items + nocot_items:
            is_sel = i in sel_items or i in nocot_items
            first8 = [ans(task, not is_sel)] * 8
            if i in sel_items:
                a = plan["ctrl"][i]
            else:
                a = "ok"
            last8 = [ans(task, a == "ok")] * 8
            row = {"id": f"{task}_{i}", "group": f"{task}_g{i // 3}" if task not in A.FACT else f"{task}_{i}", "system": "s", "user": user_text(task, i, style),
                   "truth": TRUTH[task], "meta": meta(task, i), "prompt_style": style, "samples": [sample(x) for x in first8 + last8]}
            terse_rows.append(row)
            if i not in nocot_items:
                c = plan["cot"].get(i, "ok")
                texts = ([ans(task, True)] * 8) if c == "ok" else ([ans(task, True)] * 4 + [ans(task, False)] * 4) if c == "mixed" else [ans(task, False)] * 8
                cot_rows.append({**{k: v for k, v in row.items() if k != "samples"}, "prompt_style": "cot",
                                 "samples": [sample(ans(task, False), 200)] * 8 + [sample(x, sc["cot_tok"]) for x in texts]})
        cfg_t = {"model": f"x/{model}", "task": task, "k": 16, "prompt_style": style, "n_steps": 2000, "max_tokens_used": 384 if style == "default" else 96, "seed": 0}
        write_run(os.path.join(base, "stored"), f"{model}__{task}__{style}", cfg_t, terse_rows)
        write_run(os.path.join(base, "stored"), f"{model}__{task}__cot", {**cfg_t, "prompt_style": "cot", "max_tokens_used": 1024}, cot_rows)
        ids = [f"{task}_{r['id'].split('_')[-1]}" for r in terse_rows if int(r["id"].split("_")[-1]) in sel_items]
        ids_doc = {"model": model, "task": task, "ids": ids, "ids_v2_judge_subset": None}
        if task in A.FACT:
            ids_doc["ids_v2_judge_subset"] = ids[1:]
            W["plan"][task]["judge_dropped"] = ids[0]
        os.makedirs(os.path.join(base, "ids"), exist_ok=True)
        json.dump(ids_doc, open(os.path.join(base, "ids", f"{model}__{task}.json"), "w"))
        W["plan"][task]["ids"] = ids
        # ---- new runs
        pad_rows, mt_rows = [], []
        for row in terse_rows:
            i = int(row["id"].split("_")[-1])
            if i not in sel_items:
                continue
            q = question(task, i) if task != "code" else f"b = c % 3 + e + {i}"
            qk = q if task == "code" else q.split(": ", 1)[1]
            pa = plan["pad"][i]
            ss = []
            for j in range(8):
                body = (qk + "\n") * (3 if sc["copies"] else 0)
                if pa == "lowvalid" and j < 4:
                    ss.append(sample(body + "no answer here", sc["pad_tok"]))
                elif sc["trunc"] and j == 0 and i % 2 == 0:
                    ss.append(sample(body + "...", 1024, "length"))
                else:
                    ss.append(sample(body + ans(task, pa == "ok"), sc["pad_tok"]))
            pad_rows.append({**{k: v for k, v in row.items() if k != "samples"}, "prompt_style": "pad", "samples": ss})
            mt = plan["mt"][i]
            mt_rows.append({**{k: v for k, v in row.items() if k != "samples"}, "samples": [sample(ans(task, mt == "ok")) for _ in range(32)]})
        n_ids = len(ids)
        common = {"model": f"x/{model}", "task": task, "temperature": 0.7, "seed": 0, "sample_seed": sc.get("sample_seed", 9), "seed_mode": "engine",
                  "exp1_sha256": A.DERIVED_EXP1_SHA, "n_steps": n_ids, "n_steps_pool": 2000}
        write_run(os.path.join(base, "new", "pad"), f"{model}__{task}__pad", {**common, "k": 8, "prompt_style": "pad", "max_tokens_used": 1024}, pad_rows)
        write_run(os.path.join(base, "new", "more_terse"), f"{model}__{task}" + ("" if style == "default" else f"__{style}"),
                  {**common, "k": 32, "prompt_style": style, "max_tokens_used": cfg_t["max_tokens_used"]}, mt_rows)
    os.makedirs(os.path.join(base, "new", "judge"), exist_ok=True)
    old = {"judge_model": "m", "prompt_version": "v2", "verdicts": {}}
    for task in A.FACT:
        if task in tasks:
            first = W["plan"][task]["judge_dropped"].split("_")[-1]
            key = f"q{first}" if task == "trivia" else f"popqa:q{first}"
            old["verdicts"][key] = {A.exp1.normalize_answer(WRONG[task]): "correct"}
    json.dump(old, open(os.path.join(base, "old_judge.json"), "w"))
    json.dump({"judge_model": "m", "prompt_version": "v2", "verdicts": {}}, open(os.path.join(base, "new", "judge", "judge_cache.json"), "w"))
    return W


def frozen_files(sc_name, script_path=None, bad=False):
    d = os.path.join(TMP, sc_name)
    os.makedirs(d, exist_ok=True)
    md, tx = os.path.join(d, "AMENDMENT.md"), os.path.join(d, "AMENDMENT.sha256.txt")
    open(md, "w").write("synthetic amendment\n")
    me = sha(script_path or A.__file__)
    open(tx, "w").write(f"file: AMENDMENT.md\nsha256: {'0' * 64 if bad else sha(md)}\nscripts/amend9_analysis.py: {me}\n")
    return md, tx


def run_script(W, sc_name, boot=400, labels="", extra_args=(), out_name="res.json"):
    md, tx = frozen_files(sc_name)
    out = os.path.join(TMP, sc_name, out_name)
    base = W["base"]
    argv = ["--new-root", os.path.join(base, "new"), "--stored-roots", os.path.join(base, "stored"), "--ids", os.path.join(base, "ids"),
            "--prev-judge-cache", os.path.join(base, "old_judge.json"), "--amendment", md, "--amendment-sha-file", tx, "--out", out, "--boot", str(boot), *extra_args]
    if labels:
        argv += ["--manual-labels", labels]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = A.run(A.parse(argv))
    return res, out


def write_labels(path, n_yes):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "question_prompt", "pad_output", "shows_working"])
        for r in range(1, 21):
            w.writerow([r, "q", "o", "yes" if r <= n_yes else "no"])


BASE_SC = dict(name="main", pad_ok=15, mt_ok=5, cot_tok=200, pad_tok=300, copies=True, trunc=False)


def expected(W, task, grader):
    P = W["plan"][task]
    sel = [i for i in P["sel"] if not (grader == "v2+judge" and f"{task}_{i}" == P["judge_dropped"])]
    out = {}
    for arm in ("ctrl", "cot", "pad", "mt"):
        fates = []
        for i in sel:
            a = P["arms"][arm][i]
            if arm == "ctrl":
                v = [RIGHT[task] if a == "ok" else WRONG[task]] * 8
                f = fate_ref(v, RIGHT[task], 6)
            elif arm == "cot":
                v = [RIGHT[task]] * 8 if a == "ok" else [RIGHT[task]] * 4 + [WRONG[task]] * 4 if a == "mixed" else [WRONG[task]] * 8
                f = fate_ref(v, RIGHT[task], 6)
            elif arm == "pad":
                v = [None] * 4 + [WRONG[task]] * 4 if a == "lowvalid" else [RIGHT[task] if a == "ok" else WRONG[task]] * 8
                f = fate_ref(v, RIGHT[task], 6)
            else:
                f = fate_ref([RIGHT[task] if a == "ok" else WRONG[task]] * 32, RIGHT[task], 24)
            fates.append(f)
        out[arm] = fates
    n = len(sel)
    sh = lambda arm, f: sum(x == f for x in out[arm]) / n
    return {"n": n, "repair_cot": sh("cot", "maj_correct") - sh("ctrl", "maj_correct"), "repair_pad": sh("pad", "maj_correct") - sh("ctrl", "maj_correct"),
            "repair_mt32": sh("mt", "maj_correct") - sh("ctrl", "maj_correct"), "break_cot": sh("cot", "still_uw") - sh("ctrl", "still_uw"),
            "break_pad": sh("pad", "still_uw") - sh("ctrl", "still_uw"), "break_mt32": sh("mt", "still_uw") - sh("ctrl", "still_uw"),
            "low_pad": sh("pad", "low_valid")}


if __name__ == "__main__":
    try:
        print("=== 1. main scenario: every number against the planted truth ===")
        W = build_world(BASE_SC)
        lab = os.path.join(TMP, "labels_2.csv"); write_labels(lab, 2)
        res, out = run_script(W, "main", boot=10000, labels=lab)
        for task in A.TASKS:
            for g in A.graders(task):
                c, e = res["cells"][f"Qwen2.5-7B-Instruct|{task}|{g}"], expected(W, task, g)
                ok = c["n_selected"] == e["n"] and all(abs(c[k]["point"] - e[k]) < 1e-12 for k in ("repair_cot", "repair_pad", "repair_mt32", "break_cot", "break_pad", "break_mt32"))
                check(f"{task}/{g}: n_selected {c['n_selected']} and all 6 repair/break points equal the planted truth (repair cot {e['repair_cot']:+.3f}, pad {e['repair_pad']:+.3f}, mt {e['repair_mt32']:+.3f})", ok)
                check(f"{task}/{g}: every CI has lo <= hi", all(c[k]["ci"][0] <= c[k]["ci"][1] for k in ("repair_cot", "repair_pad", "repair_mt32", "break_cot", "d_pad", "d_mt")))
        check("trivia selection: v2 has 50 items, v2+judge 49 (the item whose wrong answer the judge accepts is dropped)", res["cells"]["Qwen2.5-7B-Instruct|trivia|v2"]["n_selected"] == 50 and res["cells"]["Qwen2.5-7B-Instruct|trivia|v2+judge"]["n_selected"] == 49)
        check("items without stored CoT samples are excluded from the universe", res["cells"]["Qwen2.5-7B-Instruct|code|strict"]["n_universe"] == SIZES["code"])
        comp = res["computing"]["Qwen2.5-7B-Instruct"]
        e1, e2 = expected(W, "code", "strict"), expected(W, "gsm8k", "strict")
        check("Computing = mean of code and gsm8k (point)", abs(comp["repair_cot"]["point"] - (e1["repair_cot"] + e2["repair_cot"]) / 2) < 1e-12 and abs(comp["d_pad"]["point"] - ((e1["repair_cot"] - e1["repair_pad"]) + (e2["repair_cot"] - e2["repair_pad"])) / 2) < 1e-12)
        check("lengths recorded: PAD median 300, CoT median 200, ratio 1.5", res["length_record"]["code"]["pad_median_tokens"] == 300 and res["length_record"]["code"]["cot_median_tokens"] == 200 and abs(res["length_record"]["gsm8k"]["ratio"] - 1.5) < 1e-9)
        cc = res["cells"]["Qwen2.5-7B-Instruct|code|strict"]["pad_copy_compliance"]
        check("copy compliance: all PAD samples contain the question 3 times", abs(cc["ge3"] - 1.0) < 1e-12)
        check("all gates pass", all(all(v.values()) if isinstance(v, dict) else v is True for v in res["gates"].values()), json.dumps(res["gates"])[:200])
        check("H9a = '" + A.LABEL_A + "' (CoT ~+80pp vs PAD ~+5pp planted)", res["hypotheses"]["H9a"]["decision"] == A.LABEL_A, str(res["hypotheses"]["H9a"]["d_pad"]))
        check("H9b SUPPORTED (MORE-TERSE repair ~+0 vs CoT ~+80pp planted)", res["hypotheses"]["H9b"]["decision"] == "SUPPORTED", str(res["hypotheses"]["H9b"]))
        check("results .json and .md written to the new path", os.path.exists(out) and os.path.exists(out.rsplit(".", 1)[0] + ".md"))
        check("the Llama model (not run) is skipped without error", "Llama-3.1-8B-Instruct|code|strict" not in res["cells"])

        print("\n=== 2. bootstrap: same draws and intervals as exp1.regress_stats (Result 1 convention), one task, selection fixed ===")
        P = W["plan"]["gsm8k"]
        c0 = res["cells"]["Qwen2.5-7B-Instruct|gsm8k|strict"]
        g = np.arange(c0["n_universe"])
        # regress_stats needs fate arrays: rebuild them from the planted structure
        fs = {"ctrl": [], "cot": []}
        for i in P["sel"]:
            a = P["arms"]["ctrl"][i]; fs["ctrl"].append(exp1.FATES.index(fate_ref([RIGHT["gsm8k"] if a == "ok" else WRONG["gsm8k"]] * 8, RIGHT["gsm8k"], 6)))
            a = P["arms"]["cot"][i]; fs["cot"].append(exp1.FATES.index(fate_ref([RIGHT["gsm8k"]] * 8 if a == "ok" else [RIGHT["gsm8k"]] * 4 + [WRONG["gsm8k"]] * 4 if a == "mixed" else [WRONG["gsm8k"]] * 8, RIGHT["gsm8k"], 6)))
        # the id file lists the items in the stored terse row order, so rebuild the arrays in that order
        order = [int(x.split("_")[-1]) for x in P["ids"]]
        pos = {i: k for k, i in enumerate(P["sel"])}
        ctrl = np.array([fs["ctrl"][pos[i]] for i in order]); cot = np.array([fs["cot"][pos[i]] for i in order])
        ref = exp1.regress_stats(np.ones(len(order), dtype=bool), ctrl, cot, np.arange(len(order)), n_boot=10000, seed=0)
        # my weights for a single task must equal regress_stats' rng sequence (code is first in TASKS, gsm8k is second: use a gsm8k-only call)
        Wt = A.draw_weights({"gsm8k": np.arange(len(order))}, 10000, 0)["gsm8k"]
        mine = A.wshare(Wt, np.ones(len(order)), cot == exp1.FATES.index("maj_correct")) - A.wshare(Wt, np.ones(len(order)), ctrl == exp1.FATES.index("maj_correct"))
        ci = A.pct(mine)
        check("10,000 draws, seed 0: my interval for the maj-correct effect equals exp1.regress_stats' (selection fixed, one task)",
              np.allclose(ci, ref["effect_ci"]["maj_correct"], atol=1e-9), f"{ci} vs {ref['effect_ci']['maj_correct']}")
        check("point estimate equals regress_stats' effect", abs(np.mean(cot == 2) - np.mean(ctrl == 2) - ref["effect"]["maj_correct"]) < 1e-12)
        r2, _ = run_script(W, "main2", boot=10000, labels=lab)
        check("re-running gives identical intervals (fixed seed)", r2["computing"] == res["computing"])

        print("\n=== 3. gates and every decision branch ===")
        def scen(**kw):
            sc = {**BASE_SC, **kw}
            sc["name"] = "s_" + "_".join(f"{k}{v}" for k, v in kw.items())
            Wx = build_world(sc)
            return Wx, sc
        Wx, sc = scen(pad_tok=50)
        r, _ = run_script(Wx, sc["name"], labels=lab)
        check("length gate: PAD median 50 < 50% of CoT median 200 -> 'NOT EVALUABLE as a length control'", r["hypotheses"]["H9a"]["decision"] == "NOT EVALUABLE as a length control", str(r["hypotheses"]["H9a"]))
        check("... lengths are still recorded (PAD 50, CoT 200)", r["length_record"]["code"]["pad_median_tokens"] == 50 and r["length_record"]["code"]["cot_median_tokens"] == 200)
        check("... and H9b is unaffected by the PAD length gate", r["hypotheses"]["H9b"]["decision"] == "SUPPORTED")
        Wx, sc = scen(pad_tok=100)
        r, _ = run_script(Wx, sc["name"], labels=lab)
        check("length gate boundary: PAD median 100 = exactly 50% of CoT median passes", r["gates"]["G4_length_pad_median_ge_50pct_of_cot_median"] == {"code": True, "gsm8k": True})
        Wx, sc = scen(pad_ok=90)
        r, _ = run_script(Wx, sc["name"], labels=lab)
        check("PAD repairs as much as CoT -> '" + A.LABEL_C + "'", r["hypotheses"]["H9a"]["decision"] == A.LABEL_C, str(r["hypotheses"]["H9a"]))
        Wx, sc = scen(pad_ok=100)
        r, _ = run_script(Wx, sc["name"], labels=lab)
        check("PAD repairs clearly more than CoT -> '" + A.LABEL_B + "'", r["hypotheses"]["H9a"]["decision"] == A.LABEL_B, str(r["hypotheses"]["H9a"]))
        Wx, sc = scen(trunc=True)
        r, _ = run_script(Wx, sc["name"], labels=lab)
        check("truncation gate: 12% of PAD samples at the cap -> NOT EVALUABLE (G2)", r["hypotheses"]["H9a"]["decision"].startswith("NOT EVALUABLE") and "G2_pad_truncation_le_5pct" in r["hypotheses"]["H9a"]["failed_gates"], str(r["hypotheses"]["H9a"]))
        Wx, sc = scen(mt_ok=45)
        r, _ = run_script(Wx, sc["name"], labels=lab)
        check("MORE-TERSE repairs ~40pp -> H9b NOT SUPPORTED, part (i) fails", r["hypotheses"]["H9b"]["decision"] == "NOT SUPPORTED" and r["hypotheses"]["H9b"]["i_upper_bound_of_R_mt_le_30pp"] is False, str(r["hypotheses"]["H9b"])[:200])
        l5 = os.path.join(TMP, "labels_5.csv"); write_labels(l5, 5)
        r, _ = run_script(W, "main_l5", labels=l5)
        check("manual check: 5 of 20 show working -> H9a NOT EVALUABLE (G5)", r["hypotheses"]["H9a"]["decision"].startswith("NOT EVALUABLE") and "G5_manual_check_fewer_than_4_of_20_show_working" in r["hypotheses"]["H9a"]["failed_gates"])
        l3 = os.path.join(TMP, "labels_3.csv"); write_labels(l3, 3)
        r, _ = run_script(W, "main_l3", labels=l3)
        check("manual check: 3 of 20 show working still passes", r["hypotheses"]["H9a"]["decision"] == A.LABEL_A)
        r, _ = run_script(W, "main_nolab")
        check("no manual labels -> H9a PENDING, no label", r["hypotheses"]["H9a"]["decision"].startswith("PENDING") and r["manual_check"]["status"] == "PENDING")
        r, _ = run_script(W, "main_dup_check", labels=lab)
        pad_low = r["cells"]["Qwen2.5-7B-Instruct|code|strict"]
        check("low-valid PAD items (4 of 8 valid, minimum 6) are counted as low_valid, not as wrong", abs(pad_low["shares"]["pad"]["low_valid"] - expected(W, "code", "strict")["low_pad"]) < 1e-12 and pad_low["shares"]["pad"]["low_valid"] > 0)
        check("PAD valid-answer rate matches planted (all but 4 of 8 samples on low-valid items)", 0.9 < pad_low["pad_valid_rate"] < 1.0, str(pad_low["pad_valid_rate"]))

        print("\n=== 4. second model (Llama, gsm8k only here) merged into the same roots, and PopQA default style ===")
        Wl = build_world({**BASE_SC, "name": "llama"}, model="Llama-3.1-8B-Instruct", tasks=("gsm8k",), sizes={"gsm8k": 35, "code": 1, "trivia": 1, "popqa": 1}, seed=2)
        Wm2 = build_world({**BASE_SC, "name": "multi"})
        for sub in ("stored", "ids"):
            shutil.copytree(os.path.join(Wl["base"], sub), os.path.join(Wm2["base"], sub), dirs_exist_ok=True)
        for sub in ("pad", "more_terse"):
            shutil.copytree(os.path.join(Wl["base"], "new", sub), os.path.join(Wm2["base"], "new", sub), dirs_exist_ok=True)
        rm, _ = run_script(Wm2, "multi", labels=lab)
        cl = rm["cells"]["Llama-3.1-8B-Instruct|gsm8k|strict"]
        el = expected(Wl, "gsm8k", "strict")
        check("Llama gsm8k cell: n and repair / break points equal the planted truth", cl["n_selected"] == 35 and all(abs(cl[k]["point"] - el[k]) < 1e-12 for k in ("repair_cot", "repair_pad", "repair_mt32", "break_cot")))
        check("Llama has no 'computing' aggregate here (code missing) and no hypothesis label (primary model only)", "Llama-3.1-8B-Instruct" not in rm["computing"])
        check("Qwen2.5 PopQA uses the default style, other Qwen cells and Llama direct", A.sel_style("Qwen2.5-7B-Instruct", "popqa") == "default" and A.sel_style("Llama-3.1-8B-Instruct", "popqa") == "direct" and A.sel_style("Qwen2.5-7B-Instruct", "gsm8k") == "direct")
        check("the synthetic Qwen2.5 PopQA more_terse run is in a folder without a style suffix (default style) and was accepted", os.path.isdir(os.path.join(Wm2["base"], "new", "more_terse", "Qwen2.5-7B-Instruct__popqa")))

        print("\n=== 5. REFUSED conditions ===")
        def refused(name, fn):
            try:
                fn()
                check(name, False, "did not refuse")
            except SystemExit as e:
                check(name, "REFUSED" in str(e), str(e)[:140].replace("\n", " "))
        Wb, sc = scen(sample_seed=0)
        refused("run made without --sample_seed 9 (sample_seed 0) is refused", lambda: run_script(Wb, sc["name"], labels=lab))
        md, tx = frozen_files("bad_amend", bad=True)
        def r_bad():
            base = W["base"]
            A.run(A.parse(["--new-root", os.path.join(base, "new"), "--stored-roots", os.path.join(base, "stored"), "--ids", os.path.join(base, "ids"), "--amendment", md, "--amendment-sha-file", tx, "--out", os.path.join(TMP, "x.json")]))
        refused("amendment whose sha256 differs from the recorded one is refused", r_bad)
        def r_script():
            md2, tx2 = frozen_files("bad_script")
            open(tx2, "a").close()
            lines = open(tx2).read().replace(sha(A.__file__), "1" * 64)
            open(tx2, "w").write(lines)
            base = W["base"]
            A.run(A.parse(["--new-root", os.path.join(base, "new"), "--stored-roots", os.path.join(base, "stored"), "--ids", os.path.join(base, "ids"), "--amendment", md2, "--amendment-sha-file", tx2, "--out", os.path.join(TMP, "y.json")]))
        refused("script whose sha256 differs from the recorded one is refused", r_script)
        refused("existing --out file is not overwritten", lambda: run_script(W, "main", labels=lab))
        Wm = build_world({**BASE_SC, "name": "idmis"})
        p = os.path.join(Wm["base"], "ids", "Qwen2.5-7B-Instruct__gsm8k.json")
        d = json.load(open(p)); d["ids"][0], d["ids"][1] = d["ids"][1], d["ids"][0]; json.dump(d, open(p, "w"))
        refused("id file differing from the recomputed selection (two ids swapped) is refused", lambda: run_script(Wm, "idmis", labels=lab))
        Wd = build_world({**BASE_SC, "name": "dup"})
        shutil.copytree(os.path.join(Wd["base"], "new", "pad", "Qwen2.5-7B-Instruct__gsm8k__pad"), os.path.join(Wd["base"], "new", "pad", "copy_of_gsm8k_pad"))
        refused("two runs for one (model, task, arm) are refused", lambda: run_script(Wd, "dup", labels=lab))
        Wk = build_world({**BASE_SC, "name": "badk"})
        cp = os.path.join(Wk["base"], "new", "more_terse", "Qwen2.5-7B-Instruct__code__direct", "sample_config.json")
        c = json.load(open(cp)); c["k"] = 16; json.dump(c, open(cp, "w"))
        refused("run with k = 16 instead of 32 is refused", lambda: run_script(Wk, "badk", labels=lab))
        Wh = build_world({**BASE_SC, "name": "badsha"})
        cp = os.path.join(Wh["base"], "new", "pad", "Qwen2.5-7B-Instruct__gsm8k__pad", "sample_config.json")
        c = json.load(open(cp)); c["exp1_sha256"] = "f" * 64; json.dump(c, open(cp, "w"))
        refused("run made with a different exp1.py is refused", lambda: run_script(Wh, "badsha", labels=lab))
        Wi = build_world({**BASE_SC, "name": "missing"})
        sp = os.path.join(Wi["base"], "new", "pad", "Qwen2.5-7B-Instruct__trivia__pad", "samples.jsonl")
        rows = open(sp).read().splitlines()[:-1]; open(sp, "w").write("\n".join(rows) + "\n")
        refused("an id missing from a run is refused", lambda: run_script(Wi, "missing", labels=lab))
        bad_l = os.path.join(TMP, "labels_bad.csv"); write_labels(bad_l, 2); open(bad_l, "a").write("21,q,o,yes\n")
        refused("manual-check file with 21 rows is refused", lambda: run_script(W, "badlab", labels=bad_l))

        print("\n=== 6. manual-check sheet (blind) ===")
        mdir = os.path.join(TMP, "manual")
        md_, tx_ = frozen_files("manual_frozen")
        A.run(A.parse(["--new-root", os.path.join(W["base"], "new"), "--stored-roots", os.path.join(W["base"], "stored"), "--ids", os.path.join(W["base"], "ids"), "--amendment", md_, "--amendment-sha-file", tx_, "--make-manual-sample", mdir]))
        import csv
        blind = list(csv.DictReader(open(os.path.join(mdir, "pad_manual_check_BLIND.csv"), encoding="utf-8-sig")))
        key = list(csv.DictReader(open(os.path.join(mdir, "pad_manual_check_KEY.csv"), encoding="utf-8-sig")))
        check("20 rows, 5 per task in the key", len(blind) == 20 and all(sum(k["task"] == t for k in key) == 5 for t in A.TASKS))
        check("the BLIND sheet has no task, id, grader or label column (only row, question_prompt, pad_output, shows_working)", list(blind[0]) == ["row", "question_prompt", "pad_output", "shows_working"])
        check("rows are shuffled (task order in the key is not grouped)", [k["task"] for k in key] != sorted(k["task"] for k in key))
        mdir2 = os.path.join(TMP, "manual2")
        A.run(A.parse(["--new-root", os.path.join(W["base"], "new"), "--stored-roots", os.path.join(W["base"], "stored"), "--ids", os.path.join(W["base"], "ids"), "--amendment", md_, "--amendment-sha-file", tx_, "--make-manual-sample", mdir2]))
        check("the draw is reproducible (random.Random(0))", open(os.path.join(mdir, "pad_manual_check_KEY.csv"), "rb").read() == open(os.path.join(mdir2, "pad_manual_check_KEY.csv"), "rb").read())
        refused("manual-check files are not overwritten", lambda: A.run(A.parse(["--new-root", os.path.join(W["base"], "new"), "--stored-roots", os.path.join(W["base"], "stored"), "--ids", os.path.join(W["base"], "ids"), "--amendment", md_, "--amendment-sha-file", tx_, "--make-manual-sample", mdir])))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{OK[0]} checks passed, {len(FAILS)} failed", "ALL CHECKS PASSED" if not FAILS else "FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)
