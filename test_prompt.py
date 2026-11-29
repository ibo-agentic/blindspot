"""Prompt test (exp1_PROMPT.ipynb): the recall / stepback prompt styles are applied correctly (knowledge tasks only, only the instruction sentence changes), `sample --ids_file`
keeps exactly the requested items, the item lists equal the original split-half selections (+ seeded controls), the notebook runs the 12 sampling runs with the right arguments
(resumable, time-guarded, status.json) and judges only NEW pairs, and judge_trivia --prev_judge_cache skips already judged pairs."""
import contextlib, io, json, os, random, shutil, subprocess, sys, tempfile
from types import SimpleNamespace
sys.path.insert(0, ".")
import exp1

NL = chr(10)
# ---------------- 1. prompt styles ----------------
for task in ("trivia", "popqa"):
    step = {"id": "x1", "system": exp1.TRIVIA_SYSTEM, "user": exp1.TRIVIA_USER.format(q="Who wrote Hamlet?"), "truth": "william shakespeare", "meta": {}}
    cot = exp1.apply_prompt_style(task, step, "cot")
    for style in ("recall", "stepback"):
        st = exp1.apply_prompt_style(task, step, style)
        txt = exp1._KNOW_STYLE_TEXT[style]
        assert st["prompt_style"] == style and st["system"] == step["system"] and txt in st["user"] and exp1._TRIVIA_MARK not in st["user"]
        assert st["user"].replace(txt, "@") == cot["user"].replace(exp1._KNOW_COT[task], "@"), "only the instruction sentence may differ from cot"
        assert "Question: Who wrote Hamlet?" in st["user"] and exp1._FORMAT_LEAD in st["user"] and "ANSWER: <short answer>" in st["user"] and "thinking" not in st
        assert exp1.STYLE_MAX_TOKENS[style] == 1024 == exp1.STYLE_MAX_TOKENS["cot"]
assert "2-5 short lines" in exp1._KNOW_STYLE_TEXT["recall"] and "more general background question" in exp1._KNOW_STYLE_TEXT["stepback"]
for task, user in (("gsm8k", exp1.GSM_USER.format(q="1+1?")), ("code", "x")):
    try:
        exp1.apply_prompt_style(task, {"user": user}, "recall")
        raise AssertionError("recall must be rejected outside the knowledge tasks")
    except ValueError as e:
        assert "knowledge tasks" in str(e)
assert "recall" in exp1.PROMPT_STYLES and "stepback" in exp1.PROMPT_STYLES
r = subprocess.run([sys.executable, "exp1.py", "sample", "--help"], capture_output=True, text=True)
assert r.returncode == 0 and "--ids_file" in r.stdout and "stepback" in r.stdout and "--prev_judge_cache" in r.stdout
print("prompt styles ok: recall / stepback replace only the instruction sentence (knowledge tasks only), max_tokens 1024, CLI options present")

# ---------------- 2. --ids_file ----------------
with tempfile.TemporaryDirectory() as td:
    steps = [{"id": f"s{i}"} for i in range(50)]
    p = os.path.join(td, "ids.json")
    json.dump({"ids": ["s40", "s3", "s17"]}, open(p, "w"))
    a = SimpleNamespace(ids_file=p, n_steps=50)
    with contextlib.redirect_stdout(io.StringIO()):
        out = exp1.filter_steps_by_ids(steps, a)
    assert [s["id"] for s in out] == ["s3", "s17", "s40"] and a.n_steps == 3 and a.n_steps_pool == 50 and len(a.ids_sha256) == 64    # item-list order, not file order
    json.dump(["s3", "s99"], open(p, "w"))                                         # plain list form; an unknown id is a (deterministic) error
    try:
        exp1.filter_steps_by_ids(steps, SimpleNamespace(ids_file=p, n_steps=50))
        raise AssertionError("missing id must fail")
    except ValueError as e:
        assert "1 of 2 ids" in str(e)
    assert exp1.filter_steps_by_ids(steps, SimpleNamespace(ids_file="", n_steps=50)) is steps
print("--ids_file ok: keeps exactly the listed items in item-list order, records n_steps_pool / n_steps / ids_sha256, fails on an unknown id")

# ---------------- 3. item lists = the original selections ----------------
PI = json.load(open(os.path.join("runs_combined", "phase2", "prompt_items.json")))
G = json.load(open(os.path.join("runs_combined", "phase2", "graders_v2", "trivia_graders.json")))["table"]
nsel = {(g["model"], g["task"], g["terse_style"], g["grader"]): g["sh_n_selected"] for g in G if g["parse"] == "strict" and not g["excl_time_dependent"] and g["bin"] is None}
assert set(PI) == {"Qwen/Qwen2.5-7B-Instruct|trivia", "meta-llama/Llama-3.1-8B-Instruct|trivia", "Qwen/Qwen2.5-7B-Instruct|popqa", "meta-llama/Llama-3.1-8B-Instruct|popqa"}
for k, v in PI.items():
    union = set().union(*map(set, v["selected"].values()))
    assert set(v["ids"]) == union | set(v["control"]) and len(v["control"]) == 200 and v["n_pool"] == 2000 and v["seed"] == 0
    for sk, ids in v["selected"].items():
        style, grader = sk.split("|")
        assert len(ids) == nsel[(v["model"].split("/")[-1], v["task"], style, grader)], (k, sk)   # same selection size as the split-half analysis
    rng = random.Random(f"20261128|{v['model']}|{v['task']}")
    rows_ids = [r["id"] for r in exp1.load_samples(os.path.join("run-pilot-results", v["terse_runs"][0]))]
    assert v["control"] == sorted(rng.sample(sorted(rows_ids), 200)), "control sample must be the seeded one"
# exact recomputation for one run (no judge needed): Llama PopQA, v2
v = PI["meta-llama/Llama-3.1-8B-Instruct|popqa"]
rows = exp1.load_samples(os.path.join("run-pilot-results", v["terse_runs"][0]))
keys = exp1._keys_for(rows, "popqa", False, None)
assert sorted(r["id"] for r in rows if exp1._selected(keys[r["id"]][:8], r["truth"])) == sorted(v["selected"]["direct|v2"])
print("item lists ok: selections equal the split-half selections (sizes for all 8, exact ids for Llama PopQA v2), seeded 200-item controls, ids = union")

# ---------------- 4. notebook ----------------
nb = json.load(open("exp1_PROMPT.ipynb", encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
get = lambda key: next(c for c in code if key in c)
import nbhash
nbhash.check_pinned("exp1_PROMPT.ipynb")    # embedded exp1.py == pinned hash == exp1_sha256 recorded in the 12 PROMPT run configs (when present locally)
cfg_src, run_src, judge_src, tok_src = get('MODE = "PROMPT"'), get("def run_stage("), get("Judge (Llama-3.1-8B, prompt v2)"), get("def _get_hf_token")
with tempfile.TemporaryDirectory() as td:
    td_ = td.replace(chr(92), "/")
    fix = lambda src: src.replace("/kaggle/input", td_ + "/input").replace("/kaggle/working", td_ + "/work")
    os.makedirs(td_ + "/work")
    os.makedirs(td_ + "/input")
    ns = {"BACKEND": "vllm"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(fix(cfg_src), "cfg", "exec"), ns)
    assert ns["MODE"] == "PROMPT" and len(ns["RUNS"]) == 12 and ns["PREV_JUDGE_CACHE"] == "" and ns["K"] == 16 and ns["TEMPERATURE"] == 0.7 and ns["SEED_MODE"] == "engine"
    assert [r[2] for r in ns["RUNS"][:3]] == ["cot", "recall", "stepback"] and all(not r[0].startswith("meta-llama") for r in ns["RUNS"][:6])    # Qwen first, cot first
    for (m, t, s), p in ns["IDS_FILE"].items():
        assert json.load(open(p))["ids"] == PI[f"{m}|{t}"]["ids"] and ns["N_POOL"][(m, t, s)] == 2000
    assert 3 < sum(ns["EST_HOURS"].values()) < 10.5
    # the token cell knows the Llama runs are gated
    os.environ.pop("HF_TOKEN", None)
    try:
        exec(compile(tok_src, "tok", "exec"), dict(ns))
        raise AssertionError("missing token must fail")
    except RuntimeError as e:
        assert "meta-llama/Llama-3.1-8B-Instruct" in str(e)
    # one / two input judge caches
    os.makedirs(td_ + "/input/jc/llama")
    json.dump({}, open(td_ + "/input/jc/llama/judge_cache.json", "w"))
    n1 = {"BACKEND": "vllm"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(fix(cfg_src), "cfg", "exec"), n1)
    assert n1["PREV_JUDGE_CACHE"].replace(chr(92), "/").endswith("/input/jc/llama/judge_cache.json")
    os.makedirs(td_ + "/input/jc/qwen")
    json.dump({}, open(td_ + "/input/jc/qwen/judge_cache.json", "w"))
    try:
        exec(compile(fix(cfg_src), "cfg", "exec"), {"BACKEND": "vllm"})
        raise AssertionError("two caches must fail")
    except SystemExit as e:
        assert "more than one judge_cache.json" in str(e)
    shutil.rmtree(td_ + "/input/jc/qwen")
    ns = n1

    # stub exp1.py: sample writes sample_config.json into the run folder; judge_trivia writes judge_cache.json; every call is logged
    open(td_ + "/work/exp1.py", "w").write(NL.join([
        "import sys, os, json",
        "a = sys.argv[1:]",
        "g = lambda k: a[a.index(k) + 1]",
        "open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calls.jsonl'), 'a').write(json.dumps(a) + chr(10))",
        "if a[0] == 'sample':",
        "    d = os.path.join(g('--out'), g('--model').split('/')[-1] + '__' + g('--task') + '__' + g('--prompt_style')); os.makedirs(d, exist_ok=True)",
        "    if os.environ.get('STUB_FAIL') == g('--prompt_style'): sys.exit(3)",
        "    json.dump({'ok': 1}, open(os.path.join(d, 'sample_config.json'), 'w'))",
        "elif a[0] == 'judge_trivia':",
        "    os.makedirs(g('--out'), exist_ok=True); json.dump({'n_pairs': 1}, open(os.path.join(g('--out'), 'judge_cache.json'), 'w'))", ""]))
    calls = lambda: [json.loads(l) for l in open(td_ + "/work/calls.jsonl")] if os.path.exists(td_ + "/work/calls.jsonl") else []

    def run_cell(src, env=None, ago=0.0, n=None):
        n2 = dict(ns) if n is None else n
        os.environ.update(env or {})
        try:
            with contextlib.redirect_stdout(io.StringIO()) as b:
                exec(compile(fix(src.replace("T_START = time.time()", f"T_START = time.time() - {ago}")), "c", "exec"), n2)
        finally:
            for k in (env or {}):
                os.environ.pop(k, None)
        return n2, b.getvalue()

    # judge cell before any sampling: not started
    n2, out = run_cell(run_src, ago=11.5 * 3600)                                     # time budget used up: nothing runs
    assert calls() == [] and "SKIP for now" in out and "MISSING" in out
    n2, out = run_cell(judge_src, n=n2)
    assert calls() == [] and "NOT STARTED" in n2["status"]["judge"]
    # one stepback run fails deterministically: not retried, others run
    n2, out = run_cell(run_src, env={"STUB_FAIL": "stepback"})
    c = calls()
    samp = [x for x in c if x[0] == "sample"]
    assert len(samp) == 12, len(samp)                                                   # 8 ok + 4 stepback attempts (exit 3: no retry)
    for x in samp:
        g = lambda k: x[x.index(k) + 1]
        assert g("--n_steps") == "2000" and g("--k") == "16" and g("--temperature") == "0.7" and g("--seed") == "0" and g("--seed_mode") == "engine" and g("--tp") == "2"
        assert json.load(open(g("--ids_file")))["ids"] == PI[f"{g('--model')}|{g('--task')}"]["ids"] and g("--prompt_style") in ("cot", "recall", "stepback")
    st = json.load(open(td_ + "/work/runs_PROMPT/status.json"))
    assert sum(v == "ok" for v in st.values()) == 8 and sum("deterministic" in v for v in st.values()) == 4
    n2, out = run_cell(judge_src, n=n2)
    assert not any(x[0] == "judge_trivia" for x in calls()) and "4 sampling runs missing" in n2["status"]["judge"]
    # re-run: only the 4 missing runs, then the judge with --prev_judge_cache
    k0 = len(calls())
    n2, out = run_cell(run_src)
    assert len(calls()) - k0 == 4 and all(x[x.index("--prompt_style") + 1] == "stepback" for x in calls()[k0:]) and "MISSING: none" in out
    n2, out = run_cell(judge_src, n=n2)
    j = [x for x in calls() if x[0] == "judge_trivia"]
    assert len(j) == 1 and j[0][j[0].index("--model") + 1] == "meta-llama/Llama-3.1-8B-Instruct" and j[0][j[0].index("--roots") + 1].replace(chr(92), "/").endswith("/runs_PROMPT")
    assert j[0][j[0].index("--prev_judge_cache") + 1].replace(chr(92), "/").endswith("/input/jc/llama/judge_cache.json") and j[0][j[0].index("--pair_subset") + 1] == "all"
    assert json.load(open(td_ + "/work/runs_PROMPT/status.json"))["judge"] == "ok"
    k1 = len(calls())
    run_cell(run_src)
    run_cell(judge_src, n=n2)
    assert len(calls()) == k1, "everything done: nothing runs again"
print("notebook ok: 12 runs (Qwen first, cot first), --ids_file with the stored ids, K 16 / T 0.7 / seed 0 / engine, exit 3 not retried, resumable, time guard, judge only after all runs with --prev_judge_cache")

# ---------------- 5. judge_trivia --prev_judge_cache ----------------
judged = []


def fake_generate(prompts, model, backend="hf", tp=1, batch=8, chunk_size=0, on_chunk=None):
    judged.extend(prompts)
    return ["INCORRECT"] * len(prompts)


exp1._judge_generate = fake_generate
with tempfile.TemporaryDirectory() as root:
    items = [{"qid": f"q{i}", "question": f"Which thing number {i}?", "value": f"Gold{i}", "aliases": [f"Gold{i}"], "norm_aliases": []} for i in range(20)]
    exp1._DATASET_LOADERS["trivia"] = lambda: items
    d = os.path.join(root, "Qwen2.5-7B-Instruct__trivia__recall")
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for i in range(20):
            truth = exp1.normalize_answer(f"Gold{i}")
            al = exp1.trivia_alias_set(f"Gold{i}", [f"Gold{i}"], [])
            texts = [f"ANSWER: Wrong {i}"] * 16
            smp = [{"text": t, "n_tokens": 5, "finish": "stop", "mean_logprob": -0.1, "key": exp1.normalize_answer(f"Wrong {i}")} for t in texts]
            f.write(json.dumps({"id": f"i{i}", "group": f"i{i}", "user": f"Question: Which thing number {i}?" + NL, "truth": truth, "samples": smp,
                                "meta": {"qid": f"q{i}", "value": f"Gold{i}", "aliases_norm": al, "alias_rule": "v2"}, "label": exp1.label_step([s["key"] for s in smp], truth, 12)}) + NL)
    json.dump({"model": "Qwen/Qwen2.5-7B-Instruct", "task": "trivia", "prompt_style": "recall", "k": 16, "n_steps": 20, "sampling_seconds": 1.0}, open(os.path.join(d, "sample_config.json"), "w"))
    prev = os.path.join(root, "prev.json")
    json.dump({"judge_model": "fake/judge", "prompt_version": exp1.JUDGE_PROMPT_VERSION, "verdicts": {f"q{i}": {exp1.normalize_answer(f"Wrong {i}"): "incorrect"} for i in range(12)}}, open(prev, "w"))
    a = SimpleNamespace(labels="", model="fake/judge", judge_backend="hf", tp=1, roots=[root], out=os.path.join(root, "j"), pair_subset="all", n_calib=0, chunk=0, max_minutes=0, prev_judge_cache=prev)
    with contextlib.redirect_stdout(io.StringIO()):
        exp1.cmd_judge_trivia(a)
    jc = json.load(open(os.path.join(root, "j", "judge_cache.json")))
    assert len(judged) == 8 and jc["n_pairs"] == 8 and sorted(jc["verdicts"]) == sorted(f"q{i}" for i in range(12, 20))    # only the 8 new pairs
    json.dump({"judge_model": "other/judge", "prompt_version": exp1.JUDGE_PROMPT_VERSION, "verdicts": {}}, open(prev, "w"))
    try:
        exp1.cmd_judge_trivia(SimpleNamespace(**{**vars(a), "out": os.path.join(root, "j2")}))
        raise AssertionError("a cache of another judge must be refused")
    except SystemExit as e:
        assert "other/judge" in str(e)
print("judge --prev_judge_cache ok: only new (item, answer) pairs are judged; a cache of another judge model / prompt is refused")
# ---------------- 6. the analysis script reproduces the stored split-half numbers (stand-in: the stored Llama PopQA cot run under all three prompt names) ----------------
sys.path.insert(0, os.path.join("runs_combined", "phase2"))
import prompt_analysis
with tempfile.TemporaryDirectory() as sp:
    ids = set(PI["meta-llama/Llama-3.1-8B-Instruct|popqa"]["ids"])
    src = os.path.join("run-pilot-results", "unzipped_S3", "runs_S3", "p2d", "Llama-3.1-8B-Instruct__popqa__cot")
    for p in ("cot", "recall", "stepback"):
        d = os.path.join(sp, f"Llama-3.1-8B-Instruct__popqa__{p}")
        os.makedirs(d)
        with open(os.path.join(d, "samples.jsonl"), "w") as f:
            for l in open(os.path.join(src, "samples.jsonl")):
                if json.loads(l)["id"] in ids:
                    f.write(l)
        shutil.copy(os.path.join(src, "sample_config.json"), d)
    one = {"meta-llama/Llama-3.1-8B-Instruct|popqa": PI["meta-llama/Llama-3.1-8B-Instruct|popqa"]}
    with contextlib.redirect_stdout(io.StringIO()):
        res = prompt_analysis.analyse(sp, one, [os.path.join("run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")], boot=200)
    v2, vj = [r for r in res if r["grader"] == "v2"][0], [r for r in res if r["grader"] == "v2+judge"][0]
    assert v2["n_selected"] == 151 and vj["n_selected"] == 118                              # = the split-half selections
    assert round(100 * v2["prompts"]["cot"]["broken"][0]) == -46 and round(100 * v2["prompts"]["cot"]["repaired"][0]) == 5 and round(100 * vj["prompts"]["cot"]["repaired_finished"][0]) == 7
    assert vj["prompts"]["recall"]["vs_cot"][0] == 0.0 and prompt_analysis.decision(res)[0].startswith("CLAIM STANDS")
    fake = [{"model": "m", "task": "trivia", "terse": "direct", "grader": "v2+judge", "prompts": {"recall": {"repaired": [0.41, 0.3, 0.5], "vs_cot": [0.05, -0.02, 0.12]}}}]
    assert prompt_analysis.decision(fake)[0].startswith("CLAIM CHANGES")
    fake[0]["prompts"]["recall"] = {"repaired": [0.30, 0.2, 0.4], "vs_cot": [0.25, 0.16, 0.34]}
    assert prompt_analysis.decision(fake)[0].startswith("CLAIM CHANGES")
    fake[0]["prompts"]["recall"] = {"repaired": [0.30, 0.2, 0.4], "vs_cot": [0.20, 0.14, 0.26]}
    fake[0]["grader"] = "v2+judge"
    assert prompt_analysis.decision(fake)[0].startswith("CLAIM STANDS")
print("prompt_analysis ok: reproduces the stored split-half numbers (151 / 118 selected, broken -46, repaired +5, finished-only +7); decision rule applied as written")
print("ALL PROMPT TESTS PASSED")
