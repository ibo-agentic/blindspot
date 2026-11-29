"""exp1_JUDGE.ipynb (the final LLM-judge job: no sampling, MODE fixed) and pack_judge_input.py (the zip that becomes its input dataset):
config cell finds the input dataset or fails clearly, the run cell runs the two judge steps with the right arguments, is resumable, time-guarded and never runs the cross-check
without the main judge; the embedded exp1.py is the project's; the packer keeps only samples.jsonl + sample_config.json of trivia / PopQA runs."""
import contextlib, io, json, os, subprocess, sys, tempfile, zipfile
sys.path.insert(0, ".")
import exp1

nb = json.load(open("exp1_JUDGE.ipynb", encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
get = lambda key: next(c for c in code if key in c)
import nbhash
nbhash.check_pinned("exp1_JUDGE.ipynb")     # embedded exp1.py == pinned hash (notebook_exp1_hashes.json), not today's exp1.py; the judge run's stored copy is checked too
cfg_src, run_src, cmp_src, tok_src = get('MODE = "JUDGE"'), get("def run_step("), get("Self-bias of the Llama judge (CPU)"), get("def _get_hf_token")
assert 'MODE = "JUDGE"' in cfg_src and "PRESETS" not in cfg_src and "--n_steps" not in run_src and "sample" not in run_src.replace("sample_config", "").replace("samples", "")     # no sampling anywhere

with tempfile.TemporaryDirectory() as td:
    td_ = td.replace(chr(92), "/")
    fix = lambda src: src.replace("/kaggle/input", td_ + "/input").replace("/kaggle/working", td_ + "/work")
    os.makedirs(td_ + "/work")

    def make_input(ds, n):
        for i in range(n):
            d = f"{td_}/input/{ds}/run{i}"
            os.makedirs(d, exist_ok=True)
            open(d + "/sample_config.json", "w").write("{}")
            open(d + "/samples.jsonl", "w").write("")

    # ---- config cell: finds the dataset, fails clearly when there is none / two / too few runs ----
    base = {"BACKEND": "vllm", "os": os}
    try:
        exec(compile(fix(cfg_src), "cfg", "exec"), dict(base))
        raise AssertionError("no input dataset must fail")
    except SystemExit as e:
        assert "Expected exactly ONE input dataset" in str(e) and "none" in str(e)
    make_input("judge-input", 5)
    try:
        exec(compile(fix(cfg_src), "cfg", "exec"), dict(base))
        raise AssertionError("5 runs must fail")
    except SystemExit as e:
        assert "only 5 run folders" in str(e)
    make_input("judge-input", 25)
    make_input("other-dataset", 3)
    try:
        exec(compile(fix(cfg_src), "cfg", "exec"), dict(base))
        raise AssertionError("two datasets must fail")
    except SystemExit as e:
        assert "judge-input" in str(e) and "other-dataset" in str(e)
    import shutil
    shutil.rmtree(td_ + "/input/other-dataset")
    ns = dict(base)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(fix(cfg_src), "cfg", "exec"), ns)
    assert ns["INPUT_ROOT"].replace(chr(92), "/") == td_ + "/input/judge-input" and ns["MODE"] == "JUDGE" and ns["JUDGE_MAIN"].startswith("meta-llama/") and ns["JUDGE_CROSS"].startswith("Qwen/") and ns["N_CALIB"] == 3000
    # the HF-token cell knows the main judge is gated
    os.environ.pop("HF_TOKEN", None)
    try:
        exec(compile(tok_src, "tok", "exec"), dict(ns))
        raise AssertionError("a missing token must fail")
    except RuntimeError as e:
        assert "meta-llama/Llama-3.1-8B-Instruct" in str(e)

    # ---- run cell with a stub exp1 (judge_trivia writes judge_cache.json unless it is asked to 'run out of time') ----
    open(td_ + "/work/exp1.py", "w").write("""
import sys, os, json
a = sys.argv[1:]
g = lambda k: a[a.index(k) + 1]
log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.jsonl")
open(log, "a").write(json.dumps(a) + chr(10))
if a[0] == "judge_trivia":
    out = g("--out"); os.makedirs(out, exist_ok=True)
    if os.environ.get("STUB_FAIL") == g("--pair_subset"):
        sys.exit(1)
    if os.environ.get("STUB_STOP") == g("--pair_subset"):
        open(os.path.join(out, "judge_partial.jsonl"), "w").write("{}")
        sys.exit(0)
    json.dump({"judge_model": g("--model"), "n_pairs": 3, "verdicts": {}}, open(os.path.join(out, "judge_cache.json"), "w"))
elif a[0] == "judge_compare":
    json.dump({"ok": True}, open(os.path.join(g("--out"), "judge_compare.json"), "w"))
""")
    calls = lambda: [json.loads(l) for l in open(td_ + "/work/calls.jsonl")] if os.path.exists(td_ + "/work/calls.jsonl") else []

    def run_cell(env=None, T_START_AGO=0.0):
        n2 = dict(ns)
        n2["failures"] = []
        os.environ.update(env or {})
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(fix(run_src.replace("T_START = time.time()", f"T_START = time.time() - {T_START_AGO}")), "run", "exec"), n2)
        finally:
            for k in (env or {}):
                os.environ.pop(k, None)
        return n2, buf.getvalue()

    n2, out = run_cell()
    c = calls()
    assert [x[x.index("--pair_subset") + 1] for x in c if x[0] == "judge_trivia"] == ["all", "crosscheck"], c
    main, cross = [x for x in c if x[0] == "judge_trivia"]
    assert main[main.index("--model") + 1] == "meta-llama/Llama-3.1-8B-Instruct" and cross[cross.index("--model") + 1] == "Qwen/Qwen2.5-7B-Instruct"
    for x in (main, cross):
        assert x[x.index("--roots") + 1].replace(chr(92), "/") == td_ + "/input/judge-input" and x[x.index("--judge_backend") + 1] == "vllm" and x[x.index("--tp") + 1] == "2" and x[x.index("--chunk") + 1] == "8000"
        assert float(x[x.index("--max_minutes") + 1]) > 600 and x[x.index("--n_calib") + 1] == "3000"
    assert main[main.index("--out") + 1].replace(chr(92), "/").endswith("/runs_JUDGE/llama") and cross[cross.index("--out") + 1].replace(chr(92), "/").endswith("/runs_JUDGE/qwen_crosscheck")
    assert os.path.exists(td_ + "/work/runs_JUDGE/llama/judge_cache.json") and os.path.exists(td_ + "/work/runs_JUDGE/qwen_crosscheck/judge_cache.json")
    st = json.load(open(td_ + "/work/runs_JUDGE/status.json"))
    assert st == {"llama_main": "ok", "qwen_crosscheck": "ok"}, st
    # re-run: nothing is judged again
    n_calls = len(calls())
    run_cell()
    assert len(calls()) == n_calls, "a finished step must be skipped"
    # compare cell
    with contextlib.redirect_stdout(io.StringIO()) as b2:
        exec(compile(fix(cmp_src), "cmp", "exec"), dict(n2))
    assert os.path.exists(td_ + "/work/runs_JUDGE/judge_compare.json") and calls()[-1][0] == "judge_compare"
    print("judge notebook: config, steps, arguments, skip-when-done, compare ok")

    # main judge stopped by the time guard (exit 0, no cache): not retried, cross-check NOT started
    shutil.rmtree(td_ + "/work/runs_JUDGE")
    os.remove(td_ + "/work/calls.jsonl")
    n3, out = run_cell(env={"STUB_STOP": "all"})
    c = calls()
    assert [x[x.index("--pair_subset") + 1] for x in c] == ["all"], c
    assert json.load(open(td_ + "/work/runs_JUDGE/status.json"))["llama_main"].startswith("INCOMPLETE") and "qwen_crosscheck" not in json.load(open(td_ + "/work/runs_JUDGE/status.json"))
    # crash (exit 1): retried ONCE
    shutil.rmtree(td_ + "/work/runs_JUDGE")
    os.remove(td_ + "/work/calls.jsonl")
    n4, out = run_cell(env={"STUB_FAIL": "all"})
    assert [x[x.index("--pair_subset") + 1] for x in calls()] == ["all", "all"] and n4["failures"] == ["llama_main"], calls()
    # almost no time left: the step is not started, the cross-check neither
    shutil.rmtree(td_ + "/work/runs_JUDGE")
    os.remove(td_ + "/work/calls.jsonl")
    n5, out = run_cell(T_START_AGO=10.8 * 3600)
    assert calls() == [] and "SKIP for now" in out
    print("judge notebook: time guard, no retry after a time stop, one retry after a crash, cross-check never without the main judge ok")

# ---- the packer ----
sys.path.insert(0, ".")
import pack_judge_input
with tempfile.TemporaryDirectory() as td:
    roots = []
    for label, runs in (("A", [("M__trivia", "trivia"), ("M__popqa__cot", "popqa"), ("M__gsm8k", "gsm8k")]), ("B", [("M__trivia", "trivia")])):
        r = os.path.join(td, label)
        for name, task in runs:
            d = os.path.join(r, name)
            os.makedirs(d)
            json.dump({"task": task, "n_steps": 3}, open(os.path.join(d, "sample_config.json"), "w"))
            open(os.path.join(d, "samples.jsonl"), "w").write("{}" + chr(10))
            open(os.path.join(d, "post.npy"), "wb").write(b"x" * 1000)             # hidden states must NOT be packed
        roots.append((label, r))
    out = os.path.join(td, "judge_input.zip")
    with contextlib.redirect_stdout(io.StringIO()):
        n = pack_judge_input.pack(roots, out)
    names = sorted(zipfile.ZipFile(out).namelist())
    assert n == 3 and names == ["A/M__popqa__cot/sample_config.json", "A/M__popqa__cot/samples.jsonl", "A/M__trivia/sample_config.json", "A/M__trivia/samples.jsonl",
                                "B/M__trivia/sample_config.json", "B/M__trivia/samples.jsonl"], names           # same-named runs of two sources stay apart; gsm8k and post.npy are not packed
    # the zip is discoverable by exp1 exactly like the real run folders
    with tempfile.TemporaryDirectory() as td2:
        zipfile.ZipFile(out).extractall(td2)
        assert len(exp1._discover_runs([td2])) == 3
print("pack_judge_input ok: only samples.jsonl + sample_config.json of trivia / PopQA runs, labels keep same-named runs apart")
print("ALL JUDGE NOTEBOOK TESTS PASSED")
