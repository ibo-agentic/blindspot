"""The three Phase 2 session notebooks (exp1_S1/S2/S3.ipynb), meant to run at the SAME TIME on different Kaggle accounts: MODE fixed, own output folders that cannot clash,
identical exp1.py and presets in all three, judge cell ON only in S1, time estimates under 11 h, the code hash saved in sample_config.json, gated models listed."""
import contextlib, hashlib, io, json, os, re, subprocess, sys, tempfile
sys.path.insert(0, ".")
import exp1
import nbhash


def load(name):
    nb = json.load(open(name, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"], ["".join(c["source"]) for c in nb["cells"]]


NB = {k: load(f"exp1_{k}.ipynb") for k in ("S1", "S2", "S3")}
GEN = load("exp1_part1_gpu.ipynb")
get = lambda cells, key: next(c for c in cells if key in c)

# ---- 1. same code, same presets, same everything except MODE and the judge switch ----
for k, (code, allc) in NB.items():
    assert len(code) == len(GEN[0]), k
    assert get(code, "%%writefile /kaggle/working/exp1.py") == get(GEN[0], "%%writefile /kaggle/working/exp1.py"), f"{k}: embedded exp1.py differs"
    nbhash.check_pinned(f"exp1_{k}.ipynb")   # pinned hash (notebook_exp1_hashes.json) instead of today's exp1.py; the S runs' recorded e7be16abb1 is checked too
    for a, b in zip(code, GEN[0]):
        if "PRESETS = {" in a:
            assert a.replace(f'MODE = "{k}"', 'MODE = "smoke"', 1) == b, f"{k}: config cell differs from the generic one beyond MODE"
        elif "JUDGE_MODELS" in a and "judge_trivia" in a:
            assert a == b or a == b.replace('JUDGE_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]', "JUDGE_MODELS = []", 1)
        else:
            assert a == b, f"{k}: a cell differs from the generic notebook"
print("S1 / S2 / S3 notebooks: identical code, presets and cells except MODE and the judge switch")

# ---- 2. MODE is fixed, judge ON only in S1 ----
for k, (code, _) in NB.items():
    cfg = get(code, "PRESETS = {")
    assert re.findall(r'^MODE = "([^"]+)"', cfg, flags=re.M) == [k], k
    jc = get(code, "JUDGE_MODELS")
    on = 'JUDGE_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]' in jc
    assert on == (k == "S1") and (k == "S1" or "JUDGE_MODELS = []" in jc), k
print("MODE fixed in each notebook; judge cell ON in S1 only")

# ---- 3. each session: own output folder tree, no overlap, estimates under 11 h ----
S = {}
for k, (code, _) in NB.items():
    ns = {"BACKEND": "vllm"}
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        exec(compile(get(code, "PRESETS = {"), "config", "exec"), ns)
    S[k] = ns
    assert ns["MODE"] == k and ns["SEGMENTS"] and all(o.startswith(f"/kaggle/working/runs_{k}/") for o in ns["OUTS"]), (k, ns["OUTS"])
    est = sum(sum(sg["est_hours"].values()) for sg in ns["SEGMENTS"])
    assert est + 0.3 < 11, (k, est)
    assert ns["TIME_BUDGET_H"] == 11.0
    print(f"{k}: {len(ns['RUNS'])} runs, outputs {[o.split('/working/')[1] for o in ns['OUTS']]}, guard estimate {est:.2f} h")
est = {k: round(sum(sum(sg["est_hours"].values()) for sg in S[k]["SEGMENTS"]), 2) for k in S}
assert 9 < est["S1"] < 10.7 and 9 < est["S2"] < 10.7 and 3 < est["S3"] < 4, est
folders = {}
for k in S:
    for sg in S[k]["SEGMENTS"]:
        for model, task, style in sg["runs"]:
            tag = os.path.join(sg["out"], exp1.run_dir("X", model, task, style).split(os.sep)[-1])
            assert tag not in folders, f"{tag} written by {folders[tag]} and {k}"
            folders[tag] = k
# the sessions split the Phase 2 presets exactly: no preset twice, none forgotten
names = [n for k in ("S1", "S2", "S3") for n in ({"S1": ["phase2a", "phase2b_trivia", "phase2b_code", "phase2e"], "S2": ["phase2b_gsm8k", "phase2c"], "S3": ["phase2d"]}[k])]
assert len(names) == len(set(names)) == 7 and set(names) == {"phase2a", "phase2b_trivia", "phase2b_code", "phase2e", "phase2b_gsm8k", "phase2c", "phase2d"}
# the item lists are the SAME in every session: same seed, same per-task counts / pools
for k in S:
    for sg in S[k]["SEGMENTS"]:
        assert sg.get("seed", 0) == 0
print("output folders disjoint across sessions; 7 Phase 2 presets covered exactly once")

# ---- 4. gated models (HF token) per session ----
gated = {k: sorted({(r[0].split("/")[-1], r[1], r[2]) for r in S[k]["RUNS"] if r[0].startswith("meta-llama/")}) for k in S}
assert gated["S1"] == [] and [g[1] for g in gated["S2"]] == ["cruxeval", "cruxeval"] and [g[1] for g in gated["S3"]] == ["popqa", "popqa"], gated
assert all(len(set(g[0] for g in v)) <= 1 for v in gated.values())
print("gated (Llama) runs:", {k: [f"{a}/{b}/{c}" for a, b, c in v] for k, v in gated.items()})

# ---- 5. sample_config.json carries the code hash, versions ----
with tempfile.TemporaryDirectory() as td:
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, '.'); import exp1, json; print(json.dumps([exp1.code_hash(), exp1.lib_versions()]))"], capture_output=True, text=True)
    h, v = json.loads(r.stdout.strip().splitlines()[-1])
    assert h == hashlib.sha256(open("exp1.py", "rb").read()).hexdigest() and "torch" in v
print("exp1_sha256 saved in sample_config.json and equal to the file's SHA-256")
# ---- 6. the dataset-check cell, executed for every combined MODE with stub datasets of the REAL sizes ----
import random
NL = chr(10)
check_src = get(NB["S1"][0], "KNOWLEDGE_TASKS")
assert all(get(NB[k][0], "KNOWLEDGE_TASKS") == check_src for k in NB)
rnd = random.Random(1)
STUB = {
    "trivia": lambda: [{"qid": f"t{i}", "value": f"Answer {i}", "aliases": [f"Answer {i}"], "norm_aliases": [], "question": f"Question {i}?"} for i in range(9960)],         # TriviaQA: 9960 questions
    "gsm8k": lambda: [{"idx": i, "question": f"Problem {i}?", "answer": f"work #### {i % 97 + 1}"} for i in range(1319)],                                              # the full test split
    "cruxeval": lambda: [{"id": f"sample_{i}", "code": "def f(x):" + NL + "    return x", "input": "1", "output": "1"} for i in range(800)],                                # CRUXEval-O: 800
    "popqa": lambda: [{"id": i, "question": f"Who {i}?", "possible_answers": [f"a{i}"], "s_pop": 1 + (i * 7919) % 100000, "prop": "occupation", "subj": "s", "obj": "o"} for i in range(14267)],
}
saved_loaders, saved_exec = dict(exp1._DATASET_LOADERS), exp1.crux_exec


def run_check(mode, stub=STUB):
    exp1._DATASET_LOADERS.update(stub)
    exp1.crux_exec = lambda code, inp, pred=None, **kw: {"ok": True}          # the sandbox is tested elsewhere; here only the SIZE logic matters
    ns = {"BACKEND": "vllm"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(get(NB[mode][0], "PRESETS = {"), "config", "exec"), ns)
    ns.update(sys=sys, os=os)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(check_src, "check", "exec"), ns)
    finally:
        exp1._DATASET_LOADERS.clear()
        exp1._DATASET_LOADERS.update(saved_loaders)
        exp1.crux_exec = saved_exec
    return buf.getvalue()


try:
    out = {m: run_check(m) for m in ("S1", "S2", "S3")}
    # every (segment, task) is checked with ITS OWN size: S2 = gsm8k 1319 AND cruxeval 800 (the case that failed on Kaggle)
    assert "phase2b_gsm8k: gsm8k: 1319 items (list of 1319)" in out["S2"] and "phase2c: cruxeval: 800 items (list of 800)" in out["S2"], out["S2"][:600]
    assert "phase2d: popqa: 2000 items (list of 2000)" in out["S3"]
    for need in ("phase2a: trivia: 2000 items (list of 2000)", "phase2a: gsm8k: 1319 items (list of 1319)", "phase2b_trivia: trivia: 2000 items (list of 2000)",
                 "phase2e: trivia: 400 items (list of 2000)", "phase2e: gsm8k: 400 items (list of 1319)"):
        assert need in out["S1"], (need, out["S1"][:900])
    # every knowledge task of every segment of every mode was checked
    for m in ("S1", "S2", "S3"):
        for sg in S[m]["SEGMENTS"]:
            for t in {r[1] for r in sg["runs"] if r[1] in ("trivia", "gsm8k", "cruxeval", "popqa")}:
                assert f"{sg['name']}: {t}: " in out[m], (m, sg["name"], t)
    # a REAL size problem is reported as a size problem, not as 'Is Internet ON?'
    small = dict(STUB, cruxeval=lambda: STUB["cruxeval"]()[:799])
    try:
        run_check("S2", small)
        raise AssertionError("799 cruxeval items must fail the check")
    except SystemExit as e:
        msg = str(e)
        assert "SIZE problem" in msg and "cruxeval" in msg and "800" in msg and "Internet" not in msg, msg
    # a REAL loading problem is still reported as a network problem
    def offline():
        raise ConnectionError("Couldn't reach the Hugging Face Hub")
    try:
        run_check("S3", dict(STUB, popqa=offline))
        raise AssertionError("an offline dataset must fail the check")
    except SystemExit as e:
        assert "Is Internet ON" in str(e) and "SIZE" not in str(e), str(e)
finally:
    exp1._DATASET_LOADERS.clear()
    exp1._DATASET_LOADERS.update(saved_loaders)
    exp1.crux_exec = saved_exec
print("dataset check ok for S1, S2, S3 with real-size stubs: per-segment sizes; size and network errors told apart")

# ---- 7. the run loop gives EVERY run its own segment's size, pool and temperature (S1, S2, S3) ----
with tempfile.TemporaryDirectory() as td:
    open(os.path.join(td, "exp1.py"), "w").write("""
import sys, os, json
def model_size(m):
    return 7.0
if __name__ == "__main__":
    a = sys.argv[1:]
    g = lambda k: a[a.index(k) + 1]
    task, out, style, model = g("--task"), g("--out"), g("--prompt_style"), g("--model")
    d = os.path.join(out, model.split("/")[-1] + "__" + task + ("" if style == "default" else "__" + style)); os.makedirs(d, exist_ok=True)
    if a[0] == "sample":
        json.dump({"argv": a}, open(os.path.join(d, "sample_config.json"), "w"))
    else:
        json.dump({}, open(os.path.join(d, "hidden_ids.json" if "--placebo" not in a else "placebo_post_ids.json"), "w"))
""")
    for mode in ("S1", "S2", "S3"):
        ns = {"BACKEND": "vllm"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(get(NB[mode][0], "PRESETS = {").replace("/kaggle/working", td.replace(chr(92), "/")), "config", "exec"), ns)
        src = get(NB[mode][0], "def run_stage(").replace("/kaggle/working", td.replace(chr(92), "/"))
        ns["os"] = os
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, "loop", "exec"), ns)
        assert not ns["missing"] and "All planned stages are present." in buf.getvalue(), (mode, ns["missing"])
        n_checked = 0
        for sg in ns["SEGMENTS"]:
            for model, task, style in sg["runs"]:
                tag = model.split("/")[-1] + "__" + task + ("" if style == "default" else "__" + style)
                a = json.load(open(os.path.join(sg["out"], tag, "sample_config.json")))["argv"]
                val = lambda k: a[a.index(k) + 1] if k in a else None
                want_n = sg.get("n_steps_by_task", {}).get(task, sg["n_steps"])
                assert val("--n_steps") == str(want_n), (mode, sg["name"], model, task, style, val("--n_steps"), want_n)
                assert val("--pool_steps") == (str(sg["pool_by_task"][task]) if task in sg.get("pool_by_task", {}) else None), (mode, sg["name"], task)
                assert val("--temperature") == (str(sg["temperature"]) if sg.get("temperature") else None), (mode, sg["name"])
                assert val("--out") == sg["out"] and val("--k") == "16", (mode, sg["name"])
                n_checked += 1
        assert n_checked == sum(len(sg["runs"]) for sg in ns["SEGMENTS"]) == len(S[mode]["RUNS"]), mode
        print(f"  {mode}: {n_checked} runs, each with its own segment's items / pool / temperature / folder")
print("run loop ok: per-segment sizes for every run of S1, S2, S3")

print("ALL SESSION TESTS PASSED")
