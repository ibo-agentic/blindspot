"""Tests of the Kaggle presets in exp1_part1_gpu.ipynb: (1) no two runs of any preset (or of presets that share an output folder) can get the same run folder,
thinking OFF / ON always differ; configuration typos are caught; (2) the run loop verifies done-markers, retries once, and prints a summary of missing runs."""
import contextlib, io, json, os, re, sys, tempfile
sys.path.insert(0, ".")
import exp1

nb = json.load(open("exp1_part1_gpu.ipynb", encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
cfg_src = next(c for c in cells if "PRESETS = {" in c)
loop_src = next(c for c in cells if "def run_stage(" in c)
ns0 = {"BACKEND": "vllm"}
exec(compile(cfg_src, "config", "exec"), ns0)
P_ALL = ns0["PRESETS"]
assert len(P_ALL) >= 18 and "taclpilot_fix" in P_ALL and "S1" in P_ALL, sorted(P_ALL)
P = {k: v for k, v in P_ALL.items() if "segments" not in v}               # combined modes (S1) are made of these presets and are tested below

# the notebook's own folder rule (copied out of the loop cell) must equal exp1's naming
m = re.search(r"def rdir\(model, task, style\):\n    return (.*)\n", loop_src)
assert m, "rdir not found in the loop cell"
rdir_ns = {"os": os, "OUT": "OUT"}
exec(f"def rdir(model, task, style):\n    return {m.group(1)}", rdir_ns)
rdir = rdir_ns["rdir"]
with tempfile.TemporaryDirectory() as td:
    for model, task, style in {r for p in P.values() for r in p["runs"]}:
        want = os.path.relpath(exp1.run_dir(os.path.join(td, "OUT"), model, task, style), td)
        assert os.path.normpath(rdir(model, task, style)) == os.path.normpath(want), (model, task, style, rdir(model, task, style), want)

by_out = {}
for name, p in P.items():
    folders = [os.path.basename(rdir(*r)) for r in p["runs"]]
    assert len(folders) == len(set(folders)), f"{name}: two runs share an output folder: {sorted(f for f in folders if folders.count(f) > 1)}"
    assert len(p["runs"]) == len(set(p["runs"])), f"{name}: a run is listed twice"
    for r in p["runs"]:
        assert r[2] in exp1.PROMPT_STYLES, (name, r)
        if r[2] != "default":
            assert os.path.basename(rdir(*r)).endswith("__" + r[2]), (name, r)                  # the prompt style is ALWAYS part of the folder name
        assert (r[2] == "default") == (not os.path.basename(rdir(*r)).endswith(("__cot", "__direct", "__direct_think", "__direct_nothink")))
    # thinking OFF and ON of the same model / task must never share a folder
    for (m_, t_, s_) in p["runs"]:
        if s_ == "direct_think":
            assert rdir(m_, t_, "direct_think") != rdir(m_, t_, "direct_nothink") and rdir(m_, t_, "direct_think") != rdir(m_, t_, "direct")
    # configuration keys must refer to runs of the same preset (a typo would silently skip a stage or a guard)
    for key in ("run_stages", "est_hours"):
        stray = [k for k in p.get(key, {}) if k not in p["runs"]]
        assert not stray, f"{name}: {key} has keys that are not runs of this preset: {stray}"
    tasks = {r[1] for r in p["runs"]}
    assert set(p.get("n_steps_by_task", {})) <= tasks and set(p.get("pool_by_task", {})) <= tasks, name
    for t in p.get("pool_by_task", {}):
        assert p.get("n_steps_by_task", {}).get(t, p["n_steps"]) <= p["pool_by_task"][t], f"{name}: {t} asks for more items than its pool"
    by_out.setdefault(p["out"], []).append((name, p))
# presets that write into the same output folder (phase2b_*) must not collide either
for out, group in by_out.items():
    seen = {}
    for name, p in group:
        for r in p["runs"]:
            f = os.path.basename(rdir(*r))
            assert f not in seen or seen[f][1] == r and seen[f][2] == p.get("temperature"), f"{out}: {name} and {seen[f][0]} both write {f}"
            seen[f] = (name, r, p.get("temperature"))
# one model tag must never stand for two different models
tags = {}
for p in P.values():
    for model, _, _ in p["runs"]:
        assert tags.setdefault(exp1.model_tag(model), model) == model, (exp1.model_tag(model), model, tags[exp1.model_tag(model)])
# the taclpilot_fix preset: exactly the four runs that were missing, same items as taclpilot, own folder
fx, tp = P["taclpilot_fix"], P["taclpilot"]
assert fx["out"] != tp["out"] and fx["n_steps"] == tp["n_steps"] == 150 and not fx.get("pool_by_task") and not tp.get("pool_by_task") and fx["k"] == tp["k"] == 16
assert set(fx["runs"]) <= set(tp["runs"]) and len(fx["runs"]) == 4
assert {os.path.basename(rdir(*r)) for r in fx["runs"]} == {"Qwen2.5-7B-Instruct__trivia__direct", "Qwen2.5-7B-Instruct__code__direct",
                                                              "Qwen3-8B__gsm8k__direct_nothink", "Qwen3-8B__code__direct_nothink"}
# ---- combined MODE S1 = phase2a + phase2b_trivia + phase2b_code + phase2e ----
S1 = P_ALL["S1"]
assert S1["segments"] == ["phase2a", "phase2b_trivia", "phase2b_code", "phase2e"], S1
segs = [P[n] for n in S1["segments"]]
est = sum(sum(sg["est_hours"].values()) for sg in segs)
assert 9 < est < 11 - 0.3, f"S1 guard estimate {est:.2f} h (must leave room for the ~0.3 h judge cell inside 11 h)"
seen_dirs = {}
for n, sg in zip(S1["segments"], segs):
    for r in sg["runs"]:
        key = (sg["out"], os.path.basename(rdir(*r)))
        assert key not in seen_dirs, f"S1: {n} and {seen_dirs[key]} write the same folder {key}"
        seen_dirs[key] = n
        assert r in sg["est_hours"], (n, r)                                                          # every S1 run has a time guard
assert P["phase2e"].get("temperature") == 1.0 and P["phase2a"].get("temperature") is None             # segments keep their own temperature
# with MODE = "S1" the config cell builds SEGMENTS / OUTS / one flat RUNS list, and the printed total matches
ns1 = {"BACKEND": "vllm"}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(cfg_src.replace('MODE = "smoke"', 'MODE = "S1"', 1), "config", "exec"), ns1)
assert [sg["name"] for sg in ns1["SEGMENTS"]] == S1["segments"] and len(ns1["OUTS"]) == len(set(ns1["OUTS"])) == 3, ns1["OUTS"]
assert len(ns1["RUNS"]) == sum(len(sg["runs"]) for sg in segs) and "TOTAL guard estimate for S1" in buf.getvalue()
print(f"S1 ok: {len(ns1['RUNS'])} runs in {len(ns1['SEGMENTS'])} segments, guard estimate {est:.2f} h")
print(f"folder uniqueness ok for {len(P)} presets, {sum(len(p['runs']) for p in P.values())} runs")

# ---------------- the run loop: verified done-markers, one retry, status.json, summary ----------------
with tempfile.TemporaryDirectory() as td:
    stub = os.path.join(td, "exp1.py")
    open(stub, "w").write('''
import sys, os, json
def model_size(m):
    return 7.0
if __name__ == "__main__":
    a = sys.argv[1:]
    g = lambda k: a[a.index(k) + 1]
    task, out, style, model = g("--task"), g("--out"), g("--prompt_style"), g("--model")
    tag = model.split("/")[-1] + "__" + task + ("" if style == "default" else "__" + style)
    d = os.path.join(out, tag); os.makedirs(d, exist_ok=True)
    cnt = os.path.join(d, "calls.txt"); n = int(open(cnt).read()) + 1 if os.path.exists(cnt) else 1; open(cnt, "w").write(str(n))
    if a[0] != "sample":
        sys.exit(0)
    if task == "badexit":
        sys.exit(1)
    if task == "determ":
        sys.exit(3)                      # deterministic error: must NOT be retried
    if task == "noout":
        sys.exit(0)                      # exit code 0 but no done-marker: must NOT count as done
    if task == "flaky" and n == 1:
        sys.exit(1)
    json.dump({"done": True}, open(os.path.join(d, "sample_config.json"), "w"))
''')
    src = loop_src.replace("/kaggle/working", td.replace(chr(92), "/"))
    runs = [("org/M", t, "direct") for t in ("fine", "badexit", "noout", "flaky", "determ")]
    ns = {"os": os, "RUNS": runs, "STAGES": ("sample",), "OUT": os.path.join(td, "out"), "N_STEPS": 5, "K": 2, "MIN_VALID": 1, "BACKEND": "vllm", "RUN_STAGES": {},
          "N_STEPS_BY_TASK": {}, "POOL_BY_TASK": {}, "TEMPERATURE": None, "SEED_MODE": None, "EST_HOURS": {}, "TIME_BUDGET_H": 11.0}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "loop", "exec"), ns)
    out = buf.getvalue()
    st = json.load(open(os.path.join(td, "out", "status.json")))
    assert st["sample M/fine/direct"] == "ok" and st["sample M/flaky/direct"] == "ok", st                 # a flaky stage is retried once and then counts
    assert st["sample M/badexit/direct"].startswith("FAILED (exit code 1)") and st["sample M/noout/direct"].startswith("NO OUTPUT"), st
    assert st["sample M/determ/direct"].startswith("FAILED (deterministic error, exit code 3; not retried)"), st
    calls = lambda t: int(open(os.path.join(td, "out", f"M__{t}__direct", "calls.txt")).read())
    # retry policy: ONE retry for a possibly transient crash (exit 1); none for a deterministic error (exit 3) or for exit 0 without output
    assert (calls("fine"), calls("flaky"), calls("badexit"), calls("noout"), calls("determ")) == (1, 2, 2, 1, 1)
    assert "RUN SUMMARY" in out and "MISSING:" in out and "badexit" in out and "noout" in out
    assert [("M", "badexit", "direct", "sample"), ("M", "noout", "direct", "sample"), ("M", "determ", "direct", "sample")] == ns["missing"], ns["missing"]
    line = lambda t: next(l for l in out.splitlines() if f"M__{t}__direct" in l and l.startswith("  M__"))
    mark = lambda t_: line(t_).split()[-1]
    assert (mark("fine"), mark("flaky"), mark("badexit"), mark("noout"), mark("determ")) == ("S--", "S--", "X--", "X--", "X--")
    # re-running skips what is done (resumable) and does not call the finished stages again
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        exec(compile(src, "loop", "exec"), dict(ns, failures=[]))
    assert calls("fine") == 1 and calls("flaky") == 2
print("run loop ok: done-marker verified, one retry, status.json, summary of missing runs")

# ---------------- combined mode in the loop: per-segment output folders, settings, status files; every finished run flushed before the next ----------------
with tempfile.TemporaryDirectory() as td:
    stub = os.path.join(td, "exp1.py")
    open(stub, "w").write('''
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
''')
    src = loop_src.replace("/kaggle/working", td.replace(chr(92), "/"))
    A, B = os.path.join(td, "outA"), os.path.join(td, "outB")
    segments = [dict(name="segA", runs=[("org/M", "t1", "direct")], out=A, n_steps=7, k=2, stages=("sample",), temperature=None),
                dict(name="segB", runs=[("org/M", "t1", "direct"), ("org/M", "t2", "cot")], out=B, n_steps=3, k=2, stages=("sample",), temperature=1.0, n_steps_by_task={"t2": 5})]
    ns = {"os": os, "SEGMENTS": segments, "RUNS": [], "STAGES": (), "OUT": "", "N_STEPS": 0, "K": 2, "MIN_VALID": 1, "BACKEND": "vllm", "RUN_STAGES": {}, "N_STEPS_BY_TASK": {},
          "POOL_BY_TASK": {}, "TEMPERATURE": None, "SEED_MODE": None, "EST_HOURS": {}, "TIME_BUDGET_H": 11.0}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "loop", "exec"), ns)
    o = buf.getvalue()
    argv = lambda d, n: json.load(open(os.path.join(d, n, "sample_config.json")))["argv"]
    a1, b1, b2 = argv(A, "M__t1__direct"), argv(B, "M__t1__direct"), argv(B, "M__t2__cot")
    assert a1[a1.index("--n_steps") + 1] == "7" and "--temperature" not in a1                      # segment A: its own items, default temperature
    assert b1[b1.index("--n_steps") + 1] == "3" and b1[b1.index("--temperature") + 1] == "1.0" and b2[b2.index("--n_steps") + 1] == "5"
    assert json.load(open(os.path.join(A, "status.json"))) == {"sample M/t1/direct": "ok"} and len(json.load(open(os.path.join(B, "status.json")))) == 2   # one status file per segment
    assert "segment segA" in o and "segment segB" in o and "stages saved" in o and o.count("stages saved") == 3 and "All planned stages are present." in o and not ns["missing"], o[-600:]
    assert ns["OUT"] == A                                                                         # later cells see the first segment
print("combined-mode loop ok: per-segment folders, temperature, items and status files; a flush after every run")

# ---------------- the judge cell: runs automatically when the audit CSV exists, audit rows only ----------------
judge_src = next(c for c in cells if "JUDGE_MODELS" in c and "judge_trivia" in c)
with tempfile.TemporaryDirectory() as td:
    td_ = td.replace(chr(92), "/")
    src = judge_src.replace("/kaggle/working", td_).replace("/kaggle/input", td_ + "/input")
    calls = []
    import subprocess as _sp
    class R:  # noqa
        returncode, stdout, stderr = 0, "EVAL", ""
    real_run = _sp.run
    _sp.run = lambda cmd, **kw: (calls.append(cmd), R())[1]
    try:
        # (a) no audit CSV anywhere -> skipped with a clear message, no judge call
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, "judge", "exec"), {"os": os, "T_START": __import__("time").time()})
        assert "JUDGE CELL SKIPPED" in buf.getvalue() and not calls
        # (b) the CSV exists (auto-found in the input folder): both judges run on the audit rows, the pairs run does not
        os.makedirs(td_ + "/input/ds")
        open(td_ + "/input/ds/trivia_audit_labeled.csv", "w").write("stratum,hand_label" + chr(10) + "x,correct" + chr(10))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, "judge", "exec"), {"os": os, "T_START": __import__("time").time()})
        mods = [c[c.index("--model") + 1] for c in calls if "judge_trivia" in c]
        assert mods == ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"] and sum("judge_eval" in c for c in calls) == 2, calls
        assert all("--labels" in c for c in calls if "judge_trivia" in c) and not any("--roots" in c for c in calls)     # audit rows only
        # (c) too late in the session: skipped
        calls.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, "judge", "exec"), {"os": os, "T_START": __import__("time").time() - 11.6 * 3600})
        assert not [c for c in calls if "judge_trivia" in c]
    finally:
        _sp.run = real_run
print("judge cell ok: auto-runs on the audit rows when the CSV exists, skips cleanly otherwise")
print("ALL PRESET TESTS PASSED")
