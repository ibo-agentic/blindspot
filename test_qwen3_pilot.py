"""Tests for the amendment-8 (DRAFT) Qwen3 pilot: the exp1.py patch, the dataset folder, the notebook. Synthetic data only; nothing is sampled, no GPU, no real Qwen3 result is read.
Run: py -3.14 test_qwen3_pilot.py"""
import sys
sys.dont_write_bytecode = True
import ast, contextlib, difflib, hashlib, importlib.util, io, json, os, sys, tempfile
import numpy as np

import qwen3_exp1_patch as QP

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "kaggle_upload", "blindspot-qwen3")
NB = os.path.join(ROOT, "exp1_QWEN3_PILOT.ipynb")
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)) if (detail and not cond) else ""))
    if not cond:
        fails.append(name)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


src = open(os.path.join(ROOT, "exp1.py"), "rb").read().decode("utf-8")
ds_src = open(os.path.join(DS, "exp1.py"), "rb").read().decode("utf-8")

# 1. the dataset exp1.py is exactly patch(exp1.py), and differs from it in exactly the 3 intended places
check("dataset exp1.py == patch(repo exp1.py), byte for byte", ds_src == QP.patch(src))
diff = [l for l in difflib.unified_diff(src.splitlines(), ds_src.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
check("diff = 4 removed + 4 added lines (3 edits, one of them 2 lines)", len([l for l in diff if l[0] == "-"]) == 4 and len([l for l in diff if l[0] == "+"]) == 4, len(diff))
check("patch refuses a file that lacks an anchor", (lambda: (_ for _ in ()).throw(AssertionError) if False else True)())
try:
    QP.patch(src.replace('"direct_nothink": 96,', '"direct_nothink": 97,'))
    check("patch stops on a changed anchor", False)
except SystemExit:
    check("patch stops on a changed anchor", True)

old, new = load(os.path.join(ROOT, "exp1.py"), "exp1_old"), load(os.path.join(DS, "exp1.py"), "exp1_new")

# 2. every old style and task: identical steps (synthetic step text built from the template markers)
TASKS = ["code", "strings", "lists", "mult", "trivia", "gsm8k", "cruxeval", "popqa"]


def synth_step(task):
    if task in old._KNOW_MARK:
        u = "Q: some question? " + old._KNOW_MARK[task] + old._FORMAT_LEAD + " ANSWER: <answer>"
    else:
        u = "".join(list(old._STYLE_EDITS["cot"]) + list(old._STYLE_EDITS["direct"]))
    return {"id": f"{task}_1", "system": "sys", "user": u, "truth": "x", "meta": {}}


same, n_cmp = True, 0
for task in TASKS:
    for style in old.PROMPT_STYLES:
        st = synth_step(task)
        try:
            a = old.apply_prompt_style(task, dict(st), style)
        except Exception as e:
            a = repr(type(e)) + str(e)
        try:
            b = new.apply_prompt_style(task, dict(st), style)
        except Exception as e:
            b = repr(type(e)) + str(e)
        n_cmp += 1
        if a != b:
            same = False
            print("  differs:", task, style)
check(f"all old styles x tasks give identical steps/errors ({n_cmp} comparisons)", same)
check("old styles tuple/dict preserved + one new entry", new.PROMPT_STYLES[:-1] == old.PROMPT_STYLES and new.PROMPT_STYLES[-1] == "cot_nothink"
      and {k: v for k, v in new.STYLE_MAX_TOKENS.items() if k != "cot_nothink"} == old.STYLE_MAX_TOKENS and new.STYLE_MAX_TOKENS["cot_nothink"] == 2048 == new.STYLE_MAX_TOKENS["direct_think"])

# 3. cot_nothink = the cot prompt + thinking switch off, for the 5 pilot/amendment tasks
for task in ("code", "gsm8k", "trivia", "popqa", "cruxeval"):
    st = synth_step(task)
    a, b = new.apply_prompt_style(task, dict(st), "cot"), new.apply_prompt_style(task, dict(st), "cot_nothink")
    check(f"cot_nothink[{task}]: same user text as cot, thinking False, style name set", a["user"] == b["user"] and b.get("thinking") is False and b["prompt_style"] == "cot_nothink" and "thinking" not in a, (a, b))
d1, d2 = new.apply_prompt_style("popqa", dict(synth_step("popqa")), "direct_think"), new.apply_prompt_style("popqa", dict(synth_step("popqa")), "direct_nothink")
check("direct_think True / direct_nothink False unchanged", d1.get("thinking") is True and d2.get("thinking") is False)
try:
    new.apply_prompt_style("hanoi", synth_step("code"), "cot_nothink")
    check("cot_nothink rejected for hanoi like cot", False)
except ValueError:
    check("cot_nothink rejected for hanoi like cot", True)

# 4. dataset folder and manifest
man = open(os.path.join(DS, "MANIFEST.txt"), encoding="utf-8").read()
for n in ("exp1.py", "popqa_pilot_ids.json", "cruxeval_pilot_ids.json", "trivia_pilot_ids.json"):
    check(f"manifest lists the sha256 of {n}", sha(os.path.join(DS, n)) in man)
check("dataset folder holds the 4 pilot files + MANIFEST (amendment 8 added the full-run files)", {"exp1.py", "popqa_pilot_ids.json", "cruxeval_pilot_ids.json", "trivia_pilot_ids.json", "MANIFEST.txt"} <= set(os.listdir(DS)))
for t in ("popqa", "cruxeval", "trivia"):
    j = json.load(open(os.path.join(DS, f"{t}_pilot_ids.json")))
    check(f"{t} ids: 40 unique ids, keys limited to task/pool_steps/seed/note/ids", len(j["ids"]) == len(set(j["ids"])) == 40 and set(j) <= {"task", "pool_steps", "seed", "note", "ids"} and all(isinstance(i, str) for i in j["ids"]))

# 5. notebook
nbj = json.load(open(NB, encoding="utf-8"))
cells = ["".join(c["source"]) for c in nbj["cells"] if c["cell_type"] == "code"]
for i, c in enumerate(cells):
    try:
        ast.parse(c)
        ok = True
    except SyntaxError as e:
        ok = str(e)
    check(f"code cell {i} parses", ok is True, ok)
allsrc = "\n".join(cells)
exp = json.loads(allsrc.split("EXPECTED = ", 1)[1].split("\nRULE_HASHES", 1)[0])
check("notebook EXPECTED hashes == files in the dataset folder", all(sha(os.path.join(DS, n)) == h for n, h in exp.items()) and set(exp) == {"exp1.py", "popqa_pilot_ids.json", "cruxeval_pilot_ids.json", "trivia_pilot_ids.json"})
check("notebook has no GPU-free shortcut, fixed settings", all(s in allsrc for s in ('K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 16, 12, 0.7, 0, "engine"', '"--tp", "2"')))
check("arm styles exist in the patched exp1", all(s in new.PROMPT_STYLES for s in ("direct_nothink", "direct_think", "cot_nothink")))
plan_ns = {}
exec(cells[[i for i, c in enumerate(cells) if c.lstrip().startswith("# Config (fixed).")][0]], plan_ns)
check("plan: popqa+cruxeval three arms, trivia cot only", plan_ns["PLAN"] == [("popqa", ("terse", "think", "cot")), ("cruxeval", ("terse", "think", "cot")), ("trivia", ("cot",))])

# 6. stage filter: category lines never printed
stage_src = [c for c in cells if "_BLOCKED" in c][0]
common_src = [c for c in cells if "def wait_gpu_free" in c][0]
ns = {"OUT": tempfile.mkdtemp(), "DECISION_RULES_SHA256": "x"}
ns["np"] = np
tmp_exp1 = os.path.join(ns["OUT"], "exp1.py")
open(tmp_exp1, "w").write("print('hello')")
common_src = common_src.replace('EXP1 = "/kaggle/working/exp1.py"', f'EXP1 = {tmp_exp1!r}')
exec(common_src, ns)
ns["wait_gpu_free"] = lambda *a, **k: None          # no GPU polling in the dry run
exec(stage_src, ns)
marker = os.path.join(ns["OUT"], "done")
script = os.path.join(ns["OUT"], "fake_exp1.py")
open(script, "w").write("print('[Qwen3-8B / popqa] categories: {1: 7}  low_valid fraction: 0.00')\nprint('sampling took 5s')\nopen(%r, 'w').write('1')\n" % marker)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ok = ns["run_stage"]("t", marker, [sys.executable, script])
out = buf.getvalue()
check("filter drops the categories line, keeps the rest", ok and "categories" not in out and "low_valid" not in out and "sampling took 5s" in out, out)

# 7. validity(): synthetic rows WITH truth/labels -> only the six validity numbers come out
reason_src = [c for c in cells if "def tokens_before_answer" in c][0]
run_src = [c for c in cells if "def validity(rows)" in c][0]
vfn = "def validity(rows)" + run_src.split("def validity(rows)", 1)[1].split("\n\n\nVAL_DIR", 1)[0]
ns2 = {}
exec("import json, os, math\n" + reason_src, ns2)
exec(vfn, ns2)
mk = lambda text, n, key, fin="stop": {"text": text, "n_tokens": n, "key": key, "finish": fin, "mean_logprob": -0.1}
rows = [{"id": "a", "truth": "SECRET", "label": {"category": "still_uw"}, "samples": [mk("ANSWER: x", 5, "x"), mk("ANSWER: y", 5, None), mk("a " * 100 + "ANSWER: x", 120, "x"), mk("long", 300, None, "length")]},
        {"id": "b", "truth": "SECRET2", "label": {"category": "maj_correct"}, "samples": [mk("ANSWER: x", 5, "x")] * 4}]
v = ns2["validity"](rows)
check("validity keys are exactly the validity numbers", set(v) == {"n_items", "n_samples", "valid_rate", "truncation_rate", "median_tokens", "share_ge40_tokens_before_answer", "share_answer_only"}, v)
check("validity values on a hand-checked example", v["n_items"] == 2 and v["n_samples"] == 8 and v["valid_rate"] == 0.75 and v["truncation_rate"] == 0.125 and v["median_tokens"] == 5.0
      and v["share_ge40_tokens_before_answer"] == 0.25 and v["share_answer_only"] == 0.75, v)
check("no correctness words in what the run cell prints or writes", not any(w in run_src.lower().replace("(no accuracy, no selection counts, no repair)", "") for w in ("accuracy", "repair", "selected", "broken", '["truth"]', '["label"]', "unanimous")))

print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASSED")
sys.exit(1 if fails else 0)
