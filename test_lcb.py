"""Task `lcbexec` (DECISION_RULES_AMENDMENT_6.md draft): the pinned pool and its loader, the item builder, the CRUXEval-style prompt and the terse / cot instructions, the answer parser, the
sandbox (allow-list, blocked imports / open / timeouts), gate G2 on the REAL pool (all 479 gold outputs accepted through the sandbox, a shuffled-wrong-output control rejected), the CLI,
and the proof that the MIXED task is untouched: every mixed function and constant of exp1.py is byte-identical to the pilot version (kaggle_upload/blindspot-mixed-pilot/exp1.py, sha256
455d3982...), and exp1.py equals that version + the LCB block + four small hooks (build_steps, parse_answer, cmd_sample, main), exactly."""
import ast, hashlib, json, os, subprocess, sys, tempfile
sys.path.insert(0, ".")
import exp1
from exp1 import (LCB_ALLOWED, LCB_PREAMBLE, LCB_USER, apply_prompt_style, build_lcbexec, build_steps, lcb_exec, lcbexec_parse, parse_answer)

HERE = os.getcwd()
UP = os.path.join("kaggle_upload", "blindspot-lcb")
POOL = os.path.join(UP, "lcb_pool.json")
PILOT_EXP1 = os.path.join("kaggle_upload", "blindspot-mixed-pilot", "exp1.py")
os.environ["LCB_POOL"] = os.path.join(HERE, POOL)

# ---------------------------------------------------------------- 1. the pinned pool and the allow-list
raw = open(POOL, "rb").read()
pool = json.loads(raw.decode("utf-8"))
hd, items = pool["header"], pool["items"]
assert hd["dataset"] == "livecodebench/execution-v2" and hd["commit"] == "ff6ea0e2a638001006ddcc41259eff23a4283fb2" == exp1.LCB_COMMIT
assert hd["parquet_sha256"] == "c54e4377642f689758c2ee8664457af1b95ba95813a18208003c7a5a1efa410f" == exp1.LCB_PARQUET_SHA256
assert hd["n_items"] == len(items) == 479 and hd["n_problems"] == len({i["question_id"] for i in items}) == 92
assert hd["difficulty_items"] == {"easy": 216, "medium": 254, "hard": 9} and hd["difficulty_problems"] == {"easy": 38, "medium": 50, "hard": 4}
assert hd["contest_date_range"] == ["2023-05-07", "2023-11-25"] and len({i["id"] for i in items}) == 479
for i in items:
    ast.literal_eval(i["output"])
    assert i["input"].startswith(i["function_name"] + "(") and i["difficulty"] in ("easy", "medium", "hard")
sa = hd["static_analysis"]
assert set(LCB_ALLOWED) == {"bisect", "collections", "functools", "heapq", "itertools", "math", "numpy", "operator", "typing"}, "the allow-list is exactly what the 479 items need"
# every module the items import explicitly is allowed; no allowed module is unexplained (explicit import by an item, or an implicit use of its names / the module)
assert set(sa["explicit_imports_items_per_module"]) <= set(LCB_ALLOWED)
implicit_modules = {m for ms in sa["free_names_provided_by"].values() for m in ms}
for m in LCB_ALLOWED:
    assert m in sa["explicit_imports_items_per_module"] or m in implicit_modules or m in sa["free_names_items_per_name"], f"{m} is allowed but no item needs it"
# every free name an item uses without importing it is provided by the preamble (except the one on a branch its call does not take)
ns = {}
exec(LCB_PREAMBLE, ns)
missing = [n for n in sa["free_names_items_per_name"] if n not in ns]
assert missing == ["Solution"], missing
assert "numpy" not in LCB_PREAMBLE and "import *" not in LCB_PREAMBLE.replace("from typing import *", "")
assert not (set(LCB_ALLOWED) & {"os", "sys", "subprocess", "socket", "re", "random", "string", "copy", "decimal", "fractions", "statistics", "datetime", "textwrap"}), "only what the items use"
print("pool and allow-list ok:", sorted(LCB_ALLOWED))

# ---------------------------------------------------------------- 2. the loader refuses another dataset / commit / parquet
bad_dir = tempfile.mkdtemp()
for key, val in (("commit", "0" * 40), ("parquet_sha256", "1" * 64), ("dataset", "livecodebench/execution")):
    p2 = json.loads(raw.decode("utf-8"))
    p2["header"][key] = val
    f = os.path.join(bad_dir, key + ".json")
    json.dump(p2, open(f, "w"))
    os.environ["LCB_POOL"] = f
    try:
        build_lcbexec(10, 0)
        raise AssertionError(f"a pool with another {key} must be refused")
    except ValueError as e:
        assert "was not built from" in str(e)
os.environ["LCB_POOL"] = os.path.join(HERE, POOL)
steps = build_lcbexec(479, 0)
assert exp1._LCB_POOL_SHA == [hashlib.sha256(raw).hexdigest()]
print("loader ok")

# ---------------------------------------------------------------- 3. items: all 479, none dropped; seeded order; the first 100 are a prefix; groups = problems
assert len(steps) == 479 and len({s["id"] for s in steps}) == 479 and {s["id"] for s in steps} == {"lcbexec_" + i["id"] for i in items}
assert [s["id"] for s in build_lcbexec(479, 0)] == [s["id"] for s in steps] and [s["id"] for s in build_lcbexec(479, 1)] != [s["id"] for s in steps]
assert [s["id"] for s in build_steps("lcbexec", 479, 0)[:100]] == [s["id"] for s in steps[:100]]                      # --pool_steps 479 --n_steps 100
assert len({s["group"] for s in steps}) == 92 and all(s["group"] == "lcbexec_q" + s["meta"]["question_id"] for s in steps)
by = {i["id"]: i for i in items}
for s in steps:
    it = by[s["id"][len("lcbexec_"):]]
    assert s["truth"] == exp1.py_canon(ast.literal_eval(it["output"])) and s["meta"]["call"] == it["input"] and s["meta"]["code"] == it["code"]
    assert s["meta"]["difficulty"] == it["difficulty"] and s["meta"]["answer_type"] == type(ast.literal_eval(it["output"])).__name__
assert sum(s["meta"]["answer_type"] == "bool" for s in steps) == 47
try:
    build_lcbexec(480, 0)
    raise AssertionError("asking for more than 479 items must fail")
except ValueError:
    pass
print("items ok")

# ---------------------------------------------------------------- 4. prompt: CRUXEval-style, same terse / cot instructions
s0 = steps[0]
u = s0["user"]
assert s0["system"] == exp1.CRUX_SYSTEM and "```python" in u and s0["meta"]["code"].strip() in u and ("The function is called as:\n" + s0["meta"]["call"]) in u
assert u.endswith(exp1.PY_ANSWER_FORMAT) and "You may show brief work. " in u and "ANSWER: <python literal>" in u and "f(" not in u.split("The function is called as:")[1].split("\n")[1][:2]
d, c = apply_prompt_style("lcbexec", s0, "direct"), apply_prompt_style("lcbexec", s0, "cot")
assert "Do NOT explain and do NOT show any work. " in d["user"] and "Your entire response must be exactly ONE line in this format:" in d["user"] and "brief work" not in d["user"]
assert "Think step by step: work through the computation carefully and show your reasoning, then give the final answer. " in c["user"] and "brief work" not in c["user"]
cx = {"system": "s", "user": exp1.CRUX_USER.format(code="def f(x):\n    return x", inp="1")}
lx = {"system": "s", "user": LCB_USER.format(code="def f(x):\n    return x", call="f(1)")}
for style in ("direct", "cot"):                                                                                         # the SAME instruction edits as CRUXEval
    e1, e2 = apply_prompt_style("cruxeval", cx, style)["user"], apply_prompt_style("lcbexec", lx, style)["user"]
    assert e1.split("What does it return?")[1] == e2.split("What does it return?")[1]
assert exp1.MAX_TOKENS["lcbexec"] == 384 and exp1.STYLE_MAX_TOKENS["direct"] == 96 and exp1.STYLE_MAX_TOKENS["cot"] == 1024
print("prompt ok")

# ---------------------------------------------------------------- 5. sandbox and parser (our own test code; the real pool is checked in section 6)
assert lcb_exec("def f(x):\n    return x + 1", "f(1)")["repr"] == "2"
assert lcb_exec("def g(a: List[int]) -> int:\n    return sum(a)", "g(a = [1, 2, 3])", pred="6") == {"ok": True}                    # implicit typing import
assert lcb_exec("def g(a):\n    return collections.Counter(a)[1] + math.gcd(4, 6)", "g([1, 1])", pred="4") == {"ok": True}       # implicit module names
assert lcb_exec("def g():\n    return bisect.bisect_left([1, 3, 5], 3)", "g()", pred="1") == {"ok": True}
assert lcb_exec("import numpy\ndef g():\n    return int(numpy.zeros(3).sum()) + 7", "g()", pred="7") == {"ok": True}                # numpy allowed (lcbexec only)
assert lcb_exec("def g(x, y, m):\n    return pow(x, y, m)", "g(2, 10, 1000)", pred="24") == {"ok": True}                          # builtin pow not shadowed
assert lcb_exec("def g():\n    return 1", "g()", pred="True") == {"ok": True}                                                     # == semantics as CRUXEval (1 == True)
assert lcb_exec("def g():\n    return 1", "g()", pred="2") == {"ok": False}
for code, why in (("import os\ndef g():\n    return 1", "os"), ("import re\ndef g():\n    return 1", "re"), ("import subprocess\ndef g():\n    return 1", "subprocess"),
                  ("def g():\n    import socket\n    return 1", "socket"), ("import random\ndef g():\n    return 1", "random")):
    r = lcb_exec(code, "g()", pred="1")
    assert "blocked in the sandbox" in r.get("error", "") and why in r["error"], (why, r)
assert "NameError" in lcb_exec("def g():\n    return open('x')", "g()", pred="1").get("error", "")
assert "NameError" in lcb_exec("def g():\n    return eval('1')", "g()", pred="1").get("error", "")
assert lcb_exec("def g():\n    while True:\n        pass", "g()", pred="1", timeout=2.0) == {"error": "timeout"}
assert "ZeroDivisionError" in lcb_exec("def g():\n    return 1 // 0", "g()", pred="1")["error"]
# the CRUXEval sandbox is untouched: numpy and the lcbexec preamble names are NOT available there
assert "blocked" in exp1.crux_exec("import numpy\ndef f(x):\n    return 1", "1", pred="1").get("error", "")
st = {"id": "lcbexec_t", "truth": "5", "meta": {"code": "def f(x):\n    return 5", "call": "f(1)"}}
assert lcbexec_parse("blah\nANSWER: 5", st) == "5" and lcbexec_parse("ANSWER: 7", st) == "7" and lcbexec_parse("no answer", st) is None
assert lcbexec_parse("ANSWER: 5.0", st) == "5"                                                                                     # 5 == 5.0 under the assertion semantics
st2 = {"id": "lcbexec_t3", "truth": "True", "meta": {"code": "def f(x):\n    return True", "call": "f(1)"}}
assert lcbexec_parse("ANSWER: 1", st2) == "True"                                                                                   # int 1 == True under the assertion semantics, as for CRUXEval
assert lcbexec_parse("ANSWER: [1, 2]", st2) == "[1, 2]"
assert parse_answer("lcbexec", "ANSWER: 5", st) == "5" and parse_answer("lcbexec", "<think>x</think>\nANSWER: 5", st) == "5"
print("sandbox and parser ok")

# ---------------------------------------------------------------- 6. gate G2 on the REAL pool (executes the dataset's own code in the sandbox)
g2 = exp1.lcb_gold_check()
assert g2["n_items"] == 479 and g2["gold_accepted"] == 479 and g2["gold_rejected"] == [], g2["gold_rejected"][:5]
assert g2["control_n"] == 479 and g2["control_rejected"] == 479 and g2["control_accepted"] == [] and g2["passed"] is True
assert g2["allowed"] == list(LCB_ALLOWED) and g2["pool_sha256"] == hashlib.sha256(raw).hexdigest()
rec = json.load(open(os.path.join("runs_combined", "mechanism", "lcb_gold_check.json")))
assert rec["passed"] and rec["gold_accepted"] == 479 and rec["control_rejected"] == 479 and rec["pool_sha256"] == g2["pool_sha256"], "lcb_gold_check.json is stale: rerun lcb_gold_check.py"
assert rec["exp1_sha256"] == exp1.code_hash(), "lcb_gold_check.json was made with another exp1.py: rerun runs_combined/mechanism/lcb_gold_check.py"
print("G2 ok: gold 479/479 accepted, control 479/479 rejected")

# ---------------------------------------------------------------- 7. CLI
r = subprocess.run([sys.executable, "exp1.py", "sample", "--task", "lcbexec", "--help"], capture_output=True, text=True)
assert r.returncode == 0 and "lcbexec" in r.stdout and "mixedhop" in r.stdout
r = subprocess.run([sys.executable, "exp1.py", "sample", "--task", "nonsense", "--help"], capture_output=True, text=True)
assert r.returncode != 0
print("CLI ok")

# ---------------------------------------------------------------- 8. the MIXED task is untouched
old_src = open(PILOT_EXP1, encoding="utf-8", newline="").read()
new_src = open("exp1.py", encoding="utf-8", newline="").read()
assert hashlib.sha256(old_src.encode("utf-8")).hexdigest() == "455d3982cfddfa1a21940c58f4aded0ade3a182027ac78d6597986cd1910c492"
old_t, new_t = ast.parse(old_src), ast.parse(new_src)


def top(tree, src):
    out = {}
    for n in tree.body:
        names = [n.name] if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else [t.id for t in getattr(n, "targets", []) if isinstance(t, ast.Name)] + \
                ([n.target.id] if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) else [])
        for nm in names:
            out.setdefault(nm, ast.get_source_segment(src, n))
    return out


old_d, new_d = top(old_t, old_src), top(new_t, new_src)
MIXED = ["MIXED_HOP1_TEMPLATES", "MIXED_HOP2_TEMPLATES", "MIXED_DATE_RELATIONS", "MIXED_MULTIVALUED", "clean_subject", "mixed_disambiguator", "_DIS_WORK", "_DIS_ROLE", "_DIS_TITLE", "_DIS_CASE",
         "_dis_words", "_dis_leaks", "_disambiguated_np", "sub_question_ex", "sub_question", "_MONTHS", "_MON", "parse_date_parts", "date_accepts", "_MIXED_POOL_SHA", "_mixed_pool_path",
         "_load_mixed_items", "_mixed_meta", "_mixed_usable", "build_mixed", "build_mixedhop", "mixed_parse", "KNOWLEDGE_TASKS", "staged_ids", "cmd_stage_ids", "label_step", "_selected",
         "_fate", "split_half_arrays", "_keys_for", "trivia_parse", "literal_parse", "cruxeval_parse", "crux_exec", "_CRUX_RUNNER", "build_cruxeval", "py_canon"]
for nm in MIXED:
    assert nm in old_d and nm in new_d, nm
    assert old_d[nm] == new_d[nm], f"{nm} changed"
changed = sorted(nm for nm in old_d if nm in new_d and old_d[nm] != new_d[nm])
assert set(changed) == {"build_steps", "parse_answer", "cmd_sample", "main"}, changed          # only these four dispatch / config functions carry a small hook
print("mixed functions and constants byte-identical:", len(MIXED), "checked; changed functions:", changed)
# exp1.py == pilot version + LCB block + the hooks, EXACTLY: undo them and compare the bytes
b0 = new_src.index("# ---------------------------------------------------------------------------\n# Task \"lcbexec\"")
b1 = new_src.index('# Structured "thinking" prompts for the KNOWLEDGE tasks only (prompt test)')
undone = new_src[:b0] + new_src[b1:]
for a, b in (('"mixed": lambda n, sd: build_mixed(n, sd), "mixedhop": lambda n, sd: build_mixedhop(n, sd),\n            "lcbexec": lambda n, sd: build_lcbexec(n, sd)}[task](n_steps, seed)',
              '"mixed": lambda n, sd: build_mixed(n, sd), "mixedhop": lambda n, sd: build_mixedhop(n, sd)}[task](n_steps, seed)'),
             ('    if task == "lcbexec":\n        return lcbexec_parse(text, step)\n', ""),
             ('"popqa", "mixed", "mixedhop", "lcbexec"], default="mult")', '"popqa", "mixed", "mixedhop"], default="mult")'),
             ('**({"mixed_pool_sha256": _MIXED_POOL_SHA[0]} if _MIXED_POOL_SHA and args.task in ("mixed", "mixedhop") else {}),\n                   **({"lcb_pool_sha256": _LCB_POOL_SHA[0]} if _LCB_POOL_SHA and args.task == "lcbexec" else {})}, f, indent=2)',
              '**({"mixed_pool_sha256": _MIXED_POOL_SHA[0]} if _MIXED_POOL_SHA and args.task in ("mixed", "mixedhop") else {})}, f, indent=2)')):
    assert undone.count(a) == 1, a[:60]
    undone = undone.replace(a, b)
assert undone == old_src, "exp1.py is not (pilot version + LCB block + 4 hooks)"
lcb_lines = new_src[b0:b1].count("\n")
assert "lcbexec" in new_src[b0:b1] and "build_mixed(" not in new_src[b0:b1] and "mixed_parse(" not in new_src[b0:b1]      # the LCB block does not touch or call the mixed code
print(f"exp1.py = pilot version + {lcb_lines}-line LCB block + 4 small hooks, byte for byte")
print("ALL LCB TESTS PASSED")
