"""Tests for the TACL-pilot additions: the CRUXEval executing grader (+ sandbox), the PopQA grader and popularity-stratified sampling,
and Qwen3 thinking on/off (chat-template switch, think-block parsing, token caps)."""
import json, os, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, ".")
import exp1
from exp1 import crux_exec, cruxeval_parse, build_steps, apply_prompt_style, parse_answer, normalize_answer as N

NL = chr(10)
# ---------------- 1. sandbox ----------------
assert crux_exec("def f(nums):" + NL + "    return sorted(nums)", "[3, 1, 2]") == {"repr": "[1, 2, 3]"}
assert crux_exec("def f(x):" + NL + "    return x", "1", pred="1.0")["ok"] is True                    # assert f(1) == 1.0 passes in Python
assert crux_exec("def f(x):" + NL + "    return x", "1", pred="True")["ok"] is True                   # ... and == True
assert crux_exec("def f(x):" + NL + "    return [x]", "1", pred="(1,)")["ok"] is False                # list != tuple
assert crux_exec("def f(x):" + NL + "    return x", "'a'", pred="'b'")["ok"] is False
assert crux_exec("def f(x):" + NL + "    return {'a': 1, 'b': 2}", "0", pred="{'b': 2, 'a': 1}")["ok"] is True
assert crux_exec("def f(x):" + NL + "    return x[0] if x else None", "[]", pred="None")["ok"] is True
r = crux_exec("def f(x):" + NL + "    return 1 / x", "0")
assert "ZeroDivisionError" in r["error"]                                                                # errors are reported, not raised
t0 = __import__("time").time()
r = crux_exec("def f(x):" + NL + "    while True:" + NL + "        pass", "1", timeout=2)
assert r == {"error": "timeout"} and __import__("time").time() - t0 < 6                                  # infinite loop is killed
assert "blocked" in crux_exec("import os" + NL + "def f(x):" + NL + "    return os.getcwd()", "1")["error"]
assert "blocked" in crux_exec("import socket" + NL + "def f(x):" + NL + "    return 1", "1")["error"]       # no network
assert "blocked" in crux_exec("import subprocess" + NL + "def f(x):" + NL + "    return 1", "1")["error"]
assert "NameError" in crux_exec("def f(x):" + NL + "    return open('/etc/passwd').read()", "1")["error"]  # no file access
assert "NameError" in crux_exec("def f(x):" + NL + "    return eval('1+1')", "1")["error"]                  # no eval / exec inside the sandbox
assert crux_exec("import math, re, collections" + NL + "def f(x):" + NL + "    return math.floor(x)", "2.5")["repr"] == "2"           # whitelisted imports work
assert "sys" not in str(crux_exec("def f(x):" + NL + "    return 1", "1"))
print("sandbox ok")

# ---------------- 2. cruxeval grader ----------------
code = "def f(nums):" + NL + "    return [n * 2 for n in nums]"
step = {"id": "cruxeval_t", "truth": exp1.py_canon([2, 4]), "meta": {"code": code, "input": "[1, 2]"}}
assert step["truth"] == "[2, 4]"
G = lambda txt: cruxeval_parse(txt, step)
assert G("ANSWER: [2, 4]") == step["truth"] and G("ANSWER: [2,4]") == step["truth"] and G("work" + NL + "ANSWER: [ 2 , 4 ]") == step["truth"]
assert G("ANSWER: [2.0, 4]") == step["truth"]                      # 2.0 == 2: the executed assertion passes, so it counts as correct
assert G("ANSWER: [2, 4, 6]") == "[2, 4, 6]" and G("ANSWER: (2, 4)") == "(2, 4)"        # wrong answers keep their own canonical key (list != tuple)
assert G("ANSWER: [True, 4]") == "[True, 4]"                       # True == 2 is False: wrong, and it keeps its own key
assert G("ANSWER: not a literal") is None and G("no answer line") is None
assert G("ANSWER: __import__('os').system('echo hacked')") is None                   # the model's text is only literal_eval'ed, never executed
assert exp1._CRUX_CACHE[("cruxeval_t", "[2.0, 4]")] is True       # the equal-by-== answer was graded by execution
assert ("cruxeval_t", "[2, 4, 6]") in exp1._CRUX_CACHE and exp1._CRUX_CACHE[("cruxeval_t", "[2, 4, 6]")] is False
# sixteen samples with spelling variants of the right answer collapse to unanimous-correct
keys = [G(f"ANSWER: {x}") for x in ["[2, 4]", "[2,4]", "[2.0, 4]", "[2, 4.0]", "[2.0, 4.0]"] * 3 + ["[2, 4]"]]
assert exp1.label_step(keys, step["truth"], 12)["category"] == "unan_correct"
print("cruxeval grader ok")

# ---------------- 3. cruxeval builder (in-memory items; one with a WRONG recorded output must be dropped) ----------------
fake = [{"id": f"sample_{i}", "code": f"def f(x):{NL}    return x + {i}", "input": "10", "output": str(10 + i)} for i in range(40)]
fake.append({"id": "sample_bad", "code": f"def f(x):{NL}    return x", "input": "3", "output": "99"})                   # recorded output does not reproduce
fake.append({"id": "sample_nolit", "code": f"def f(x):{NL}    return x", "input": "3", "output": "<object at 0x1>"})
exp1._DATASET_LOADERS["cruxeval"] = lambda: fake
a, b, c = build_steps("cruxeval", 20, 0), build_steps("cruxeval", 20, 0), build_steps("cruxeval", 20, 1)
assert [s["id"] for s in a] == [s["id"] for s in b] and [s["id"] for s in a] != [s["id"] for s in c] and len({s["id"] for s in a}) == 20
assert not any("bad" in s["id"] or "nolit" in s["id"] for s in a + c)
assert all(s["truth"] == str(10 + int(s["meta"]["crux_id"].split("_")[1])) for s in a)
assert "f(10)" in a[0]["user"] and "def f(x)" in a[0]["user"] and "ANSWER: <python literal>" in a[0]["user"]
for style, marker in (("cot", "step by step"), ("direct", "Do NOT explain")):
    v = apply_prompt_style("cruxeval", a[0], style)
    assert marker in v["user"] and v["user"].startswith(a[0]["user"][:60]) and v["id"] == a[0]["id"] and v["truth"] == a[0]["truth"]
try:
    build_steps("cruxeval", 100, 0)
    raise SystemExit("asking for more verified items than exist must fail")
except ValueError:
    pass
print("cruxeval builder ok")

# ---------------- 4. popqa: possible_answers parsing, alias grading, popularity-stratified sampling ----------------
assert exp1._parse_possible_answers('["politician", "political leader", "pol"]') == ["politician", "political leader", "pol"]
assert exp1._parse_possible_answers("plain text") == ["plain text"] and exp1._parse_possible_answers(["a", " ", "b"]) == ["a", "b"]
rng = np.random.default_rng(0)
pop = [{"id": 1000 + i, "question": f"What is the occupation of person {i}?", "possible_answers": ["Politician", "political leader", "The Pol."],
        "s_pop": int(10 ** rng.uniform(0.3, 6.5)), "prop": "occupation", "subj": f"p{i}", "obj": "politician"} for i in range(2000)]
pop.append({"id": 9, "question": "empty answers?", "possible_answers": [], "s_pop": 10, "prop": "x", "subj": "s", "obj": "o"})
exp1._DATASET_LOADERS["popqa"] = lambda: pop
p = build_steps("popqa", 150, 0)
assert len(p) == 150 and len({s["id"] for s in p}) == 150 and not any(s["id"] == "popqa_9" for s in p)
bins = np.array([s["meta"]["pop_bin"] for s in p])
assert [int((bins == b).sum()) for b in range(5)] == [30] * 5, np.bincount(bins)              # stratified: 30 per popularity bin
sp = {b: [s["meta"]["s_pop"] for s in p if s["meta"]["pop_bin"] == b] for b in range(5)}
assert all(max(sp[b]) <= min(sp[b + 1]) * 1.001 for b in range(4)), "bins must be ordered by popularity"
assert all("s_pop" in s["meta"] and s["meta"]["prop"] == "occupation" for s in p)               # popularity is kept for later analysis
assert [s["id"] for s in build_steps("popqa", 150, 0)] == [s["id"] for s in p] and [s["id"] for s in build_steps("popqa", 150, 1)] != [s["id"] for s in p]
assert [int(b) for b in np.bincount([s["meta"]["pop_bin"] for s in build_steps("popqa", 152, 0)])] == [31, 31, 30, 30, 30]   # remainder goes to the first bins
s0 = p[0]
for good in ("ANSWER: Politician", "ANSWER: politician.", "ANSWER: political leader", "ANSWER: the pol", "ANSWER: **Pol**"):
    assert parse_answer("popqa", good, s0) == s0["truth"], good
assert parse_answer("popqa", "ANSWER: Teacher", s0) == "teacher" and parse_answer("popqa", "Politician", s0) is None
assert parse_answer("popqa", "Politician", s0, lenient=True) == s0["truth"]                    # lenient option works for the new task too
for style, marker in (("cot", "step by step"), ("direct", "Do NOT explain")):
    assert marker in apply_prompt_style("popqa", s0, style)["user"]
print("popqa ok")

# ---------------- 5. Qwen3 thinking on / off ----------------
assert exp1.STYLE_MAX_TOKENS["direct_think"] == 2048 and exp1.STYLE_MAX_TOKENS["direct_nothink"] == 96
assert exp1.model_size("Qwen/Qwen3-8B") == 8.2 and exp1.model_family("Qwen/Qwen3-8B") == "Qwen"
step_t = build_steps("popqa", 5, 0)[0]
on, off, base = (apply_prompt_style("popqa", step_t, s) for s in ("direct_think", "direct_nothink", "direct"))
assert on["thinking"] is True and off["thinking"] is False and "thinking" not in base
assert on["user"] == off["user"] == base["user"] and "Do NOT explain" in on["user"]            # identical one-line prompt; only the template switch differs
assert exp1.run_dir(tempfile.mkdtemp(), "Qwen/Qwen3-8B", "trivia", "direct_think").endswith("Qwen3-8B__trivia__direct_think")


class MockTok:
    def __init__(self):
        self.kw = None
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        self.kw = kw
        return "PROMPT"


tk = MockTok()
exp1.chat_prompt(tk, "s", "u")
assert "enable_thinking" not in tk.kw and "date_string" in tk.kw                                   # other models never see the switch
exp1.chat_prompt(tk, "s", "u", thinking=True)
assert tk.kw["enable_thinking"] is True
exp1.chat_prompt(tk, "s", "u", thinking=False)
assert tk.kw["enable_thinking"] is False
stp = {"id": "t", "truth": "7", "meta": {}}
cases = {"<think>\nlet me see ANSWER: 3\n</think>\n\nANSWER: 7": "7",                              # an ANSWER-looking line inside the thinking is ignored
         "hmm ANSWER: 3 </think>\nANSWER: 7": "7", "<think>\nlong long\n": None,                     # unclosed thinking block (cap hit): invalid
         "<think>\n\n</think>\n\nANSWER: 7": "7", "<think>reasoning</think>\nno answer line": None,   # thinking OFF template output / final answer missing
         "ANSWER: 7": "7", "<think>a</think>\n<think>b</think>\nANSWER: 7": "7"}
for txt, want in cases.items():
    assert parse_answer("gsm8k", txt, stp) == want, (txt, parse_answer("gsm8k", txt, stp))
assert parse_answer("gsm8k", "<think>x</think>\n7", stp) is None and parse_answer("gsm8k", "<think>x</think>\n7", stp, lenient=True) == "7"
print("thinking ok")

# ---------------- 6. CLI on the tiny model: new tasks, caps and the per-row thinking flag ----------------
CODE = ("import sys, json; sys.path.insert(0, '.'); import exp1; cp, pp = sys.argv[1], sys.argv[2]; "
        "exp1._DATASET_LOADERS['cruxeval'] = lambda: json.load(open(cp)); exp1._DATASET_LOADERS['popqa'] = lambda: json.load(open(pp)); "
        "sys.argv = ['exp1.py'] + sys.argv[3:]; exp1.main()")
with tempfile.TemporaryDirectory() as td:
    cp, pp = os.path.join(td, "c.json"), os.path.join(td, "p.json")
    json.dump(fake, open(cp, "w")); json.dump(pop, open(pp, "w"))
    ids = {}
    for task in ("cruxeval", "popqa"):
        for style, cap in (("default", 384), ("cot", 1024), ("direct", 96), ("direct_nothink", 96), ("direct_think", 2048)):
            extra = ["--max_tokens", "24"] if style == "direct_think" else []             # do not generate 2048 tokens on a CPU test model
            r = subprocess.run([sys.executable, "-c", CODE, cp, pp, "sample", "--model", "./tiny", "--task", task, "--out", td, "--backend", "hf",
                                "--n_steps", "3", "--k", "2", "--min_valid", "1", "--prompt_style", style, *extra], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-1500:]
            d = os.path.join(td, f"tiny__{task}" + ("" if style == "default" else f"__{style}"))
            c = json.load(open(os.path.join(d, "sample_config.json")))
            assert c["prompt_style"] == style and c["task"] == task and c["max_tokens_used"] == (24 if style == "direct_think" else cap), c
            rows = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"))]
            ids.setdefault(task, []).append([x["id"] for x in rows])
            if style in ("direct_think", "direct_nothink"):
                assert all(x.get("thinking") is (style == "direct_think") for x in rows)
            else:
                assert all("thinking" not in x for x in rows)
    for task, lst in ids.items():
        assert all(l == lst[0] for l in lst), task                                         # paired: identical item ids in every style
# --pool_steps: the 5 items sampled with --n_steps 5 --pool_steps 50 are exactly the first 5 of the 50-item list (nested, paired subsets)
with tempfile.TemporaryDirectory() as td:
    cp, pp = os.path.join(td, "c.json"), os.path.join(td, "p.json")
    json.dump(fake, open(cp, "w")); json.dump(pop, open(pp, "w"))
    r = subprocess.run([sys.executable, "-c", CODE, cp, pp, "sample", "--model", "./tiny", "--task", "popqa", "--out", td, "--backend", "hf",
                        "--n_steps", "5", "--k", "2", "--min_valid", "1", "--pool_steps", "50"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    got = [json.loads(l)["id"] for l in open(os.path.join(td, "tiny__popqa", "samples.jsonl"))]
    assert got == [s["id"] for s in build_steps("popqa", 50, 0)[:5]] and got != [s["id"] for s in build_steps("popqa", 5, 0)], got
print("pool_steps ok")
print("cli ok")
print("ALL TACL TESTS PASSED")
