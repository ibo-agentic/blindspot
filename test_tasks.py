import json, sys
import numpy as np
sys.path.insert(0, ".")
from exp1 import *

# 1. Hanoi procedure: legal, solves, follows MAKER rule, every n used
for n in (2, 4, 8, 10, 12, 14):
    sol = hanoi_solution(n)
    assert len(sol) == 2**n - 1
    for t, (prev, before, move, after) in enumerate(sol):
        disk, src, dst = move
        assert before[src][-1] == disk
        if prev is None or prev[0] != 1:
            assert disk == 1 and dst == (src + 1) % 3
        else:
            assert disk != 1
    print("hanoi ok", n, sol[-1][3])

# 2. Parser on MAKER-style answer (Appendix D short sample, adapted to our n)
sol = hanoi_solution(8)
prev, before, move, after = sol[37]
good = f"Let's analyze...\n```\nmove = {move}\nnext_state = {after}\n```"
key = hanoi_parse(good, 8)
assert key == json.dumps([move, after], separators=(",", ":")), key
assert hanoi_parse("move = [1, 0, 1]\nnext_state = [[8,7],[1],[6]]", 8) is None   # missing disks -> red flag
assert hanoi_parse("no answer here", 8) is None
assert hanoi_parse("move = [1,0,1] then move = " + str(move) + "\nnext_state = " + str(after), 8) == key  # last match wins
print("hanoi parse ok")

# 3. int parser
assert int_parse("work...\nANSWER: 1,234,567") == "1234567"
assert int_parse("ANSWER: -42\n") == "-42"
assert int_parse("answer: **17**") == "17"
assert int_parse("ANSWER: 5\nwait\nANSWER: 6") == "6"
assert int_parse("the result is 5") is None
assert int_parse("ANSWER: 12.5") is None            # decimals are NOT silently truncated to 12
assert int_parse("ANSWER: <integer>") is None       # echoed placeholder
assert int_parse("ANSWER: 1,23") is None            # malformed thousands grouping
assert int_parse("ANSWER: 5 + 3") is None
assert int_parse("ANSWER: 1e5") is None
assert int_parse("ANSWER: $5") is None
assert int_parse("ANSWER: 17.") == "17"
assert int_parse("ANSWER: 5" + chr(10) + "ANSWER: 6.5") is None  # last ANSWER line wins, and it is not clean
print("int parse ok")

# 4. builders + truth
for task in ("hanoi", "mult", "code"):
    st = build_steps(task, 300, 0)
    assert len(st) == 300 and len({s["id"] for s in st}) == 300, task
    print(task, len({s["group"] for s in st}), "groups;", st[0]["id"])
for s in build_steps("mult", 60, 1):
    m = s["meta"]; A, B, k, d = m["A"], m["B"], m["k"], m["d"]
    assert int(s["truth"]) == A * (B % 10**(k+1)) and d == (B // 10**k) % 10
for s in build_steps("code", 200, 2):
    env = s["meta"]["env"]; tgt, expr = s["meta"]["line"].split(" = ", 1)
    exec_env = dict(env); exec(s["meta"]["line"], {"__builtins__": {"max": max, "min": min, "abs": abs}}, exec_env)
    assert str(exec_env[tgt]) == s["truth"]
print("truth ok")
print(build_steps("code", 3, 5)[0]["user"])
print("----"); print(build_steps("mult", 3, 5)[0]["user"])

# 5. labels
T = "x"
assert label_step([T]*16, T, 8)["category"] == "unan_correct"
assert label_step(["y"]*16, T, 8)["category"] == "unan_wrong"
l = label_step(["y"]*10 + [T]*4 + [None]*2, T, 8); assert l["category"] == "mixed" and not l["majority_correct"] and l["n_valid"] == 14
assert label_step([None]*10 + [T]*6, T, 8)["category"] == "low_valid"
assert label_step(["y"]*8 + [T]*8, T, 8)["tie"]
assert label_step(["y"]*12 + [None]*4, T, 8)["category"] == "unan_wrong"
print("labels ok")

# 6. hanoi groups: blocks of 1024 per disk count, plus the coarse disk-count group
hs = build_steps("hanoi", 400, 0)
for s in hs:
    n, tt = s["meta"]["n"], s["meta"]["t"]
    assert s["group"] == f"hanoi_n{n}_b{tt // 1024}" and s["group_n"] == f"hanoi_n{n}"
assert len({s["group_n"] for s in hs}) == 4
print("hanoi groups ok", len({s["group"] for s in hs}), "fine groups")

# 7. tpr_at_fpr: random tie-breaking, continuous scores, perfect scores
y = np.array([0] * 200 + [1] * 100)
assert abs(tpr_at_fpr(y, np.zeros(300)) - 0.10) < 0.06, tpr_at_fpr(y, np.zeros(300))   # constant score ~ chance, NOT 0
assert tpr_at_fpr(y, y.astype(float)) == 1.0
rs = np.random.default_rng(0).normal(size=300)
assert abs(tpr_at_fpr(y, rs) - 0.10) < 0.12
assert np.isnan(tpr_at_fpr(np.zeros(5), np.arange(5.0)))
print("tpr ties ok", tpr_at_fpr(y, np.zeros(300)))

# 8. grouped folds: disjoint groups, full coverage, seeds give different shuffles
g = np.array([f"g{i // 4}" for i in range(80)])
f0, f1 = group_folds(g, 5, 0), group_folds(g, 5, 1)
for tr, te in f0:
    assert not set(g[tr]) & set(g[te])
assert sorted(np.concatenate([te for _, te in f0]).tolist()) == list(range(80))
assert any(set(a[1]) != set(b[1]) for a, b in zip(f0, f1))
print("group folds ok")

# 9. log-prob feature never fills missing with 0
rows = [{"label": {"majority": "a"}, "samples": [{"key": "a", "mean_logprob": -0.5}, {"key": "b", "mean_logprob": None}]},
        {"label": {"majority": "a"}, "samples": [{"key": "a", "mean_logprob": None}]}]
v, miss = logprob_feature(rows)
assert miss == 1 and v[0] == 0.5 and np.isnan(v[1])
print("logprob feature ok")

# 10. combined output-only baseline: 2 features, sign learned on training folds (works for either sign)
import exp1
rng = np.random.default_rng(0)
n = 400
grp = np.array([f"g{i // 4}" for i in range(n)])
yy = rng.integers(0, 2, n)
for sign in (+1, -1):
    length = 50 + sign * 8 * yy + rng.normal(0, 8, n)          # informative in either direction
    lpf = rng.normal(0, 1, n)                                    # pure noise feature
    X = np.column_stack([length, lpf])
    sc = oof_scores(X, yy, grp, exp1._scalar_probe())
    a = auroc(yy, sc)
    assert a > 0.75, (sign, a)                                   # sign learned, never needs max(AUC, 1-AUC)
print("combined baseline learns sign ok")

# 11. paired bootstrap: informative score beats a constant one; identical scores give a CI around 0
s_good = yy + rng.normal(0, 0.8, n)
lo, hi = exp1.group_bootstrap_diff(yy, s_good, np.zeros(n), grp, auroc, n_boot=300)
assert lo > 0.1, (lo, hi)
lo0, hi0 = exp1.group_bootstrap_diff(yy, s_good, s_good, grp, auroc, n_boot=100)
assert lo0 == 0 == hi0
print("paired bootstrap ok", round(lo, 3), round(hi, 3))

# 12. placebo device plan: small -> one GPU, 7B -> split over 2 GPUs, refuse on 1 GPU / CPU
P = exp1._placebo_plan
assert P(3.0, 1) == "single" and P(0.5, 2) == "single" and P(None, 0) == "cpu" and P(0.5, 0) == "cpu"
assert P(7.0, 2) == "split" and P(7.0, 4) == "split"
for n_gpu in (0, 1):
    try:
        P(7.0, n_gpu); raise AssertionError("7B placebo should be refused with <2 GPUs")
    except SystemExit:
        pass
print("placebo plan ok")

# ===================== new tasks: strings / lists =====================
import copy, os
from unittest import mock

# 13. truth = real execution; each step's prior state is the TRUE state after the previous step
for task, order in (("strings", exp1._STR_ORDER), ("lists", exp1._LIST_ORDER)):
    st = build_steps(task, 400, 1)
    assert len(st) == 400 and len({s["id"] for s in st}) == 400
    for s in st:
        env, line, tgt = s["meta"]["env"], s["meta"]["line"], s["meta"]["target"]
        e2 = copy.deepcopy(env); exec(line, {"__builtins__": exp1._PY_BUILTINS}, e2)           # independent re-execution
        assert exp1.py_canon(e2[tgt]) == s["truth"], (task, line)
        for v in order:                                                                         # prompt shows the prior state
            assert f"{v} = {env[v]!r}" in s["user"]
        assert f"`{tgt}`" in s["user"] and line in s["user"] and "ANSWER: <python literal>" in s["user"]
    full = build_steps(task, 8 * 40, 2)                                                         # whole problems -> chain check
    bygrp = {}
    for s in full:
        bygrp.setdefault(s["group"], {})[int(s["id"].rsplit("_l", 1)[1])] = s
    n_chain = 0
    for g, steps in bygrp.items():
        for li in range(7):
            if li in steps and li + 1 in steps:
                assert steps[li + 1]["meta"]["env"] == exp1.run_statement(steps[li]["meta"]["line"], steps[li]["meta"]["env"])
                n_chain += 1
    assert n_chain > 50
    lines = " ".join(s["meta"]["line"] for s in st)
    if task == "strings":
        for frag in (".find(", ".rfind(", ".replace(", ".split(", ".join(", ".upper()", ".lower()", ".count(", "[::-", "[-"):
            assert frag in lines, frag
        assert {type(eval(s["truth"])).__name__ for s in st} >= {"str", "int", "list"}
    else:
        for frag in (".append(", ".insert(", ".pop(", "sorted(", "key=lambda", ".update(", ".get(", "[::", ".sort(", ".extend("):
            assert frag in lines, frag
        assert {type(eval(s["truth"])).__name__ for s in st} >= {"list", "int", "dict"}
    print(task, "builder ok: truth by execution, chained true state,", len({s['group'] for s in st}), "groups")
a = build_steps("strings", 50, 7); b = build_steps("strings", 50, 7)
assert [s["id"] for s in a] == [s["id"] for s in b] and [s["truth"] for s in a] == [s["truth"] for s in b]   # deterministic

# 14. strict, exact literal parsing
lp, canon = exp1.literal_parse, exp1.py_canon
assert lp("ANSWER: 'abc'") == "'abc'" == lp('ANSWER: "abc"')                    # quote style does not matter
assert lp("ANSWER: [1, 2]") != lp("ANSWER: (1, 2)")                              # list vs tuple differ
assert lp("ANSWER: 1.0") != lp("ANSWER: 1") and lp("ANSWER: True") != lp("ANSWER: 1")   # exact types
assert lp("ANSWER: {'b': 2, 'a': 1}") == lp("ANSWER: {'a': 1, 'b': 2}")        # dict order does not matter
assert lp("ANSWER: 5") == "5" and lp("ANSWER: -3") == "-3" and lp("ANSWER: []") == "[]" and lp("ANSWER: None") == "None"
assert lp("ANSWER: `'abc'`") == "'abc'" and lp("ANSWER: **5**") == "5"
assert lp("ANSWER: 1\nANSWER: 2") == "2"                                         # last wins
for bad in ("ANSWER: abc", "ANSWER: 'a' + 'b'", "ANSWER: <python literal>", "ANSWER: 'abc'.", "ANSWER: len('abc')",
            "ANSWER: [1, 2", "the answer is 5", "ANSWER:", "ANSWER: __import__('os')"):
    assert lp(bad) is None, bad
assert parse_answer("strings", "ANSWER: 'x'", {}) == "'x'" and parse_answer("lists", "ANSWER: [1]", {}) == "[1]"
assert parse_answer("code", "ANSWER: 7", {}) == "7"                              # old tasks unchanged
l = label_step(["1.0"] * 16, "1", 12); assert l["category"] == "unan_wrong"       # exact compare: 1.0 != 1
print("literal parse ok")

# 15. chat template: date pinned (Llama-3.2 inserts today's date), works with system+user prompts
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained("tiny")
base = tk.chat_template
p = chat_prompt(tk, "SYS", "USR"); assert "SYS" in p and "USR" in p and p.endswith("<|im_start|>assistant\n")     # Qwen-like still fine
tk.chat_template = ("<|begin_of_text|>{{ 'Today Date: ' + (date_string if date_string is defined else strftime_now('%d %b %Y')) }}\n"
                    "{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}\n{% endfor %}")
p = chat_prompt(tk, "SYS", "USR"); assert "Today Date: 26 Jul 2024" in p, p
assert tk.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False).find("26 Jul 2024") == -1  # unpinned would differ
tk.chat_template = base
print("chat template date pin ok")
try:   # optional online check on public mirrors of the (gated) Llama tokenizers; skipped when offline
    for repo in ("unsloth/Llama-3.2-3B-Instruct", "unsloth/Llama-3.1-8B-Instruct"):
        lt = AutoTokenizer.from_pretrained(repo)
        p = chat_prompt(lt, "SYS PROMPT", "USER PROMPT")
        assert "Today Date: 26 Jul 2024" in p and p.startswith("<|begin_of_text|>") and p.endswith("assistant<|end_header_id|>\n\n"), p
        assert lt(p, add_special_tokens=False)["input_ids"].count(lt.bos_token_id) == 1        # exactly one BOS
    print("llama template (public mirrors) ok")
except Exception as e:
    print("llama template online check SKIPPED:", type(e).__name__)

# 16. gated models: clear failure without a token; ungated models and local paths never touch the network
import huggingface_hub
with mock.patch.dict(os.environ, {}, clear=False):
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    with mock.patch.object(huggingface_hub, "get_token", return_value=None):
        try:
            exp1.check_gated_access("meta-llama/Llama-3.1-8B-Instruct"); raise AssertionError("should fail without token")
        except SystemExit as e:
            msg = str(e); assert "HF_TOKEN" in msg and "Kaggle" in msg and "Secrets" in msg, msg
        exp1.check_gated_access("Qwen/Qwen2.5-7B-Instruct"); exp1.check_gated_access("./tiny")        # no error
    with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
         mock.patch.object(huggingface_hub, "hf_hub_download", side_effect=RuntimeError("401")):
        try:
            exp1.check_gated_access("meta-llama/Llama-3.2-3B-Instruct"); raise AssertionError("should fail on no access")
        except SystemExit as e:
            assert "cannot access" in str(e) and "hf_dummy" not in str(e)                                # token never printed
print("gated access check ok")

# 17. model metadata
assert exp1.model_size("meta-llama/Llama-3.1-8B-Instruct") == 8.0 and exp1.model_size("meta-llama/Llama-3.2-3B-Instruct") == 3.2
assert exp1.model_size("x/Foo-1.5B-Instruct") == 1.5 and exp1.model_size("./tiny") is None
assert exp1.model_family("meta-llama/Llama-3.1-8B-Instruct") == "Llama" and exp1.model_family("Qwen/Qwen2.5-7B-Instruct") == "Qwen"
assert exp1._placebo_plan(3.2, 1) == "single" and exp1._placebo_plan(8.0, 2) == "split"
print("model metadata ok")

# ===================== prompt styles, run naming, memory-safe hidden states =====================
import tempfile, json as _json, subprocess as _sp, sys as _sys
# 18. prompt variants: only the instruction sentences change; original prompt stays untouched
for task in ("mult", "code", "strings", "lists"):
    base = build_steps(task, 30, 3)
    assert [exp1.apply_prompt_style(task, s, "default") for s in base] == base            # default = identical objects/values
    for style in ("cot", "direct"):
        var = [exp1.apply_prompt_style(task, s, style) for s in base]
        for b, v in zip(base, var):
            assert v["truth"] == b["truth"] and v["id"] == b["id"] and v["group"] == b["group"] and v["system"] == b["system"]
            assert v["prompt_style"] == style and v["user"] != b["user"]
            assert "You may show brief work." not in v["user"]
            assert "ANSWER: <" in v["user"]                                                 # answer format kept
            tail = b["user"].split("You may show brief work.")[0]
            assert v["user"].startswith(tail)                                               # task text + variable values untouched
            if style == "cot":
                assert "step by step" in v["user"] and "End your response with a final line in this EXACT format" in v["user"]
            else:
                assert "Do NOT explain" in v["user"] and "exactly ONE line" in v["user"] and "End your response" not in v["user"]
for bad in (("hanoi", "cot"), ("code", "nonsense")):
    try:
        exp1.apply_prompt_style(bad[0], build_steps(bad[0], 5, 0)[0] if bad[0] != "code" else build_steps("code", 5, 0)[0], bad[1]); raise AssertionError(bad)
    except ValueError:
        pass
assert (exp1.STYLE_MAX_TOKENS["cot"], exp1.STYLE_MAX_TOKENS["direct"]) == (1024, 96)
print("prompt styles ok")

# 19. run folder naming: default keeps the old name; variants get a suffix
with tempfile.TemporaryDirectory() as td:
    q = "Qwen/Qwen2.5-7B-Instruct"
    assert exp1.run_dir(td, q, "code").endswith("Qwen2.5-7B-Instruct__code")
    assert exp1.run_dir(td, q, "code", "cot").endswith("Qwen2.5-7B-Instruct__code__cot")
    assert exp1.run_dir(td, q, "lists", "direct").endswith("Qwen2.5-7B-Instruct__lists__direct")
print("run naming ok")

# 20. hidden states are read ONE LAYER at a time from a float16 memmap
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    arr = np.random.default_rng(0).normal(size=(50, 5, 8)).astype(np.float16)
    np.save(os.path.join(td, "post.npy"), arr)
    ids = [f"id{i}" for i in range(50)]
    _json.dump({"ids": ids, "sig": "S", "shape": [50, 5, 8]}, open(os.path.join(td, "post_ids.json"), "w"))
    H = exp1.load_H(td, "", "post", ids, "S")
    assert isinstance(H, exp1.HStates) and isinstance(H.arr, np.memmap) and H.arr.dtype == np.float16
    assert H.shape == (50, 5, 8)
    l2 = H.layer(2); assert l2.dtype == np.float32 and l2.shape == (50, 8) and np.array_equal(l2, arr[:, 2, :].astype(np.float32))
    mask = np.arange(50) % 3 == 0
    sub = H.subset(mask); assert sub.shape == (17, 5, 8) and np.array_equal(sub.layer(4), arr[mask, 4, :].astype(np.float32))
    tr = np.array([1, 4, 5, 9]); assert np.array_equal(sub.layer(1, tr), arr[mask][tr, 1, :].astype(np.float32))
    assert np.array_equal(sub.subset(np.arange(17) < 5).layer(0), arr[mask][:5, 0, :].astype(np.float32))   # nested subsets
    try:
        exp1.load_H(td, "", "post", ids, "WRONG"); raise AssertionError("stale signature accepted")
    except RuntimeError:
        pass
    del H, sub, l2                                                          # release the memmap (Windows locks open files)
    import gc; gc.collect()
    bad = arr.copy(); bad[7, 3, 2] = np.inf; np.save(os.path.join(td, "post.npy"), bad)
    try:
        exp1.load_H(td, "", "post", ids, "S"); raise AssertionError("non-finite accepted")
    except RuntimeError as e:
        assert "non-finite" in str(e)
print("memory-safe hidden states ok")

# 21. CLI plumbing on the tiny model: prompt_style -> folder name, sample_config, token cap, prompt text
with tempfile.TemporaryDirectory() as td:
    for style, cap in (("direct", 96), ("cot", 1024)):
        r = _sp.run([_sys.executable, "exp1.py", "sample", "--model", "./tiny", "--task", "code", "--out", td, "--backend", "hf",
                     "--n_steps", "3", "--k", "2", "--min_valid", "1", "--prompt_style", style], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        d = os.path.join(td, f"tiny__code__{style}")
        c = _json.load(open(os.path.join(d, "sample_config.json")))
        assert c["prompt_style"] == style and c["max_tokens_used"] == cap, c
        rows = [_json.loads(l) for l in open(os.path.join(d, "samples.jsonl"))]
        assert all(("Do NOT explain" in x["user"]) == (style == "direct") and ("step by step" in x["user"]) == (style == "cot") for x in rows)
    r = _sp.run([_sys.executable, "exp1.py", "sample", "--model", "./tiny", "--task", "code", "--out", td, "--backend", "hf",
                 "--n_steps", "3", "--k", "2", "--min_valid", "1"], capture_output=True, text=True)
    assert r.returncode == 0 and os.path.isdir(os.path.join(td, "tiny__code"))                   # default: original folder name
    c = _json.load(open(os.path.join(td, "tiny__code", "sample_config.json")))
    assert c["prompt_style"] == "default" and c["max_tokens_used"] == 384
print("cli prompt_style plumbing ok")
