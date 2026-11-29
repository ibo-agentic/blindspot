"""Tests for the knowledge-vs-execution tasks: answer graders (alias normalization, numeric parsing) on tricky examples,
the seeded paired builders, the prompt styles, `compare` on them, and (if online) the real datasets."""
import json, os, shutil, subprocess, sys, tempfile
sys.path.insert(0, ".")
import exp1
from exp1 import normalize_answer as N, trivia_parse, gsm8k_parse, label_step, build_steps, apply_prompt_style

# ---------------- 1. trivia: alias normalization ----------------
same = [("The Beatles", "beatles"), ("the beatles.", "Beatles"), ("U.S.A.", "USA"), ("Zürich", "zurich"), ("Beyoncé", "beyonce"),
        ("Jean-Paul Sartre", "jean paul sartre"), ("Jean Paul  Sartre ", "Jean-Paul Sartre"), ("Marks & Spencer", "marks and spencer"),
        ("King’s Cross", "kings cross"), ("King's Cross", "KINGS CROSS"), ("  PARIS!  ", "paris"), ("A Tale of Two Cities", "tale of two cities"),
        ("Coca-Cola", "coca cola"), ("Apollo 11", "apollo 11"), ("“Paris”", "paris"), ("St. Louis", "st louis")]
for a, b in same:
    assert N(a) == N(b), (a, N(a), b, N(b))
diff = [("Paris, Texas", "paris"), ("Apollo 11", "apollo 13"), ("Theatre", "tre"), ("Anthem", "nthem"), ("Saint Louis", "St. Louis"), ("1066", "1067")]
for a, b in diff:
    assert N(a) != N(b), (a, b)
assert N("The") == "" and N(" . ") == "" and N("an") == ""
assert N("Theatre") == "theatre" and N("anthem") == "anthem"          # articles only as whole words
step = {"truth": "beatles", "meta": {"aliases_norm": sorted({N(x) for x in ["The Beatles", "Beatles", "Fab Four", "The Fab 4"]})}}
for good in ["ANSWER: The Beatles", "ANSWER: beatles", "ANSWER: **Fab Four**", "ANSWER: `the fab 4`", 'ANSWER: "The Beatles."',
             "Thinking...\nANSWER: Wings\nANSWER: the beatles", "answer: THE BEATLES"]:
    assert trivia_parse(good, step) == "beatles", good                    # every alias spelling collapses to the canonical key
assert trivia_parse("ANSWER: The Rolling Stones", step) == "rolling stones"          # wrong answers keep their normalized text
assert trivia_parse("ANSWER: Beatles (band)", step) == "beatles band"                # EM: extra words -> NOT a match
assert trivia_parse("The answer is the Beatles", step) is None                        # no ANSWER line -> invalid
assert trivia_parse("ANSWER:", step) is None and trivia_parse("ANSWER: The", step) is None and trivia_parse("ANSWER: " + "x" * 300, step) is None
# unanimity is measured on the canonical key: 16 spellings of the right answer = unanimous-correct
spell = ["The Beatles", "beatles", "Beatles.", "Fab Four", "the fab 4"] * 3 + ["BEATLES"]
keys = [trivia_parse(f"ANSWER: {x}", step) for x in spell]
lab = label_step(keys, step["truth"], 12)
assert lab["category"] == "unan_correct" and lab["majority_correct"], lab
wrong = [trivia_parse(f"ANSWER: {x}", step) for x in ["The Rolling Stones", "rolling stones", "Rolling Stones."] * 5 + ["ROLLING STONES"]]
assert label_step(wrong, step["truth"], 12)["category"] == "unan_wrong"

# ---- alias rule v2: parentheticals, vessel prefixes / honorifics, dataset normalized_aliases ----
S2 = exp1.trivia_alias_set
assert exp1.ALIAS_RULE == "v2"
assert {"apple", "apple computers"} <= set(S2("Apple (computers)", [], []))                    # parenthetical qualifier removed AND kept
assert "endurance" in S2("HMS Endurance", [], []) and "hms endurance" in S2("HMS Endurance", [], [])
assert "enterprise" in S2("The USS Enterprise", [], []) and "isaac newton" in S2("Sir Isaac Newton", ["Newton"], [])
assert "mercury" in S2("Mercury [planet]", [], []) and "bean" in S2("Mr. Bean", [], [])
assert "no" not in S2("Dr. No", [], [])                                                          # fewer than 4 characters would remain
assert S2("HMS", [], []) == ["hms"] and S2("Mist", [], []) == ["mist"] and S2("Missile Command", [], []) == ["missile command"]   # whole-word prefixes only
assert "bar baz" in S2("Foo", [], ["Bar Baz"]) and S2("The", [], []) == []                      # dataset normalized aliases are normalized and added
assert "sylviidae" not in S2("WARBLER", [], [])                                                  # the rule does NOT add synonyms
step2 = {"truth": N("Apple (computers)"), "meta": {"aliases_norm": S2("Apple (computers)", ["Apple Inc."], [])}}
for good in ["ANSWER: Apple", "ANSWER: apple.", "ANSWER: Apple (computers)", "ANSWER: Apple Inc"]:
    assert trivia_parse(good, step2) == step2["truth"], good
assert trivia_parse("ANSWER: Microsoft", step2) == "microsoft"
step3 = {"truth": N("HMS Endurance"), "meta": {"aliases_norm": S2("HMS Endurance", [], [])}}
assert trivia_parse("ANSWER: Endurance", step3) == step3["truth"] and trivia_parse("ANSWER: The Endurance", step3) == step3["truth"]
assert trivia_parse("ANSWER: Discovery", step3) == "discovery"
print("alias rule v2 ok")

# ---- lenient parsing (official sensitivity option) ----
LT = exp1.lenient_text
NL = chr(10)
assert LT("Sri Lanka") == "ANSWER: Sri Lanka" and LT("  Sri Lanka." + NL) == "ANSWER: Sri Lanka."
assert LT("Australia II" + NL + "ANSWER:") == "ANSWER: Australia II" and LT("Australia II" + NL + "ANSWER:  " + NL) == "ANSWER: Australia II"
unchanged = ["thinking" + NL + "more" + NL + "ANSWER: 5", "two" + NL + "lines", "ANSWER:", "", "   ", "Paris" + NL + "ANSWER: Lyon"]
for u in unchanged:
    assert LT(u) == u, repr(u)
assert exp1.parse_answer("gsm8k", "6", {}) is None and exp1.parse_answer("gsm8k", "6", {}, lenient=True) == "6"
assert exp1.parse_answer("gsm8k", "$1,250.00" + NL + "ANSWER:", {}, lenient=True) == "1250"
assert exp1.parse_answer("code", "42", {}) is None and exp1.parse_answer("code", "42", {}, lenient=True) == "42"
assert exp1.parse_answer("strings", "['a', 'b']", {}, lenient=True) == "['a', 'b']" and exp1.parse_answer("strings", "['a', 'b']", {}) is None
assert exp1.parse_answer("trivia", "Sri Lanka", {"truth": "sri lanka", "meta": {"aliases_norm": ["sri lanka"]}}, lenient=True) == "sri lanka"
assert exp1.parse_answer("hanoi", "garbage", {"meta": {"n": 8}}, lenient=True) is None            # hanoi has its own strict format
assert exp1.parse_answer("gsm8k", "ANSWER: 7", {}, lenient=True) == exp1.parse_answer("gsm8k", "ANSWER: 7", {}) == "7"   # lenient never changes a valid answer
print("lenient parsing ok")
print("trivia grader ok")

# ---------------- 2. gsm8k: numeric parsing ----------------
P = gsm8k_parse
ok = {"ANSWER: 18": "18", "ANSWER: $1,250.00": "1250", "ANSWER: 1,250": "1250", "ANSWER: 12 apples": "12", "ANSWER: **18**": "18",
      "ANSWER: -5": "-5", "ANSWER: −5": "-5", "ANSWER: $-5": "-5", "ANSWER: -$5": "-5", "ANSWER: 25%": "25", "ANSWER: 5.0": "5",
      "ANSWER: 5.50": "5.5", "ANSWER: .5": "0.5", "ANSWER: 3/4": "0.75", "ANSWER: 6/3": "2", "ANSWER: 1,000,000": "1000000",
      "ANSWER: 7.": "7", "reasoning 12 + 3\nANSWER: 15": "15", "ANSWER: 10\nANSWER: 12": "12", "answer: 42 dollars": "42", "ANSWER: `7`": "7"}
for t, v in ok.items():
    assert P(t) == v, (t, P(t), v)
for bad in ["ANSWER: 2 + 3", "ANSWER: 5 or 6", "ANSWER: 5-6", "ANSWER: 10 - 3", "ANSWER: 1,5", "ANSWER: 12,34,567", "ANSWER: 3 1/2", "ANSWER: five",
            "ANSWER: none", "ANSWER:", "no answer line 12", "ANSWER: 1/0", "ANSWER: 3.14.15", "ANSWER: 5 * 3", "ANSWER: " + "9" * 200]:
    assert P(bad) is None, (bad, P(bad))
assert P("ANSWER: 18") == P("ANSWER: 18.00") == P("ANSWER: $18") == P("ANSWER: 18 eggs")             # all spellings of 18 give the SAME key
assert exp1._num_canon("1,234") == "1234" and exp1._num_canon("0.10") == "0.1"
print("gsm8k grader ok")

# ---------------- 3. builders (in-memory datasets): seeded, paired across styles ----------------
fake_trivia = [{"qid": f"q{i}", "question": f"Question number {i}?", "value": f"Answer {i}", "aliases": [f"Answer {i}", f"The Answer {i}", f"A{i}"]}
               for i in range(300)] + [{"qid": "bad", "question": "x", "value": "The", "aliases": []}]     + [dict(fake_trivia_row) for fake_trivia_row in [{"qid": f"q{i}", "question": f"Question number {i}?", "value": f"Answer {i}", "aliases": [f"Answer {i}"]} for i in range(0, 300, 3)]]   # duplicate question ids (as in the real rc.nocontext)
fake_gsm = [{"idx": i, "question": f"Tom has {i} apples and buys 3 more. How many?", "answer": f"Tom has {i}+3.\n#### {i + 3:,}"} for i in range(500)] \
    + [{"idx": 900, "question": "no gold", "answer": "no hash marks"}]
exp1._DATASET_LOADERS["trivia"] = lambda: fake_trivia
exp1._DATASET_LOADERS["gsm8k"] = lambda: fake_gsm
for task in ("trivia", "gsm8k"):
    a, b, c = build_steps(task, 100, 0), build_steps(task, 100, 0), build_steps(task, 100, 1)
    assert [s["id"] for s in a] == [s["id"] for s in b] and [s["id"] for s in a] != [s["id"] for s in c]
    assert len({s["id"] for s in a}) == 100 and all(s["group"] == s["id"] for s in a)     # no duplicate items even if the loader returns duplicates
    assert "bad" not in " ".join(s["id"] for s in a) and "gsm8k_test900" not in " ".join(s["id"] for s in a)
    for style in ("cot", "direct"):                                   # same items, same order, only the instruction differs
        v = [apply_prompt_style(task, s, style) for s in a]
        assert [s["id"] for s in v] == [s["id"] for s in a] and [s["truth"] for s in v] == [s["truth"] for s in a]
        assert all(("step by step" in s["user"]) == (style == "cot") and ("Do NOT explain" in s["user"]) == (style == "direct") for s in v)
        assert all(("EXACT format" in s["user"]) == (style != "direct") for s in v)                  # direct: 'exactly ONE line' instead
    assert all("directly" in s["user"] and "step by step" not in s["user"] for s in a)                 # default asks for the answer directly
    d = [apply_prompt_style(task, s, "direct") for s in a]
    assert all("exactly ONE line" in s["user"] for s in d)
    # the task text is identical across styles
    q = a[0]["user"].split("\n\n")[0]
    assert all(apply_prompt_style(task, a[0], st)["user"].startswith(q) for st in ("cot", "direct"))
try:
    build_steps("gsm8k", 5000, 0)
    raise SystemExit("asking for more items than exist must fail")
except ValueError:
    pass
t0 = build_steps("trivia", 5, 0)[0]
assert t0["truth"] == N(t0["meta"]["value"]) and t0["truth"] in t0["meta"]["aliases_norm"]
g0 = build_steps("gsm8k", 5, 0)[0]
i = g0["meta"]["idx"]
assert g0["truth"] == str(i + 3) and exp1.parse_answer("gsm8k", f"so\nANSWER: {i + 3:,}", g0) == g0["truth"]
assert exp1.parse_answer("trivia", f"ANSWER: the answer {t0['meta']['qid'][1:]}", t0) == t0["truth"]
assert (exp1.STYLE_MAX_TOKENS["cot"], exp1.STYLE_MAX_TOKENS["direct"]) == (1024, 96) and exp1.MAX_TOKENS["trivia"] == 384 and exp1.MAX_TOKENS["gsm8k"] == 384
print("builders and styles ok")

# ---------------- 4. CLI on the tiny model (in-memory datasets injected): same item ids under every style ----------------
CODE = ("import sys, json; sys.path.insert(0, '.'); import exp1; tp, gp = sys.argv[1], sys.argv[2]; "
        "exp1._DATASET_LOADERS['trivia'] = lambda: json.load(open(tp)); "
        "exp1._DATASET_LOADERS['gsm8k'] = lambda: json.load(open(gp)); sys.argv = ['exp1.py'] + sys.argv[3:]; exp1.main()")
with tempfile.TemporaryDirectory() as td:
    tp, gp = os.path.join(td, "t.json"), os.path.join(td, "g.json")
    json.dump(fake_trivia, open(tp, "w")); json.dump(fake_gsm, open(gp, "w"))
    ids = {}
    for task in ("trivia", "gsm8k"):
        for style, cap in (("default", 384), ("cot", 1024), ("direct", 96)):
            r = subprocess.run([sys.executable, "-c", CODE, tp, gp, "sample", "--model", "./tiny", "--task", task, "--out", td, "--backend", "hf",
                                "--n_steps", "3", "--k", "2", "--min_valid", "1", "--prompt_style", style], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-1500:]
            d = os.path.join(td, f"tiny__{task}" + ("" if style == "default" else f"__{style}"))
            c = json.load(open(os.path.join(d, "sample_config.json")))
            assert c["prompt_style"] == style and c["max_tokens_used"] == cap and c["task"] == task, c
            rows = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"))]
            ids.setdefault(task, []).append([x["id"] for x in rows])
    for task, lst in ids.items():
        assert lst[0] == lst[1] == lst[2], (task, lst)                       # paired: identical item ids in all three styles
print("cli on tiny model ok (paired item ids)")

# ---------------- 5. compare on a knowledge-style example: strict vs lenient, regraded from the stored texts ----------------
import csv
root = "runs_know"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
TW = {"trivia": ("The Beatles", "Rolling Stones"), "gsm8k": ("7", "9")}


def write_run(name, style, kinds, model="Qwen/Qwen2.5-7B-Instruct", task="trivia", ntok=10, secs=100.0, cap=384, bare=()):
    """kinds: uc / uw / mx (9 wrong : 7 right) / mc (9 right : 7 wrong). Steps whose index is in `bare` are written WITHOUT the ANSWER: prefix."""
    d = os.path.join(root, name)
    os.makedirs(d)
    T, W = TW[task]
    truth = N(T) if task == "trivia" else T
    meta = {"aliases_norm": [N(T)], "qid": None, "alias_rule": "v2"} if task == "trivia" else {}
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for i, kd in enumerate(kinds):
            say = {"uc": [T] * 16, "uw": [W] * 16, "mx": [W] * 9 + [T] * 7, "mc": [T] * 9 + [W] * 7}[kd]
            smp = [{"text": (v if i in bare else f"ANSWER: {v}"), "n_tokens": ntok, "finish": "stop", "mean_logprob": -0.1, "key": "x"} for v in say]
            f.write(json.dumps({"id": f"i{i}", "group": f"i{i}", "truth": truth, "meta": meta, "samples": smp, "label": {}}) + chr(10))
    json.dump({"model": model, "task": task, "prompt_style": style, "k": 16, "sampling_seconds": secs, "max_tokens_used": cap},
              open(os.path.join(d, "sample_config.json"), "w"))


# trivia (knowledge errors): 10 default-unanimous-wrong; cot rescues only 1, 2 become mixed-wrong, 7 stay unanimous-wrong.
# The default run writes 5 of its unanimous-correct steps (10..14) as BARE answers: strict drops them, lenient keeps them.
base = ["uw"] * 10 + ["uc"] * 40 + ["mx"] * 10
cot = ["uc"] + ["mx"] * 2 + ["uw"] * 7 + ["uc"] * 40 + ["mx"] * 10
# gsm8k (execution errors): 10 default-unanimous-wrong; cot fixes all of them
gbase = ["uw"] * 10 + ["uc"] * 20 + ["mx"] * 10 + ["uc"] * 20
gcot = ["uc"] * 6 + ["mc"] * 4 + ["uc"] * 20 + ["mx"] * 10 + ["uc"] * 20
write_run("Qwen2.5-7B-Instruct__trivia", "default", base, bare=range(10, 15))
write_run("Qwen2.5-7B-Instruct__trivia__cot", "cot", cot, ntok=150, secs=600.0, cap=1024)
write_run("Qwen2.5-7B-Instruct__gsm8k", "default", gbase, task="gsm8k")
write_run("Qwen2.5-7B-Instruct__gsm8k__cot", "cot", gcot, task="gsm8k", ntok=280, secs=900.0, cap=1024)
r = subprocess.run([sys.executable, "exp1.py", "compare", "--roots", root, "--out", root], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
out = r.stdout
rowsc = list(csv.DictReader(open(os.path.join(root, "style_comparison.csv"))))
assert {(x["task"], x["style"], x["labelling"]) for x in rowsc} == {(t, s, m) for t in ("trivia", "gsm8k") for s in ("default", "cot") for m in ("strict", "lenient")}
byc = {(x["task"], x["style"], x["labelling"]): x for x in rowsc}
assert abs(float(byc[("trivia", "default", "strict")]["low_valid_pct"]) - 100 * 5 / 60) < 1e-6        # bare answers dropped by strict ...
assert float(byc[("trivia", "default", "lenient")]["low_valid_pct"]) == 0.0                           # ... kept by lenient
assert int(byc[("trivia", "default", "strict")]["unan_wrong"]) == int(byc[("trivia", "default", "lenient")]["unan_wrong"]) == 10
assert int(byc[("trivia", "cot", "strict")]["unan_wrong"]) == 7 and int(byc[("gsm8k", "cot", "strict")]["unan_wrong"]) == 0
lines = [ln for ln in out.splitlines() if "default->cot" in ln]
assert len(lines) == 4, out[-2000:]                                   # trivia + gsm8k, strict + lenient
tr = [ln for ln in lines if " trivia " in ln][0].split("|")
gs = [ln for ln in lines if " gsm8k " in ln][0].split("|")
assert tr[1].split() == ["7", "2", "1", "0"], tr[1]                  # STILL unanimous-wrong 7, mixed 2, unanimous-correct 1, low_valid 0
assert tr[2].split()[0] == "1/10", tr[2]                              # vote now correct for only 1 of the 10 (the knowledge errors stay)
assert gs[1].split() == ["0", "4", "6", "0"] and gs[2].split()[0] == "10/10", gs                  # gsm8k: none stay; all 10 end up voting correctly
print("compare on knowledge tasks ok (strict + lenient)")
shutil.rmtree(root, ignore_errors=True)

# ---------------- 6. real datasets (skipped when offline): schema, sizes, gold answers grade as correct ----------------
try:
    import datasets  # noqa: F401
    exp1._DATASET_LOADERS["gsm8k"] = exp1._load_gsm8k_items
    exp1._DATASET_LOADERS["trivia"] = exp1._load_trivia_items
    gs = build_steps("gsm8k", 400, 0)
    tv = build_steps("trivia", 400, 0)
except Exception as e:                       # offline / no datasets library
    print("real-dataset check SKIPPED:", type(e).__name__, str(e)[:80])
else:
    assert len(gs) == 400 and len({s["id"] for s in gs}) == 400 and len(tv) == 400 and len({s["id"] for s in tv}) == 400
    for s in gs:
        assert gsm8k_parse(f"ANSWER: {s['truth']}") == s["truth"]
    first = exp1._load_gsm8k_items()[0]
    assert first["answer"].strip().endswith("#### 18") and len(exp1._load_gsm8k_items()) == 1319
    for s in tv:
        assert s["truth"] in s["meta"]["aliases_norm"]
        for a in s["meta"]["aliases_norm"]:                       # every normalized alias is accepted and maps to the canonical key
            assert trivia_parse(f"ANSWER: {a}", s) == s["truth"]
    assert [s["id"] for s in build_steps("gsm8k", 400, 0)] == [s["id"] for s in gs]
    print("real datasets ok: gsm8k test=1319 items, 400-item seeded subsets, gold answers self-grade; example:", tv[0]["user"].split(chr(10))[0])
print("ALL KNOWLEDGE TESTS PASSED")
