"""Mechanism tests (runs_combined/mechanism): chat-template system fallback, recognition scoring (teacher-forced continuation log-probs with a tiny
torch model), staged cot item lists, the third-model smoke rule, the recognition decision rule (all branches), the recognition items file, the frozen
DECISION_RULES.md hash, and the three notebooks (RECOG, THIRD_SMOKE, THIRD)."""
import hashlib, json, os, random, subprocess, sys
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join("runs_combined", "mechanism"))
import numpy as np
import exp1

# ---------------- 1. chat_prompt: system message fallback ----------------
class Tok:
    """Character-level fake tokenizer with a tiny chat template; reject_system=True mimics a template that raises on a system role."""
    def __init__(self, reject_system=False):
        self.reject, self.eos_token = reject_system, "</s>"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
        if self.reject and any(m["role"] == "system" for m in msgs):
            raise ValueError("Conversation roles must alternate user/assistant/user/assistant/...")
        s = "".join(f"<{m['role']}>{m['content']}<eot>" for m in msgs)
        return s + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 97 for c in text]}

exp1.SYSTEM_IN_USER["used"] = False
p = exp1.chat_prompt(Tok(), "SYS", "USER")
assert p == "<system>SYS<eot><user>USER<eot><assistant>" and exp1.SYSTEM_IN_USER["used"] is False
p2 = exp1.chat_prompt(Tok(reject_system=True), "SYS", "USER")
assert p2 == "<user>SYS\n\nUSER<eot><assistant>" and exp1.SYSTEM_IN_USER["used"] is True
exp1.SYSTEM_IN_USER["used"] = False

# ---------------- 2. recognition texts and teacher-forced scoring ----------------
assert exp1.end_of_turn_text(Tok()) == "<eot>"
pre, full = exp1.recognition_texts(Tok(), "S", "Q", "Paris")
assert pre.endswith("<assistant>ANSWER:") and full == pre + " Paris<eot>"
import torch


class LM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(97, 16)
        self.out = torch.nn.Linear(16, 97)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids):
        class O:
            pass
        o = O()
        o.logits = self.out(self.emb(input_ids))
        return o


lm, tok = LM(), Tok()
r = exp1.continuation_logprob(lm, tok, pre, full)
ids = tok(full)["input_ids"]
n = len(tok(pre)["input_ids"])
with torch.no_grad():
    lp = torch.log_softmax(lm(torch.tensor([ids])).logits[0], -1)
manual = [float(lp[i - 1, ids[i]]) for i in range(n, len(ids))]
assert r["boundary_ok"] and r["n_tok"] == len(" Paris<eot>") and abs(r["mean_lp"] - np.mean(manual)) < 1e-5 and abs(r["sum_lp"] - sum(manual)) < 1e-4

# ---------------- 3. staged ids ----------------
def row(i, keys, truth="t"):
    return {"id": f"x{i}", "truth": truth, "meta": {}, "samples": [{"text": f"ANSWER: {k}", "finish": "stop"} for k in keys]}

rows = [row(0, [7] * 16, "3"), row(1, [3] * 16, "3"), row(2, [7] * 7 + [8] + [7] * 8, "3")] + [row(i, [3] * 16, "3") for i in range(3, 40)]
ids, n_sel, n_ctl, ov = exp1.staged_ids(rows, "gsm8k", 5, 0)
assert n_sel == 1 and "x0" in ids and "x2" not in ids or "x2" in random.Random(0).sample([r["id"] for r in rows], 5)
assert n_ctl == 5 and len(ids) == len({"x0"} | set(random.Random(0).sample([r["id"] for r in rows], 5)))
assert ids == [r["id"] for r in rows if r["id"] in set(ids)], "item-list order kept"

# ---------------- 4. smoke rule ----------------
def cfg(nd=(16, 16, 16)):
    return {"k": 16, "sampler": {"canary": {"distinct_counts": list(nd), "k": 16}}, "system_in_user": False}

def srows(valid_share, n=50):
    nv = int(round(valid_share * 16))
    return [{"samples": [{"key": "a" if j < nv else None} for j in range(16)]} for _ in range(n)]

good = {(t, k): (cfg(), srows(0.95 if k == "terse" else 0.85)) for t in ("gsm8k", "cruxeval", "trivia", "popqa") for k in ("terse", "cot")}
assert exp1.smoke_decision(good)[0] is True
bad_cot = dict(good)
bad_cot[("cruxeval", "cot")] = (cfg(), srows(0.75))
assert exp1.smoke_decision(bad_cot)[0] is False
bad_can = dict(good)
bad_can[("trivia", "terse")] = (cfg((1, 1, 2)), srows(1.0))
assert exp1.smoke_decision(bad_can)[0] is False
missing = dict(good)
missing[("popqa", "cot")] = (None, None)
assert exp1.smoke_decision(missing)[0] is False

# ---------------- 5. recognition decision rule (all branches) ----------------
import recognition_analysis as RA


def fake(r_ac, r_pu, r_tr, n_ac=400, n_pu=200, n_tr=80, r_ac_pop=None):
    items, sc = {}, {}
    def add(set_, task, model, wins, n):
        for i in range(n):
            k = f"{model}|{task}|{set_}|{i}"
            items[k] = {"key": k, "set": set_, "task": task, "model": model, "pop_bin": i % 5, "answer_type": "PERSON" if i % 2 else "other"}
            w = i < round(wins * n)
            sc[k] = {"gold": {"mean_lp": -1.0 if w else -3.0}, "foil": {"mean_lp": -2.0}, "wrong": {"mean_lp": -1.5}}
    for m in ("A", "B"):
        add("always_correct", "trivia", m, r_ac, n_ac // 4)
        add("always_correct", "popqa", m, r_ac if r_ac_pop is None else r_ac_pop, n_ac // 4)
        add("selected_unrepaired", "popqa", m, r_pu, n_pu // 2)
        add("selected_repaired", "trivia", m, r_tr, n_tr // 2)
    return items, sc

assert RA.decide(*fake(0.85, 0.5, 0.9))["verdict"].startswith("NOT INTERPRETED")
assert RA.decide(*fake(0.95, 0.8, 0.9))["verdict"].startswith("CONTRADICTS")
assert RA.decide(*fake(0.95, 0.55, 0.9))["verdict"].startswith("SUPPORTS")
assert RA.decide(*fake(0.95, 0.30, 0.9))["verdict"].startswith("INCONCLUSIVE")              # outside the 50 +- 15 band
assert RA.decide(*fake(0.95, 0.60, 0.62))["verdict"].startswith("INCONCLUSIVE")            # in the band but no clear gap
assert RA.win({"gold": {"mean_lp": -1.0}, "foil": {"mean_lp": -1.0}}, "gold", "foil") == 0.5
dec, md = RA.report(*fake(0.95, 0.55, 0.9))
assert "gold > own wrong answer (reported only)" in md and dec["n"]["popqa_unrepaired"] == 200
# amendment 1, reported-only checks: foil difficulty per task and PopQA unrepaired vs always-correct; they never change the verdict
dec2, md2 = RA.report(*fake(0.98, 0.55, 0.9, r_ac_pop=0.84))     # pooled sanity 0.91 passes; PopQA foils harder than trivia foils
ro = dec2["reported_only"]
assert abs(ro["sanity_trivia"]["rate"] - 0.98) < 0.011 and abs(ro["sanity_popqa"]["rate"] - 0.84) < 0.011 and ro["sanity_trivia_minus_popqa"]["ci"][0] > 0
assert abs(ro["popqa_unrepaired_minus_always_correct"]["diff"] - (0.55 - 0.84)) < 0.02 and ro["popqa_unrepaired_minus_always_correct"]["ci"][1] < 0
assert "Reported-only checks" in md2 and "foil difficulty" in md2 and dec2["verdict"].startswith("SUPPORTS")
# amendment 2, reported only: per-answer-type table; the verdict does not depend on it
bt = RA.by_type(*fake(0.98, 0.55, 0.9, r_ac_pop=0.84))
assert set(bt) == {(t, ty) for t in ("trivia", "popqa") for ty in ("PERSON", "other")} and sum(len(v["always_correct"]) + len(v["selected"]) for v in bt.values()) == 680
assert "by answer type (AMENDMENT 2" in md2 and "| trivia | PERSON |" in md2
assert RA.decide(*fake(0.98, 0.55, 0.9, r_ac_pop=0.84))["verdict"] == RA.decide(*fake(0.91, 0.55, 0.9))["verdict"]

# ---------------- 6. recognition items, frozen rules ----------------
M = os.path.join("runs_combined", "mechanism")
ri = json.load(open(os.path.join(M, "recognition_items.json"), encoding="utf-8"))["items"]
assert len({it["key"] for it in ri}) == len(ri)
assert all(it["candidates"]["gold"] and it["candidates"]["foil"] and exp1.normalize_answer(it["candidates"]["foil"]) != exp1.normalize_answer(it["candidates"]["gold"]) for it in ri)
assert all((it["candidates"]["wrong"] is None) == (it["set"] == "always_correct") for it in ri)
assert all((it["foil_question_similarity"] is not None) == (it["task"] == "trivia") and it["foil_item_id"] != it["item_id"] for it in ri)
RJ = json.load(open(os.path.join(M, "recognition_items.json"), encoding="utf-8"))
assert "amendment 1" in RJ["trivia_foil"] and "same answer type (amendment 2)" in RJ["trivia_foil"] and RJ["answer_types"]["model"].startswith("en_core_web_sm")
TYPES = {"PERSON", "GPE/LOC", "ORG", "DATE", "CARDINAL/QUANTITY", "NORP", "WORK_OF_ART", "EVENT", "other"}
assert all(it["answer_type"] in TYPES and it["foil_answer_type"] in TYPES for it in ri)
assert all(it["foil_answer_type"] == it["answer_type"] for it in ri if it["task"] == "trivia"), "amendment 2: trivia foil has the gold's answer type"
for name, sha in (("DECISION_RULES_AMENDMENT_1", "08272bbabfd9eeb7c61727cf108a640953d34720509ebd25c56715fda9622823"), ("DECISION_RULES_AMENDMENT_2", None)):
    h = hashlib.sha256(open(os.path.join(M, name + ".md"), "rb").read()).hexdigest()
    assert f"sha256: {h}" in open(os.path.join(M, name + ".sha256.txt")).read() and (sha is None or h == sha), f"{name}.md changed after its hash was recorded"
cnt = {}
for it in ri:
    cnt[(it["model"].split("/")[-1], it["task"], it["set"])] = cnt.get((it["model"].split("/")[-1], it["task"], it["set"]), 0) + 1
assert cnt[("Llama-3.1-8B-Instruct", "popqa", "selected_unrepaired")] == 112 and cnt[("Qwen2.5-7B-Instruct", "popqa", "selected_unrepaired")] == 89
assert all(v == 200 for k, v in cnt.items() if k[2] == "always_correct")
rec = open(os.path.join(M, "DECISION_RULES.sha256.txt")).read()
sha = hashlib.sha256(open(os.path.join(M, "DECISION_RULES.md"), "rb").read()).hexdigest()
assert f"sha256: {sha}" in rec, "DECISION_RULES.md changed after its hash was recorded"

# ---------------- 7. notebooks: no embedded files, < 200 KB, inputs from a Kaggle dataset checked by sha256 ----------------
import re, shutil, tempfile
MECH_NB = ("exp1_RECOG.ipynb", "exp1_THIRD_SMOKE.ipynb", "exp1_THIRD.ipynb")
UP = os.path.join("kaggle_upload", "blindspot-mech")


def nb_code(name):
    nb = json.load(open(name, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def fsha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# The mechanism notebooks (RECOG, THIRD_SMOKE, THIRD) and their Kaggle dataset were built, and RECOG / THIRD_SMOKE were run, with this exp1.py. exp1.py has since gained the
# `mixed` / `mixedhop` tasks (amendment 5 draft); the old artifacts are NOT regenerated, so the dataset copy is pinned to the hash it was built from (as notebook_exp1_hashes.json
# does for the older notebooks) instead of to today's file. The mixed dataset (kaggle_upload/blindspot-mixed) is checked by test_mixed_notebooks.py.
MECH_EXP1_SHA256 = "4c490f41e6a3260260da55255726ba261f268b071af9b2c8c980b3fb24ced078"
TODAY = {"exp1.py": MECH_EXP1_SHA256, "recognition_items.json": fsha(os.path.join(M, "recognition_items.json"))}
RULES5 = {f"{n}.md": open(os.path.join(M, f"{n}.sha256.txt")).read().split("sha256: ", 1)[1].split()[0]
          for n in ("DECISION_RULES", "DECISION_RULES_AMENDMENT_1", "DECISION_RULES_AMENDMENT_2", "DECISION_RULES_AMENDMENT_3", "DECISION_RULES_AMENDMENT_4")}
RULES = {k: v for k, v in RULES5.items() if "AMENDMENT_4" not in k}        # exp1_RECOG.ipynb (built before amendment 4, not regenerated) prints these four
RULES_OF = {"exp1_RECOG.ipynb": RULES, "exp1_THIRD_SMOKE.ipynb": RULES5, "exp1_THIRD.ipynb": RULES5}
# the upload folder holds byte-exact copies of today's files, and MANIFEST.txt lists their sha256 and size
assert sorted(os.listdir(UP)) == ["MANIFEST.txt", "exp1.py", "recognition_items.json"], os.listdir(UP)
man = open(os.path.join(UP, "MANIFEST.txt"), encoding="utf-8").read()
for n, h in TODAY.items():
    assert fsha(os.path.join(UP, n)) == h, f"kaggle_upload copy of {n} differs from the project file"
    assert re.search(rf"^{h}\s+{os.path.getsize(os.path.join(UP, n))}\s+{re.escape(n)}$", man, re.M), f"MANIFEST.txt line for {n}"
for n, h in RULES5.items():
    assert f"{h}  {n}" in man


def fetch_parts(cell):
    exp = json.loads(cell.split("EXPECTED = ", 1)[1].split("\nRULE_HASHES = ", 1)[0])
    rules = json.loads(cell.split("RULE_HASHES = ", 1)[1].split("\nNEED_SMOKE_DECISION = ", 1)[0])
    smoke = cell.split("NEED_SMOKE_DECISION = ", 1)[1].split("\n", 1)[0].strip() == "True"
    return exp, rules, smoke


for name, need, smoke_want in (("exp1_RECOG.ipynb", {"exp1.py", "recognition_items.json"}, False), ("exp1_THIRD_SMOKE.ipynb", {"exp1.py"}, False),
                               ("exp1_THIRD.ipynb", {"exp1.py"}, True)):
    assert os.path.getsize(name) < 200_000, f"{name} is {os.path.getsize(name)} bytes (limit 200 KB; Kaggle rejects kernels over 1 MB)"
    cells = nb_code(name)
    assert not any("%%writefile" in c for c in cells), f"{name} must not embed exp1.py"
    assert "INPUT CHECK (first cell)" in cells[0], f"{name}: the first code cell must be the input check"
    for c in cells:
        compile(c, name, "exec")
    exp, rules, smoke = fetch_parts(cells[0])
    assert set(exp) == need and all(exp[n] == TODAY[n] for n in need), f"{name}: pinned input hashes are not today's files"
    assert rules == RULES_OF[name] and smoke is smoke_want
    allc = "\n".join(cells)
    assert "status.json" in allc and "make_archive" in allc and "exp1.py sha256" in allc and 'EXP1 = "/kaggle/working/exp1.py"' in allc
rc = "\n".join(nb_code("exp1_RECOG.ipynb")[1:])
assert '"recognition", "--model"' in rc and "Llama-3.1-8B-Instruct" in rc and "Qwen2.5-7B-Instruct" in rc and "recognition_config.json" in rc
assert 'ITEMS_FILE = "/kaggle/working/recognition_items.json"' in rc and "json.loads(" not in rc, "RECOG reads the checked items file, embeds nothing"
ts = "\n".join(nb_code("exp1_THIRD_SMOKE.ipynb")[1:])
assert '"--n_steps", str(N_SMOKE)' in ts and '"--pool_steps"' in ts and '"smoke_check"' in ts and 'CANDIDATES = ["ibm-granite/granite-3.1-8b-instruct"]' in ts
assert "mistralai/Mistral-7B-Instruct-v0.3" not in ts, "amendment 4: Mistral is no longer a smoke candidate"
assert "reasoning_check(" in ts and "output_health(" in ts and '"amendment": 4' in ts and '"reasoning_pass"' in ts and '"validity_pass"' in ts
th = "\n".join(nb_code("exp1_THIRD.ipynb")[1:])
for s_ in ('"stage_ids"', '"--ids_file", idf', '"--n_control", str(N_CONTROL)', '"judge_trivia"', "SMOKE_DECISION_PATH", '"--prompt_style", "direct"', '"--prompt_style", "cot"'):
    assert s_ in th, s_
assert '{"gsm8k": 1319, "cruxeval": 800, "trivia": 2000, "popqa": 2000}' in th and "TIME_BUDGET_H = 11.0" in th and "DEFAULT_MODEL" not in th


def run_fetch(name, layout, smoke_files=()):
    """Execute the notebook's first cell with /kaggle/input and /kaggle/working redirected to a temp dir. layout: {relative path under input: source file or bytes}."""
    td = tempfile.mkdtemp().replace(chr(92), "/")
    try:
        for rel, src in layout.items():
            p = os.path.join(td, "input", rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(src if isinstance(src, bytes) else open(src, "rb").read())
        for rel in smoke_files:
            p = os.path.join(td, "input", rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump({"chosen_model": "mistralai/Mistral-7B-Instruct-v0.3"}, open(p, "w"))
        os.makedirs(os.path.join(td, "work"))
        cell = nb_code(name)[0].replace("/kaggle/input", td + "/input").replace("/kaggle/working", td + "/work")
        g = {}
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                exec(cell, g)
                err = None
            except RuntimeError as e:
                err = str(e)
        copied = {n: fsha(os.path.join(td, "work", n)) for n in os.listdir(os.path.join(td, "work"))}
        return err, g, copied, out.getvalue()
    finally:
        shutil.rmtree(td, ignore_errors=True)


ok_layout = {"any-dataset-name/exp1.py": os.path.join(UP, "exp1.py"), "any-dataset-name/recognition_items.json": os.path.join(UP, "recognition_items.json")}
err, g, copied, out = run_fetch("exp1_RECOG.ipynb", ok_layout)
assert err is None and copied == TODAY and "INPUT CHECK PASSED" in out and g["DECISION_RULES_SHA256"] == RULES["DECISION_RULES.md"]
assert all(f"{n} sha256 recorded before this notebook was built: {h}" in out for n, h in RULES.items()), "the four rule hashes are printed"
err, *_ = run_fetch("exp1_RECOG.ipynb", {"d/exp1.py": os.path.join(UP, "exp1.py")})
assert err and "STOP" in err and "recognition_items.json: not found" in err
err, *_ = run_fetch("exp1_RECOG.ipynb", {**ok_layout, "any-dataset-name/exp1.py": open("exp1.py", "rb").read() + b"\n# changed\n"})
assert err and "exp1.py: 1 file(s) found, none with the expected sha256" in err
err, g, copied, out = run_fetch("exp1_RECOG.ipynb", {**ok_layout, "old-dataset/exp1.py": b"print('old version')\n"})      # a decoy copy elsewhere is ignored
assert err is None and copied == TODAY and "DOES NOT MATCH" in out
err, *_ = run_fetch("exp1_THIRD.ipynb", {"d/exp1.py": os.path.join(UP, "exp1.py")})
assert err and "smoke_decision.json: not found" in err
err, g, copied, _ = run_fetch("exp1_THIRD.ipynb", {"d/exp1.py": os.path.join(UP, "exp1.py")}, smoke_files=("smoke-out/runs_THIRD_SMOKE/smoke_decision.json",))
assert err is None and g["SMOKE_DECISION_PATH"].endswith("smoke_decision.json") and copied == {"exp1.py": TODAY["exp1.py"]}
err, *_ = run_fetch("exp1_THIRD.ipynb", {"d/exp1.py": os.path.join(UP, "exp1.py")}, smoke_files=("a/smoke_decision.json", "b/smoke_decision.json"))
assert err and "2 copies found" in err
err, g, copied, _ = run_fetch("exp1_THIRD_SMOKE.ipynb", {"d/exp1.py": os.path.join(UP, "exp1.py")})
assert err is None and copied == {"exp1.py": TODAY["exp1.py"]}
r = subprocess.run([sys.executable, "exp1.py", "recognition", "--help"], capture_output=True, text=True)
assert r.returncode == 0 and "--items" in r.stdout and "--ids_out" in r.stdout and "--n_control" in r.stdout
print("test_mechanism: all checks passed (notebooks < 200 KB, inputs pinned by sha256, input check stops on missing / changed files)")

# ---------------- amendment 3: foil-difficulty interpretation line (the section-1 decision is printed unchanged) ----------------
for args, kw, want in (((0.98, 0.55, 0.9), {"r_ac_pop": 0.84}, True),        # trivia sanity 98% vs PopQA 84%: +14 pp, CI above 0 -> confounded
                       ((0.95, 0.55, 0.9), {}, False),                         # equal foil difficulty -> no confound
                       ((1.0, 0.55, 0.9), {"r_ac_pop": 0.90}, False)):         # exactly +10 pp is not "more than 10 pp"
    it_, sc_ = fake(*args, **kw)
    d0 = RA.decide(it_, sc_)
    dd, mdd = RA.report(it_, sc_)
    assert dd["verdict"] == d0["verdict"], "amendment 3 must not change the section-1 decision"
    assert dd["amendment3_confounded"] is want, (args, kw, dd["reported_only"]["sanity_trivia_minus_popqa"])
    assert mdd.index("Decision (DECISION_RULES.md section 1)") < mdd.index("AMENDMENT 3:"), "original decision printed first, unchanged"
    assert ("CONFOUNDED BY FOIL DIFFICULTY" in mdd and "main recognition evidence = within-PopQA contrast" in mdd) is want
    assert ("no foil-difficulty confound" in mdd) is (not want)
ro = {"sanity_trivia_minus_popqa": {"diff": 0.20, "ci": [-0.01, 0.40]}, "popqa_unrepaired_minus_always_correct": {"diff": -0.3, "ci": [-0.4, -0.2]}}
assert RA.amendment3(ro)[0] is False, "a CI that crosses 0 is not a confound"
ro["sanity_trivia_minus_popqa"]["ci"] = [0.01, 0.40]
assert RA.amendment3(ro)[0] is True and "-30.0 pp [-40.0, -20.0]" in RA.amendment3(ro)[1]
h3 = hashlib.sha256(open(os.path.join(M, "DECISION_RULES_AMENDMENT_3.md"), "rb").read()).hexdigest()
assert f"sha256: {h3}" in open(os.path.join(M, "DECISION_RULES_AMENDMENT_3.sha256.txt")).read(), "DECISION_RULES_AMENDMENT_3.md changed after its hash was recorded"
print("test_mechanism: amendment 3 checks passed")

# ---------------- amendment 4: Granite-only smoke notebook (reasoning + fp16 health), THIRD gate ----------------
import third_family_analysis as TF
reason_cell = next(c for c in nb_code("exp1_THIRD_SMOKE.ipynb") if "def output_health" in c)
gR = {"json": json, "os": os}
exec(reason_cell, gR)
def mk(texts_ntoks, lp=-0.5):
    return [{"samples": [{"text": t, "n_tokens": n, "mean_logprob": lp} for t, n in texts_ntoks]}]
cases = {"one-liners": mk([(" ANSWER: Paris", 4)] * 16),
         "reasoned": mk([("Let me think about the capital and recall facts. " * 6 + "\nANSWER: Paris", 90)] * 16),
         "mixed": mk([(" ANSWER: Paris", 4)] * 9 + [("Step by step reasoning text here, " * 10 + "\nANSWER: Rome", 80)] * 7),
         "no answer line": mk([("long text without the final line " * 10, 70)] * 16)}
for name, rows in cases.items():
    assert gR["reasoning_check"](rows) == TF.reasoning_check(rows), f"notebook and analysis reasoning checks differ on {name}"
assert TF.reasoning_check(cases["one-liners"])["pass"] is False and TF.reasoning_check(cases["reasoned"])["pass"] is True
assert TF.reasoning_check(cases["mixed"])["pass"] is False and TF.reasoning_check(cases["one-liners"])["share_answer_only"] == 1.0
assert gR["output_health"](cases["reasoned"])["ok"] is True
assert gR["output_health"](mk([("", 0)] * 16))["ok"] is False, "empty fp16 outputs must stop the notebook"
assert gR["output_health"](mk([("ANSWER: x", 3)] * 16, lp=float("nan")))["ok"] is False, "NaN log-probs must stop the notebook"
ts_all = "\n".join(nb_code("exp1_THIRD_SMOKE.ipynb"))
assert 'raise RuntimeError(f"STOP - fp16 output failure' in ts_all and "WARNING:" in ts_all and "if validity and reasoning_ok:" in ts_all
cfg_cell = next(c for c in nb_code("exp1_THIRD.ipynb") if 'MODE = "THIRD"' in c)
td = tempfile.mkdtemp().replace(chr(92), "/")
def gate(dec):
    p = os.path.join(td, "smoke_decision.json")
    json.dump(dec, open(p, "w"))
    g = {"SMOKE_DECISION_PATH": p}
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            exec(cfg_cell.replace("/kaggle/input", td + "/input"), g)
            return g.get("THIRD_MODEL"), None
        except RuntimeError as e:
            return None, str(e)
G = "ibm-granite/granite-3.1-8b-instruct"
ok_dec = {"chosen_model": G, "validity_pass": True, "reasoning_pass": True, "amendment": 4}
assert gate(ok_dec) == (G, None)
m_, err = gate({"chosen_model": "mistralai/Mistral-7B-Instruct-v0.3", "candidates_tried": ["mistralai/Mistral-7B-Instruct-v0.3"]})   # the real old decision
assert m_ is None and "amendment != 4" in err and "not an eligible model" in err
assert "reasoning_pass is not true" in gate({**ok_dec, "reasoning_pass": False})[1]
assert "validity_pass is not true" in gate({**ok_dec, "validity_pass": False})[1]
assert gate({**ok_dec, "chosen_model": None})[1] is not None
old_real = json.load(open(os.path.join("run-pilot-results", "unzipped_THIRD_SMOKE", "runs_THIRD_SMOKE", "smoke_decision.json")))
assert gate(old_real)[0] is None, "the actual Mistral smoke decision must be refused"
shutil.rmtree(td, ignore_errors=True)
h4 = hashlib.sha256(open(os.path.join(M, "DECISION_RULES_AMENDMENT_4.md"), "rb").read()).hexdigest()
assert f"sha256: {h4}" in open(os.path.join(M, "DECISION_RULES_AMENDMENT_4.sha256.txt")).read(), "DECISION_RULES_AMENDMENT_4.md changed after its hash was recorded"
print("test_mechanism: amendment 4 checks passed")
