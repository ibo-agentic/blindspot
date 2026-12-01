"""third_family_analysis.py on fake THIRD / THIRD_SMOKE outputs: every outcome (replicates, partial, fails, underpowered, not evaluable), the smoke
rule with the fallback model, consistency with the notebook's smoke_decision.json, staged cot runs (cot only on selected + controls), and the CLI."""
import json, os, shutil, subprocess, sys, tempfile
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join("runs_combined", "mechanism"))
import third_family_analysis as TF

TAG = "Mistral-7B-Instruct-v0.3"
GOOD = {"gsm8k": ("5", "7"), "cruxeval": ("5", "7"), "trivia": ("Paris", "Rome"), "popqa": ("Paris", "Rome")}


def row(task, i, ans16, finish="stop"):
    right, _ = GOOD[task]
    meta = {"code": "def f(x):\n    return 5", "input": "0"} if task == "cruxeval" else ({"qid": f"{task}{i}", "value": "Paris", "aliases_norm": ["paris"], "alias_rule": "v2"} if task in ("trivia", "popqa") else {})
    truth = "paris" if task in ("trivia", "popqa") else "5"
    return {"id": f"{task}_{i}", "group": f"{task}_{i}", "truth": truth, "meta": meta, "samples": [{"text": f"ANSWER: {a}", "finish": finish} for a in ans16]}


def write_run(root, task, style, rows, extra=None):
    d = os.path.join(root, f"{TAG}__{task}__{style}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"model": "mistralai/" + TAG, "task": task, "prompt_style": style, "k": 16, "system_in_user": False,
               "sampler": {"canary": {"distinct_counts": [16, 16, 16], "k": 16}}, **(extra or {})}, open(os.path.join(d, "sample_config.json"), "w"))


def fake_third(root, plan, n=120, n_ctrl=20, low_valid=0):
    """plan: {task: (n_selected, repaired fraction)}. cot run = selected + n_ctrl controls (staged)."""
    for task, (S, f) in plan.items():
        right, wrong = GOOD[task]
        terse = [row(task, i, [wrong] * 16 if i < S else [right] * 16) for i in range(n)]
        write_run(root, task, "direct", terse)
        cot = []
        for i in list(range(S)) + list(range(S, S + n_ctrl)):
            if i < S and i < round(f * S):
                ans = [right] * 16
            elif i < S:
                ans = [wrong] * 16
            else:
                ans = [right] * 16
            r = row(task, i, ans)
            if i < S and i >= S - low_valid:
                for x in r["samples"][8:]:
                    x["finish"] = "length"
            cot.append(r)
        write_run(root, task, "cot", cot)


def run(plan, **kw):
    d = tempfile.mkdtemp()
    try:
        fake_third(d, plan, **kw)
        return TF.analyse(d, TAG, {}, "v2+judge", boot=300)
    finally:
        shutil.rmtree(d, ignore_errors=True)


r = run({"gsm8k": (60, 0.9), "cruxeval": (60, 0.9), "trivia": (60, 0.5), "popqa": (60, 0.1)})
assert r["outcome"] == "REPLICATES", r["outcome"]
assert abs(r["tasks"]["trivia"]["repaired"] - 0.5) < 1e-9 and abs(r["G1_computing_minus_trivia"] - 0.4) < 1e-9 and abs(r["G2_trivia_minus_popqa"] - 0.4) < 0.02
assert r["tasks"]["popqa"]["n_selected"] == 60 and r["tasks"]["popqa"]["n_selected_without_cot"] == 0 and abs(r["tasks"]["gsm8k"]["broken"] + 0.9) < 1e-9
r = run({"gsm8k": (40, 0.5), "cruxeval": (40, 0.5), "trivia": (40, 0.4), "popqa": (40, 0.325)})
assert r["outcome"].startswith("PARTIAL") and r["G1_computing_minus_trivia"] > 0 and r["G2_trivia_minus_popqa"] > 0 and min(r["G1_ci"][0], r["G2_ci"][0]) <= 0, r
r = run({"gsm8k": (60, 0.4), "cruxeval": (60, 0.4), "trivia": (60, 0.6), "popqa": (60, 0.1)})
assert r["outcome"].startswith("FAILS"), r["outcome"]
r = run({"gsm8k": (60, 0.9), "cruxeval": (60, 0.9), "trivia": (60, 0.5), "popqa": (20, 0.0)})
assert "UNDERPOWERED" in r["outcome"] and r["tasks"]["popqa"]["underpowered"] and not r["tasks"]["trivia"]["underpowered"], r["outcome"]
r = run({"gsm8k": (60, 0.9), "cruxeval": (25, 0.9), "trivia": (60, 0.5), "popqa": (60, 0.1)})
assert r["outcome"] == "REPLICATES" and r["underpowered"] == ["cruxeval"], "an underpowered computing task is flagged but does not label the outcome"
r = run({"gsm8k": (60, 0.9), "cruxeval": (60, 0.9), "trivia": (60, 0.5), "popqa": (60, 0.1)}, low_valid=10)
assert r["tasks"]["popqa"]["cot_low_valid"] > 0 and r["tasks"]["trivia"]["repaired_finished_only"] >= r["tasks"]["trivia"]["repaired"]
d = tempfile.mkdtemp()
fake_third(d, {"gsm8k": (60, 0.9), "cruxeval": (60, 0.9), "trivia": (60, 0.5)})
assert TF.analyse(d, TAG, {}, boot=50)["outcome"].startswith("NOT EVALUABLE")
shutil.rmtree(d, ignore_errors=True)

# smoke: Mistral fails (CRUXEval cot 75% valid), Granite passes -> chosen Granite; consistency with the notebook's files
sm = tempfile.mkdtemp()
for m, cot_valid in (("mistralai/Mistral-7B-Instruct-v0.3", 12), ("ibm-granite/granite-3.1-8b-instruct", 14)):
    tag = m.split("/")[-1]
    mo = os.path.join(sm, f"smoke_{tag}")
    for t in TF.TASKS:
        for style in ("direct", "cot"):
            d = os.path.join(mo, f"{tag}__{t}__{style}")
            os.makedirs(d, exist_ok=True)
            nv = cot_valid if (style == "cot" and t == "cruxeval") else 16
            with open(os.path.join(d, "samples.jsonl"), "w") as f:
                for i in range(50):
                    f.write(json.dumps({"samples": [{"key": "a" if j < nv else None} for j in range(16)]}) + "\n")
            json.dump({"k": 16, "sampler": {"canary": {"distinct_counts": [16, 15, 16], "k": 16}}}, open(os.path.join(d, "sample_config.json"), "w"))
    json.dump({"pass": cot_valid >= 13}, open(os.path.join(mo, f"smoke_decision_{tag}.json"), "w"))
json.dump({"chosen_model": "ibm-granite/granite-3.1-8b-instruct"}, open(os.path.join(sm, "smoke_decision.json"), "w"))
s = TF.smoke_section(sm)
assert s["chosen_model"] == "ibm-granite/granite-3.1-8b-instruct" and s["consistent"] and not s["candidates"]["Mistral-7B-Instruct-v0.3"]["pass"]
assert s["candidates"]["Mistral-7B-Instruct-v0.3"]["per_run"]["cruxeval|cot"]["valid_share"] == 0.75
json.dump({"chosen_model": "mistralai/Mistral-7B-Instruct-v0.3"}, open(os.path.join(sm, "smoke_decision.json"), "w"))
assert TF.smoke_section(sm)["consistent"] is False, "a notebook decision that contradicts the rule must be flagged"

# CLI end to end
d = tempfile.mkdtemp()
fake_third(d, {"gsm8k": (60, 0.9), "cruxeval": (60, 0.9), "trivia": (60, 0.5), "popqa": (60, 0.1)})
out = os.path.join(d, "res.md")
p = subprocess.run([sys.executable, os.path.join("runs_combined", "mechanism", "third_family_analysis.py"), "--third_root", d, "--smoke_root", sm, "--boot", "200", "--out_md", out],
                   capture_output=True, text=True)
assert p.returncode == 0, p.stderr[-2000:]
md = open(out, encoding="utf-8").read()
assert "**Outcome (DECISION_RULES.md section 2, main grader v2+judge): REPLICATES**" in md and "## Smoke test" in md and os.path.exists(out.replace(".md", ".json"))
shutil.rmtree(d, ignore_errors=True)
shutil.rmtree(sm, ignore_errors=True)
print("test_third_family: all checks passed")

# ---------------- amendment 4: reasoning_section (validity + reasoning; Granite only eligible) ----------------
def smoke_tree(root, tag, cot_text, cot_ntok, valid=16):
    mo = os.path.join(root, f"smoke_{tag}")
    for t in TF.TASKS:
        for style in ("direct", "cot"):
            d = os.path.join(mo, f"{tag}__{t}__{style}")
            os.makedirs(d, exist_ok=True)
            txt, nt = (cot_text(t), cot_ntok(t)) if style == "cot" else (" ANSWER: x", 4)
            with open(os.path.join(d, "samples.jsonl"), "w") as f:
                for i in range(50):
                    f.write(json.dumps({"samples": [{"key": "a" if j < valid else None, "text": txt, "n_tokens": nt} for j in range(16)]}) + "\n")
            json.dump({"k": 16, "sampler": {"canary": {"distinct_counts": [16, 16, 16], "k": 16}}}, open(os.path.join(d, "sample_config.json"), "w"))

LONG = "Let me reason about this step by step and recall the relevant facts carefully. " * 4 + "\nANSWER: x"
know_short = lambda t: " ANSWER: x" if t in ("trivia", "popqa") else LONG
sm = tempfile.mkdtemp()
smoke_tree(sm, "Mistral-7B-Instruct-v0.3", know_short, lambda t: 8 if t in ("trivia", "popqa") else 200)      # the observed Mistral pattern
smoke_tree(sm, "granite-3.1-8b-instruct", lambda t: LONG, lambda t: 120)
json.dump({"chosen_model": "ibm-granite/granite-3.1-8b-instruct", "validity_pass": True, "reasoning_pass": True, "amendment": 4}, open(os.path.join(sm, "smoke_decision.json"), "w"))
r4 = TF.reasoning_section(sm)
mis, gra = r4["candidates"]["Mistral-7B-Instruct-v0.3"], r4["candidates"]["granite-3.1-8b-instruct"]
assert mis["validity_pass"] and not mis["reasoning_pass"] and not mis["eligible"]
assert not mis["reasoning_per_task"]["trivia"]["pass"] and mis["reasoning_per_task"]["gsm8k"]["pass"]
assert gra["pass_both"] and r4["chosen_model"] == "ibm-granite/granite-3.1-8b-instruct" and r4["consistent"]
assert TF.smoke_section(sm)["chosen_model"] == "mistralai/Mistral-7B-Instruct-v0.3", "the original smoke_section outcome is unchanged"
shutil.rmtree(sm, ignore_errors=True)
sm = tempfile.mkdtemp()                                                     # Granite reasons too little on PopQA -> no third-family result
smoke_tree(sm, "granite-3.1-8b-instruct", lambda t: " ANSWER: x" if t == "popqa" else LONG, lambda t: 10 if t == "popqa" else 120)
r4 = TF.reasoning_section(sm)
assert r4["chosen_model"] is None and r4["consistent"] and not r4["candidates"]["granite-3.1-8b-instruct"]["reasoning_pass"]
shutil.rmtree(sm, ignore_errors=True)
sm = tempfile.mkdtemp()                                                     # Granite fails validity (cot 70% valid) -> none
smoke_tree(sm, "granite-3.1-8b-instruct", lambda t: LONG, lambda t: 120, valid=11)
assert TF.reasoning_section(sm)["chosen_model"] is None
shutil.rmtree(sm, ignore_errors=True)
real = TF.reasoning_section(os.path.join("run-pilot-results", "unzipped_THIRD_SMOKE", "runs_THIRD_SMOKE"))
assert real["chosen_model"] is None and not real["candidates"]["Mistral-7B-Instruct-v0.3"]["reasoning_pass"] and real["consistent"] is False
print("test_third_family: amendment 4 checks passed (real Mistral run fails the reasoning check; its old smoke_decision.json is flagged inconsistent)")
