"""lcb_analysis.py (amendment 6: H3 on Qwen only, gates G1-G3, finished-only, pilot, exploratory rows) on fake data: every outcome (PARTIAL single-model, INCONCLUSIVE, FAILS, FAILS at
exactly 0, UNDERPOWERED, NOT INTERPRETED for G1 and G2, runs missing, never SUPPORTS), the interpretation of each, finished-only, the exploratory rows (HARD IS COUNTS ONLY), the pilot
(no broken / repaired), and the CLI. The sandbox is replaced by a stub here (it is tested in test_lcb.py)."""
import json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join("runs_combined", "mechanism"))
import exp1
import lcb_analysis as LA

exp1.lcb_exec = lambda code, call, pred=None, timeout=10.0: {"ok": False}          # fake runs only: a wrong answer is graded wrong without starting a sandbox process

SU, MC = exp1.FATES.index("still_uw"), exp1.FATES.index("maj_correct")
Q, L = "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"
BOOT = 300


# ------------------------------------------------------------------ array-level outcomes
def spread(n, k):
    """k True values spread evenly over n positions (so every problem of 5 consecutive items holds a mix, as real data does)."""
    return [((i + 1) * k) // n != (i * k) // n for i in range(n)]


def arr_lcb(n_sel, n_rep, n_other=40, per_problem=5, hard=0):
    """n_sel selected items (n_rep repaired by cot) + n_other unselected; items grouped by problem; difficulty easy / medium (the last `hard` items hard)."""
    n = n_sel + n_other
    sel = np.array([1.0] * n_sel + [0.0] * n_other)
    cot = np.array([MC if r_ else SU for r_ in spread(n_sel, n_rep)] + [SU] * n_other)
    grp = [f"lcbexec_q{i // per_problem}" for i in range(n)]
    diff = np.array(["easy" if i % 2 == 0 else "medium" for i in range(n)])
    if hard:
        diff[-hard:] = "hard"
    return {"ids": [f"lcbexec_sample_{i}" for i in range(n)], "sel": sel, "ctrl": np.full(n, SU), "cot": cot, "group": grp, "difficulty": diff,
            "is_bool": np.zeros(n, bool)}


def arr_triv(n, rep, other=20):
    sel = np.array([1.0] * n + [0.0] * other)
    cot = np.array([MC] * rep + [SU] * (n - rep) + [SU] * other)
    return {"ids": [f"t{i}" for i in range(n + other)], "sel": sel, "ctrl": np.full(n + other, SU), "cot": cot, "g": np.arange(n + other)}


def h3(q, trivia=(100, 26)):
    """q = (n selected, n repaired) of LiveCodeBench; trivia = (n, repaired)."""
    a = arr_lcb(*q)
    LA.assign_problem_index({Q: a})
    return LA.h3_analysis(a, arr_triv(*trivia), boot=BOOT)


r = h3((100, 70))                                                              # far above trivia (+26): CI lower > 0
assert r["outcome"] == "PARTIAL (single-model)" and r["gap"] > 0.4 and r["gap_ci"][0] > 0, r
assert LA.interpretation(r["outcome"]) == "single-model evidence consistent with computing vs facts"
r = h3((12, 4))                                                                # gap ~ +7 on 12 items: the CI crosses 0
assert r["outcome"].startswith("INCONCLUSIVE") and r["gap"] > 0 and r["gap_ci"][0] <= 0 and LA.interpretation(r["outcome"]) == "", r
r = h3((100, 10))                                                              # below trivia
assert r["outcome"].startswith("FAILS") and r["gap"] < 0 and LA.interpretation(r["outcome"]) == "slip vs missing capability (fact or skill)"
r = h3((100, 26))                                                              # exactly 0 -> FAILS ("<= 0"), same phrase whatever the CI upper bound
assert r["outcome"].startswith("FAILS") and r["gap"] == 0 and r["gap_ci"][1] > 0 and LA.interpretation(r["outcome"]) == LA.SENT_FAILS
assert h3((0, 0))["outcome"].startswith("NOT EVALUABLE")
assert not any(h3(q)["outcome"].startswith("SUPPORTS") for q in ((100, 100), (100, 70), (12, 4), (100, 10))), "never SUPPORTS"
# gates over a raw outcome: G2 first, then G1, then < 30 selected (which also replaces FAILS)
GT = {"G1_pass": True, "G2_pass": True, "G2_note": "n", "G3_underpowered": False, "G3_selected": 40}
for raw in ("PARTIAL (single-model)", "FAILS (gap <= 0)", "INCONCLUSIVE (x)"):
    assert LA.apply_gates(raw, GT) == raw
    u = LA.apply_gates(raw, {**GT, "G3_underpowered": True, "G3_selected": 29})
    assert u == "UNDERPOWERED (29 < 30 selected)" and LA.interpretation(u) == ""
    for gt_, start in (({**GT, "G1_pass": False}, "NOT INTERPRETED (reasoning"), ({**GT, "G2_pass": False, "G1_pass": False}, "NOT INTERPRETED (G2 failed")):
        v = LA.apply_gates(raw, gt_)
        assert v.startswith(start) and LA.interpretation(v) == "", v
# finished-only: selected items whose cot fate is low_valid are dropped, control read on the same items
LV = exp1.FATES.index("low_valid")
a = arr_lcb(10, 5, n_other=0)
a["cot"][[i for i in range(10) if a["cot"][i] != MC][:3]] = LV
a["ctrl"][[i for i in range(10) if a["cot"][i] == LV]] = MC                    # their control values must leave with them
f = LA.finished_only(a)
assert f["sel"].sum() == 7 and abs(LA.repaired(f, np.ones(10)) - 5 / 7) < 1e-12 and abs(LA.repaired(a, np.ones(10)) - 0.2) < 1e-12
print("H3 outcomes, gates and finished-only ok")


# ------------------------------------------------------------------ fake runs (pipeline: gates, exploratory, pilot)
def row(item, truth, ans16, group, difficulty="easy", answer_type="int", long_cot=False, tokens=None, finish="stop"):
    samples = []
    for a in ans16:
        text = f"ANSWER: {a}" if not long_cot else ("tracing the loop step by step " * 12) + f"\nANSWER: {a}"
        samples.append({"text": text, "finish": finish, "n_tokens": tokens if tokens is not None else (len(text.split()) + 3)})
    return {"id": item, "group": group, "truth": truth, "user": "Here is a Python function and a call of it.", "samples": samples,
            "meta": {"code": "def f(x):\n    return 5", "call": "f(1)", "difficulty": difficulty, "answer_type": answer_type, "function_name": "f", "question_id": group[len("lcbexec_q"):]}}


def write(root, tag, style, rows):
    d = os.path.join(root, f"{tag}__lcbexec__{style}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for r_ in rows:
            f.write(json.dumps(r_) + "\n")
    json.dump({"model": "x/" + tag, "task": "lcbexec", "prompt_style": style, "k": 16, "system_in_user": False, "sampler": {"canary": {"distinct_counts": [16, 16, 16], "k": 16}},
               "lcb_pool_sha256": "p" * 64, "exp1_sha256": "e" * 64}, open(os.path.join(d, "sample_config.json"), "w"))


def fake_model(root, tag, n_sel=40, n_rep=32, n_other=60, long_cot=True, n_hard_sel=0, n_bool_sel=0, per_problem=5, bool_unrepaired=False):
    """n_sel unanimous-wrong terse items (the first n_rep repaired by cot; the first n_hard_sel hard; the last n_bool_sel bool-valued) + n_other unanimous-correct terse items."""
    terse, cot = [], []
    rep_flags = spread(n_sel, n_rep)
    for i in range(n_sel):
        item, grp = f"lcbexec_s{i:03d}", f"lcbexec_q{i // per_problem}"
        d = "hard" if i < n_hard_sel else ("easy" if i % 2 == 0 else "medium")
        at = "bool" if ((not rep_flags[i]) if bool_unrepaired else i >= n_sel - n_bool_sel) else "int"
        terse.append(row(item, "5", ["7"] * 16, grp, d, at))
        cot.append(row(item, "5", ["5"] * 16 if rep_flags[i] else ["7"] * 16, grp, d, at, long_cot=long_cot))
    for i in range(n_other):
        item, grp = f"lcbexec_o{i:03d}", f"lcbexec_q{100 + i // per_problem}"
        terse.append(row(item, "5", ["5"] * 16, grp))
        cot.append(row(item, "5", ["5"] * 16, grp, long_cot=long_cot))
    write(root, tag, "direct", terse)
    write(root, tag, "cot", cot)


def stored_fake(trivia=(100, 26), crux=(100, 50)):
    return lambda: {m: (arr_triv(*trivia), arr_triv(*crux)) for m in (Q, L)}


GOLD_OK = {"n_items": 479, "gold_accepted": 479, "gold_rejected": [], "control_n": 479, "control_rejected": 479, "control_accepted": [], "passed": True}
td = tempfile.mkdtemp()
root = os.path.join(td, "runs_LCB")
fake_model(root, Q, n_sel=40, n_rep=32, n_hard_sel=3, n_bool_sel=4)           # the full run has Qwen only
res = LA.analyse(root, GOLD_OK, stored_fake(), boot=BOOT)
assert res["model"] == Q and res["gates"]["G1_pass"] and res["gates"]["G2_pass"] and not res["gates"]["G3_underpowered"] and res["gates"]["G3_selected"] == 40
assert res["outcome"] == "PARTIAL (single-model)" and res["interpretation"] == LA.SENT_PARTIAL, res["outcome"]
h = res["h3"]
assert abs(h["lcb"] - 0.8) < 1e-9 and abs(h["trivia"] - 0.26) < 1e-9 and abs(h["gap"] - 0.54) < 1e-9
assert res["finished_only"]["verdict"] == "PARTIAL (single-model)" and res["finished_only"]["gap"] == h["gap"]
ex = res["exploratory"]
assert set(ex["difficulty"]["rows"]) == {"easy", "medium"}, "no repaired value for hard"
assert ex["difficulty"]["counts"]["hard"] == {"items": 3, "problems": 1, "selected": 3} and ex["difficulty"]["counts"]["easy"]["selected"] > 0
em = ex["difficulty"]["easy_minus_medium"]
assert em["ci"][0] <= em["value"] <= em["ci"][1]
assert ex["vs_cruxeval"]["cruxeval"] == 0.5 and abs(ex["vs_cruxeval"]["gap"] - 0.3) < 1e-9
assert "outcome" not in ex["no_bool_gap"], "exploratory rows carry no outcome label"
md = LA.to_md(res)
assert "H3 (Qwen2.5-7B-Instruct only): PARTIAL (single-model)" in md and "(counts only)" in md and "finished-only" in md and "Exploratory only" in md and LA.SENT_PARTIAL in md
assert "SUPPORTS" not in md and "Llama" not in md
hard_rows = [l for l in md.splitlines() if l.startswith("| hard |")]
assert len(hard_rows) == 1 and "(counts only)" in hard_rows[0]
fake_model(root, L, n_sel=40, n_rep=0)                                         # Llama runs present are ignored
assert LA.analyse(root, GOLD_OK, stored_fake(), boot=BOOT)["h3"] == h
print("pipeline PARTIAL and exploratory ok")

res_f = LA.analyse(root, GOLD_OK, stored_fake(trivia=(100, 90)), boot=BOOT)
assert res_f["outcome"].startswith("FAILS") and res_f["interpretation"] == LA.SENT_FAILS
res_i = LA.analyse(root, GOLD_OK, stored_fake(trivia=(100, 76)), boot=BOOT)     # 80% vs 76%: positive but inside noise
assert res_i["outcome"].startswith("INCONCLUSIVE") and res_i["interpretation"] == "", res_i["outcome"]

for bad in (None, {**GOLD_OK, "passed": False, "gold_accepted": 478, "gold_rejected": [["lcbexec_sample_3", "ImportError"]]}, {**GOLD_OK, "control_accepted": ["lcbexec_sample_9"]},
            {**GOLD_OK, "n_items": 400, "gold_accepted": 400}):
    r2 = LA.analyse(root, bad, stored_fake(), boot=BOOT)
    assert not r2["gates"]["G2_pass"] and r2["outcome"].startswith("NOT INTERPRETED (G2 failed") and r2["interpretation"] == "" and "gap" in r2["h3"], bad
    assert r2["finished_only"]["verdict"].startswith("NOT INTERPRETED")
root1 = os.path.join(td, "runs_short")
fake_model(root1, Q, long_cot=False)
r1 = LA.analyse(root1, GOLD_OK, stored_fake(), boot=BOOT)
assert not r1["gates"]["G1_pass"] and r1["outcome"].startswith("NOT INTERPRETED (reasoning check failed") and r1["interpretation"] == "" and "gap" in r1["h3"]
root3 = os.path.join(td, "runs_few")
fake_model(root3, Q, n_sel=29, n_rep=25)
r3 = LA.analyse(root3, GOLD_OK, stored_fake(), boot=BOOT)
assert r3["gates"]["G3_underpowered"] and r3["outcome"] == "UNDERPOWERED (29 < 30 selected)" and r3["interpretation"] == "" and "gap" in r3["h3"], r3["outcome"]
root30 = os.path.join(td, "runs_30")
fake_model(root30, Q, n_sel=30, n_rep=26)
assert LA.analyse(root30, GOLD_OK, stored_fake(), boot=BOOT)["outcome"] == "PARTIAL (single-model)"
root4 = os.path.join(td, "runs_missing")
fake_model(root4, L)                                                           # only the model that is not used
r4 = LA.analyse(root4, GOLD_OK, stored_fake(), boot=BOOT)
assert r4["outcome"].startswith("NOT EVALUABLE") and r4["interpretation"] == "" and "UNDERPOWERED" not in LA.to_md(r4).split("## Gates")[0]
rootb = os.path.join(td, "runs_bool")
fake_model(rootb, Q, n_sel=40, n_rep=20, bool_unrepaired=True)                  # the 20 bool items are exactly the unrepaired ones
rb = LA.analyse(rootb, GOLD_OK, stored_fake(), boot=BOOT)
assert abs(rb["h3"]["lcb"] - 0.5) < 1e-9 and abs(rb["exploratory"]["no_bool_gap"]["lcb"] - 1.0) < 1e-9
# finished-only through the pipeline: 5 selected items with no parsable cot answer
rootv = os.path.join(td, "runs_lowvalid")
fake_model(rootv, Q, n_sel=40, n_rep=32)
dc = os.path.join(rootv, f"{Q}__lcbexec__cot", "samples.jsonl")
rows_ = [json.loads(l) for l in open(dc)]
unrep = [r_ for r_ in rows_ if r_["id"].startswith("lcbexec_s") and r_["samples"][0]["text"].endswith("ANSWER: 7")][:5]
for r_ in unrep:
    for x in r_["samples"]:
        x["text"] = "no answer line " * 30
open(dc, "w").write("".join(json.dumps(r_) + chr(10) for r_ in rows_))
rv = LA.analyse(rootv, GOLD_OK, stored_fake(), boot=BOOT)
assert rv["h3"]["n_selected"] == 40 and rv["finished_only"]["n_selected"] == 35 and abs(rv["finished_only"]["lcb"] - 32 / 35) < 1e-9 and abs(rv["h3"]["lcb"] - 0.8) < 1e-9
print("gates and finished-only pipeline ok")

# ------------------------------------------------------------------ pilot: valid %, selection rate, reasoning check ONLY
pr = os.path.join(td, "runs_LCB_PILOT")
for tag in (Q, L):
    terse = [row(f"lcbexec_p{i:03d}", "5", ["7"] * 16 if i < 12 else ["5"] * 16, f"lcbexec_q{i}") for i in range(100)]
    terse[12]["samples"][3]["text"] = "no answer line"
    cot = [row(f"lcbexec_p{i:03d}", "5", ["5"] * 16, f"lcbexec_q{i}", long_cot=True) for i in range(100)]
    write(pr, tag, "direct", terse)
    write(pr, tag, "cot", cot)
pil = LA.pilot_section(pr)
for tag in (Q, L):
    v = pil[tag]
    assert v["ran"] and v["n_items"] == 100 and v["n_unanimous_wrong_terse_1_8_strict"] == 12 and v["unanimous_wrong_rate_strict"] == 0.12 and v["reasoning_check"]["pass"]
    assert 0.99 < v["valid_terse"] < 1 and v["valid_cot"] == 1.0
assert not any(("repair" in k or "broken" in k or "fate" in k) for v in pil.values() for k in v)
assert pil[Q]["lcb_pool_sha256"] == "p" * 64
pmd = LA.pilot_md(pil)
assert "Not computed" in pmd and "repaired" not in pmd.replace("broken, repaired", "")
assert LA.pilot_section(os.path.join(td, "nowhere"))[Q] == {"ran": False}
print("pilot ok")

# ------------------------------------------------------------------ CLI (pilot mode) and the usage errors
out_md = os.path.join(td, "pilot.md")
r = subprocess.run([sys.executable, os.path.join("runs_combined", "mechanism", "lcb_analysis.py"), "--pilot_root", pr, "--out_md", out_md], capture_output=True, text=True)
assert r.returncode == 0 and "Not computed" in open(out_md).read() and os.path.exists(out_md.replace(".md", ".json")), r.stderr[-400:]
r = subprocess.run([sys.executable, os.path.join("runs_combined", "mechanism", "lcb_analysis.py")], capture_output=True, text=True)
assert r.returncode != 0 and "--lcb_root" in r.stderr
print("CLI ok")
print("ALL LCB ANALYSIS TESTS PASSED")
