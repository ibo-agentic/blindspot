"""lcb_analysis.py (H3, gates G1-G3, pilot, exploratory rows) on fake data: every outcome of H3 (supports, partial by CI, partial by a reversed model, fails, fails at exactly 0), the
interpretation sentence of each outcome, the gates (reasoning check -> NOT INTERPRETED, gold check -> NOT INTERPRETED, < 30 selected -> UNDERPOWERED, runs missing), the exploratory
rows (easy vs medium; HARD IS COUNTS ONLY), the pilot (no broken / repaired), and the CLI. The sandbox is replaced by a stub here (it is tested in test_lcb.py)."""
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
            "is_bool": np.zeros(n, bool), "finished": np.ones(n, bool)}


def arr_triv(n, rep, other=20):
    sel = np.array([1.0] * n + [0.0] * other)
    cot = np.array([MC] * rep + [SU] * (n - rep) + [SU] * other)
    return {"ids": [f"t{i}" for i in range(n + other)], "sel": sel, "ctrl": np.full(n + other, SU), "cot": cot, "g": np.arange(n + other)}


def h3(q, l, trivia=(100, 26)):
    """q, l = (n selected, n repaired) of LiveCodeBench per model; trivia = (n, repaired) for both models."""
    A = {Q: arr_lcb(*q), L: arr_lcb(*l)}
    LA.assign_problem_index(A)
    return LA.h3_analysis(A, {Q: arr_triv(*trivia), L: arr_triv(*trivia)}, boot=BOOT)


r = h3((100, 70), (100, 75))                                                   # LiveCodeBench far above trivia (+26): gaps ~ +44 / +49
assert r["outcome"] == "SUPPORTS" and r["gap_pooled"] > 0.4 and r["gap_ci"][0] > 0 and all(v["gap"] > 0 for v in r["per_model"].values()), r
assert LA.interpretation(r["outcome"], r["gap_ci"]) == LA.SENT_SUPPORTS
r = h3((12, 4), (12, 4))                                                       # pooled gap ~ +7 but only 12 selected items per model: the CI crosses 0
assert r["outcome"].startswith("PARTIAL") and "the CI crosses 0" in r["outcome"] and r["gap_pooled"] > 0 and r["gap_ci"][0] <= 0, r
assert LA.interpretation(r["outcome"], r["gap_ci"]) == ""
r = h3((100, 60), (100, 10))                                                   # Llama below trivia, Qwen far above: pooled > 0, one model reversed
assert r["outcome"].startswith("PARTIAL") and f"a model's gap is <= 0: {L}" in r["outcome"] and r["gap_pooled"] > 0 and r["per_model"][L]["gap"] < 0, r
r = h3((100, 10), (100, 15))                                                   # below trivia in both
assert r["outcome"].startswith("FAILS") and r["gap_pooled"] < 0
assert LA.interpretation(r["outcome"], r["gap_ci"]) == LA.SENT_FAILS                       # CI upper bound < 0: "at or below" is claimed
r = h3((100, 26), (100, 26))                                                   # pooled exactly 0 -> FAILS ("<= 0")
assert r["outcome"].startswith("FAILS") and r["gap_pooled"] == 0
assert LA.interpretation(r["outcome"], r["gap_ci"]) == LA.SENT_FAILS_SOFT and "does not repair above" in LA.SENT_FAILS_SOFT       # CI upper bound > 0: softened wording
r = h3((100, 60), (100, 5))                                                    # pooled = (+34 + -21)/2 > 0, one model reversed -> still PARTIAL, not SUPPORTS
assert r["outcome"].startswith("PARTIAL")
# a model without selected items: NaN pooled -> not evaluable
A = {Q: arr_lcb(0, 0), L: arr_lcb(10, 5)}
LA.assign_problem_index(A)
assert LA.h3_analysis(A, {Q: arr_triv(100, 26), L: arr_triv(100, 26)}, boot=50)["outcome"].startswith("NOT EVALUABLE")
# the bootstrap resamples PROBLEMS, the same ones for both models: 5 items of one problem always move together
A = {Q: arr_lcb(100, 70), L: arr_lcb(100, 75)}
G = LA.assign_problem_index(A)
assert G == len({g for a in A.values() for g in a["group"]}) and (A[Q]["gidx"] == A[L]["gidx"]).all()
print("H3 outcomes ok")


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
for tag in (Q, L):
    fake_model(root, tag, n_sel=40, n_rep=32, n_hard_sel=3, n_bool_sel=4)
res = LA.analyse(root, GOLD_OK, stored_fake(), boot=BOOT)
assert res["gates"]["G1_pass"] and res["gates"]["G2_pass"] and res["gates"]["G3_underpowered_models"] == [] and res["gates"]["G3_selected"] == {Q: 40, L: 40}
assert res["outcome"] == "SUPPORTS" and res["interpretation"] == LA.SENT_SUPPORTS, res["outcome"]
h = res["h3"]
assert abs(h["per_model"][Q]["lcb"] - 0.8) < 1e-9 and abs(h["per_model"][Q]["trivia"] - 0.26) < 1e-9 and abs(h["gap_pooled"] - 0.54) < 1e-9
# exploratory: easy vs medium with CIs; HARD IS COUNTS ONLY
ex = res["exploratory"]
assert set(ex["difficulty"]["rows"][Q]) == {"easy", "medium"}, "no repaired value for hard"
assert ex["difficulty"]["counts"]["hard"][Q] == {"items": 3, "problems": 1, "selected": 3} and ex["difficulty"]["counts"]["easy"][Q]["selected"] > 0
assert ex["difficulty"]["easy_minus_medium_pooled"]["ci"][0] <= ex["difficulty"]["easy_minus_medium_pooled"]["value"] <= ex["difficulty"]["easy_minus_medium_pooled"]["ci"][1]
assert ex["vs_cruxeval"][Q]["cruxeval"] == 0.5 and abs(ex["vs_cruxeval"][Q]["gap"] - 0.3) < 1e-9
assert ex["no_bool_gap"]["outcome"] == "SUPPORTS" and ex["finished_only"][Q] == h["per_model"][Q]["lcb"]
md = LA.to_md(res)
assert "H3: SUPPORTS" in md and "(counts only)" in md and "| hard | " in md and "Exploratory only" in md and "computing vs facts" in md
hard_rows = [l for l in md.splitlines() if l.startswith("| hard |")]
assert len(hard_rows) == 2 and all("(counts only)" in l for l in hard_rows)
print("pipeline SUPPORTS and exploratory ok")

# a FAILS outcome through the pipeline, with its sentence
res_f = LA.analyse(root, GOLD_OK, stored_fake(trivia=(100, 90)), boot=BOOT)
assert res_f["outcome"].startswith("FAILS") and res_f["interpretation"] == LA.SENT_FAILS and "slip vs missing capability" in res_f["interpretation"]
res_p = LA.analyse(root, GOLD_OK, stored_fake(trivia=(100, 76)), boot=BOOT)                      # LiveCodeBench 80% vs trivia 76%: positive but inside noise
assert res_p["outcome"].startswith("PARTIAL") and res_p["interpretation"] == "", res_p["outcome"]

# gate G2: the gold check must be complete and clean
for bad in (None, {**GOLD_OK, "passed": False, "gold_accepted": 478, "gold_rejected": [["lcbexec_sample_3", "ImportError"]]}, {**GOLD_OK, "control_accepted": ["lcbexec_sample_9"]},
            {**GOLD_OK, "n_items": 400, "gold_accepted": 400}):
    r2 = LA.analyse(root, bad, stored_fake(), boot=BOOT)
    assert not r2["gates"]["G2_pass"] and r2["outcome"].startswith("NOT INTERPRETED (G2 failed") and r2["interpretation"] == "" and "gap_pooled" in r2["h3"], bad
# gate G1: replies that do not reason -> NOT INTERPRETED, numbers still reported
root1 = os.path.join(td, "runs_short")
fake_model(root1, Q, long_cot=False)
fake_model(root1, L)
r1 = LA.analyse(root1, GOLD_OK, stored_fake(), boot=BOOT)
assert not r1["gates"]["G1_pass"] and r1["outcome"].startswith("NOT INTERPRETED (reasoning check failed") and Q in r1["outcome"] and r1["interpretation"] == "" and "gap_pooled" in r1["h3"]
# gate G3: fewer than 30 selected in a model -> UNDERPOWERED label, no sentence
root3 = os.path.join(td, "runs_few")
fake_model(root3, Q, n_sel=25, n_rep=20)
fake_model(root3, L)
r3 = LA.analyse(root3, GOLD_OK, stored_fake(), boot=BOOT)
assert r3["gates"]["G3_underpowered_models"] == [Q] and r3["outcome"].endswith(f"UNDERPOWERED (< 30 selected: {Q})") and r3["interpretation"] == "", r3["outcome"]
# runs missing
root4 = os.path.join(td, "runs_missing")
fake_model(root4, Q)
r4 = LA.analyse(root4, GOLD_OK, stored_fake(), boot=BOOT)
assert r4["outcome"].startswith("NOT EVALUABLE") and r4["interpretation"] == ""
# the sensitivity row without bool answers can change the outcome of the exploratory gap but never the main outcome
rootb = os.path.join(td, "runs_bool")
for tag in (Q, L):
    fake_model(rootb, tag, n_sel=40, n_rep=20, bool_unrepaired=True)                # the 20 bool items are exactly the unrepaired ones
rb = LA.analyse(rootb, GOLD_OK, stored_fake(), boot=BOOT)
assert abs(rb["h3"]["per_model"][Q]["lcb"] - 0.5) < 1e-9 and abs(rb["exploratory"]["no_bool_gap"]["per_model"][Q]["lcb"] - 1.0) < 1e-9 and rb["outcome"] == "SUPPORTS"
print("gates ok")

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
