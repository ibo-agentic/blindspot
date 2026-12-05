"""mixed_analysis.py (H1, H2, gates, pilot) and mixed_audit.py on fake data: every outcome of H1 (supports, partial by CI, partial by a reversed model, fails, underpowered),
every outcome of H2 (supports, partial, fails-low, fails-high), the gates (reasoning check -> NOT INTERPRETED, < 30 selected -> UNDERPOWERED, judge audit -> main grader),
the pilot (reports no broken / repaired), the blind audit make / score, and the CLI."""
import csv, json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join("runs_combined", "mechanism"))
import exp1
import mixed_analysis as MA
import mixed_audit as AU

SU, MC = exp1.FATES.index("still_uw"), exp1.FATES.index("maj_correct")
Q, L = "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"
BOOT = 300


# ------------------------------------------------------------------ array-level outcomes
def arr(groups, other=40):
    """groups: [(tag, n_items, n_repaired)] -> arrays of selected items (control fate still_uw; cot maj_correct for the repaired ones) plus `other` unselected items."""
    sel, tag, cot = [], [], []
    for t, n, r in groups:
        sel += [1.0] * n
        tag += [t] * n
        cot += [MC] * r + [SU] * (n - r)
    sel += [0.0] * other
    tag += [-1] * other
    cot += [SU] * other
    n = len(sel)
    return {"ids": [f"mixed_{i}" for i in range(n)], "sel": np.array(sel), "ctrl": np.full(n, SU), "cot": np.array(cot), "g": np.arange(n), "tag": np.array(tag)}


def h1(qk, qn, lk, ln):
    """(known n, repaired) and (not-known n, repaired) per model."""
    return MA.h1_analysis({Q: arr([(1, *qk), (0, *qn)]), L: arr([(1, *lk), (0, *ln)])}, boot=BOOT)


r = h1((30, 24), (30, 6), (30, 24), (30, 6))
assert r["outcome"] == "SUPPORTS" and r["D_pooled"] > 0.5 and r["D_ci"][0] > 0 and r["counts_pooled"]["both_known"] == 60 and r["counts_pooled"]["not_both_known"] == 60
r = h1((12, 7), (12, 6), (12, 7), (12, 6))                                           # pooled positive, CI crosses 0
assert r["outcome"].startswith("PARTIAL") and "CI lower bound" in r["outcome"] and r["D_pooled"] > 0 and r["D_ci"][0] <= 0 and not r["underpowered"], r
r = h1((30, 27), (30, 3), (30, 9), (30, 12))                                         # Llama reversed, pooled still positive
assert r["outcome"].startswith("PARTIAL") and "a model is not positive: " + L in r["outcome"] and r["D_pooled"] > 0 and r["per_model"][L]["D"] < 0, r
r = h1((30, 6), (30, 24), (30, 6), (30, 24))                                         # pooled negative
assert r["outcome"].startswith("FAILS") and r["D_pooled"] < 0
r = h1((30, 15), (30, 15), (30, 15), (30, 15))                                       # pooled exactly 0 -> FAILS ("<= 0")
assert r["outcome"].startswith("FAILS") and r["D_pooled"] == 0
r = h1((9, 8), (30, 3), (9, 8), (30, 3))                                             # 18 both-known items pooled < 20
assert r["outcome"].startswith("UNDERPOWERED") and r["underpowered"] and r["counts_pooled"]["both_known"] == 18
r = h1((10, 9), (30, 3), (10, 9), (30, 3))                                           # exactly 20 pooled: not underpowered
assert r["outcome"] == "SUPPORTS" and not r["underpowered"]
r = h1((30, 24), (19, 3), (30, 24), (0, 0))                                          # 19 + 0 not-both-known pooled; an empty group in one model
assert r["outcome"].startswith("UNDERPOWERED")
r = MA.h1_analysis({Q: arr([(1, 30, 24), (0, 30, 6), (-1, 10, 5)]), L: arr([(1, 30, 24), (0, 30, 6)])}, boot=BOOT)      # untagged selected items are excluded and counted
assert r["counts"][Q]["untagged_selected"] == 10 and r["counts"][Q]["selected"] == 70 and r["outcome"] == "SUPPORTS"
print("H1 outcomes ok")


# ------------------------------------------------------------------ H2
def one(n, rep):
    return arr([(1, n, rep)], other=20)


def h2(q, l):
    """q, l = ((mixed n, rep), (trivia n, rep), (gsm n, rep), (crux n, rep))."""
    M = {m: one(*v[0]) for m, v in ((Q, q), (L, l))}
    T = {m: one(*v[1]) for m, v in ((Q, q), (L, l))}
    C = {m: {"gsm8k": one(*v[2]), "cruxeval": one(*v[3])} for m, v in ((Q, q), (L, l))}
    return MA.h2_analysis(M, T, C, boot=BOOT)


good = ((100, 48), (100, 26), (100, 88), (100, 50))
r = h2(good, good)
assert r["outcome"] == "SUPPORTS" and r["G_T_ci"][0] > 0 and r["G_C_ci"][0] > 0 and all(v["order_ok"] for v in r["per_model"].values()), r
close = ((40, 11), (100, 26), (100, 88), (100, 50))                                 # mixed 27.5 vs trivia 26: CI crosses 0
r = h2(close, close)
assert r["outcome"].startswith("PARTIAL") and "gap CI lower bound" in r["outcome"] and r["G_T"] > 0 and r["G_T_ci"][0] <= 0, r
r = h2(good, ((100, 20), (100, 26), (100, 88), (100, 50)))                           # Llama mixed below its own trivia, pooled gaps still > 0
assert r["outcome"].startswith("PARTIAL") and "a model breaks the order: " + L in r["outcome"] and r["G_T"] > 0 and r["G_C"] > 0, r
low = ((100, 20), (100, 26), (100, 88), (100, 50))
r = h2(low, low)
assert r["outcome"].startswith("FAILS-low") and r["G_T"] < 0
high = ((100, 75), (100, 26), (100, 88), (100, 50))                                  # mixed 75 > computing mean 69
r = h2(high, high)
assert r["outcome"].startswith("FAILS-high") and r["G_C"] < 0 and r["G_T"] > 0
eq = ((100, 26), (100, 26), (100, 88), (100, 50))
assert MA.h2_analysis({Q: one(100, 26), L: one(100, 26)}, {Q: one(100, 26), L: one(100, 26)},
                      {m: {"gsm8k": one(100, 88), "cruxeval": one(100, 50)} for m in (Q, L)}, boot=BOOT)["outcome"].startswith("FAILS-low")   # G_T == 0 -> fails
print("H2 outcomes ok")

# ------------------------------------------------------------------ fake runs (pipeline: gates, graders, pilot, audit)
def row(item, truth, ans16, long_cot=False, meta=None, tokens=None, text_fn=None):
    m = {"qid": item.split("_", 1)[1], "value": truth.title(), "aliases_norm": [truth], "alias_rule": "v2", "answer_kind": "entity", "date_gold": None,
         "type": "compositional", "hop1_relation": "director", "hop2_relation": "place of birth", **(meta or {})}
    samples = []
    for a in ans16:
        text = f"ANSWER: {a}" if not long_cot else ("recalling the facts step by step " * 12) + f"\nANSWER: {a}"
        samples.append({"text": text, "finish": "stop", "n_tokens": tokens if tokens is not None else (len(text.split()) + 3)})
    return {"id": item, "group": item, "truth": truth, "user": f"Question: where is {item} located?\nAnswer directly", "meta": m, "samples": samples}


def write(root, tag, task, style, rows, k=16):
    d = os.path.join(root, f"{tag}__{task}__{style}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for r_ in rows:
            f.write(json.dumps(r_) + "\n")
    json.dump({"model": "x/" + tag, "task": task, "prompt_style": style, "k": k, "system_in_user": False, "sampler": {"canary": {"distinct_counts": [16, 16, 16], "k": 16}},
               "mixed_pool_sha256": "p" * 64, "exp1_sha256": "e" * 64}, open(os.path.join(d, "sample_config.json"), "w"))


def fake_model(root, tag, n_sel=40, n_both=20, rep_both=16, rep_not=4, n_ctrl=15, n_other=100, long_cot=True, hops=True, jm_wrong_for=0):
    """n_sel unanimous-wrong terse items; the first n_both have both single hops known; the first rep_both (of the known) and the first rep_not (of the rest) are repaired by cot."""
    terse, cot, hop = [], [], []
    for i in range(n_sel):
        item = f"mixed_s{i:03d}"
        wrong = ["wrongville"] * 16
        terse.append(row(item, "paris", wrong))
        rep = (i < rep_both) if i < n_both else ((i - n_both) < rep_not)
        cot.append(row(item, "paris", ["paris"] * 16 if rep else ["wrongville"] * 16, long_cot=long_cot))
        if hops:
            for h in (1, 2):
                known = i < n_both
                hop.append(row(f"mixedhop_s{i:03d}_h{h}", f"a{h}", [f"a{h}"] * 16 if known else ["nope"] * 16, meta={"template_ok": True, "hop": h}))
    for i in range(n_ctrl):                                                               # controls: unanimous-correct
        item = f"mixed_c{i:03d}"
        terse.append(row(item, "paris", ["paris"] * 16))
        cot.append(row(item, "paris", ["paris"] * 16, long_cot=long_cot))
    for i in range(n_other):                                                              # other terse items (not staged)
        terse.append(row(f"mixed_o{i:03d}", "paris", ["paris"] * 16))
    write(root, tag, "mixed", "direct", terse)
    write(root, tag, "mixed", "cot", cot)
    if hops:
        write(root, tag, "mixedhop", "direct", hop)


def stored_fake(grader):
    good_ = ((100, 48), (100, 26), (100, 88), (100, 50))
    return {m: (one(*good_[1]), {"gsm8k": one(*good_[2]), "cruxeval": one(*good_[3])}) for m in (Q, L)}


td = tempfile.mkdtemp()
root = os.path.join(td, "runs_MIXED")
for tag in (Q, L):
    fake_model(root, tag)
res = MA.analyse(root, {}, audit=None, stored_loader=stored_fake, boot=BOOT)
assert res["main_grader"] == "v2+judge" and "PROVISIONALLY" in res["gates"]["G2_note"]
assert res["gates"]["G1_pass"] and res["gates"]["G3_underpowered_models"] == [] and res["gates"]["G3_selected"] == {Q: 40, L: 40}
assert res["outcome"]["h1"] == "SUPPORTS", res["outcome"]
assert res["outcome"]["h2"] == "SUPPORTS", res["outcome"]
h1r = res["graders"]["v2+judge"]["h1"]
assert h1r["counts"][Q] == {"both_known": 20, "not_both_known": 20, "untagged_selected": 0, "selected": 40} and abs(h1r["per_model"][Q]["both_known"] - 0.8) < 1e-9 and abs(h1r["per_model"][Q]["not_both_known"] - 0.2) < 1e-9
md = MA.to_md(res)
assert "H1 (primary): SUPPORTS" in md and "H2 (secondary): SUPPORTS" in md and "Main grader: **v2+judge**" in md
print("end-to-end ok")

# gate G1: replies that do not reason (short cot) -> NOT INTERPRETED, numbers still reported
root2 = os.path.join(td, "runs_short")
for tag in (Q, L):
    fake_model(root2, tag, long_cot=False)
res2 = MA.analyse(root2, {}, stored_loader=stored_fake, boot=BOOT)
assert not res2["gates"]["G1_pass"] and res2["outcome"]["h1"].startswith("NOT INTERPRETED") and res2["outcome"]["h2"].startswith("NOT INTERPRETED")
assert "D_pooled" in res2["graders"]["v2+judge"]["h1"]
# gate G3: one model < 30 selected -> H1 / H2 on the OTHER model only, labelled single-model, capped at PARTIAL; both < 30 -> UNDERPOWERED
def small_root(name, **per_model):
    r_ = os.path.join(td, name)
    for tag, key in ((Q, "q"), (L, "l")):
        fake_model(r_, tag, **per_model.get(key, {}))
    return r_


SMALL = dict(n_sel=24, n_both=12, rep_both=10, rep_not=2)
BIG = dict(n_sel=60, n_both=30, rep_both=24, rep_not=6)
res3 = MA.analyse(small_root("g3_support", q=SMALL, l=BIG), {}, stored_loader=stored_fake, boot=BOOT)
gt3 = res3["gates"]
assert gt3["G3_mode"] == "single-model" and gt3["evaluated_models"] == [L] and gt3["G3_underpowered_models"] == [Q]
raw = res3["graders"]["v2+judge"]
assert raw["h1"]["outcome"] == "SUPPORTS" and raw["h2"]["outcome"] == "SUPPORTS" and list(raw["h1"]["per_model"]) == [L] and list(raw["h2"]["per_model"]) == [L]      # only the other model
for h in ("h1", "h2"):                                                                  # SUPPORTS is capped
    o = res3["outcome"][h]
    assert o.startswith("PARTIAL (capped") and f"single-model: {L} only" in o and f"{Q} has 24 < 30" in o and not o.startswith("SUPPORTS"), o
    assert res3["finished_only"]["outcome"][h].startswith("PARTIAL (capped")
# a rule outcome of FAILS stays FAILS (single-model), PARTIAL stays PARTIAL, H1's own group rule stays UNDERPOWERED
fails = dict(n_sel=60, n_both=30, rep_both=1, rep_not=12)
r_f = MA.analyse(small_root("g3_fails", q=SMALL, l=fails), {}, stored_loader=stored_fake, boot=BOOT)
assert r_f["outcome"]["h1"].startswith("FAILS") and "single-model" in r_f["outcome"]["h1"], r_f["outcome"]
assert r_f["outcome"]["h2"].startswith("FAILS-low") and "single-model" in r_f["outcome"]["h2"], r_f["outcome"]
part = dict(n_sel=60, n_both=30, rep_both=11, rep_not=9)
r_p = MA.analyse(small_root("g3_partial", q=SMALL, l=part), {}, stored_loader=stored_fake, boot=BOOT)
assert r_p["outcome"]["h1"].startswith("PARTIAL (pooled difference > 0") and "single-model" in r_p["outcome"]["h1"], r_p["outcome"]
r_u = MA.analyse(small_root("g3_groups", q=SMALL, l=dict(n_sel=60, n_both=10, rep_both=8, rep_not=10)), {}, stored_loader=stored_fake, boot=BOOT)
assert r_u["outcome"]["h1"].startswith("UNDERPOWERED (a group has < 20") and "single-model" in r_u["outcome"]["h1"], r_u["outcome"]
# exactly 30 counts as enough; 29 does not
assert MA.analyse(small_root("g3_30", q=dict(n_sel=30, n_both=15, rep_both=12, rep_not=3), l=BIG), {}, boot=BOOT)["gates"]["G3_mode"] == "both-models"
assert MA.analyse(small_root("g3_29", q=dict(n_sel=29, n_both=15, rep_both=12, rep_not=3), l=BIG), {}, boot=BOOT)["gates"]["G3_mode"] == "single-model"
# both models < 30
r_b = MA.analyse(small_root("g3_both", q=SMALL, l=SMALL), {}, stored_loader=stored_fake, boot=BOOT)
assert r_b["gates"]["G3_mode"] == "underpowered" and all(r_b["outcome"][h].startswith("UNDERPOWERED (both models have < 30 selected") for h in ("h1", "h2")), r_b["outcome"]
assert "D_pooled" in r_b["graders"]["v2+judge"]["h1"]                                      # the numbers are still reported
print("G3 single-model / underpowered ok")

# finished-only: selected items whose cot fate is low_valid leave both the cot and the control side
rootf = small_root("fin", q=BIG, l=BIG)
for tag in (Q, L):
    d = os.path.join(rootf, f"{tag}__mixed__cot", "samples.jsonl")
    rows = [json.loads(x) for x in open(d)]
    for k_, r_ in enumerate(rows):
        if r_["id"].startswith("mixed_s") and int(r_["id"][-3:]) >= 45:                   # 15 unrepaired, not-both-known items never write an ANSWER line
            for x in r_["samples"]:
                x["text"] = "thinking at length " * 20 + "I do not know"
    open(d, "w").write("".join(json.dumps(r_) + "\n" for r_ in rows))
rf = MA.analyse(rootf, {}, stored_loader=stored_fake, boot=BOOT)
main_, fin = rf["graders"]["v2+judge"], rf["finished_only"]
assert main_["n_selected"] == {Q: 60, L: 60} and fin["n_selected"] == {Q: 45, L: 45}
x_m, x_f = main_["h1"]["per_model"][Q], fin["h1"]["per_model"][Q]
assert abs(x_m["not_both_known"] - 6 / 30) < 1e-9 and abs(x_f["not_both_known"] - 6 / 15) < 1e-9 and abs(x_f["both_known"] - x_m["both_known"]) < 1e-9, (x_m, x_f)
assert fin["h2"]["per_model"][Q]["mixed"] > main_["h2"]["per_model"][Q]["mixed"] and fin["h2"]["per_model"][Q]["trivia"] == main_["h2"]["per_model"][Q]["trivia"]
assert abs(rf["valid"][L]["cot"] - (1 - 15 / 75)) < 1e-9 and rf["valid"][L]["terse"] == 1.0
print("finished-only ok")

# lenient (exploratory): bare answers count; selection unchanged; no verdict
rootl = small_root("len", q=BIG, l=BIG)
d = os.path.join(rootl, f"{L}__mixed__cot", "samples.jsonl")
rows = [json.loads(x) for x in open(d)]
for r_ in rows:
    if r_["id"].startswith("mixed_s") and int(r_["id"][-3:]) < 12:                        # 12 repaired items answer bare, without the ANSWER line
        for x in r_["samples"]:
            x["text"] = "paris"
            x["n_tokens"] = 60
open(d, "w").write("".join(json.dumps(r_) + "\n" for r_ in rows))
rl = MA.analyse(rootl, {}, stored_loader=stored_fake, boot=BOOT)
le = rl["lenient_exploratory"]
assert "outcome" not in le["h1"] and le["h1"]["counts"][L]["selected"] == rl["graders"]["v2+judge"]["h1"]["counts"][L]["selected"] == 60
assert abs(rl["graders"]["v2+judge"]["h1"]["per_model"][L]["both_known"] - 12 / 30) < 1e-9 and abs(le["h1"]["per_model"][L]["both_known"] - 24 / 30) < 1e-9
assert le["valid"][L]["cot"] == 1.0 and rl["valid"][L]["cot"] < 1.0
print("lenient exploratory ok")

# valid % beside every Llama number
for res_ in (rl, res3, rf):
    md_ = MA.to_md(res_)
    v_ = res_["valid"][L]
    note = f"Llama valid: terse {100 * v_['terse']:.1f}%, cot {100 * v_['cot']:.1f}%"
    for line in md_.splitlines():
        if L in line and f"* {L}: terse" not in line:
            assert note in line, line
        if line.startswith(("* **H1", "* **H2")) or " pp" in line and L in res_["gates"]["evaluated_models"]:
            assert note in line or Q in line and L not in line and "pooled" not in line, line
assert "Sensitivity: finished-only" in MA.to_md(rf) and "Exploratory: lenient parsing" in MA.to_md(rl)
print("Llama valid labels ok")
# one model run missing -> not evaluable, no crash
root4 = os.path.join(td, "runs_missing")
fake_model(root4, Q)
res4 = MA.analyse(root4, {}, stored_loader=stored_fake, boot=BOOT)
assert not res4["gates"]["G1_pass"] and res4["outcome"]["h1"].startswith("NOT INTERPRETED")
# no hop runs at all: everything untagged -> underpowered
root5 = os.path.join(td, "runs_nohop")
for tag in (Q, L):
    fake_model(root5, tag, hops=False)
assert MA.analyse(root5, {}, boot=BOOT)["outcome"]["h1"].startswith("UNDERPOWERED")
# template_ok False -> untagged and counted
root6 = os.path.join(td, "runs_tpl")
for tag in (Q, L):
    fake_model(root6, tag)
    d = os.path.join(root6, f"{tag}__mixedhop__direct", "samples.jsonl")
    rows = [json.loads(x) for x in open(d)]
    for r_ in rows[:6]:                                                                # the first three items: hop 1 not ok
        if r_["meta"]["hop"] == 1:
            r_["meta"]["template_ok"] = False
    open(d, "w").write("".join(json.dumps(r_) + "\n" for r_ in rows))
A6 = MA.arrays_mixed(root6, Q, "v2", {})
assert A6["n_untagged_template"] == 3 and int((A6["tag"][:3] == -1).sum()) == 3 and int(A6["sel"].sum()) == 40
# the judge changes selection: 'wrongville' accepted for item s000 -> that item is no longer selected under v2+judge, still under v2
jm = {"mixed:s000": {"wrongville"}}
Aj, Av = MA.arrays_mixed(root, Q, "v2+judge", jm), MA.arrays_mixed(root, Q, "v2", jm)
assert int(Av["sel"].sum()) == 40 and int(Aj["sel"].sum()) == 39 and Aj["sel"][0] == 0
# hop tag uses the strict plurality of 16 samples with >= 12 valid
rows = [json.loads(x) for x in open(os.path.join(root, f"{Q}__mixedhop__direct", "samples.jsonl"))]
assert exp1._fate(["a1"] * 16, "a1", min_valid=12) == "maj_correct" and exp1._fate(["a1"] * 6 + ["b"] * 5 + [None] * 5, "a1", min_valid=12) == "low_valid"
assert exp1._fate(["a1"] * 6 + ["b"] * 6 + ["c"] * 4, "a1", min_valid=12) == "mixed_wrong" and exp1._fate(["a1"] * 6 + ["b"] * 5 + ["c"] * 5, "a1", min_valid=12) == "maj_correct"
print("gates ok")

# gate G2: the audit decides the main grader
for fa, want in ((0.15, "v2"), (0.10, "v2+judge"), (0.0386, "v2+judge")):
    assert MA.gates({Q: Aj, L: Aj}, {"weighted_false_accept": fa})["main_grader"] == want
r_audit = MA.analyse(root, {}, audit={"weighted_false_accept": 0.2}, stored_loader=stored_fake, boot=BOOT)
assert r_audit["main_grader"] == "v2" and r_audit["outcome"]["h1"] == "SUPPORTS" and "Main grader: **v2**" in MA.to_md(r_audit)
print("audit gate ok")

# pilot: only valid %, the unanimous-wrong rate, the reasoning check; nothing that needs cot fates
pr = os.path.join(td, "runs_PILOT")
for tag in (Q, L):
    terse = [row(f"mixed_p{i:03d}", "paris", (["wrongville"] * 16 if i < 10 else ["paris"] * 16)) for i in range(100)]
    terse[10] = row("mixed_p010", "paris", ["paris"] * 8 + ["wrongville"] * 8)
    terse[11] = row("mixed_p011", "paris", ["wrongville"] * 7 + ["paris"] * 9)                  # not unanimous on samples 1-8? 7 wrong + 1 right -> not unanimous
    terse[12]["samples"][0]["text"] = "no answer line"
    cot = [row(f"mixed_p{i:03d}", "paris", ["paris"] * 16, long_cot=True) for i in range(100)]
    write(pr, tag, "mixed", "direct", terse)
    write(pr, tag, "mixed", "cot", cot)
pil = MA.pilot_section(pr)
v = pil[Q]
assert v["n_items"] == 100 and v["n_unanimous_wrong_terse_1_8_strict"] == 10 and v["unanimous_wrong_rate_strict"] == 0.1
assert abs(v["valid_terse"] - (1600 - 1) / 1600) < 1e-4 and v["valid_cot"] == 1.0 and v["reasoning_check"]["pass"] is True
blob = json.dumps(pil).lower()
assert "repair" not in blob and "broken" not in blob and "fate" not in blob and "maj_correct" not in blob
md = MA.pilot_md(pil)
assert "Not computed:" in md and "PASS" in md and "repaired" in md.lower().split("not computed:")[1][:60]
print("pilot ok")

# ------------------------------------------------------------------ blind audit: make / score
auroot = os.path.join(td, "runs_AUDIT")
for tag in (Q, L):
    terse, cot = [], []
    for i in range(60):
        item = f"mixed_a{i:03d}"
        # each item: a distinct wrong answer per model; the Llama judge will accept every third one
        wrong = [f"w{tag[:1]}{i}"] * 16
        terse.append(row(item, "paris", wrong))
        cot.append(row(item, "paris", wrong, long_cot=True))
    write(auroot, tag, "mixed", "direct", terse)
    write(auroot, tag, "mixed", "cot", cot)
verd = {}
for tag in (Q, L):
    for i in range(60):
        verd.setdefault(f"mixed:a{i:03d}", {})[f"w{tag[:1]}{i}".lower()] = "correct" if i % 3 == 0 else ("ambiguous" if i % 3 == 1 else "incorrect")
cache = {"judge_model": "x", "prompt_version": "v2", "verdicts": verd, "fams": {}}
cp = os.path.join(td, "judge_cache.json")
json.dump(cache, open(cp, "w"))
loaded = exp1._discover_runs([auroot])
pop = AU.population(loaded, cache)
assert {k: len(v) for k, v in pop.items()} == {("Qwen2.5", "C"): 20, ("Qwen2.5", "I"): 40, ("Llama", "C"): 20, ("Llama", "I"): 40}      # ambiguous counts as 'judge incorrect'
out_dir = os.path.join(td, "audit")
r_ = subprocess.run([sys.executable, "runs_combined/mechanism/mixed_audit.py", "make", "--mixed_root", auroot, "--judge_cache", cp, "--out_dir", out_dir], capture_output=True, text=True)
assert r_.returncode == 0, r_.stderr[-500:]
lab = list(csv.DictReader(open(os.path.join(out_dir, "mixed_blind_audit.csv"), encoding="utf-8-sig")))
key = list(csv.DictReader(open(os.path.join(out_dir, "mixed_blind_audit_KEY.csv"), encoding="utf-8-sig")))
assert len(lab) == len(key) == 60 and list(lab[0]) == ["row", "question", "gold_value", "gold_aliases", "model_answer", "hand_label"]
assert all(r["hand_label"] == "" for r in lab) and not any(c in lab[0] for c in ("judge_verdict", "answering_family", "stratum"))        # the labelling file shows no key column
assert sorted(set(zip((k["answering_family"] for k in key), (k["judge_verdict"] == "correct" for k in key)))) == sorted([("Llama", False), ("Llama", True), ("Qwen2.5", False), ("Qwen2.5", True)])
from collections import Counter
cnt = Counter((k["answering_family"], k["judge_verdict"] == "correct") for k in key)
assert set(cnt.values()) == {15}
strata = json.load(open(os.path.join(out_dir, "mixed_blind_audit_strata.json")))
assert strata["population"] == {"Qwen2.5|C": 20, "Qwen2.5|I": 40, "Llama|C": 20, "Llama|I": 40} and strata["seed"] == AU.SEED
r_b = subprocess.run([sys.executable, "runs_combined/mechanism/mixed_audit.py", "make", "--mixed_root", auroot, "--judge_cache", cp, "--out_dir", os.path.join(td, "audit2")], capture_output=True, text=True)
assert open(os.path.join(td, "audit2", "mixed_blind_audit.csv"), encoding="utf-8-sig").read() == open(os.path.join(out_dir, "mixed_blind_audit.csv"), encoding="utf-8-sig").read()   # seeded: identical
# score: hand labels agree with the judge except for a chosen number of false accepts
kd = {int(k["row"]): k for k in key}


def label_file(fa_rows, fr_rows, path):
    """judge-correct rows: hand 'incorrect' for the first fa_rows per family (false accepts), else 'correct'; judge-incorrect rows: hand 'correct' for the first fr_rows per family."""
    seen = Counter()
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(lab[0]))
        w.writeheader()
        for r in lab:
            k = kd[int(r["row"])]
            c = k["judge_verdict"] == "correct"
            seen[(k["answering_family"], c)] += 1
            n = seen[(k["answering_family"], c)]
            r = dict(r)
            r["hand_label"] = (("incorrect" if n <= fa_rows else "correct") if c else ("correct" if n <= fr_rows else "incorrect"))
            w.writerow(r)


p1 = os.path.join(td, "labels_fa.csv")
label_file(3, 0, p1)                                                                    # 3 of 15 judge-correct rows per family are false accepts (20%), no false rejects
s = subprocess.run([sys.executable, "runs_combined/mechanism/mixed_audit.py", "score", "--labels", p1, "--key", os.path.join(out_dir, "mixed_blind_audit_KEY.csv"),
                    "--strata", os.path.join(out_dir, "mixed_blind_audit_strata.json")], capture_output=True, text=True)
assert s.returncode == 0, s.stderr[-500:]
sc = json.load(open(p1.replace(".csv", "_score.json")))
a_, N_c, N_i = 3 / 15, 20, 40
fp, tn = 2 * N_c * a_, 2 * N_i * 1.0                                                     # judge-incorrect rows are all hand-incorrect (b = 1)
assert abs(sc["weighted_false_accept"] - fp / (fp + tn)) < 1e-9 and abs(sc["precision"] - (1 - a_)) < 1e-9 and sc["false_reject"] == 0
assert sc["main_grader"] == "v2+judge" and sc["false_accept_ci95"][0] <= sc["weighted_false_accept"] <= sc["false_accept_ci95"][1]       # 8 / 88 = 9.1% <= 10%
p2 = os.path.join(td, "labels_fa2.csv")
label_file(8, 0, p2)                                                                     # 8 of 15 -> weighted false-accept 21 / 101 -> above 10%
subprocess.run([sys.executable, "runs_combined/mechanism/mixed_audit.py", "score", "--labels", p2, "--key", os.path.join(out_dir, "mixed_blind_audit_KEY.csv"),
                "--strata", os.path.join(out_dir, "mixed_blind_audit_strata.json")], capture_output=True, text=True)
sc2 = json.load(open(p2.replace(".csv", "_score.json")))
assert sc2["weighted_false_accept"] > 0.10 and sc2["main_grader"] == "v2" and sc2["hand_labels"]["incorrect"] > 0
# the unweighted rate would differ: weighting by the population is what the rule uses (judge-incorrect rows are twice as common here)
unw = (2 * 8) / (2 * 8 + 2 * 15)
assert abs(sc2["weighted_false_accept"] - unw) > 0.01
# ambiguous: counted NOT correct by default; the sensitivity counts it as correct
p3 = os.path.join(td, "labels_amb.csv")
label_file(0, 0, p3)
rows_ = list(csv.DictReader(open(p3, encoding="utf-8-sig")))
for r in rows_:
    if kd[int(r["row"])]["judge_verdict"] == "correct":
        r["hand_label"] = "ambiguous"
with open(p3, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(lab[0]))
    w.writeheader()
    w.writerows(rows_)
subprocess.run([sys.executable, "runs_combined/mechanism/mixed_audit.py", "score", "--labels", p3, "--key", os.path.join(out_dir, "mixed_blind_audit_KEY.csv"),
                "--strata", os.path.join(out_dir, "mixed_blind_audit_strata.json")], capture_output=True, text=True)
sc3 = json.load(open(p3.replace(".csv", "_score.json")))
assert sc3["weighted_false_accept"] > 0.10 and sc3["main_grader"] == "v2" and sc3["ambiguous_counted_correct"]["weighted_false_accept"] == 0
# an incomplete label file stops
rows_[0]["hand_label"] = ""
with open(p3, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(lab[0]))
    w.writeheader()
    w.writerows(rows_)
bad = subprocess.run([sys.executable, "runs_combined/mechanism/mixed_audit.py", "score", "--labels", p3, "--key", os.path.join(out_dir, "mixed_blind_audit_KEY.csv"),
                      "--strata", os.path.join(out_dir, "mixed_blind_audit_strata.json")], capture_output=True, text=True)
assert bad.returncode != 0 and "hand_label" in (bad.stderr + bad.stdout)
# too few pairs in a stratum stops
fewroot = os.path.join(td, "runs_few")
fake_model(fewroot, Q, n_sel=5, n_ctrl=2, n_other=2, hops=False)
fake_model(fewroot, L, n_sel=5, n_ctrl=2, n_other=2, hops=False)
fc = {"verdicts": {"mixed:s000": {"wrongville": "correct"}}}
json.dump(fc, open(os.path.join(td, "few.json"), "w"))
bad2 = subprocess.run([sys.executable, "runs_combined/mechanism/mixed_audit.py", "make", "--mixed_root", fewroot, "--judge_cache", os.path.join(td, "few.json"), "--out_dir", os.path.join(td, "a3")],
                      capture_output=True, text=True)
assert bad2.returncode != 0 and "STOP" in (bad2.stderr + bad2.stdout)
print("audit make / score ok")

# ------------------------------------------------------------------ CLI
cli = subprocess.run([sys.executable, "runs_combined/mechanism/mixed_analysis.py", "--pilot_root", pr, "--out_md", os.path.join(td, "pilot.md")], capture_output=True, text=True)
assert cli.returncode == 0 and "reported quantities only" in open(os.path.join(td, "pilot.md"), encoding="utf-8").read()
pj = json.load(open(os.path.join(td, "pilot.json")))
assert set(pj[Q]) >= {"valid_terse", "valid_cot", "unanimous_wrong_rate_strict", "reasoning_check"}
print("cli ok")
print("ALL MIXED ANALYSIS TESTS PASSED")
