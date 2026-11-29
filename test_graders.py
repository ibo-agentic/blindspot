"""Tests for the trivia grader work: placeholder echo (strict invalid / lenient fallback), alias rule v1 / v2 and the v3 proposal (whole-word containment, year range),
time-dependent flags, the audit export (no vote-tie artefacts), grader_sensitivity with hand labels, and the `graders` command (side-by-side numbers, Type A re-fit)."""
import csv, json, os, shutil, subprocess, sys
import numpy as np

sys.path.insert(0, ".")
import exp1
N_ = exp1.normalize_answer
S = exp1.trivia_alias_set
NL = chr(10)

# ---------------- units ----------------
st = {"truth": "ankle", "meta": {"aliases_norm": S("Ankle", ["Ancle"])}}
assert exp1.trivia_parse("Ankle ANSWER: <short answer>", st) is None                         # strict: an echoed template is NOT an answer (before: the key 'short answer')
assert exp1.parse_answer("trivia", "Ankle ANSWER: <short answer>", st) is None
assert exp1.parse_answer("trivia", "Ankle ANSWER: <short answer>", st, lenient=True) == "ankle"                        # lenient: the text before the placeholder (same line)
assert exp1.parse_answer("trivia", "supercontinents" + NL + "ANSWER: <short answer>", {"truth": "continents", "meta": {"aliases_norm": ["continents"]}}, lenient=True) == "supercontinents"
assert exp1.parse_answer("trivia", "ANSWER: <short answer>", st, lenient=True) is None                                  # nothing before it: still invalid
assert exp1.parse_answer("gsm8k", "7 ANSWER: <number>", {}, lenient=True) == "7" and exp1.parse_answer("gsm8k", "ANSWER: <number>", {}) is None
assert exp1.parse_answer("trivia", "ANSWER: Ankle", st) == "ankle"
assert S("Apple (computers)", [], rule="v1") == ["apple computers"] and "apple" in S("Apple (computers)", [], rule="v2")                     # v1 = exact only
assert S("HMS Endurance", [], rule="v1") == ["hms endurance"] and "endurance" in S("HMS Endurance", [])
# v3
V3 = exp1.trivia_v3_accepts
for ans, gold in (("Operation Dynamo", "Dynamo"), ("River Aire", "Aire"), ("vertical integration", "Vertical"), ("HMS Royal Oak", "Royal Oak"), ("Violet Kray", "Violet")):
    assert V3(N_(ans), S(gold, [])), (ans, gold)
assert not V3(N_("Nigeria"), S("Niger", [])) and not V3(N_("Parisian"), S("Paris", []))                                # whole WORDS only
assert not V3("is it so", ["it"]) and V3("is itx so", ["itx"])                                                          # aliases shorter than 3 characters are ignored
assert V3(N_("Paris Texas"), S("Paris", []))                                                                            # a documented false accept: the containment rule cannot see this
rg = exp1.year_ranges(["1818-1848", "1914 to 1918", "1914-18", "no range", "1900-1500"])
assert (1818, 1848) in rg and (1914, 1918) in rg and not any(a == 1900 for a, _ in rg)
assert V3("1847", [], rg) and V3("born in 1916", [], rg) and not V3("1920", [], rg) and not V3("1817", [], rg) and V3("1818", [], rg) and V3("1848", [], rg)   # inclusive
assert [exp1.time_dependent(q) for q in ("Who is the current Australian prime minister?", "Who is the author of Hamlet?", "What is this year's Eurovision winner", "Which river runs through Leeds?")] \
    == ["strong", "weak", "strong", ""]
print("grader units ok")

# ---------------- fixture: 400 trivia items with planted grader disagreements ----------------
root = "runs_graders"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
NI = 400
items, kinds = [], []
for i in range(NI):
    k = "A" if i < 100 else "B" if i < 140 else "C" if i < 160 else "D"
    kinds.append(k)
    gold = {"A": f"Gold{i}", "B": f"Dynamo{i}", "C": f"Apple{i} (computers)", "D": f"Real{i}"}[k]
    q = f"Who is the current prime minister number {i}?" if i < 5 else f"Which thing number {i}?"
    items.append({"qid": f"q{i}", "question": q, "value": gold, "aliases": [gold], "norm_aliases": []})
json.dump(items, open(os.path.join(root, "items.json"), "w"))


def build_rows(cot):
    rows = []
    for i, k in enumerate(kinds):
        it = items[i]
        truth = N_(it["value"])
        aliases = S(it["value"], it["aliases"], [])
        gold_ans = it["value"]
        if cot:
            ans = gold_ans if (k != "A" or i < 20) else "Rolling Stones"           # cot fixes 20 of the 100 hard items and everything else
        else:
            ans = {"A": "Rolling Stones", "B": f"Operation Dynamo{i}", "C": f"apple{i}", "D": gold_ans}[k]
        texts = [f"ANSWER: {ans}"] * 16
        if not cot and k == "D" and 200 <= i < 210:
            texts = [f"{ans} ANSWER: <short answer>"] * 3 + [f"ANSWER: {ans}"] * 13          # 10 items echo the template in 3 of 16 samples
        smp = [{"text": t, "n_tokens": 8, "finish": "stop", "mean_logprob": -0.1, "key": "x"} for t in texts]
        step = {"truth": truth, "meta": {"aliases_norm": aliases}}
        keys = [exp1.trivia_parse(t, step) for t in texts]
        rows.append({"id": f"i{i}", "group": f"i{i}", "user": f"Question: {it['question']}" + NL, "truth": truth, "samples": smp,
                     "meta": {"qid": f"q{i}", "value": it["value"], "aliases_norm": aliases, "alias_rule": "v2"}, "label": exp1.label_step(keys, truth, 12)})
    return rows


def write_run(name, style, rows, model="Qwen/Qwen2.5-7B-Instruct"):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + NL)
    json.dump({"model": model, "task": "trivia", "prompt_style": style, "k": 16, "n_steps": len(rows), "sampling_seconds": 1.0, "max_tokens_used": 384},
              open(os.path.join(d, "sample_config.json"), "w"))
    return d


rows_t, rows_c = build_rows(False), build_rows(True)
dt = write_run("Qwen2.5-7B-Instruct__trivia", "default", rows_t)
write_run("Qwen2.5-7B-Instruct__trivia__cot", "cot", rows_c)
# hidden states with a signal for the labels of the MAIN grader (v2): items of kinds A and B are 'wrong' under v2
ar = exp1.analysis_rows(rows_t)
cat = np.array([r["label"]["category"] for r in ar])
y2 = (cat == "unan_wrong").astype(int)
assert int(y2.sum()) == 140 and len(ar) == NI                                                       # v2: A (100) + B (40) are unanimous-wrong, C is accepted by v2
rng = np.random.default_rng(0)
H = rng.normal(size=(len(ar), 3, 24)).astype(np.float16)
H[:, 1, 0] = (3.0 * y2 + rng.normal(size=len(ar))).astype(np.float16)
np.save(os.path.join(dt, "post.npy"), H)
sig = exp1.rows_signature(ar)
json.dump({"ids": [r["id"] for r in ar], "sig": sig}, open(os.path.join(dt, "post_ids.json"), "w"))
json.dump({"ids": [r["id"] for r in ar], "sig": sig}, open(os.path.join(dt, "hidden_ids.json"), "w"))
json.dump({"model": "Qwen/Qwen2.5-7B-Instruct", "task": "trivia", "probes": [{"probe": "real_post_linear_unanonly", "layer": 1}]}, open(os.path.join(dt, "analysis.json"), "w"))
LOADER = ("import sys, json; sys.path.insert(0, '.'); import exp1; pth = sys.argv[1]; exp1._DATASET_LOADERS['trivia'] = lambda: json.load(open(pth)); "
          "sys.argv = ['exp1.py'] + sys.argv[2:]; exp1.main()")
run = lambda *a: subprocess.run([sys.executable, "-c", LOADER, os.path.join(root, "items.json"), *a], capture_output=True, text=True)

# ---------------- the `graders` command: echo counts, time-dependent counts, side-by-side numbers ----------------
r = run("graders", "--roots", root, "--out", root, "--n_boot", "200")
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
out = r.stdout
assert "30 " in out and "10 / 400" in out, out[:900]                                                      # 10 items x 3 echoed templates = 30 samples, 10 steps
assert "strong 5" in out and "flagged total 5" in out
tab = json.load(open(os.path.join(root, "trivia_graders.json")))["table"]
get = lambda g, p, ex=False: next(x for x in tab if x["grader"] == g and x["parse"] == p and x["excl_time_dependent"] == ex)
v1, v2, v3 = get("v1", "strict"), get("v2", "strict"), get("v3", "strict")
assert (v1["n_unan_wrong"], v2["n_unan_wrong"], v3["n_unan_wrong"]) == (160, 140, 100), (v1["n_unan_wrong"], v2["n_unan_wrong"], v3["n_unan_wrong"])
assert abs(v1["cot_fixes"] - 80 / 160) < 1e-9 and abs(v2["cot_fixes"] - 60 / 140) < 1e-9 and abs(v3["cot_fixes"] - 20 / 100) < 1e-9
assert v3["terse_acc"] > v2["terse_acc"] > v1["terse_acc"]                                                  # looser grader = higher terse accuracy
ex = get("v2", "strict", True)
assert ex["items"] == NI - 5 and ex["n_unan_wrong"] == 140 - 5                                              # 5 'who is the current ...' items are excluded (all of them were unanimous-wrong)
# Type A is RE-FITTED per grader: v3 relabels the 40 'contains' items as correct although their hidden states look 'wrong'
assert v2["typeA"] is not None and v2["probe_auroc"] > 0.9 and v3["probe_auroc"] < v2["probe_auroc"] - 0.03, (v2["probe_auroc"], v3["probe_auroc"])
assert v1["probe_n_uw"] == 160 and v2["probe_n_uw"] == 140 and v3["probe_n_uw"] == 100
print("graders command ok: v1 / v2 / v3 unanimous-wrong", (v1["n_unan_wrong"], v2["n_unan_wrong"], v3["n_unan_wrong"]),
      "| probe AUROC v2 %.2f vs v3 %.2f" % (v2["probe_auroc"], v3["probe_auroc"]))
# lenient parsing recovers the 10 echo steps' samples: no steps change category here, but lenient is computed and reported
assert get("v2", "lenient")["items"] == NI

# ---------------- audit export: no vote-tie artefacts, new columns ----------------
# add a TIE item to the terse run: 8 samples gold, 8 samples wrong -> the item vote is not 'correct' but the displayed answer can be the gold
tie_row = json.loads(json.dumps(rows_t[300]))
tie_row["id"], tie_row["group"] = "itie", "itie"
tie_row["meta"]["qid"] = "q300"
for j, x in enumerate(tie_row["samples"]):
    x["text"] = "ANSWER: Real300" if j < 8 else "ANSWER: Wrong300"
rt2 = rows_t + [tie_row]
rc2 = rows_c + [dict(json.loads(json.dumps(rows_c[300])), id="itie", group="itie")]
for nm in ("Qwen2.5-7B-Instruct__trivia", "Qwen2.5-7B-Instruct__trivia__cot"):
    shutil.rmtree(os.path.join(root, nm))
dt = write_run("Qwen2.5-7B-Instruct__trivia", "default", rt2)
write_run("Qwen2.5-7B-Instruct__trivia__cot", "cot", rc2)
r = run("audit_trivia", "--roots", root, "--out", root, "--n_audit", "60", "--seed", "3")
assert r.returncode == 0, r.stdout[-1000:] + r.stderr[-1500:]
rows = list(csv.DictReader(open(os.path.join(root, "trivia_audit.csv"), encoding="utf-8-sig")))
assert all(x["item_id"] != "itie" for x in rows)                                                           # the tie item is NOT 'graded wrong'
assert {"terse_vote_distribution", "answer_graded_wrong", "time_dependent"} <= set(rows[0]) and all(x["answer_graded_wrong"] == "yes" for x in rows)

# ---------------- grader_sensitivity with hand labels ----------------
# label: kind B ('Operation Dynamo<i>' for 'Dynamo<i>') and C (apple) rows are 'correct' (false negatives), kind A rows 'incorrect'; one ambiguous
for x in rows:
    i = int(x["item_id"][1:])
    x["hand_label"] = "incorrect" if i < 100 else "correct"
rows[0]["hand_label"] = "ambiguous"
lab = os.path.join(root, "labeled.csv")
with open(lab, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
r = run("grader_sensitivity", "--roots", root, "--labels", lab, "--out", root)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
gs = json.load(open(os.path.join(root, "grader_sensitivity.json")))
print(r.stdout[r.stdout.index("hand labels"):][:1500])
ev = gs["versions"]
assert ev["v3"]["of_correct"] == ev["v3"]["fixes"] > 0, ev                          # v3 accepts every labelled-correct row here (the 'contains' kind) ...
assert ev["v3"]["wrongly_accepts"] == 0 and ev["v2"]["fixes"] == 0 and ev["v1"]["fixes"] == 0, ev      # ... and none of the labelled-incorrect ones; v1 / v2 fix nothing (rows were drawn from v2-wrong items)
assert "rows by kind" in r.stdout and "matching" in r.stdout
print("grader_sensitivity (labels) ok")
shutil.rmtree(root, ignore_errors=True)
print("ALL GRADER TESTS PASSED")
