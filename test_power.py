"""Tests for `power` (equal-power, class-balanced re-estimation of decodability) and `trivia_proxy` (within-task variation with answer knownness)
on synthetic data with planted truth."""
import csv, json, os, shutil, subprocess, sys
import numpy as np

sys.path.insert(0, ".")
import exp1

root = "runs_power"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
rng = np.random.default_rng(0)

# ---------------- power: task A has a decodable signal, task B has none; B has fewer items ----------------
L, D = 3, 24


def make_run(model, task, n_uw, n_uc, n_mx, signal, seed):
    r = np.random.default_rng(seed)
    d = os.path.join(root, f"{model}__{task}")
    os.makedirs(d)
    cats = ["unan_wrong"] * n_uw + ["unan_correct"] * n_uc + ["mixed"] * n_mx
    perm = r.permutation(len(cats))
    cats = [cats[i] for i in perm]
    n = len(cats)
    ids = [f"{task}_{i}" for i in range(n)]
    rows = [{"id": ids[i], "group": f"g{i // 2}", "label": {"category": c, "majority": "w" if c != "unan_correct" else "t", "majority_correct": c == "unan_correct",
                                                       "n_samples": 16, "n_valid": 16}, "samples": [], "truth": "t"} for i, c in enumerate(cats)]
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for x in rows:
            f.write(json.dumps(x) + chr(10))
    json.dump({"model": f"Qwen/{model}", "task": task, "prompt_style": "default", "k": 16, "n_steps": n}, open(os.path.join(d, "sample_config.json"), "w"))
    ar = exp1.analysis_rows(rows)
    sig = exp1.rows_signature(ar)
    y = np.array([1 if c == "unan_wrong" else 0 for c in cats])
    for prefix, sg in (("", signal), ("placebo_", 0.0)):
        H = r.normal(size=(n, L, D)).astype(np.float16)
        H[:, 1, 0] = (sg * y + r.normal(size=n)).astype(np.float16)
        np.save(os.path.join(d, f"{prefix}post.npy"), H)
        json.dump({"ids": ids, "sig": sig}, open(os.path.join(d, f"{prefix}post_ids.json"), "w"))
    json.dump({"ids": ids, "sig": sig}, open(os.path.join(d, "hidden_ids.json"), "w"))
    probes = [{"probe": "real_post_linear_unanonly", "auroc_unan": 0.9, "typeA_share_corrected": 0.5, "typeA_share_ci": [0.4, 0.6], "auroc_unan_ci": [0.8, 0.95], "layer": 1},
              {"probe": "placebo_post_linear_unanonly", "auroc_unan": 0.5, "typeA_share_corrected": 0.0, "layer": 1}]
    json.dump({"model": f"Qwen/{model}", "task": task, "probes": probes}, open(os.path.join(d, "analysis.json"), "w"))


make_run("QW", "code", 100, 150, 50, signal=2.5, seed=1)          # decodable, plenty of items
make_run("QW", "gsm8k", 60, 90, 50, signal=0.0, seed=2)           # NOT decodable, fewest items -> sets the balanced target (60 / 90)
r = subprocess.run([sys.executable, "exp1.py", "power", "--roots", root, "--out", root, "--n_draws", "6", "--boot_per_draw", "20"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
res = json.load(open(os.path.join(root, "equal_power.json")))
a, b = res["QW|code"], res["QW|gsm8k"]
assert a["target"] == b["target"] == [60, 90], (a["target"], b["target"])                    # both tasks down-sampled to the same counts
assert a["n_uw_full"] == 100 and b["n_uw_full"] == 60 and a["n_uc_full"] == 150
print("code AUROC %.3f [%.3f, %.3f]; gsm8k %.3f [%.3f, %.3f]" % (a["real"]["auroc"], *a["real"]["auroc_ci"], b["real"]["auroc"], *b["real"]["auroc_ci"]))
assert a["real"]["auroc"] > 0.85 and a["real"]["auroc_ci"][0] > 0.75
assert b["real"]["auroc_ci"][0] <= 0.5 <= b["real"]["auroc_ci"][1] and abs(b["real"]["auroc"] - 0.5) < 0.12
for t in (a, b):
    assert t["placebo"]["auroc_ci"][0] <= 0.5 <= t["placebo"]["auroc_ci"][1]                    # the random-weight placebo stays at chance
d = res["QW|code-minus-gsm8k"]
assert d["delta_auroc"] > 0.3 and d["delta_ci"][0] > 0, d                                       # at equal power the planted gap is recovered
assert "gsm8k CLEARLY less decodable" in r.stdout
rows = list(csv.DictReader(open(os.path.join(root, "equal_power.csv"))))
assert {(x["task"], x["kind"]) for x in rows} == {("code", "real"), ("code", "placebo"), ("gsm8k", "real"), ("gsm8k", "placebo")}
print("power ok")

# ---------------- trivia_proxy: accuracy and decodability planted to increase with the number of accepted aliases ----------------
N_ = exp1.normalize_answer
n_items = 900
items, alias_n = [], rng.integers(2, 31, size=n_items)
for i in range(n_items):
    items.append({"qid": f"q{i}", "question": f"Which thing number {i}?", "value": f"Ans {i}", "aliases": [f"Ans {i}"] + [f"alt {i} {j}" for j in range(alias_n[i] - 1)], "norm_aliases": []})
json.dump(items, open(os.path.join(root, "items.json"), "w"))
TR = {}
cats, y, kinds_t, kinds_c = [], [], [], []
for i in range(n_items):
    p_ok = alias_n[i] / 35.0
    u = rng.random()
    k = "uc" if u < p_ok else ("uw" if rng.random() < 0.6 else "mx")
    kinds_t.append(k)
    kinds_c.append("uc" if (k == "uw" and rng.random() < 0.3) else k)


def write_run(name, style, kinds, model="Qwen/Qwen2.5-7B-Instruct"):
    d = os.path.join(root, name)
    os.makedirs(d)
    rowsw = []
    for i, kd in enumerate(kinds):
        truth = N_(f"Ans {i}")
        say = {"uc": [f"Ans {i}"] * 16, "uw": ["Wrong"] * 16, "mx": ["Wrong", f"Ans {i}"] * 7 + ["Wrong", "Wrong"]}[kd]
        smp = [{"text": f"ANSWER: {x}", "n_tokens": 5, "finish": "stop", "mean_logprob": -0.1, "key": "x"} for x in say]
        aliases_norm = exp1.trivia_alias_set(f"Ans {i}", items[i]["aliases"], [])
        keys = [truth if x == f"Ans {i}" else "wrong" for x in say]
        rowsw.append({"id": f"i{i}", "group": f"i{i}", "user": f"Question: Which thing number {i}?" + chr(10), "truth": truth, "samples": smp,
                      "meta": {"qid": f"q{i}", "value": f"Ans {i}", "aliases_norm": aliases_norm, "alias_rule": "v2"}, "label": exp1.label_step(keys, truth, 12)})
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for x in rowsw:
            f.write(json.dumps(x) + chr(10))
    json.dump({"model": model, "task": "trivia", "prompt_style": style, "k": 16, "n_steps": len(kinds), "sampling_seconds": 1.0, "max_tokens_used": 384},
              open(os.path.join(d, "sample_config.json"), "w"))
    return d, rowsw


dt, rows_t = write_run("Qwen2.5-7B-Instruct__trivia", "default", kinds_t)
write_run("Qwen2.5-7B-Instruct__trivia__cot", "cot", kinds_c)
ar = exp1.analysis_rows(rows_t)
cat = np.array([x["label"]["category"] for x in ar])
yv = np.array([0 if x["label"]["majority_correct"] else 1 for x in ar])
aidx = np.array([alias_n[int(x["id"][1:])] for x in ar], dtype=float)
score = yv * (aidx / 10.0) + rng.normal(size=len(ar))                         # decodable only when the answer has many aliases (well-known)
exp1.save_oof(dt, [x["id"] for x in ar], exp1.rows_signature(ar), yv, np.array([x["group"] for x in ar]), cat, {"real_post_linear_unanonly": score})
LOADER = ("import sys, json; sys.path.insert(0, '.'); import exp1; pth = sys.argv[1]; exp1._DATASET_LOADERS['trivia'] = lambda: json.load(open(pth)); "
          "sys.argv = ['exp1.py'] + sys.argv[2:]; exp1.main()")
r = subprocess.run([sys.executable, "-c", LOADER, os.path.join(root, "items.json"), "trivia_proxy", "--roots", root, "--out", root, "--n_boot", "300"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
pj = json.load(open(os.path.join(root, "trivia_proxy.json")))
k = "Qwen2.5-7B-Instruct|accepted aliases"
assert pj[k]["spearman_acc"] > 0.3 and pj[k]["spearman_acc_p"] < 0.01, pj[k]          # accuracy really tracks the proxy
tb = [x for x in csv.DictReader(open(os.path.join(root, "trivia_proxy.csv"))) if x["proxy"] == "accepted aliases"]
assert [x["tertile"] for x in tb] == ["low", "mid", "high"] and sum(int(x["n"]) for x in tb) == n_items
assert float(tb[2]["terse_acc"]) > float(tb[0]["terse_acc"]) + 0.15
assert float(tb[2]["auroc"]) > float(tb[0]["auroc"]) + 0.1, (tb[0]["auroc"], tb[2]["auroc"])         # decodability planted to rise with knownness
assert "decodability high - low tertile (AUROC): +" in r.stdout
print("trivia_proxy ok")
shutil.rmtree(root, ignore_errors=True)
print("ALL POWER / PROXY TESTS PASSED")
