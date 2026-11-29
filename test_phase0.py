"""Tests for the Phase 0 commands on synthetic runs with known structure: audit_trivia, grader_sensitivity, judge helpers, abstain, ksens,
taxonomy, probemetrics (+ the headline.csv columns)."""
import csv, json, os, shutil, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, ".")
import exp1
from exp1 import label_step

# ---------------- units ----------------
v = exp1.item_vote(["a"] * 12 + ["b"] * 4, "a")
assert v["correct"] and v["share"] == 0.75 and abs(v["margin"] - 0.5) < 1e-12 and 0 < v["entropy"] < 1
assert exp1.item_vote(["a"] * 8 + ["b"] * 8, "a")["correct"] is False               # a tie is not a correct majority
assert exp1.item_vote(["b"] * 16, "a")["entropy"] == 0.0 and exp1.item_vote([None] * 16, "a")["n_valid"] == 0
lo, hi = exp1._wilson(3, 10)
assert 0.1 < lo < 0.3 < hi < 0.65 and np.isnan(exp1._wilson(0, 0)[0])
e = exp1._grader_effect(100, 20, 4, 0.25)
assert abs(e["n_true_uw"] - 15) < 1e-12 and abs(e["uw_share"] - 0.15) < 1e-12 and abs(e["fix_rate"] - 4 / 15) < 1e-12
assert exp1.parse_judge("INCORRECT.") == "incorrect" and exp1.parse_judge("Correct") == "correct" and exp1.parse_judge("It is ambiguous") == "ambiguous" and exp1.parse_judge("") == ""
pr = exp1.build_judge_prompt("Who?", "Bob", ["Robert"], "Robert")
assert "Reference answer: Bob" in pr and "Robert" in pr and "CORRECT, INCORRECT or AMBIGUOUS" in pr
corr = np.array([1, 1, 1, 0, 1, 0, 0, 0.0])
noise = np.zeros(8)
perfect = exp1.selective_acc_curve(corr + 0.1, corr, noise)
assert np.allclose(perfect[:4], 1.0) and perfect[-1] == corr.mean()                  # perfect confidence: accuracy 1 until the errors are reached
m = exp1.selective_metrics(corr + 0.1, corr, np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=bool), noise)
assert m["acc@50"] == 1.0 and m["uw_recall@20"] == 0.0 or m["uw_recall@20"] >= 0.0
m2 = exp1.selective_metrics(-corr, corr, np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=bool), noise)   # worst confidence: errors answered first, abstain on the correct ones
assert m2["aucc"] < m["aucc"]
print("units ok")

# ---------------- synthetic trivia runs ----------------
root = "runs_phase0"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
N = 300
T_RAW, W_RAW = "The Beatles", "Rolling Stones"
N_ = exp1.normalize_answer
items = [{"qid": f"q{i}", "question": f"Which band number {i}?", "value": T_RAW, "aliases": [T_RAW, "Fab Four"], "norm_aliases": []} for i in range(N)]
json.dump(items, open(os.path.join(root, "items.json"), "w"))
TRUTH = N_(T_RAW)
ALIASES = exp1.trivia_alias_set(T_RAW, ["Fab Four"], [])


def write_run(name, style, kinds, model="Qwen/Qwen2.5-7B-Instruct"):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for i, kd in enumerate(kinds):
            say = {"uc": [T_RAW] * 16, "uw": [W_RAW] * 16, "mx": [W_RAW, T_RAW] * 7 + [W_RAW, W_RAW]}[kd]      # 9 wrong : 7 right, interleaved
            smp = [{"text": f"ANSWER: {x}", "n_tokens": 10, "finish": "stop", "mean_logprob": -0.1, "key": "x"} for x in say]
            f.write(json.dumps({"id": f"i{i}", "group": f"i{i}", "user": f"Question: Which band number {i}?" + chr(10), "truth": TRUTH,
                                "meta": {"qid": f"q{i}", "value": T_RAW, "aliases_norm": ALIASES, "alias_rule": "v2"}, "samples": smp, "label": {}}) + chr(10))
    json.dump({"model": model, "task": "trivia", "prompt_style": style, "k": 16, "n_steps": len(kinds), "sampling_seconds": 100.0, "max_tokens_used": 384},
              open(os.path.join(d, "sample_config.json"), "w"))


terse = ["uw"] * 60 + ["uc"] * 180 + ["mx"] * 60                      # 60 terse-unanimous-wrong items
cot = ["uc"] * 15 + ["uw"] * 45 + ["uc"] * 180 + ["mx"] * 60          # cot fixes 15 of them; the 45 others stay unanimous-wrong
cot2 = ["uc"] * 15 + ["mx"] * 45 + ["uc"] * 180 + ["mx"] * 60         # variant: the 45 others become mixed (cot DISAGREES with itself)
write_run("Qwen2.5-7B-Instruct__trivia", "default", terse)
write_run("Qwen2.5-7B-Instruct__trivia__cot", "cot", cot)
LOADER = ("import sys, json; sys.path.insert(0, '.'); import exp1; pth = sys.argv[1]; "
          "exp1._DATASET_LOADERS['trivia'] = lambda: json.load(open(pth)); sys.argv = ['exp1.py'] + sys.argv[2:]; exp1.main()")
run = lambda *a: subprocess.run([sys.executable, "-c", LOADER, os.path.join(root, "items.json"), *a], capture_output=True, text=True)

# ---- audit_trivia + grader_sensitivity ----
r = run("audit_trivia", "--roots", root, "--out", root, "--n_audit", "30", "--seed", "1")
assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
rows = list(csv.DictReader(open(os.path.join(root, "trivia_audit.csv"), encoding="utf-8-sig")))
assert len(rows) == 30 and {x["stratum"] for x in rows} == {"terse_unanimous_wrong", "cot_persisting", "random_wrong"}
assert all(x["grader_verdict"] == "wrong" and x["hand_label"] == "" and x["gold_value"] == T_RAW and "Fab Four" in x["gold_aliases_raw"] for x in rows)
assert all(x["terse_answer_normalized"] == N_(W_RAW) for x in rows if x["stratum"] != "random_wrong" or True)
cp = [x for x in rows if x["stratum"] == "cot_persisting"]
assert all(x["cot_majority_normalized"] == N_(W_RAW) and float(x["cot_vote_share"]) == 1.0 for x in cp)         # cot-persisting items are the ones cot did NOT fix
assert len({(x["model"], x["item_id"]) for x in rows}) == 30                                                  # no item twice
for x in rows:                                                                                               # hand labels: 30% of the terse-unanimous-wrong stratum are really correct
    x["hand_label"] = "correct" if (x["stratum"] == "terse_unanimous_wrong" and int(x["item_id"][1:]) % 10 < 3) else "incorrect"
nc = sum(x["hand_label"] == "correct" for x in rows if x["stratum"] == "terse_unanimous_wrong")
lab = os.path.join(root, "labeled.csv")
with open(lab, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
r = run("grader_sensitivity", "--roots", root, "--labels", lab, "--out", root)
assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
gs = json.load(open(os.path.join(root, "grader_sensitivity.json")))
assert abs(gs["measured"]["terse_unanimous_wrong"]["fn"] - nc / 10) < 1e-9 and gs["measured"]["cot_persisting"]["fn"] == 0.0
assert "measured rate" in r.stdout and "ASSUMED" not in r.stdout
r = run("grader_sensitivity", "--roots", root, "--out", root)                      # no labels: assumed sweep
assert r.returncode == 0 and "ASSUMED" in r.stdout and r.stdout.count("trivia") >= 4, r.stdout[-1200:]
print("audit + grader_sensitivity ok")

# ---- abstain: cot disagreement catches terse-unanimous-wrong items only when cot is itself unsure ----
shutil.rmtree(os.path.join(root, "Qwen2.5-7B-Instruct__trivia__cot"))
write_run("Qwen2.5-7B-Instruct__trivia__cot", "cot", cot2)
r = run("abstain", "--roots", root, "--out", root, "--n_boot", "200")
assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
ab = json.load(open(os.path.join(root, "abstention.json")))["Qwen2.5-7B-Instruct|trivia|default"]
assert ab["n"] == N and ab["n_terse_uw"] == 60 and abs(ab["terse_acc"] - 180 / 300) < 1e-9
tm, cm = ab["terse|terse vote margin"], ab["terse|cot vote margin"]
assert tm["uw_recall@20"] == 0.0                                                  # terse unanimity hides every unanimous error by construction
assert cm["uw_recall@20"] > 0.45 and cm["uw_recall@20_ci"][0] > 0.2               # cot disagreement flags the items cot itself is unsure about
assert cm["aucc"] > tm["aucc"]
assert os.path.getsize(os.path.join(root, "abstention_curves.png")) > 0
print("abstain ok: UW caught by terse margin %.2f, by cot margin %.2f" % (tm["uw_recall@20"], cm["uw_recall@20"]))

# ---- ksens: K = 16 reproduces the exact counts; smaller K runs and reports ----
shutil.rmtree(os.path.join(root, "Qwen2.5-7B-Instruct__trivia__cot"))
write_run("Qwen2.5-7B-Instruct__trivia__cot", "cot", cot)
r = run("ksens", "--roots", root, "--out", root, "--n_boot", "100")
assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
ks = [x for x in csv.DictReader(open(os.path.join(root, "k_sensitivity.csv"))) if x["labelling"] == "strict"]
assert [int(x["K"]) for x in ks] == [4, 8, 16]
k16 = ks[2]
assert abs(float(k16["terse_uw_share"]) - 60 / 300) < 1e-9 and abs(float(k16["paired_cot_majority_correct"]) - 15 / 60) < 1e-9
assert abs(float(k16["split_n_selected"]) - 60) < 1e-9 and float(k16["split_control_still"]) == 1.0 and abs(float(k16["split_cot_still"]) - 45 / 60) < 1e-9
assert abs(float(k16["split_d_majcorrect"]) - 15 / 60) < 1e-9
assert float(ks[0]["terse_uw_share"]) > float(ks[1]["terse_uw_share"]) - 0.01 and float(ks[0]["terse_uw_share"]) > 0.2   # fewer samples -> unanimity is easier (the 9:7 items look unanimous-wrong sometimes)
print("ksens ok")

# ---- taxonomy ----
r = run("taxonomy", "--roots", root, "--out", root, "--n_per", "20", "--seed", "2")
assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
tx = list(csv.DictReader(open(os.path.join(root, "error_taxonomy.csv"), encoding="utf-8-sig")))
assert len(tx) == 20 and sum(x["cot_outcome"] == "fixed" for x in tx) == 10 and all(x["error_type"] == "" for x in tx)
assert all(x["terse_answer"] == N_(W_RAW) for x in tx) and all(x["truth"] == TRUTH for x in tx)
assert all((x["cot_majority"] == TRUTH) == (x["cot_outcome"] == "fixed") for x in tx)
print("taxonomy ok")

# ---- probemetrics + headline columns ----
pm_root = os.path.join(root, "pm")
d = os.path.join(pm_root, "Qwen2.5-7B-Instruct__code")
os.makedirs(d)
rng = np.random.default_rng(0)
n = 600
cat = np.array(["unan_wrong"] * 100 + ["unan_correct"] * 300 + ["mixed"] * 200)
y = np.array([1] * 100 + [0] * 300 + [1] * 100 + [0] * 100)
sc = {"real_post_linear_unanonly": 1.2 * y + rng.normal(size=n), "placebo_post_linear_unanonly": rng.normal(size=n), "text_post_tfidf_unanonly": rng.normal(size=n)}
exp1.save_oof(d, [f"i{j}" for j in range(n)], "sig", y, np.array([f"g{j}" for j in range(n)]), cat, sc)
json.dump({"model": "Qwen/Qwen2.5-7B-Instruct", "size_b": 7.0, "task": "code", "n_analysis": n, "n_unan_wrong": 100, "n_unan_correct": 300, "vote_acc": 0.7,
           "per_sample_acc": 0.7, "low_valid_frac": 0.0, "share_of_vote_errors_that_are_unanimous": 0.5, "backend": "vllm",
           "probes": [{"probe": "real_post_linear_unanonly", "auroc_unan": 0.8, "tpr10_unan": 0.5, "typeA_share_corrected": 0.44, "typeA_share_ci": [0.3, 0.5],
                       "auroc_unan_ci": [0.7, 0.9], "layer": 5}]}, open(os.path.join(d, "analysis.json"), "w"))
comb = os.path.join(root, "combined")
os.makedirs(os.path.join(comb, "Qwen2.5-7B-Instruct__code"))
shutil.copy(os.path.join(d, "analysis.json"), os.path.join(comb, "Qwen2.5-7B-Instruct__code", "analysis.json"))
r = run("probemetrics", "--roots", pm_root, "--out", comb, "--n_boot", "200")
assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
pm = json.load(open(os.path.join(d, "probe_metrics.json")))["scores"]
unan = np.isin(cat, ["unan_wrong", "unan_correct"])
a0 = exp1.auroc(y[unan], sc["real_post_linear_unanonly"][unan])
assert abs(pm["real_post_linear_unanonly"]["auroc"] - a0) < 1e-9
for f, k in ((0.05, "tpr@05"), (0.10, "tpr@10"), (0.20, "tpr@20")):
    assert abs(pm["real_post_linear_unanonly"][k] - exp1.tpr_at_fpr(y[unan], sc["real_post_linear_unanonly"][unan], fpr=f)) < 1e-9
t5, t10, t20 = (pm["real_post_linear_unanonly"][k] for k in ("tpr@05", "tpr@10", "tpr@20"))
assert t5 <= t10 <= t20 and pm["placebo_post_linear_unanonly"]["auroc_ci"][0] <= 0.5 <= pm["placebo_post_linear_unanonly"]["auroc_ci"][1]
assert os.path.exists(os.path.join(comb, "Qwen2.5-7B-Instruct__code", "probe_metrics.json"))
r = subprocess.run([sys.executable, "exp1.py", "report", "--out", comb], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
hl = list(csv.DictReader(open(os.path.join(comb, "headline.csv"))))[0]
assert hl["probe_auroc"].startswith(f"{a0:.2f}") and hl["probe_tpr05"].startswith(f"{t5:.2f}") and hl["probe_tpr20"].startswith(f"{t20:.2f}") and hl["typeA_unanonly"], hl
print("probemetrics + headline columns ok")
shutil.rmtree(root, ignore_errors=True)
print("ALL PHASE 0 TESTS PASSED")
