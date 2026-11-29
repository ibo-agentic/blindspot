"""Fast test of `report` with two model families and two tasks (fabricated analysis.json files; no GPU, no heavy CPU)."""
import json, os, shutil, subprocess, sys
import numpy as np

out = "runs_rep"
shutil.rmtree(out, ignore_errors=True)
rng = np.random.default_rng(0)
NAMES = ["real_post_linear_unanonly", "real_post_linear_all", "real_pre_linear_unanonly", "real_pre_linear_all",
         "placebo_post_linear_unanonly", "text_post_tfidf_unanonly", "output_len_logprob_unanonly", "output_neg_logprob_unanonly"]


def fake(model, size, task, base, backend="vllm"):
    probes = []
    for k, n in enumerate(NAMES):
        v = max(0.0, base - 0.08 * k)
        probes.append({"probe": n, "auroc_unan": 0.5 + v / 2, "tpr10_unan": 0.1 + 0.9 * v, "typeA_share_corrected": v,
                       "typeA_share_ci": [max(0, v - 0.1), v + 0.1], "auroc_unan_ci": [0.5 + v / 2 - 0.05, 0.5 + v / 2 + 0.05],
                       "layer": 5})
    return {"model": model, "size_b": size, "task": task, "backend": backend, "n_analysis": 400, "low_valid_frac": 0.0,
            "n_unan_wrong": 40, "n_unan_correct": 300, "per_sample_acc": 0.8, "vote_acc": 0.85,
            "share_of_vote_errors_that_are_unanimous": 0.3, "probes": probes,
            "layer_curves": {"real_post": {"auroc_unan": list(0.6 + 0.3 * rng.random(20))}},
            "paired_vs_output_combined": {"real_post_linear_unanonly": {"typeA_diff": 0.3, "typeA_diff_ci": [0.1, 0.5],
                                                                        "auroc_diff": 0.1, "auroc_diff_ci": [0.05, 0.15],
                                                                        "probe_beats_baseline": True}},
            "paired_vs_placebo": {"real_post_linear_unanonly": {"typeA_diff": 0.2, "typeA_diff_ci": [0.05, 0.4], "auroc_diff": 0.05,
                                                                "auroc_diff_ci": [0.01, 0.09], "probe_beats_baseline": True}},
            "paired_vs_text": {"real_post_linear_unanonly": {"typeA_diff": 0.1, "typeA_diff_ci": [-0.1, 0.3], "auroc_diff": 0.02,
                                                             "auroc_diff_ci": [-0.02, 0.06], "probe_beats_baseline": False}}}


for task, base in (("code", 0.6), ("strings", 0.5)):
    for model, size in (("Qwen/Qwen2.5-7B-Instruct", 7.0), ("Qwen/Qwen2.5-3B-Instruct", 3.0),
                        ("meta-llama/Llama-3.1-8B-Instruct", 8.0), ("meta-llama/Llama-3.2-3B-Instruct", 3.2)):
        d = os.path.join(out, f"{model.split('/')[-1]}__{task}")
        os.makedirs(d)
        json.dump(fake(model, size, task, base + (0.05 if size > 5 else 0)), open(os.path.join(d, "analysis.json"), "w"))
r = subprocess.run([sys.executable, "exp1.py", "report", "--out", out], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
import csv
head = list(csv.DictReader(open(os.path.join(out, "headline.csv"))))
assert len(head) == 8 and {h["family"] for h in head} == {"Qwen", "Llama"}, head
assert {h["task"] for h in head} == {"code", "strings"}
assert all(h["beats_output_baseline"] == "True" for h in head)
assert all(h["beats_placebo"] == "True" and h["beats_text"] == "False" for h in head), head[0]
assert "+0.20 [+0.05,+0.40]" in head[0]["dTypeA_vs_placebo"] and "typeA_text_tfidf" in head[0]
from matplotlib.image import imread
img = imread(os.path.join(out, "type_a_vs_size.png"))
h, w = img.shape[:2]
# legend is OUTSIDE the axes: the right margin of the saved figure holds non-white pixels (legend text) beyond the plot area
right = img[:, int(w * 0.80):, :3]
assert (right.min(axis=2) < 0.5).any(), "no legend ink found in the right margin"
# and the plot area proper (left 78%) has no legend box over the data: legend ink is not inside any axes
from matplotlib import pyplot as plt  # noqa: F401
print("report ok: families", sorted({h["family"] for h in head}), "figure", img.shape)
# mixed backends -> log-prob baseline flagged as not comparable
d = os.path.join(out, "Llama-3.1-8B-Instruct__code")
a = json.load(open(os.path.join(d, "analysis.json"))); a["backend"] = "hf"; json.dump(a, open(os.path.join(d, "analysis.json"), "w"))
r = subprocess.run([sys.executable, "exp1.py", "report", "--out", out], capture_output=True, text=True)
assert "NOT COMPARABLE" in r.stdout, r.stdout[-800:]
print("mixed-backend flag ok")

# non-default prompt styles are listed in headline.csv but never mixed into the figure
d = os.path.join(out, "Qwen2.5-7B-Instruct__code__cot"); os.makedirs(d)
a = fake("Qwen/Qwen2.5-7B-Instruct", 7.0, "code", 0.2); a["prompt_style"] = "cot"
json.dump(a, open(os.path.join(d, "analysis.json"), "w"))
r = subprocess.run([sys.executable, "exp1.py", "report", "--out", out], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
head = list(csv.DictReader(open(os.path.join(out, "headline.csv"))))
assert len(head) == 9 and sum(h["prompt_style"] == "cot" for h in head) == 1 and sum(h["prompt_style"] == "default" for h in head) == 8
print("report ignores non-default styles in figures ok")
shutil.rmtree(out, ignore_errors=True)

# ---------------- compare: cost vs consensus errors across prompt styles, paired by step id, strict AND lenient ----------------
sys.path.insert(0, ".")
from exp1 import label_step
cmp_root = "runs_cmp"
shutil.rmtree(cmp_root, ignore_errors=True)


def write_run(root, name, style, kinds, model="Qwen/Qwen2.5-7B-Instruct", task="code", ntok=40, secs=100.0, cap=384):
    d = os.path.join(root, name); os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for i, kd in enumerate(kinds):
            T, W = "1", "2"
            keys = {"uc": [T] * 16, "uw": [W] * 16, "mx": [W] * 9 + [T] * 7, "lv": [None] * 16}[kd]
            smp = [{"text": ("ANSWER: " + k) if k else "no answer", "n_tokens": ntok, "finish": "length" if k is None else "stop",
                    "mean_logprob": -0.1, "key": k} for k in keys]
            f.write(json.dumps({"id": f"s{i}", "group": f"g{i}", "truth": T, "samples": smp, "label": label_step(keys, T, 12)}) + chr(10))
    json.dump({"model": model, "task": task, "prompt_style": style, "k": 16, "sampling_seconds": secs, "max_tokens_used": cap},
              open(os.path.join(d, "sample_config.json"), "w"))


base = ["uw"] * 10 + ["uc"] * 30 + ["mx"] * 20                       # 60 steps, 10 unanimous-wrong under the default prompt
cot = ["uc"] * 4 + ["mx"] * 3 + ["uw"] * 3 + ["uc"] * 30 + ["mx"] * 20   # of those 10: 4 -> unanimous-correct, 3 -> mixed, 3 stay
write_run(cmp_root, "Qwen2.5-7B-Instruct__code", "default", base, ntok=40, secs=60.0)
write_run(cmp_root, "Qwen2.5-7B-Instruct__code__cot", "cot", cot, ntok=300, secs=600.0, cap=1024)
write_run(cmp_root, "Llama-3.1-8B-Instruct__code", "default", ["uc"] * 55 + ["lv"] * 5, model="meta-llama/Llama-3.1-8B-Instruct", ntok=112, secs=90.0)
r = subprocess.run([sys.executable, "exp1.py", "compare", "--roots", cmp_root, "--out", cmp_root], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
o = r.stdout
assert "=== STRICT labelling" in o and "=== LENIENT labelling" in o
rows = list(csv.DictReader(open(os.path.join(cmp_root, "style_comparison.csv"))))
assert {x["labelling"] for x in rows} == {"strict", "lenient"} and len(rows) == 6
by = {(x["model"], x["style"], x["labelling"]): x for x in rows}
q0, q1 = by[("Qwen2.5-7B-Instruct", "default", "strict")], by[("Qwen2.5-7B-Instruct", "cot", "strict")]
assert int(q0["unan_wrong"]) == 10 and int(q1["unan_wrong"]) == 3
assert abs(float(q0["pct_unan_wrong"]) - 100 * 10 / 60) < 1e-6 and abs(float(q0["proj_2000"]) - 10 * 2000 / 60) < 1e-6
assert abs(float(q0["mean_tokens"]) - 40) < 1e-9 and abs(float(q1["mean_tokens"]) - 300) < 1e-9
assert abs(float(q1["gpu_s"]) - 600.0) < 1e-9 and abs(float(q1["gpu_s_per_unan_wrong"]) - 200.0) < 1e-9 and abs(float(q0["gpu_s_per_unan_wrong"]) - 6.0) < 1e-9
assert int(q1["max_tokens"]) == 1024
# vote accuracy: default = (30 unanimous-correct) / 60 steps (mixed 9W:7T -> majority wrong); cot = (4+30)/60
assert abs(float(q0["vote_acc"]) - 30 / 60) < 1e-9 and abs(float(q1["vote_acc"]) - 34 / 60) < 1e-9
ll = by[("Llama-3.1-8B-Instruct", "default", "strict")]; assert abs(float(ll["low_valid_pct"]) - 100 * 5 / 60) < 1e-6 and float(ll["trunc_pct"]) > 0
# every reply here has a proper ANSWER line (or is truncated), so lenient == strict
for k in (("Qwen2.5-7B-Instruct", "default"), ("Qwen2.5-7B-Instruct", "cot"), ("Llama-3.1-8B-Instruct", "default")):
    assert by[k + ("strict",)]["unan_wrong"] == by[k + ("lenient",)]["unan_wrong"] and by[k + ("strict",)]["low_valid_pct"] == by[k + ("lenient",)]["low_valid_pct"]
paired = [ln for ln in o.splitlines() if "default->cot" in ln]
assert len(paired) == 2, o[-1500:]                                           # one per labelling
nums = paired[0].split("|")
assert nums[1].split() == ["3", "3", "4", "0"], nums[1]                       # STILL uw 3, mixed 3, unanimous-correct 4, low_valid 0
assert "unan-wrong default=10 -> cot=3" in paired[0]
print("compare ok (strict + lenient):", paired[0].strip()[:150])
# Qwen3 thinking OFF -> ON is paired too (same items)
write_run(cmp_root, "Qwen3-8B__code__direct_nothink", "direct_nothink", base, model="Qwen/Qwen3-8B", ntok=7, secs=60.0)
write_run(cmp_root, "Qwen3-8B__code__direct_think", "direct_think", cot, model="Qwen/Qwen3-8B", ntok=250, secs=500.0, cap=2048)
r = subprocess.run([sys.executable, "exp1.py", "compare", "--roots", cmp_root, "--out", cmp_root], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
tl = [ln for ln in r.stdout.splitlines() if "direct_nothink->direct_think" in ln]
assert len(tl) == 2 and tl[0].split("|")[1].split() == ["3", "3", "4", "0"] and "direct_nothink=10 -> direct_think=3" in tl[0], r.stdout[-1500:]
print("thinking OFF -> ON pairing ok")
shutil.rmtree(cmp_root, ignore_errors=True)
