import json, os, subprocess, sys, numpy as np
sys.path.insert(0, ".")
import exp1
from exp1 import build_steps, label_step
rng = np.random.default_rng(0)
out, task = "runs_syn", "mult"
d = os.path.join(out, "tiny__mult"); os.makedirs(d, exist_ok=True)
steps = build_steps(task, 600, 3)
kinds = []
with open(os.path.join(d, "samples.jsonl"), "w") as f:
    for s in steps:
        T, W = s["truth"], str(int(s["truth"]) + 1)
        u = rng.random()
        if u < 0.5:   keys, kind = [T]*16, "uc"
        elif u < 0.75: keys, kind = [W]*16, "uw"
        else:         keys, kind = [W]*9 + [T]*7, "mw"
        samples = [{"text": f"ANSWER: {k}", "n_tokens": 20, "finish": "stop", "mean_logprob": -0.1, "key": k} for k in keys]
        lab = label_step(keys, T, 12)
        f.write(json.dumps({**s, "samples": samples, "label": lab}) + "\n")
        kinds.append(kind)
json.dump({"backend": "synthetic", "k": 16}, open(os.path.join(d, "sample_config.json"), "w"))  # done-marker
run = lambda *a, check=True: subprocess.run([sys.executable, "exp1.py", *a, "--model", "./tiny", "--task", task, "--out", out],
                                            check=check, capture_output=True, text=True)
run("hidden"); run("hidden", "--placebo")           # real code path on tiny model (writes ids files + markers)
hid = json.load(open(os.path.join(d, "hidden_ids.json")))
ids = hid["ids"]
for fn in ("pre_ids.json", "post_ids.json", "placebo_pre_ids.json", "placebo_post_ids.json"):
    assert os.path.exists(os.path.join(d, fn)), fn
pre = np.load(os.path.join(d, "pre.npy")); print("hidden shape", pre.shape, "placebo exists", os.path.exists(os.path.join(d, "placebo_post.npy")))
assert pre.shape[0] == len(ids)
# Overwrite arrays with planted signal: Type A = every 2nd unanimous-wrong step (and all mixed-wrong) shifted on one axis at layer 2
n, L, D = len(ids), pre.shape[1], pre.shape[2]
H = rng.normal(size=(n, L, D)).astype(np.float16)
truthA = []
uw_seen = 0
for i, k in enumerate(kinds):
    if k == "mw": H[i, 2, 0] += 3.0
    if k == "uw":
        if uw_seen % 2 == 0: H[i, 2, 0] += 3.0; truthA.append(1)
        else: truthA.append(0)
        uw_seen += 1
for rep in ("pre", "post"):
    np.save(os.path.join(d, f"{rep}.npy"), H)
    np.save(os.path.join(d, f"placebo_{rep}.npy"), rng.normal(size=(n, L, D)).astype(np.float16))
planted = float(np.mean(truthA))
print("planted Type A share:", planted, "of", len(truthA), "unanimous-wrong")

# alignment guard: a stale / mismatched ids file must make analyze fail loudly
p_ids = os.path.join(d, "post_ids.json"); good = open(p_ids).read()
bad = json.loads(good); bad["sig"] = "deadbeef"; json.dump(bad, open(p_ids, "w"))
r = run("analyze", "--boot", "0", "--repeats", "1", check=False)
assert r.returncode != 0 and "different samples" in (r.stderr + r.stdout), "alignment guard did not fire"
open(p_ids, "w").write(good)
print("alignment guard ok")

r = run("analyze", "--boot", "1", "--repeats", "5"); print(r.stdout[-3600:])
a = json.load(open(os.path.join(d, "analysis.json")))
p = {x["probe"]: x for x in a["probes"]}

# 1. nested layer selection recovers the planted layer (chosen per outer fold, across all repeats)
for name in ("real_post_linear_all", "real_post_linear_unanonly", "real_pre_linear_all", "real_pre_linear_unanonly"):
    ch = [l for rep in p[name]["chosen_layers"] for l in rep]
    frac = np.mean([l == 2 for l in ch])
    print(f"{name}: nested chosen layers mode={p[name]['layer']} frac==2: {frac:.2f}")
    assert p[name]["layer"] == 2 and frac >= 0.8, (name, ch)
assert a["layer_curves"]["real_post"]["argmax_layer_all"] == 2
assert a["layer_curves"]["real_post"]["descriptive_only"]

# 2. chance-corrected share. Ceiling for this probe class ~0.47-0.48 (oracle labels give 0.47).
#    all-steps probe: bootstrap CI must cover the planted 0.5.
#    unanimous-only probe (HEADLINE): trained with Type-B rows labelled positive => label noise attenuates it.
#    It must be a LOWER bound (<= planted) and clearly above chance; coverage of 0.5 is NOT asserted (see report).
for name in ("real_post_linear_all", "real_post_linear_unanonly"):
    x = p[name]; lo, hi = x["typeA_share_ci"]
    print(f"{name}: typeA={x['typeA_share_corrected']:.3f} CI=[{lo:.3f},{hi:.3f}] planted={planted:.2f} "
          f"repeats mean={x['repeats']['typeA_mean']:.3f} sd={x['repeats']['typeA_sd']:.3f}")
    m = x["repeats"]["typeA_mean"]
    assert lo > 0.15 and m < planted + 0.1, (name, lo, m)
x = p["real_post_linear_all"]; assert x["typeA_share_ci"][0] <= planted <= x["typeA_share_ci"][1], "all-steps CI misses planted share"
assert p["real_post_linear_unanonly"]["typeA_share_ci"][1] <= planted + 0.05  # attenuated lower bound, never above the truth

# 3. placebo and text baselines ~ chance (typeA ~ 0), constant output baseline ~ chance thanks to random tie-breaking
for name in ("placebo_post_linear_unanonly", "placebo_post_linear_all", "text_post_tfidf_unanonly", "text_pre_tfidf_unanonly",
             "output_neg_logprob_unanonly", "output_length_unanonly"):
    t = p[name]["tpr10_unan"]; print(f"{name}: tpr10={t:.3f}")
    assert t < 0.25, (name, t)
assert "output_len_logprob_unanonly" in p and "output_len_logprob_all" in p, "combined output baseline missing"
assert p["output_len_logprob_unanonly"]["tpr10_unan"] < 0.25
# paired comparison: planted probe must beat the (uninformative, constant) combined baseline with CI above 0
pv = a["paired_vs_output_combined"]["real_post_linear_all"]
print("paired vs combined output baseline:", pv)
assert pv["auroc_diff_ci"][0] > 0 and pv["typeA_diff_ci"][0] > 0 and pv["probe_beats_baseline"] is True
assert a["paired_vs_output_combined"]["real_post_linear_unanonly"]["probe_beats_baseline"] is True
assert "output_vote_share" not in " ".join(p), "constant vote-share baseline should be gone"
# paired tests vs the random-weight placebo and vs the text-only TF-IDF baseline (planted signal lives in the hidden states only)
for key in ("paired_vs_placebo", "paired_vs_text"):
    pv2 = a[key]["real_post_linear_unanonly"]
    print(key, pv2)
    assert pv2["auroc_diff_ci"][0] > 0 and pv2["typeA_diff_ci"][0] > 0 and pv2["probe_beats_baseline"] is True, (key, pv2)
assert a["paired_vs_placebo"]["real_post_linear_unanonly"]["baseline"] == "placebo_post_linear_unanonly"
assert a["paired_vs_text"]["real_post_linear_unanonly"]["baseline"] == "text_post_tfidf_unanonly"
# saved out-of-fold scores (router input) match the analysis
z = exp1.load_oof(d)
assert {"real_post_linear_unanonly", "placebo_post_linear_unanonly", "text_post_tfidf_all", "output_len_logprob_all"} <= set(z["scores"])
assert abs(exp1.auroc(z["y"][np.isin(z["cat"], ["unan_correct", "unan_wrong"])],
                      z["scores"]["real_post_linear_unanonly"][np.isin(z["cat"], ["unan_correct", "unan_wrong"])])
           - p["real_post_linear_unanonly"]["auroc_unan"]) < 1e-5
# `rescore` (for runs analysed before oof_scores.npz existed) reproduces the same numbers and paired tests
saved = json.load(open(os.path.join(d, "analysis.json")))
for k in ("paired_vs_placebo", "paired_vs_text"):
    del saved[k]
json.dump(saved, open(os.path.join(d, "analysis.json"), "w"))
os.remove(os.path.join(d, "oof_scores.npz"))
rs = run("rescore", "--boot", "1")
assert "reproduces saved analysis: real_post_linear_unanonly" in rs.stdout and "!!" not in rs.stdout, rs.stdout[-1500:]
b = json.load(open(os.path.join(d, "analysis.json")))
for k in ("paired_vs_placebo", "paired_vs_text"):
    assert b[k]["real_post_linear_unanonly"]["probe_beats_baseline"] is True
    assert abs(b[k]["real_post_linear_unanonly"]["auroc_diff"] - a[k]["real_post_linear_unanonly"]["auroc_diff"]) < 1e-9
assert os.path.exists(os.path.join(d, "oof_scores.npz"))
print("rescore ok")

# 4. sensitivity + bookkeeping present
assert any(k.endswith("@all16") for k in p), "all-16-valid sensitivity missing"
assert "low_valid_frac" in a and a["backend"] == "synthetic"
subprocess.run([sys.executable, "exp1.py", "report", "--out", out], check=True)
assert os.path.exists(os.path.join(out, "type_a_vs_size.png")) and os.path.exists(os.path.join(out, "headline.csv"))
import csv
hl = list(csv.DictReader(open(os.path.join(out, "headline.csv"))))
assert hl and hl[0]["beats_placebo"] == "True" and hl[0]["beats_text"] == "True" and hl[0]["beats_output_baseline"] == "True", hl[0]
print("ALL ANALYSIS TESTS PASSED")
