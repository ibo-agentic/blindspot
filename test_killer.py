"""Test of the `killer` command (does the out-of-fold probe score predict 'cot will NOT fix this unanimous error'?) on synthetic worlds with
known truth: probe tracks 'not fixed' (A), probe tracks the opposite (C), probe uninformative (B); controls are noise; tiny class -> no AUROC (D)."""
import json, os, shutil, subprocess, sys
import numpy as np

sys.path.insert(0, ".")
import exp1
from exp1 import label_step

T, W = "7", "9"
# ---------------- unit: cot outcome ----------------
assert exp1.cot_outcome([T] * 12 + [W] * 4, T) == "fixed" and exp1.cot_outcome([T] * 16, T) == "fixed"
assert exp1.cot_outcome([W] * 16, T) == "not_fixed" and exp1.cot_outcome([W] * 10 + [T] * 6, T) == "not_fixed"
assert exp1.cot_outcome([T] * 8 + [W] * 8, T) == "not_fixed"                       # a tie is not a fix
assert exp1.cot_outcome([T] * 6 + [W] * 5 + ["5"] * 5, T) == "fixed"                # strict plurality of the valid samples
assert exp1.cot_outcome([T] * 8 + [None] * 8, T) is None and exp1.cot_outcome([T] * 11 + [None] * 5, T) is None   # < 12 valid: outcome unknown
print("cot_outcome ok")

root = "runs_killer"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
N_UW, N_UC = 320, 60


def world(model, signal, p_fix=0.5, n_not_fixed=None, seed=0):
    rng = np.random.default_rng(seed)
    n = N_UW + N_UC
    ids = [f"i{j}" for j in range(n)]
    fixed = rng.random(N_UW) < p_fix
    if n_not_fixed is not None:                                         # force a tiny negative class
        fixed = np.ones(N_UW, dtype=bool)
        fixed[:n_not_fixed] = False
    dt, dc = [os.path.join(root, f"{model}__gsm8k"), os.path.join(root, f"{model}__gsm8k__cot")]
    os.makedirs(dt); os.makedirs(dc)
    rows_t, rows_c = [], []
    for j in range(n):
        uw = j < N_UW
        keys_t = [W] * 16 if uw else [T] * 16
        txt = lambda ks: [{"text": f"ANSWER: {k}" if k else "no answer", "n_tokens": 10, "finish": "stop", "mean_logprob": -0.1, "key": k} for k in ks]
        rows_t.append({"id": ids[j], "group": f"g{j}", "truth": T, "samples": txt(keys_t), "label": label_step(keys_t, T, 12)})
        if not uw:
            keys_c = [T] * 16
        elif fixed[j]:
            keys_c = [T] * 12 + [W] * 4
        elif rng.random() < 0.5:
            keys_c = [W] * 16                                           # still unanimous-wrong
        else:
            keys_c = [W] * 10 + [T] * 6                                 # wrong plurality
        if uw and j % 37 == 0:
            keys_c = [None] * 8 + keys_c[8:]                            # too few valid cot samples: excluded
        rows_c.append({"id": ids[j], "group": f"g{j}", "truth": T, "samples": txt(keys_c), "label": label_step(keys_c, T, 12)})
    for d, rows, style in ((dt, rows_t, "default"), (dc, rows_c, "cot")):
        with open(os.path.join(d, "samples.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + chr(10))
        json.dump({"model": f"Qwen/{model}", "task": "gsm8k", "prompt_style": style, "k": 16, "n_steps": n, "sampling_seconds": 100.0, "min_valid": 12},
                  open(os.path.join(d, "sample_config.json"), "w"))
    ar = exp1.analysis_rows(rows_t)
    assert len(ar) == n
    notfixed = np.concatenate([(~fixed).astype(float), np.zeros(N_UC)])
    noise = lambda: rng.normal(size=n)
    st = {"real_post_linear_unanonly": signal * notfixed + noise(), "real_post_linear_all": signal * notfixed + noise(),
          "placebo_post_linear_unanonly": noise(), "text_post_tfidf_unanonly": noise(), "output_len_logprob_unanonly": noise(),
          "output_length_unanonly": noise(), "output_neg_logprob_unanonly": noise()}
    cat = np.array(["unan_wrong"] * N_UW + ["unan_correct"] * N_UC)
    exp1.save_oof(dt, [r["id"] for r in ar], exp1.rows_signature(ar), np.array([1] * N_UW + [0] * N_UC), np.array([r["group"] for r in ar]), cat, st)


world("KA", +1.5, seed=1)                    # higher probe score <-> cot will NOT fix it
world("KB", 0.0, seed=2)                     # probe uninformative
world("KC", -1.5, seed=3)                    # LOWER probe score <-> not fixed (the 'Type B' direction)
world("KD", +1.5, n_not_fixed=2, seed=4)     # only 2 items cot fails to fix -> no AUROC
r = subprocess.run([sys.executable, "exp1.py", "killer", "--roots", root, "--out", root, "--n_boot", "400"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
res = json.load(open(os.path.join(root, "killer_test.json")))
get = lambda w: res[f"{w}|gsm8k|default->cot|strict"]
A, B, C, D = get("KA"), get("KB"), get("KC"), get("KD")
assert A["n"] < N_UW and A["n"] > N_UW - 12, A["n"]                      # the few items with too few valid cot samples were dropped
assert A["n_fixed"] + A["n_not_fixed"] == A["n"] and 0.35 < A["n_not_fixed"] / A["n"] < 0.65
pa = A["scores"]["probe (unanimous-only fit)"]
print("A probe AUROC %.3f [%.3f, %.3f]" % (pa["auroc"], *pa["auroc_ci"]))
assert pa["auroc"] > 0.75 and pa["auroc_ci"][0] > 0.65
pl = A["scores"]["PLACEBO probe"]
assert pl["auroc_ci"][0] <= 0.5 <= pl["auroc_ci"][1] and pl["auroc_diff_vs_ref"] > 0.2 and pl["auroc_diff_vs_ref_ci"][0] > 0, pl     # probe beats its placebo control
for ctrl in ("TEXT TF-IDF", "OUTPUT length + log-prob"):
    assert A["scores"][ctrl]["auroc_ci"][0] <= 0.5 <= A["scores"][ctrl]["auroc_ci"][1], ctrl
pb = B["scores"]["probe (unanimous-only fit)"]
assert pb["auroc_ci"][0] <= 0.5 <= pb["auroc_ci"][1], pb                                 # uninformative probe: CI covers 0.5
pc = C["scores"]["probe (unanimous-only fit)"]
print("C probe AUROC %.3f [%.3f, %.3f]" % (pc["auroc"], *pc["auroc_ci"]))
assert pc["auroc"] < 0.25 and pc["auroc_ci"][1] < 0.4                                    # the hypothesis direction: LOWER score <-> not fixed
assert pc["mean_not_fixed"] < pc["mean_fixed"] and pa["mean_not_fixed"] > pa["mean_fixed"]
assert D["n_not_fixed"] == 2 or D["n_not_fixed"] < 5
assert np.isnan(D["scores"]["probe (unanimous-only fit)"]["auroc"]), D                   # < 5 in a class: AUROC withheld
assert "fewer than 5 items in one class" in r.stdout
import csv
rows = list(csv.DictReader(open(os.path.join(root, "killer_test.csv"))))
assert {x["labelling"] for x in rows} == {"strict", "lenient"} and any(x["score"] == "PLACEBO probe" for x in rows)
print("killer ok")
shutil.rmtree(root, ignore_errors=True)
print("ALL KILLER TESTS PASSED")
