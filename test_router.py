"""Tests for the `router` command on tiny synthetic data (no GPU, no hidden states): unit checks of the curve maths,
then an end-to-end CLI run with planted structure whose answers are known."""
import json, os, shutil, subprocess, sys
import numpy as np

sys.path.insert(0, ".")
import exp1
from exp1 import label_step

# ---------------- unit: curve maths on a hand-checkable example ----------------
terse = np.array([1, 0, 0, 1, 0, 1, 1, 0.0])            # terse majority correct?
cot = np.array([1, 1, 0, 1, 1, 1, 0, 1.0])              # cot majority correct?
gain = cot - terse                                       # +1 at steps 1, 4, 7; -1 at step 6
noise = np.zeros(8)
acc_t, acc_c = terse.mean(), cot.mean()                  # 0.5, 0.75
assert abs(acc_t - 0.5) < 1e-12 and abs(acc_c - 0.75) < 1e-12
# a score that ranks steps 1, 4, 7 first, then the rest, step 6 last
score = np.array([0, 9, 1, 0, 8, 0, -5, 7.0])
acc = exp1.router_curve(score, gain, acc_t, noise)
assert len(acc) == 9 and abs(acc[0] - acc_t) < 1e-12 and abs(acc[-1] - acc_c) < 1e-12     # endpoints: always terse / always cot
assert np.allclose(acc[:4], [0.5, 0.625, 0.75, 0.875]) and abs(acc[-1] - 0.75) < 1e-12 and acc.max() == 0.875   # flagging step 6 hurts
m = exp1.router_metrics(acc, acc_c)
q = np.arange(9) / 8
assert abs(m["auc"] - np.sum((acc[1:] + acc[:-1]) / 2 * np.diff(q))) < 1e-12
assert m["q95"] == 2 / 8 and abs(acc[2] - 0.75) < 1e-12                                    # 0.95 x 0.75 = 0.7125 is first reached at k = 2
r = exp1.router_random(acc_t, acc_c, 8)
assert abs(r["auc"] - 0.625) < 1e-12 and abs(r["q95"] - (0.95 * 0.75 - 0.5) / 0.25) < 1e-12 and abs(r["acc@20"] - (0.5 + 0.2 * 0.25)) < 1e-12
assert exp1.router_random(0.74, 0.75, 8)["q95"] == 0.0                                      # terse already within 95% of cot
# constant score + random tie-break: expected curve is the straight line between the end points
rng = np.random.default_rng(0)
mean_acc = np.mean([exp1.router_curve(np.zeros(8), gain, acc_t, rng.random(8)) for _ in range(4000)], axis=0)
assert np.allclose(mean_acc, acc_t + (acc_c - acc_t) * np.arange(9) / 8, atol=0.01)
print("curve maths ok")

# ---------------- end to end: planted structure ----------------
root = "runs_router"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
N = 600
rg = np.random.default_rng(1)
terse_ok = (rg.random(N) < 0.55).astype(float)
# cot fixes 85% of the wrong terse steps and breaks 5% of the right ones
cot_ok = np.where(terse_ok == 1, (rg.random(N) > 0.05).astype(float), (rg.random(N) < 0.85).astype(float))
gain_true = cot_ok - terse_ok
good = 3.0 * (1 - terse_ok) + rg.normal(size=N)         # informative: high when terse is wrong
bad = rg.normal(size=N)                                  # pure noise
ids = [f"s{i}" for i in range(N)]
grp = [f"g{i // 2}" for i in range(N)]                   # pairs of steps share a group


def write_run(name, style, ok, secs, cap=384):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for i in range(N):
            keys = (["1"] * 12 + ["2"] * 4) if ok[i] else (["2"] * 12 + ["1"] * 4)
            smp = [{"text": "x", "n_tokens": 10, "finish": "stop", "mean_logprob": -0.1, "key": k} for k in keys]
            f.write(json.dumps({"id": ids[i], "group": grp[i], "user": f"u{i}", "truth": "1", "samples": smp,
                                "label": label_step(keys, "1", 12)}) + chr(10))
    json.dump({"model": "Qwen/Qwen2.5-7B-Instruct", "task": "code", "prompt_style": style, "n_steps": N, "k": 16,
               "sampling_seconds": secs, "max_tokens_used": cap}, open(os.path.join(d, "sample_config.json"), "w"))
    return d


dd = write_run("Qwen2.5-7B-Instruct__code", "default", terse_ok, 66 + 0.5 * N)         # 0.5 s/step after the 66 s start-up
dc = write_run("Qwen2.5-7B-Instruct__code__cot", "cot", cot_ok, 66 + 3.0 * N, cap=1024)  # 3.0 s/step
json.dump({"hidden Qwen2.5-7B-Instruct/code": 0.3 * N}, open(os.path.join(root, "timing.json"), "w"))

ar = exp1.analysis_rows(exp1.load_samples(dd))
assert len(ar) == N
y = (1 - terse_ok).astype(int)
store = {"real_post_linear_unanonly": good + 0.2 * rg.normal(size=N), "real_post_linear_all": good,
         "placebo_post_linear_all": bad, "output_length_all": bad + 0.0, "output_neg_logprob_all": rg.normal(size=N),
         "output_len_logprob_all": rg.normal(size=N), "text_post_tfidf_all": rg.normal(size=N)}
exp1.save_oof(dd, [r["id"] for r in ar], exp1.rows_signature(ar), y, np.array(grp), np.array(["mixed"] * N), store)
z = exp1.load_oof(dd, [r["id"] for r in ar], exp1.rows_signature(ar))
assert set(z["scores"]) == set(store) and np.allclose(z["scores"]["real_post_linear_all"], good, atol=1e-5)
try:
    exp1.load_oof(dd, ids[::-1], "bad")
    raise SystemExit("stale oof_scores.npz was not detected")
except AssertionError:
    pass

r = subprocess.run([sys.executable, "exp1.py", "router", "--roots", root, "--out", root, "--n_boot", "300"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2000:]
res = json.load(open(os.path.join(root, "router.json")))["Qwen2.5-7B-Instruct__code"]
T = res["triggers"]
assert res["n_steps"] == N
assert abs(res["cost_terse_s_per_step"] - 0.5) < 1e-9 and abs(res["cost_cot_s_per_step"] - 3.0) < 1e-9 and abs(res["probe_overhead_s_per_step"] - 0.3) < 1e-9
at, ac = terse_ok.mean(), cot_ok.mean()
assert abs(T["always terse"]["acc"] - at) < 1e-9 and abs(T["always cot"]["acc"] - ac) < 1e-9
assert T["always terse"]["acc_ci"][0] < at < T["always terse"]["acc_ci"][1]
# random trigger: analytic
assert abs(T["random"]["auc"] - (at + ac) / 2) < 1e-9
assert T["random"]["auc_ci"][0] < T["random"]["auc"] < T["random"]["auc_ci"][1]
# ordering: oracle >= perfect detector > informative probe > noise ~ random
auc = {k: v["auc"] for k, v in T.items() if "auc" in v}
assert auc["oracle (knows cot helps)"] >= auc["perfect error detector"] - 1e-9 >= auc["probe (all-steps fit)"] - 1e-9
assert auc["probe (all-steps fit)"] > auc["random"] + 0.02, auc
assert abs(auc["answer length"] - auc["random"]) < 0.05 and abs(auc["text TF-IDF"] - auc["random"]) < 0.05, auc   # noise triggers ~ random
d = T["answer length"]
assert d["auc_diff_vs_ref_ci"][0] > 0 and T["probe (unanimous-only fit)"]["auc_ci"][0] > auc["random"]          # probe beats noise trigger, CI excludes 0
# cost to reach 95% of always-cot accuracy: probe much cheaper than random; includes the probe's hidden-state overhead
assert T["probe (all-steps fit)"]["cost95"] < T["random"]["cost95"] - 0.3
q = T["probe (all-steps fit)"]["q95"]
assert abs(T["probe (all-steps fit)"]["cost95"] - (0.5 + 0.3 + q * 3.0)) < 1e-9
assert abs(T["random"]["cost95"] - (0.5 + T["random"]["q95"] * 3.0)) < 1e-9 and "cost95_ci" in T["random"]       # no overhead for non-hidden triggers
assert T["oracle (knows cot helps)"]["q95"] <= T["perfect error detector"]["q95"] + 1e-9
# the oracle's curve peaks ABOVE always-cot (it skips the steps cot would break)
assert max(res["curves"]["oracle (knows cot helps)"]) > ac + 0.01
for f in ("router_summary.csv", "router_curves.png"):
    assert os.path.getsize(os.path.join(root, f)) > 0, f
import csv
rows = list(csv.DictReader(open(os.path.join(root, "router_summary.csv"))))
assert {x["trigger"] for x in rows} >= {"random", "always cot", "always terse", "probe (unanimous-only fit)", "oracle (knows cot helps)"}
print("router end-to-end ok: probe AUC %.3f vs random %.3f vs oracle %.3f; cost@95%% probe %.2f vs random %.2f s/step"
      % (auc["probe (all-steps fit)"], auc["random"], auc["oracle (knows cot helps)"], T["probe (all-steps fit)"]["cost95"], T["random"]["cost95"]))

# pairing guard: cot run on different step ids -> warning, skipped
shutil.rmtree(dc)
d2 = write_run("Qwen2.5-7B-Instruct__code__cot", "cot", cot_ok, 100.0)
txt = open(os.path.join(d2, "samples.jsonl")).read().replace('"id": "s', '"id": "x')
open(os.path.join(d2, "samples.jsonl"), "w").write(txt)
r = subprocess.run([sys.executable, "exp1.py", "router", "--roots", root, "--out", root], capture_output=True, text=True)
assert r.returncode == 0 and ("too few common steps" in r.stdout or "WARNING" in r.stdout), r.stdout[-800:]
print("router pairing guard ok")
shutil.rmtree(root, ignore_errors=True)
