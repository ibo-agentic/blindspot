"""Tests for the split-half regression-to-the-mean control (`regress`) and the error-concentration metrics (`concentration`)
on synthetic worlds with KNOWN truth: a world where cot really helps, and a null world where cot changes nothing."""
import json, os, shutil, subprocess, sys
import numpy as np

sys.path.insert(0, ".")
import exp1

# ---------------- unit: fates, selection, collision probability ----------------
T = "7"
assert exp1._fate(["9"] * 8, T) == "still_uw"
assert exp1._fate(["9"] * 7 + ["8"], T) == "mixed_wrong"
assert exp1._fate([T] * 4 + ["9"] * 4, T) == "mixed_wrong"                       # tie is not a correct majority
assert exp1._fate([T] * 5 + ["9"] * 3, T) == "maj_correct" and exp1._fate([T] * 8, T) == "maj_correct"
assert exp1._fate([T] * 3 + ["9"] * 2 + ["8"] * 2 + [None], T) == "maj_correct"    # strict plurality
assert exp1._fate([None] * 2 + ["9"] * 6, T) == "still_uw" and exp1._fate([None] * 3 + ["9"] * 5, T) == "low_valid"
assert exp1._selected(["9"] * 8, T) and not exp1._selected(["9"] * 7 + [None], T) and not exp1._selected([T] * 8, T) and not exp1._selected(["9"] * 7 + ["8"], T)
it = exp1.item_concentration(["a", "a", "b", "c"] + [T] * 12, T, 12)             # wrong answers: a, a, b, c
assert abs(it["coll"] - (2 / 12)) < 1e-12 and it["n_w"] == 4 and it["d_all"] == 4 and it["d_wrong"] == 3 and it["mixed"] == 1.0
assert abs(it["acc"] - 12 / 16) < 1e-12 and it["margin_flip"] == 0.0               # top answer leads by 12-2
one = exp1.item_concentration(["a"] + [T] * 15, T, 12)
assert np.isnan(one["coll"]) and one["d_wrong"] == 1                                # a single wrong sample has no collision pair
uw = exp1.item_concentration(["a"] * 16, T, 12)
assert uw["coll"] == 1.0 and uw["mixed"] == 0.0 and uw["half_flip"] == 0.0
assert exp1.item_concentration([T] * 8 + ["a"] * 8, T, 12)["half_flip"] == 1.0    # the two halves elect different answers
assert exp1.item_concentration([T] * 9 + ["a"] * 7, T, 12)["margin_flip"] == 1.0   # leads by only 2 votes
assert exp1.item_concentration([None] * 6 + [T] * 10, T, 12)["usable"] is False
print("units ok")

# ---------------- synthetic worlds ----------------
root = "runs_regress"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
N = 800


def write_run(model, style, p, rng, wrong_conc, k=16):
    """Each item i has P(correct) = p[i]; a wrong sample takes the item's dominant wrong answer w.p. wrong_conc, else one of 6 others."""
    d = os.path.join(root, f"{model}__code" + ("" if style == "default" else f"__{style}"))
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for i in range(N):
            smp = []
            for _ in range(k):
                if rng.random() < p[i]:
                    ans = "7"
                elif rng.random() < (wrong_conc[i] if hasattr(wrong_conc, "__len__") else wrong_conc):
                    ans = str(100 + i)
                else:
                    ans = str(1000 + i * 10 + int(rng.integers(0, 6)))
                smp.append({"text": f"ANSWER: {ans}", "n_tokens": 10, "finish": "stop", "mean_logprob": -0.1, "key": ans})
            f.write(json.dumps({"id": f"s{i}", "group": f"g{i}", "truth": "7", "samples": smp, "label": {}}) + chr(10))
    json.dump({"model": f"Qwen/{model}", "task": "code", "prompt_style": style, "k": k, "n_steps": N, "sampling_seconds": 100.0, "max_tokens_used": 384},
              open(os.path.join(d, "sample_config.json"), "w"))


rng = np.random.default_rng(0)
p_terse = rng.beta(0.3, 0.6, size=N)                                   # item difficulty: many near 0, a spread in between
# Worlds for `regress` (the unanimous-wrong items need a stable wrong answer, so 97% of wrong samples are the item's dominant wrong answer):
#   "Real": cot lifts every item (p -> p + 0.5 (1 - p));   "Null": cot is a fresh draw from the SAME distribution (no effect).
write_run("Real", "default", p_terse, np.random.default_rng(1), wrong_conc=0.97)
write_run("Real", "cot", p_terse + 0.5 * (1 - p_terse), np.random.default_rng(2), wrong_conc=0.97)
write_run("Null", "default", p_terse, np.random.default_rng(3), wrong_conc=0.97)
write_run("Null", "cot", p_terse, np.random.default_rng(4), wrong_conc=0.97)
# Worlds for `concentration`: "CReal": cot makes wrong answers concentrate (dominant wrong answer 55% -> 95% of wrong samples) and is more accurate;
#   "CNull": same distribution in both styles.
write_run("CReal", "default", p_terse, np.random.default_rng(5), wrong_conc=0.55)
write_run("CReal", "cot", p_terse + 0.3 * (1 - p_terse), np.random.default_rng(6), wrong_conc=0.95)
write_run("CNull", "default", p_terse, np.random.default_rng(7), wrong_conc=0.55)
write_run("CNull", "cot", p_terse, np.random.default_rng(8), wrong_conc=0.55)

# Worlds for the difficulty-matched check: an item's wrong answers are the more concentrated the LOWER its accuracy in that style
#   (conc = 0.2 + 0.75 (1 - p_style)); cot is more accurate. "MNull": nothing else differs, so at EQUAL accuracy both styles are equally concentrated.
#   "MReal": at equal accuracy cot is +0.3 more concentrated.
p_cot = p_terse + 0.5 * (1 - p_terse)
conc = lambda p: 0.2 + 0.75 * (1 - p)
write_run("MNull", "default", p_terse, np.random.default_rng(9), wrong_conc=conc(p_terse))
write_run("MNull", "cot", p_cot, np.random.default_rng(10), wrong_conc=conc(p_cot))
write_run("MReal", "default", p_terse, np.random.default_rng(11), wrong_conc=conc(p_terse))
write_run("MReal", "cot", p_cot, np.random.default_rng(12), wrong_conc=np.minimum(0.99, conc(p_cot) + 0.3))

r = subprocess.run([sys.executable, "exp1.py", "regress", "--roots", root, "--out", root, "--n_boot", "400"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
res = json.load(open(os.path.join(root, "regression_control.json")))
real, null = res["Real|code|default->cot|strict"], res["Null|code|default->cot|strict"]
for name, W in (("real", real), ("null", null)):
    H = W["headline_cot_9_16"]
    print(name, "n_sel", H["n_selected"], "control", {k: round(v, 2) for k, v in H["control"].items()}, "cot", {k: round(v, 2) for k, v in H["cot"].items()},
          "effect STILL", round(H["effect"]["still_uw"], 3), [round(x, 3) for x in H["effect_ci"]["still_uw"]])
Hn, Hr = null["headline_cot_9_16"], real["headline_cot_9_16"]
# regression to the mean EXISTS: even with no cot effect, selected items do not stay unanimous-wrong in fresh terse samples
assert 0.3 < Hn["control"]["still_uw"] < 0.95, Hn["control"]
# null world: the control-adjusted cot effect is ~0 with a CI that covers 0 (the naive 'fraction no longer unanimous-wrong' would be large)
for cat in ("still_uw", "maj_correct", "mixed_wrong"):
    lo, hi = Hn["effect_ci"][cat]
    assert lo <= 0 <= hi and abs(Hn["effect"][cat]) < 0.12, (cat, Hn["effect"][cat], Hn["effect_ci"][cat])
naive_null = 1 - Hn["cot"]["still_uw"]
assert naive_null > 0.2, naive_null                                    # the uncorrected 'fix rate' looks big even though cot does nothing
# real world: cot lowers STILL and raises majority-correct, CIs exclude 0, and the effect is bigger than the null world's
assert Hr["effect_ci"]["still_uw"][1] < 0 and Hr["effect_ci"]["maj_correct"][0] > 0, Hr["effect_ci"]
assert Hr["effect"]["still_uw"] < Hn["effect"]["still_uw"] - 0.2 and Hr["effect"]["maj_correct"] > Hn["effect"]["maj_correct"] + 0.2
# replicate with the other cot half agrees
assert abs(real["replicate_cot_1_8"]["effect"]["still_uw"] - Hr["effect"]["still_uw"]) < 0.15
import csv
rows = list(csv.DictReader(open(os.path.join(root, "regression_control.csv"))))
assert {x["labelling"] for x in rows} == {"strict", "lenient"} and {x["fate"] for x in rows} == set(exp1.FATES)
print("regress ok: null world effect on STILL %+.3f (CI covers 0); real world %+.3f" % (Hn["effect"]["still_uw"], Hr["effect"]["still_uw"]))

r = subprocess.run([sys.executable, "exp1.py", "concentration", "--roots", root, "--out", root, "--n_boot", "400"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
cj = json.load(open(os.path.join(root, "concentration.json")))
key = lambda w: next(k for k in cj if k.startswith(f"{w}|") and k.endswith("default->cot|strict"))
cr, cn = cj[key("CReal")], cj[key("CNull")]
print("CReal: coll terse->cot %.3f -> %.3f; distinct wrong ratio %.2f; mixed fold %.2f" % (cr["coll"]["terse"], cr["coll"]["cot"], cr["d_wrong"]["ratio_cot_over_terse"], cr["mixed"]["fold_terse_over_cot"]))
# world "Real": cot concentrates wrong answers -> collision up, distinct wrong answers down, CIs exclude no-change
assert cr["coll"]["diff_ci"][0] > 0 and cr["d_wrong"]["ratio_ci"][1] < 1 and cr["d_all"]["ratio_ci"][1] < 1, cr
assert cr["coll"]["cot"] > 0.8 > cr["coll"]["terse"] > 0.2
# null world: no change; every CI covers its no-change value
assert cn["coll"]["diff_ci"][0] <= 0 <= cn["coll"]["diff_ci"][1] and cn["d_wrong"]["ratio_ci"][0] <= 1 <= cn["d_wrong"]["ratio_ci"][1], cn
assert cn["mixed"]["fold_ci"][0] <= 1 <= cn["mixed"]["fold_ci"][1] and cn["d_all"]["ratio_ci"][0] <= 1 <= cn["d_all"]["ratio_ci"][1]
assert os.path.exists(os.path.join(root, "concentration.csv"))
# difficulty-matched check: recovers the planted truth in both worlds
mk = lambda w: next(k for k in cj if k.startswith(f"{w}|") and k.endswith("strict|matched"))
mn, mr = cj[mk("MNull")], cj[mk("MReal")]
assert len(mn["bands"]) == 4 and all("diff_A_ci" in b for b in mn["bands"])
print("matched std_A: null %+.3f [%+.3f, %+.3f]; real %+.3f [%+.3f, %+.3f]" % (mn["std_A"], *mn["std_A_ci"], mr["std_A"], *mr["std_A_ci"]))
# equal concentration at equal accuracy -> a small residual only (banding on a noisy 16-sample accuracy cannot match difficulty perfectly: here -0.05),
# and the planted +0.3 is recovered: the matched estimate separates the two worlds by > 0.2
assert abs(mn["std_A"]) < 0.08, mn
assert mr["std_A_ci"][0] > 0.1 and mr["std_A"] > 0.15 and mr["std_A"] - mn["std_A"] > 0.2, mr
print("difficulty-matched check ok")
print("concentration ok")
shutil.rmtree(root, ignore_errors=True)
print("ALL REGRESS/CONCENTRATION TESTS PASSED")
