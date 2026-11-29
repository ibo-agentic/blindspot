"""Score the hand labels of the blind PopQA audit against the Llama judge, correcting for the 50 / 50 (judge correct / incorrect) design.

The sample has 4 strata (judge verdict x answer model) of 25 pairs each, drawn from populations of N_s pairs (popqa_blind_audit_KEY.csv:
stratum_population; weight = N_s / 25). Population estimates use those weights (= the Horvitz-Thompson / stratified estimator), so they refer to
ALL eligible pairs (v2-wrong answers on the split-half-selected PopQA unanimous-wrong items), not to the balanced sample.
Hand labels: correct / incorrect / ambiguous. Main analysis: ambiguous = NOT correct; sensitivity: ambiguous = correct.
CIs: stratified bootstrap (resample rows within each stratum), 10,000 draws, percentile 95%.
usage: python runs_combined/checks/score_popqa_blind_audit.py [--labels popqa_blind_audit.csv] [--key popqa_blind_audit_KEY.csv] [--boot 10000]"""
import argparse, csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--labels", default=os.path.join(HERE, "popqa_blind_audit.csv"))
ap.add_argument("--key", default=os.path.join(HERE, "popqa_blind_audit_KEY.csv"))
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

lab = {r["row_id"]: (r.get("hand_label") or "").strip().lower() for r in csv.DictReader(open(a.labels, encoding="utf-8-sig"))}
key = list(csv.DictReader(open(a.key, encoding="utf-8-sig")))
bad = {k: v for k, v in lab.items() if v not in ("correct", "incorrect", "ambiguous")}
if bad:
    sys.exit(f"{len(bad)} rows have no valid hand_label (correct / incorrect / ambiguous), e.g. {list(bad.items())[:5]}")
missing = [k["row_id"] for k in key if k["row_id"] not in lab]
if missing or len(lab) != len(key):
    sys.exit(f"labels and key do not match: missing {missing[:5]}, {len(lab)} labels vs {len(key)} key rows")

H = np.array([lab[k["row_id"]] for k in key])
J = np.array([k["judge_verdict"] == "correct" for k in key])           # judge says correct
M = np.array([k["answer_model"] for k in key])
W = np.array([float(k["weight"]) for k in key])
S = np.array([f"{k['judge_verdict']}|{k['answer_model']}" for k in key])
strata = sorted(set(S))
print(f"{len(key)} labelled rows; hand labels: " + ", ".join(f"{x} {int((H == x).sum())}" for x in ("correct", "incorrect", "ambiguous")))
print("strata (judge verdict | answer model): population N, sample n, weight N/n")
for s in strata:
    m = S == s
    print(f"  {s:38s} N={int(round(W[m][0] * m.sum())):5d} n={int(m.sum()):3d} w={W[m][0]:.2f}  hand correct {int((H[m] == 'correct').sum())}, incorrect {int((H[m] == 'incorrect').sum())}, ambiguous {int((H[m] == 'ambiguous').sum())}")


def stats(hc, j, w):
    """hc: hand-correct (bool), j: judge-correct (bool), w: weights. Returns population (weighted) metrics."""
    tot = w.sum()
    p_jc_hc = (w * (j & hc)).sum() / tot
    p_jc_hn = (w * (j & ~hc)).sum() / tot
    p_ji_hc = (w * (~j & hc)).sum() / tot
    p_ji_hn = (w * (~j & ~hc)).sum() / tot
    po = p_jc_hc + p_ji_hn
    pj, ph = p_jc_hc + p_jc_hn, p_jc_hc + p_ji_hc
    pe = pj * ph + (1 - pj) * (1 - ph)
    nan = float("nan")
    return {"hand-correct share of all eligible pairs": ph,
            "judge precision P(hand correct | judge correct)": p_jc_hc / pj if pj else nan,
            "P(hand correct | judge incorrect)": p_ji_hc / (1 - pj) if pj < 1 else nan,
            "false-accept rate P(judge correct | hand NOT correct)": p_jc_hn / (1 - ph) if ph < 1 else nan,
            "false-reject rate P(judge incorrect | hand correct)": p_ji_hc / ph if ph else nan,
            "agreement (weighted)": po,
            "Cohen kappa (weighted, correct vs rest)": (po - pe) / (1 - pe) if pe < 1 else nan}


def boot(hc, j, w, s, n, seed):
    rng = np.random.default_rng(seed)
    idx_s = [np.where(s == x)[0] for x in sorted(set(s))]
    draws = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_s])
        draws.append(stats(hc[idx], j[idx], w[idx]))
    return {k: np.nanpercentile([d[k] for d in draws], [2.5, 97.5]) for k in draws[0]}


def unweighted_kappa(hc, j):
    po = np.mean(hc == j)
    pe = np.mean(j) * np.mean(hc) + (1 - np.mean(j)) * (1 - np.mean(hc))
    return (po - pe) / (1 - pe)


for amb_as, hc_all in (("ambiguous = NOT correct (main)", H == "correct"), ("ambiguous = correct (sensitivity)", H != "incorrect")):
    print(f"\n=== {amb_as} ===")
    for grp, m in (("both answer models", np.ones(len(key), bool)), *((f"answers of {x}", M == x) for x in sorted(set(M)))):
        st = stats(hc_all[m], J[m], W[m])
        ci = boot(hc_all[m], J[m], W[m], S[m], a.boot, a.seed)
        print(f"  {grp}:")
        for k, v in st.items():
            print(f"    {k:55s} {100 * v:6.1f}%  [{100 * ci[k][0]:5.1f}, {100 * ci[k][1]:5.1f}]" if "kappa" not in k else
                  f"    {k:55s} {v:6.3f}   [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
        print(f"    {'(unweighted sample kappa, for reference only)':55s} {unweighted_kappa(hc_all[m], J[m]):6.3f}")
print("\nNote: 'false-accept' / 'false-reject' are population rates over the eligible PopQA pairs; the trivia audit (judge_eval) reports the same two "
      "quantities on its own 150-row sample (false-accept 3/79 = 3.8%, false-reject 1/50 = 2.0%).")
