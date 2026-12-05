"""Score the labelled mixed-task blind audit and say which grader is primary (frozen rule of DECISION_RULES_AMENDMENT_5.md).

Run AFTER every hand_label in mixed_blind_audit.csv is filled with correct / incorrect / ambiguous:
    py -3.14 runs_combined/mechanism/score_mixed_blind_audit.py

The sample is 15 judge-correct and 15 judge-incorrect rows per answering model (30 / 30). Each of the four strata is weighted back to its population size.
The weighting and the rule are those of the frozen mixed_audit.py (imported, not re-implemented): weighted false-accept = P(judge correct | hand not correct);
above 10% -> v2 is the primary grader, otherwise v2+judge. Added here: bootstrap CIs for false-reject, precision and kappa, and the weights themselves.
Writes mixed_blind_audit_score.json, which is the file mixed_analysis.py --audit expects."""
import argparse, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mixed_audit as MA  # noqa: E402   (frozen)

LABELS = ("correct", "incorrect", "ambiguous")
STATS = ("weighted_false_accept", "false_reject", "precision", "kappa")


def read_inputs(labels_path, key_path, strata_path):
    key = {int(r["row"]): (r["answering_family"], "C" if r["judge_verdict"] == "correct" else "I")
           for r in csv.DictReader(open(key_path, encoding="utf-8-sig"))}
    labels, bad = {}, []
    for r in csv.DictReader(open(labels_path, encoding="utf-8-sig")):
        lab = (r["hand_label"] or "").strip().lower()
        if lab not in LABELS:
            bad.append(f"row {r['row']}: {lab!r}")
        labels[int(r["row"])] = lab
    if bad:
        raise SystemExit("STOP: every row needs correct / incorrect / ambiguous. " + "; ".join(bad[:10]) + (f" (+{len(bad) - 10} more)" if len(bad) > 10 else ""))
    if set(labels) != set(key):
        raise SystemExit("STOP: the label file and the key file do not have the same rows")
    return labels, key, json.load(open(strata_path))


def bootstrap_cis(labels, key, strata, boot=MA.BOOT, seed=0):
    """Stratified bootstrap (rows resampled within each of the four strata), the same draws as mixed_audit.weighted."""
    cells = {}
    for r, lab in labels.items():
        cells.setdefault(key[r], []).append(r)
    rng = np.random.default_rng(seed)
    draws = {s: [] for s in STATS}
    for _ in range(boot):
        lab_b, key_b, n = {}, {}, 0
        for k, rows in cells.items():
            for i in rng.integers(0, len(rows), len(rows)):
                lab_b[n], key_b[n] = labels[rows[i]], k
                n += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            st = MA.weighted(lab_b, key_b, strata)
        for s in STATS:
            draws[s].append(st[s])
    return {s: np.nanpercentile(draws[s], [2.5, 97.5]).tolist() for s in STATS}


def score(labels, key, strata, boot=MA.BOOT):
    main = MA.weighted(labels, key, strata, False, boot, 0)                        # the frozen numbers, including the false-accept CI
    cis = bootstrap_cis(labels, key, strata, boot)
    fa = main["weighted_false_accept"]
    if np.isnan(fa):
        raise SystemExit("STOP: the false-accept rate is undefined (no row was labelled not correct)")
    pop = strata["population"]
    return {**main,
            **{f"{s}_ci95": cis[s] for s in STATS[1:]},
            "weights_population_per_labelled_row": {k: pop[k] / main["n_labelled"][k] for k in pop},
            "population": pop,
            "ambiguous_counted_correct": MA.weighted(labels, key, strata, True),
            "hand_labels": {v: sum(x == v for x in labels.values()) for v in LABELS},
            "gate_false_accept_max": MA.FA_MAX,
            "main_grader": "v2" if fa > MA.FA_MAX else "v2+judge"}


def report(res):
    pc = lambda x: f"{100 * x:.1f}%"
    ci = lambda c: f"[{pc(c[0])}, {pc(c[1])}]"
    s = res["ambiguous_counted_correct"]
    return "\n".join([
        f"labels: {res['hand_labels']}",
        "weights (population pairs per labelled row): " + ", ".join(f"{k} {v:.1f}" for k, v in res["weights_population_per_labelled_row"].items()),
        f"weighted false-accept: {pc(res['weighted_false_accept'])} {ci(res['false_accept_ci95'])}",
        f"weighted false-reject: {pc(res['false_reject'])} {ci(res['false_reject_ci95'])}",
        f"precision: {pc(res['precision'])} {ci(res['precision_ci95'])}",
        f"kappa: {res['kappa']:.3f} [{res['kappa_ci95'][0]:.3f}, {res['kappa_ci95'][1]:.3f}]",
        f"sensitivity, ambiguous counted correct (not used by the rule): false-accept {pc(s['weighted_false_accept'])}, false-reject {pc(s['false_reject'])}, kappa {s['kappa']:.3f}",
        f"PRIMARY GRADER (frozen rule: false-accept > {pc(res['gate_false_accept_max'])} -> v2): {res['main_grader']}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "mixed_blind_audit.csv"))
    ap.add_argument("--key", default=os.path.join(HERE, "mixed_blind_audit_KEY.csv"))
    ap.add_argument("--strata", default=os.path.join(HERE, "mixed_blind_audit_strata.json"))
    a = ap.parse_args()
    res = score(*read_inputs(a.labels, a.key, a.strata))
    out = a.labels.replace(".csv", "_score.json")
    json.dump(res, open(out, "w"), indent=1)
    print(report(res))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
