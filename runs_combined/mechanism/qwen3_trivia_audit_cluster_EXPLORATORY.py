"""EXPLORATORY (not in AUDIT_QWEN3_TRIVIA_PROTOCOL.md; changes neither the frozen audit label nor the frozen H8). Zero GPU; reads stored runs only.

Same labelled audit and the same d_trivia / H8 correction as qwen3_trivia_audit.py score (its functions are imported unchanged); only the resampling of the hand labels differs:
  row        : the scorer's own procedure (labels resampled as independent rows). Must reproduce AUDIT_QWEN3_TRIVIA_RESULTS.json exactly (check).
  cluster    : row-level precision as the point; in each draw the audited QUESTIONS of each arm are resampled with replacement, p* = correct rows / rows of the drawn questions.
  question   : question-level precision (one majority vote per question per arm, ties = not correct, ambiguous = not correct) as the point; in each draw the questions
               of each arm are resampled, p* = share of majority-correct questions.
All: 2000 draws, numpy default_rng(1); point = mean of 2000 Monte Carlo flip draws at the point precision (default_rng(1)); items resampled by group in every task as in the scorer.
usage: python qwen3_trivia_audit_cluster_EXPLORATORY.py [--labels CSV] [--key CSV] [--boot 2000]"""
import argparse, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import qwen3_trivia_audit as A  # noqa: E402  (unchanged)
import qwen3_think_vs_cot_analysis as QA  # noqa: E402  (frozen, unchanged)

CA = QA.CA
INV = {v: k for k, v in QA.ARM_STYLE.items()}


def clusters(labels_path, key_path):
    """{arm: [[1/0 per row of question q], ...]} (1 = hand 'correct'). Refuses unless every row is labelled (A.read_labels)."""
    ordered = A.read_labels(labels_path, key_path)     # per arm in key-row order: the order the scorer's row resampling uses
    lab = {int(r["row"]): r["hand_label"].strip().lower() for r in csv.DictReader(open(labels_path, encoding="utf-8-sig"))}
    by = {}
    for r in csv.DictReader(open(key_path, encoding="utf-8-sig")):
        by.setdefault((INV[r["arm"]], r["item_id"]), []).append(1.0 if lab[int(r["row"])] == "correct" else 0.0)
    cl = {a: [np.array(v) for (x, _), v in sorted(by.items()) if x == a] for a in A.ARMS}
    return cl, {a: np.array([1.0 if v == "correct" else 0.0 for v in ordered[a]]) for a in A.ARMS}


def p_rows(cl):
    return float(np.concatenate(cl).mean())


def p_questions(cl):
    return float(np.mean([1.0 if 2 * c.sum() > len(c) else 0.0 for c in cl]))


def sampler(mode, cl, rows):
    """Returns (point precision, f(rng) -> one bootstrap precision) for one arm. rows: the arm's labels in key-row order (row mode)."""
    if mode == "row":
        return p_rows(cl), lambda rng: float(rng.choice(rows, len(rows)).mean())
    if mode == "cluster":
        def f(rng):
            pick = [cl[i] for i in rng.integers(0, len(cl), len(cl))]
            return float(np.concatenate(pick).mean())
        return p_rows(cl), f
    votes = np.array([1.0 if 2 * c.sum() > len(c) else 0.0 for c in cl])
    return float(votes.mean()), lambda rng: float(votes[rng.integers(0, len(votes), len(votes))].mean())


def correction(T, cl, rows, other, mode, boot=A.BOOT, seed=A.BOOT_SEED):
    """As qwen3_trivia_audit.correction (same rng order: other tasks' weights, trivia weights, label draw think then CoT, flips), with the label draw of `mode`."""
    S = {a: sampler(mode, cl[a], rows[a]) for a in A.ARMS}
    p_hat = {a: S[a][0] for a in A.ARMS}
    rng_pt, rng = np.random.default_rng(seed), np.random.default_rng(seed)
    ones = np.ones(len(T["sel"]))
    pt = float(np.mean([A.d_corr(T, p_hat["think"], p_hat["cot"], ones, rng_pt) for _ in range(boot)]))
    o_pt = {t: QA.d_value(other[t], np.ones(len(other[t]["arms"]["think"]["sel"]))) for t in other}
    h_pt = float(np.mean([pt, o_pt["popqa"]]) - np.mean([o_pt["code"], o_pt["gsm8k"]]))
    dd, hh = [], []
    for _ in range(boot):
        w = {t: CA.boot_weights(other[t]["arms"]["think"], rng) for t in other}
        wt = CA.boot_weights(T["cell"], rng)
        ps = {a: S[a][1](rng) for a in A.ARMS}
        d = A.d_corr(T, ps["think"], ps["cot"], wt, rng)
        od = {t: QA.d_value(other[t], w[t]) for t in other}
        dd.append(d)
        hh.append(np.mean([d, od["popqa"]]) - np.mean([od["code"], od["gsm8k"]]))
    ci = lambda x: [float(v) for v in np.percentile(np.array(x)[~np.isnan(x)], [2.5, 97.5])]
    return {"p_hat": p_hat, "n_questions": {a: len(cl[a]) for a in A.ARMS}, "d_trivia": pt, "d_trivia_ci": ci(dd), "h8": h_pt, "h8_ci": ci(hh),
            "facts": float(np.mean([pt, o_pt["popqa"]])), "computing": float(np.mean([o_pt["code"], o_pt["gsm8k"]]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "qwen3_trivia_blind_audit_LABELLED.csv"))
    ap.add_argument("--key", default=os.path.join(HERE, A.KEY))
    ap.add_argument("--boot", type=int, default=A.BOOT)
    ap.add_argument("--out_md", default=os.path.join(HERE, "AUDIT_QWEN3_TRIVIA_CLUSTER_EXPLORATORY.md"))
    a = ap.parse_args()
    sha = A.check_protocol()
    cl, ordered = clusters(a.labels, a.key)
    roots, jc = A._abs(A.ROOTS_DEFAULT), A._abs(A.JUDGE_DEFAULT)
    cells_all, _, _, _ = QA.load_real(roots, jc)
    rows, km, kv, cells_t, truth = A.load_trivia(roots, jc)
    T = A.trivia_data(cells_t, km, kv, truth)
    other = {t: cells_all[t] for t in ("code", "gsm8k", "popqa")}
    R = {m: correction(T, cl, ordered, other, m, boot=a.boot) for m in ("row", "cluster", "question")}
    scored = json.load(open(os.path.join(HERE, "AUDIT_QWEN3_TRIVIA_RESULTS.json"), encoding="utf-8"))
    sc = scored["corrected"]
    same = all(abs(R["row"][k] - sc[k]) < 1e-9 for k in ("d_trivia", "h8")) and all(abs(x - y) < 1e-9 for k in ("d_trivia_ci", "h8_ci") for x, y in zip(R["row"][k], sc[k]))
    if not same:
        raise SystemExit("STOP: the 'row' mode does not reproduce AUDIT_QWEN3_TRIVIA_RESULTS.json; nothing written")
    f = lambda x: f"{100 * x:+.1f}"
    c = lambda v: f"[{100 * v[0]:+.1f}, {100 * v[1]:+.1f}]"
    yn = lambda v: "yes" if v[0] > 0 else "no"
    names = {"row": "scorer (rows resampled; frozen audit)", "cluster": "1. cluster bootstrap, row-level precision", "question": "2. question-level precision, cluster bootstrap"}
    L = ["# EXPLORATORY: trivia judge audit with question-level resampling (not part of the protocol)", "",
         f"Protocol sha256 {sha} (unchanged). Labels {os.path.relpath(a.labels, PROJ)}; {a.boot} draws, seed 1. "
         "The frozen audit label (**" + scored["audit_label"] + "**) and the frozen H8 label (**" + scored["frozen_h8_label"] + "**) are unchanged; this file only describes.", "",
         "Check: the 'row' mode reproduces AUDIT_QWEN3_TRIVIA_RESULTS.json exactly (point and CIs).", "",
         f"Audited questions: think {R['row']['n_questions']['think']}, CoT {R['row']['n_questions']['cot']}.", "",
         "| variant | precision think | precision CoT | corrected d_trivia [95% CI] | lower > 0 | corrected H8 [95% CI] | lower > 0 |", "|---|---:|---:|---|---|---|---|"]
    for m in ("row", "cluster", "question"):
        r = R[m]
        L.append(f"| {names[m]} | {100 * r['p_hat']['think']:.1f}% | {100 * r['p_hat']['cot']:.1f}% | {f(r['d_trivia'])} {c(r['d_trivia_ci'])} | {yn(r['d_trivia_ci'])} | "
                 f"{f(r['h8'])} {c(r['h8_ci'])} | {yn(r['h8_ci'])} |")
    L += ["", f"Unchanged in every variant: Computing = mean(d_code, d_gsm8k) = {f(R['row']['computing'])}; d_popqa, d_code, d_gsm8k; the item bootstrap of all tasks.",
          "Moves: the label resampling (row vs question) changes only the CIs; the question-level precision also changes the point estimates.", ""]
    md = "\n".join(L)
    print(md)
    open(a.out_md, "w", encoding="utf-8").write(md)
    json.dump({"protocol_sha256": sha, "results": R, "row_mode_reproduces_scorer": same}, open(a.out_md.replace(".md", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
