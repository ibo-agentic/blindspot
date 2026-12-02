"""Blind judge audit of the mixed task (DECISION_RULES_AMENDMENT_5.md, gate G2). Two commands.

  make  : 60 rows = 30 the Llama judge called CORRECT + 30 it called INCORRECT (15 + 15 for each answering model: Qwen2.5-7B, Llama-3.1-8B), drawn with a fixed seed
          from the distinct (item, answer) pairs that the v2 alias grader marked WRONG in the mixed runs and that the judge cache holds (pairs produced by exactly one
          answering family; an 'ambiguous' / empty verdict counts as 'judge incorrect', as the grader only uses 'correct').
          Writes mixed_blind_audit.csv (to label: question, gold, aliases, model answer; hand_label empty), mixed_blind_audit_KEY.csv (SEPARATE: model, judge verdict,
          stratum, pair key), mixed_blind_audit_strata.json (population sizes) and mixed_blind_audit_README.txt. Do not open the KEY before labelling.
  score : after hand_label is filled with correct / incorrect / ambiguous (ambiguous counts as NOT correct; the sensitivity counts it as correct).
          Reweights the four strata to their population sizes. Weighted false-accept = P(judge correct | hand not correct) = sum_s N_Cs a_s / (sum_s N_Cs a_s + sum_s N_Is b_s),
          a_s = share hand-not-correct among the labelled judge-correct rows of model s, b_s = the same among the judge-incorrect rows. Also precision, false-reject, kappa.
          95% CI: stratified bootstrap (2000 draws, seed 0). Writes <labels>_score.json: {"weighted_false_accept", ..., "main_grader"}; gate: > 10% -> v2 is the main grader.
usage: python runs_combined/mechanism/mixed_audit.py make --mixed_root <runs_MIXED> --judge_cache <judge_cache.json> --restrict_ids <a.json,b.json> --out_dir <dir>
       python runs_combined/mechanism/mixed_audit.py score --labels <mixed_blind_audit.csv> --key <mixed_blind_audit_KEY.csv> --strata <mixed_blind_audit_strata.json>"""
import argparse, csv, json, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1  # noqa: E402

FAMS = ("Qwen2.5", "Llama")
N_PER_STRATUM, SEED, FA_MAX, BOOT = 15, 20261202, 0.10, 2000


def population(loaded, cache):
    """{(fam, 'C'|'I'): [pair, ...]} over the mixed-task pairs produced by exactly one family and judged in `cache`."""
    pairs = exp1.judge_pairs([x for x in loaded if x[2]["task"] == "mixed"], {}, subset="all")
    pop = {(f, v): [] for f in FAMS for v in ("C", "I")}
    for p in sorted(pairs, key=lambda p: (p["qid"], p["answer_norm"])):
        verdict = cache["verdicts"].get(p["qid"], {}).get(p["answer_norm"])
        if verdict is None or len(p["fams"]) != 1 or p["fams"][0] not in FAMS:
            continue
        pop[(p["fams"][0], "C" if verdict == "correct" else "I")].append({**p, "verdict": verdict})
    return pop


def cmd_make(a):
    loaded = exp1._discover_runs([a.mixed_root])
    if a.restrict_ids:
        loaded = exp1.restrict_mixed_rows(loaded, a.restrict_ids)
    pop = population(loaded, json.load(open(a.judge_cache, encoding="utf-8")))
    rng = random.Random(SEED)
    short = {k: len(v) for k, v in pop.items()}
    for k, n in short.items():
        if n < N_PER_STRATUM:
            raise SystemExit(f"STOP: stratum {k} has only {n} pairs, need {N_PER_STRATUM}")
    rows = []
    for k, v in pop.items():
        for p in rng.sample(v, N_PER_STRATUM):
            rows.append((k, p))
    rng.shuffle(rows)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "mixed_blind_audit.csv"), "w", newline="", encoding="utf-8-sig") as f1, \
            open(os.path.join(a.out_dir, "mixed_blind_audit_KEY.csv"), "w", newline="", encoding="utf-8-sig") as f2:
        w1 = csv.writer(f1)
        w2 = csv.writer(f2)
        w1.writerow(["row", "question", "gold_value", "gold_aliases", "model_answer", "hand_label"])
        w2.writerow(["row", "answering_family", "judge_verdict", "stratum", "pair_key", "answer_norm"])
        for n, (k, p) in enumerate(rows, 1):
            w1.writerow([n, p["question"], p["gold"], " | ".join(p["aliases"]), p["answer_raw"], ""])
            w2.writerow([n, k[0], p["verdict"], f"{k[0]}|{k[1]}", p["qid"], p["answer_norm"]])
    json.dump({"population": {f"{k[0]}|{k[1]}": n for k, n in short.items()}, "n_per_stratum": N_PER_STRATUM, "seed": SEED, "gate": "weighted false-accept > 10% -> v2 main grader"},
              open(os.path.join(a.out_dir, "mixed_blind_audit_strata.json"), "w"), indent=1)
    open(os.path.join(a.out_dir, "mixed_blind_audit_README.txt"), "w").write(
        "BLIND AUDIT of the Llama judge on the mixed task (60 rows) -- how to label\n\n"
        "File to label: mixed_blind_audit.csv. Fill hand_label with exactly one of: correct / incorrect / ambiguous.\n"
        "  correct   = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms; a true, more specific answer also counts)\n"
        "  incorrect = wrong, or too vague to answer the question\n  ambiguous = defensible either way\n"
        "Judge only from the question, gold and aliases shown, plus your own knowledge. Every row is an answer the v2 alias grader marked WRONG. Half were accepted by the\n"
        "LLM judge, half rejected; the answering model is hidden. DO NOT OPEN mixed_blind_audit_KEY.csv or the strata file before you have finished.\n\n"
        "When done: python runs_combined/mechanism/mixed_audit.py score --labels mixed_blind_audit.csv --key mixed_blind_audit_KEY.csv --strata mixed_blind_audit_strata.json\n"
        f"Seed {SEED}. Rule: weighted false-accept > 10% -> v2 is the main grader for the mixed task, v2+judge the sensitivity row.\n")
    print(f"wrote {len(rows)} rows to {a.out_dir}; population {short}")


def weighted(labels, key, strata, amb_correct=False, boot=0, seed=0):
    """labels: {row: 'correct'|'incorrect'|'ambiguous'}; key: {row: (family, 'C'|'I')}. Returns the weighted statistics (and a bootstrap CI of the false-accept if boot)."""
    cells = {}
    for r, lab in labels.items():
        ok = lab == "correct" or (amb_correct and lab == "ambiguous")
        cells.setdefault(key[r], []).append(0 if ok else 1)          # 1 = hand NOT correct
    N = {tuple(k.split("|")): v for k, v in strata["population"].items()}

    def stats(cells_):
        fp = sum(N[(f, "C")] * np.mean(cells_[(f, "C")]) for f in FAMS)               # judge correct, hand not correct
        tp = sum(N[(f, "C")] * (1 - np.mean(cells_[(f, "C")])) for f in FAMS)
        tn = sum(N[(f, "I")] * np.mean(cells_[(f, "I")]) for f in FAMS)               # judge incorrect, hand not correct
        fn = sum(N[(f, "I")] * (1 - np.mean(cells_[(f, "I")])) for f in FAMS)
        t = tp + fp + tn + fn
        po, pe = (tp + tn) / t, ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / t ** 2
        return {"weighted_false_accept": fp / (fp + tn) if fp + tn else float("nan"), "precision": tp / (tp + fp) if tp + fp else float("nan"),
                "false_reject": fn / (fn + tp) if fn + tp else float("nan"), "kappa": (po - pe) / (1 - pe) if pe < 1 else float("nan")}

    out = stats({k: np.array(v) for k, v in cells.items()})
    if boot:
        rng = np.random.default_rng(seed)
        d = []
        for _ in range(boot):
            d.append(stats({k: np.array(v)[rng.integers(0, len(v), len(v))] for k, v in cells.items()})["weighted_false_accept"])
        out["false_accept_ci95"] = np.nanpercentile(d, [2.5, 97.5]).tolist()
    out["n_labelled"] = {f"{k[0]}|{k[1]}": len(v) for k, v in cells.items()}
    return out


def cmd_score(a):
    key = {}
    for r in csv.DictReader(open(a.key, encoding="utf-8-sig")):
        key[int(r["row"])] = (r["answering_family"], "C" if r["judge_verdict"] == "correct" else "I")
    labels = {}
    for r in csv.DictReader(open(a.labels, encoding="utf-8-sig")):
        lab = (r["hand_label"] or "").strip().lower()
        if lab not in ("correct", "incorrect", "ambiguous"):
            raise SystemExit(f"STOP: row {r['row']} has hand_label {lab!r}; every row needs correct / incorrect / ambiguous")
        labels[int(r["row"])] = lab
    if set(labels) != set(key):
        raise SystemExit("STOP: the label file and the key file do not have the same rows")
    strata = json.load(open(a.strata))
    main = weighted(labels, key, strata, False, BOOT, 0)
    sens = weighted(labels, key, strata, True)
    fa = main["weighted_false_accept"]
    res = {**main, "ambiguous_counted_correct": sens, "gate_false_accept_max": FA_MAX, "main_grader": "v2" if fa > FA_MAX else "v2+judge",
           "hand_labels": {k: sum(v == k for v in labels.values()) for k in ("correct", "incorrect", "ambiguous")}}
    out = a.labels.replace(".csv", "_score.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"weighted false-accept {100 * fa:.1f}% (gate {100 * FA_MAX:.0f}%): main grader for the mixed task = {res['main_grader']} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--mixed_root", required=True)
    m.add_argument("--judge_cache", required=True)
    m.add_argument("--restrict_ids", default="")
    m.add_argument("--out_dir", required=True)
    s = sub.add_parser("score")
    s.add_argument("--labels", required=True)
    s.add_argument("--key", required=True)
    s.add_argument("--strata", required=True)
    a = ap.parse_args()
    {"make": cmd_make, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
