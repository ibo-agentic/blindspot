"""EXPLORATORY: score the blind census audit of Result 1 TriviaQA judge-only CoT accepts, as fixed in R1_TRIVIA_AUDIT_PROTOCOL_EXPLORATORY.md
(committed in 18e29fb before labelling).

Inputs (runs_combined/mechanism/): r1_trivia_judge_audit_BLIND.csv, r1_trivia_judge_audit_LABELLED.csv (BLIND columns + label + note),
r1_trivia_judge_audit_KEY.csv; the stored runs and the Llama judge cache (same as r1_census_prepare_EXPLORATORY.py).
Output: the markdown path given by --out_md (default R1_TRIVIA_AUDIT_RESULTS_EXPLORATORY.md beside this script). Prints aggregates only.

Steps
 1. Validate the LABELLED file against the BLIND file (same row_ids, no missing / extra / duplicate; question and answer_text identical; label in
    correct / incorrect / ambiguous). Any failure -> SystemExit, nothing written.
 2. Join with the KEY. The 13 Qwen2.5 samples shared by the default and direct cells are one row each.
 3. False-accept rate (protocol, planned analysis 1-2):
      over samples   = incorrect / (correct + incorrect), ambiguous excluded; sensitivity: ambiguous counted as false accepts (denominator = all rows).
      over questions = each question's rate = mean over its labelled samples (correct 0, incorrect 1; ambiguous excluded, or = 1 in the sensitivity);
                       the rate = unweighted mean over questions. Per model the question shared by both models counts once in each model.
                       Overall (not specified in the protocol; chosen here): one value per distinct question over all its samples of both models.
    Wilson 95% CIs. Over questions the Wilson interval is applied to the mean rate with n = number of questions (an approximation: the per-question
    rates are not 0/1 when a question has mixed labels).
 4. Result 1 TriviaQA repair per cell (Llama direct, Qwen2.5 default, Qwen2.5 direct) with the CoT samples labelled incorrect graded WRONG,
    selection and control (t9-t16) as frozen (v2+judge); sensitivity: ambiguous also flipped. Shown beside frozen v2+judge, judge-at-selection-only
    (selection v2+judge, outcomes v2 only) and plain v2. Item bootstrap, 500 draws, seed 0 (exp1.regress_stats, as exp1.py:4417-4422).
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)

LABELS = ("correct", "incorrect", "ambiguous")
BLIND_COLS = ["row_id", "question", "gold_aliases", "answer_text"]
R = os.path.join(PROJ, "run-pilot-results")
RUNS = {
    ("Llama", "direct"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Llama-3.1-8B-Instruct__trivia__direct"),
    ("Llama", "cot"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Llama-3.1-8B-Instruct__trivia__cot"),
    ("Qwen2.5", "default"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Qwen2.5-7B-Instruct__trivia"),
    ("Qwen2.5", "direct"): os.path.join(R, "unzipped_S1", "runs_S1", "p2a", "Qwen2.5-7B-Instruct__trivia__direct"),
    ("Qwen2.5", "cot"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Qwen2.5-7B-Instruct__trivia__cot"),
}
CELLS = [("Llama", "direct"), ("Qwen2.5", "default"), ("Qwen2.5", "direct")]
EXPECT_SEL = {("Llama", "direct"): 59, ("Qwen2.5", "default"): 108, ("Qwen2.5", "direct"): 159}
JUDGE = os.path.join(R, "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")
FLIPPED = "__audit_false_accept__"          # a key that is never the truth


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def validate(blind, lab):
    errs = []
    if not lab or list(lab[0])[:6] != BLIND_COLS + ["label", "note"]:
        errs.append(f"LABELLED columns are {list(lab[0]) if lab else []}, expected {BLIND_COLS + ['label', 'note']}")
    b = {r["row_id"]: r for r in blind}
    ids = [r["row_id"] for r in lab]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errs.append(f"duplicate row_id(s): {dup}")
    extra = sorted(set(ids) - set(b))
    missing = sorted(set(b) - set(ids))
    if extra:
        errs.append(f"row_id(s) not in BLIND: {extra}")
    if missing:
        errs.append(f"row_id(s) missing: {missing}")
    for r in lab:
        if r["row_id"] in b:
            for c in ("question", "answer_text"):
                if r[c] != b[r["row_id"]][c]:
                    errs.append(f"{r['row_id']}: {c} differs from BLIND")
        if r.get("label") not in LABELS:
            errs.append(f"{r['row_id']}: label {r.get('label')!r} not in {LABELS}")
    if errs:
        raise SystemExit("VALIDATION FAILED, nothing written:\n" + "\n".join(errs))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rates(rows, amb_false):
    """rows: dicts with label and question_id. Returns sample and question rates with counts."""
    val = lambda l: 1.0 if l == "incorrect" or (amb_false and l == "ambiguous") else 0.0 if l == "correct" else None
    v = [val(r["label"]) for r in rows]
    vs = [x for x in v if x is not None]
    k, n = int(sum(vs)), len(vs)
    byq = defaultdict(list)
    for r, x in zip(rows, v):
        if x is not None:
            byq[r["question_id"]].append(x)
    q = [float(np.mean(x)) for x in byq.values()]
    nq = len(q)
    mq = float(np.mean(q)) if q else float("nan")
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "ci": wilson(k, n),
            "nq": nq, "qrate": mq, "qci": wilson(mq * nq, nq) if nq else (float("nan"),) * 2,
            "nq_any_false": sum(1 for x in q if x > 0), "nq_all_false": sum(1 for x in q if x == 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelled", default=os.path.join(HERE, "r1_trivia_judge_audit_LABELLED.csv"))
    ap.add_argument("--blind", default=os.path.join(HERE, "r1_trivia_judge_audit_BLIND.csv"))
    ap.add_argument("--key", default=os.path.join(HERE, "r1_trivia_judge_audit_KEY.csv"))
    ap.add_argument("--out_md", default=os.path.join(HERE, "R1_TRIVIA_AUDIT_RESULTS_EXPLORATORY.md"))
    a = ap.parse_args()

    blind, lab = read_csv(a.blind), read_csv(a.labelled)
    validate(blind, lab)
    key = {r["row_id"]: r for r in read_csv(a.key)}
    assert set(key) == {r["row_id"] for r in lab}, "KEY row_ids differ from the labelled rows"
    rows = [{**r, **{k: key[r["row_id"]][k] for k in ("model", "terse_style", "item_id", "question_id", "cot_sample_index_1based")}} for r in lab]
    counts = {m: {l: sum(1 for r in rows if r["model"] == m and r["label"] == l) for l in LABELS} for m in ("Llama", "Qwen2.5")}
    counts["all"] = {l: sum(1 for r in rows if r["label"] == l) for l in LABELS}

    # ---------------- false-accept rates
    FA = {}
    for amb in (False, True):
        for m in ("Llama", "Qwen2.5", "all"):
            sub = [r for r in rows if m == "all" or r["model"] == m]
            FA[(m, amb)] = rates(sub, amb)
    # per cell (descriptive): a shared Qwen2.5 sample belongs to both Qwen2.5 cells
    FAcell = {}
    for fam, st in CELLS:
        sub = [r for r in rows if r["model"] == fam and st in r["terse_style"].split("+")]
        for amb in (False, True):
            FAcell[(fam, st, amb)] = rates(sub, amb)

    # ---------------- repair with false accepts flipped
    import exp1  # noqa: E402
    items = {it["qid"]: it for it in exp1._DATASET_LOADERS["trivia"]()}
    v2map = exp1._trivia_info_map("v2", items)
    jc = json.load(open(JUDGE, encoding="utf-8"))
    jmap = {q: {x for x, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
    runs = {k: exp1.load_samples(d) for k, d in RUNS.items()}
    K = {}
    for k, rr in runs.items():
        K[(k, "j")] = exp1._keys_for(rr, "trivia", False, v2map, "v2", judge=jmap)
        K[(k, "2")] = exp1._keys_for(rr, "trivia", False, v2map, "v2")

    flips = {False: defaultdict(set), True: defaultdict(set)}           # family -> {(item_id, 0-based sample index)}
    for r in rows:
        s = (r["item_id"], int(r["cot_sample_index_1based"]) - 1)
        if r["label"] == "incorrect":
            flips[False][r["model"]].add(s)
            flips[True][r["model"]].add(s)
        elif r["label"] == "ambiguous":
            flips[True][r["model"]].add(s)

    def stat(kt, kc, truth, ids):
        sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
        S = exp1.regress_stats(sel, ctrl, cot, np.arange(len(ids)), n_boot=500, seed=0)
        return {"n": S["n_selected"], "rep": 100 * S["effect"]["maj_correct"], "rep_ci": [100 * x for x in S["effect_ci"]["maj_correct"]],
                "brk": 100 * S["effect"]["still_uw"], "brk_ci": [100 * x for x in S["effect_ci"]["still_uw"]]}

    REP = {}
    for fam, st in CELLS:
        kt_j, kt_2 = K[((fam, st), "j")], K[((fam, st), "2")]
        kc_j, kc_2 = K[((fam, "cot"), "j")], K[((fam, "cot"), "2")]
        truth = {r["id"]: r["truth"] for r in runs[(fam, st)]}
        ids = [i for i in truth if i in kc_j]
        out = {"frozen": stat(kt_j, kc_j, truth, ids)}
        assert out["frozen"]["n"] == EXPECT_SEL[(fam, st)], (fam, st, out["frozen"]["n"])
        for amb in (False, True):
            kc_f = {i: list(v) for i, v in kc_j.items()}
            nflip = 0
            for (iid, s) in flips[amb][fam]:
                assert kc_f[iid][s] == truth[iid] and kc_2[iid][s] != truth[iid], ("flip target is not a judge-only accept", fam, iid, s)
                kc_f[iid][s] = FLIPPED
                nflip += 1
            out["flip_amb" if amb else "flip"] = stat(kt_j, kc_f, truth, ids)
        mix = {i: list(kt_j[i][:8]) + list(kt_2[i][8:16]) for i in ids}
        out["sel_only"] = stat(mix, kc_2, truth, ids)
        out["v2"] = stat(kt_2, kc_2, truth, ids)
        REP[(fam, st)] = out

    # ---------------- report
    pc = lambda x: f"{100 * x:.1f}%"
    ci = lambda c: f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"
    sg = lambda s, k: f"{s[k]:+.1f} [{s[k + '_ci'][0]:+.1f}, {s[k + '_ci'][1]:+.1f}]"
    L = ["# EXPLORATORY: Result 1 TriviaQA judge-only CoT accepts, blind census audit: results", "",
         "Status: **EXPLORATORY.** Scored as fixed in `R1_TRIVIA_AUDIT_PROTOCOL_EXPLORATORY.md` (commit 18e29fb, 2026-12-10 22:03 +0530, before labelling; "
         "the protocol and BLIND file are unchanged since). Labels: `r1_trivia_judge_audit_LABELLED.csv` (one labeller; file time 2026-12-11 08:57 +0530). "
         "Script: `runs_combined/mechanism/score_r1_trivia_audit_EXPLORATORY.py`. No frozen file, label or result is changed.", "",
         "Validation passed: 89 row_ids identical to the BLIND file (no missing, extra or duplicate), question and answer_text identical row by row, every label in correct / incorrect / ambiguous.", "",
         "## Labels", "", "| model | samples | correct | incorrect | ambiguous | questions |", "|---|---:|---:|---:|---:|---:|"]
    for m in ("Llama", "Qwen2.5", "all"):
        sub = [r for r in rows if m == "all" or r["model"] == m]
        L.append(f"| {m} | {len(sub)} | {counts[m]['correct']} | {counts[m]['incorrect']} | {counts[m]['ambiguous']} | {len({r['question_id'] for r in sub})} |")
    L += ["", "## False-accept rate (judge says correct, v2 says wrong; share the labeller calls incorrect)", "",
          "Over samples = incorrect / (correct + incorrect). Over questions = unweighted mean of per-question rates (each = mean over its samples). Wilson 95% CIs "
          "(for questions applied to the mean with n = questions: an approximation). 'all' over questions = one value per distinct question (29), pooling both models' samples "
          "of the one shared question (this pooling is not specified in the protocol).", "",
          "| model | ambiguous | over samples: k / n | rate [95% CI] | over questions: n | rate [95% CI] | questions with >= 1 false accept | questions all false |",
          "|---|---|---|---|---|---|---|---|"]
    for amb in (False, True):
        for m in ("Llama", "Qwen2.5", "all"):
            f = FA[(m, amb)]
            L.append(f"| {m} | {'counted as false accept (sensitivity)' if amb else 'excluded (main)'} | {f['k']} / {f['n']} | {pc(f['rate'])} {ci(f['ci'])} | {f['nq']} | "
                     f"{pc(f['qrate'])} {ci(f['qci'])} | {f['nq_any_false']} | {f['nq_all_false']} |")
    L += ["", "Per cell (descriptive; the 13 shared Qwen2.5 samples are in both Qwen2.5 cells):", "",
          "| cell | over samples: k / n, rate (main) | sensitivity (ambiguous = false) |", "|---|---|---|"]
    for fam, st in CELLS:
        f0, f1 = FAcell[(fam, st, False)], FAcell[(fam, st, True)]
        L.append(f"| {fam} trivia {st} | {f0['k']} / {f0['n']}, {pc(f0['rate'])} {ci(f0['ci'])} | {f1['k']} / {f1['n']}, {pc(f1['rate'])} {ci(f1['ci'])} |")
    L += ["", "## Result 1 TriviaQA repair with the false accepts flipped to wrong", "",
          "Repair = majority-correct share under CoT (c9-c16) minus under the control (t9-t16), pp of selected items; selection and control graded v2+judge as frozen "
          "unless the column says otherwise. 'flipped' = CoT samples labelled incorrect graded wrong; 'flipped + ambiguous' also flips ambiguous. "
          "'judge at selection only' = selection v2+judge, control and CoT v2 only (the case where every outcome-side judge accept, both arms, is false; "
          "`JUDGE_SELECTION_ONLY_EXPLORATORY.md`). Item bootstrap 500 draws, seed 0. The control's judge-only accepts were not audited and stay as frozen.", "",
          "| cell | n sel (v2+judge / v2) | frozen v2+judge | flipped (main) | flipped + ambiguous | judge at selection only | plain v2 |", "|---|---|---|---|---|---|---|"]
    for fam, st in CELLS:
        o = REP[(fam, st)]
        L.append(f"| {fam} trivia {st} | {o['frozen']['n']} / {o['v2']['n']} | {sg(o['frozen'], 'rep')} | {sg(o['flip'], 'rep')} | {sg(o['flip_amb'], 'rep')} | "
                 f"{sg(o['sel_only'], 'rep')} | {sg(o['v2'], 'rep')} |")
    L += ["", "Break (still-UW share under CoT minus control), same columns:", "",
          "| cell | frozen v2+judge | flipped (main) | flipped + ambiguous | judge at selection only | plain v2 |", "|---|---|---|---|---|---|"]
    for fam, st in CELLS:
        o = REP[(fam, st)]
        L.append(f"| {fam} trivia {st} | {sg(o['frozen'], 'brk')} | {sg(o['flip'], 'brk')} | {sg(o['flip_amb'], 'brk')} | {sg(o['sel_only'], 'brk')} | {sg(o['v2'], 'brk')} |")
    L += ["", "## Caveats", "",
          "* One labeller, not blind to the study's hypotheses (blind to model, style, item and judge verdict).",
          "* 89 samples cluster in 29 questions; the per-question rate is the less cluster-weighted summary.",
          "* Only CoT-side judge accepts were audited. Judge accepts in the selection half (t1-t8) and the control (t9-t16) are as frozen; "
          "the judge's effect through selection is not tested by this audit."]
    with open(a.out_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")

    # ---------------- printed summary (aggregates only)
    print("validation: PASSED (89 rows)")
    print("labels:", counts)
    for amb in (False, True):
        for m in ("Llama", "Qwen2.5", "all"):
            f = FA[(m, amb)]
            print(f"FA {'amb=false' if amb else 'main     '} {m:8s} samples {f['k']}/{f['n']} {pc(f['rate'])} {ci(f['ci'])} | questions n={f['nq']} {pc(f['qrate'])} {ci(f['qci'])}")
    for fam, st in CELLS:
        o = REP[(fam, st)]
        print(f"repair {fam} {st}: frozen {sg(o['frozen'], 'rep')} | flipped {sg(o['flip'], 'rep')} | flipped+amb {sg(o['flip_amb'], 'rep')} | "
              f"sel-only {sg(o['sel_only'], 'rep')} | v2 {sg(o['v2'], 'rep')}")
    print("wrote", a.out_md)


if __name__ == "__main__":
    main()
