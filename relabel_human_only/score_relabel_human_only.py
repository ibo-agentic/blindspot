"""Scoring of the human-only relabelling (notes/RELABEL_PROTOCOL_HUMAN_ONLY.md). Zero GPU; reads stored files only; changes none of them.
Written and tested on FAKE labels only before any real label existed (the test lives outside the repository). It refuses to run if the protocol does not match its recorded sha256.

  (a) 150-row TriviaQA judge validation: the new labels replace `hand_label`; the stored Llama judge verdicts (`llm_judge` of
      run-pilot-results/unzipped_S1/judge/Llama-3.1-8B-Instruct_audit_judged.csv) are unchanged; the table is the unchanged exp1.cmd_judge_eval (agreement, Cohen's kappa
      3-class and correct-vs-rest, false-accept, false-reject, confusion; overall and per answering model). The same function on the old labels gives the old numbers.
  (b) 80-row Qwen3 trivia audit: the new labels replace the old ones in the unchanged scoring code of AUDIT_QWEN3_TRIVIA_PROTOCOL.md (qwen3_trivia_audit.cmd_score; the arm of each
      row comes from the original qwen3_trivia_blind_audit_KEY.csv through the original row number). The preregistered result (AUDIT_QWEN3_TRIVIA_RESULTS.json) is printed next to it.
  For both: Cohen's kappa between the old and the new labels (3-class and correct-vs-rest), the old-by-new table, and the number of changed rows.

usage: py -3.14 relabel_human_only/score_relabel_human_only.py                      (real files; run once, after labelling is finished)
       every input path can be overridden (see --help); `--check_only` checks the BLIND / KEY files against the originals and the shuffle, reads no label and no verdict."""
import argparse, contextlib, csv, hashlib, io, json, math, os, random, sys, tempfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
MECH = os.path.join(PROJ, "runs_combined", "mechanism")
for p in (MECH, PROJ):
    if p not in sys.path:
        sys.path.insert(0, p)

SEED = 20261216
COLS = ["row_id", "question", "gold_value", "gold_aliases", "model_answer", "hand_label"]
LABELS = ("correct", "incorrect", "ambiguous")
JUDGE_MODEL = "Llama-3.1-8B-Instruct"
D = {  # default input paths
    "protocol": os.path.join(PROJ, "notes", "RELABEL_PROTOCOL_HUMAN_ONLY.md"),
    "protocol_sha": os.path.join(PROJ, "notes", "RELABEL_PROTOCOL_HUMAN_ONLY.sha256.txt"),
    "val_blind": os.path.join(HERE, "validation_BLIND.csv"), "val_key": os.path.join(HERE, "validation_KEY.csv"),
    "val_labels": os.path.join(HERE, "validation_LABELLED_HUMAN.csv"),
    "q_blind": os.path.join(HERE, "qwen3_BLIND.csv"), "q_key": os.path.join(HERE, "qwen3_KEY.csv"), "q_labels": os.path.join(HERE, "qwen3_LABELLED_HUMAN.csv"),
    "val_old": os.path.join(PROJ, "runs_combined", "phase0", "trivia_audit_labeled.csv"),
    "val_judged": os.path.join(PROJ, "run-pilot-results", "unzipped_S1", "judge", f"{JUDGE_MODEL}_audit_judged.csv"),
    "val_stored_eval": os.path.join(PROJ, "runs_combined", "phase2", "judge", JUDGE_MODEL, "judge_eval.json"),
    "q_orig_sheet": os.path.join(MECH, "qwen3_trivia_blind_audit.csv"), "q_old": os.path.join(MECH, "qwen3_trivia_blind_audit_LABELLED.csv"),
    "q_orig_key": os.path.join(MECH, "qwen3_trivia_blind_audit_KEY.csv"), "q_prereg": os.path.join(MECH, "AUDIT_QWEN3_TRIVIA_RESULTS.json"),
}


# ------------------------------------------------------------------ small helpers
def read_csv(path, skip_comments=False):
    txt = open(path, encoding="utf-8-sig", newline="").read()
    if skip_comments:
        txt = "".join(l for l in txt.splitlines(True) if not l.startswith("#"))
    return list(csv.DictReader(io.StringIO(txt, newline="")))


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_protocol(protocol, record):
    sha = sha256_file(protocol)
    rec = [l.split(":", 1)[1].strip() for l in open(record, encoding="utf-8") if l.startswith("sha256:")]
    if not rec or rec[0] != sha:
        raise SystemExit(f"STOP: {protocol} sha256 {sha} does not match the record {rec}")
    return sha


def shuffles(n_val=150, n_q=80, seed=SEED):
    """Protocol section 5: one generator; validation permutation first, then the Qwen3 permutation."""
    rng = random.Random(seed)
    pv = list(range(1, n_val + 1)); rng.shuffle(pv)
    pq = list(range(1, n_q + 1)); rng.shuffle(pq)
    return pv, pq


def build_blind(A, B):
    """A: the 150 rows of trivia_audit_labeled.csv (dicts); B: the 80 rows of qwen3_trivia_blind_audit.csv. Returns the BLIND rows and KEY rows exactly as written to the files."""
    pv, pq = shuffles(len(A), len(B))
    val = [[f"V{n:03d}", A[o - 1]["question"], A[o - 1]["gold_value"], A[o - 1]["gold_aliases_raw"], A[o - 1]["terse_answer_example"], ""] for n, o in enumerate(pv, 1)]
    q = [[f"Q{n:02d}", B[o - 1]["question"], B[o - 1]["gold_value"], B[o - 1]["gold_aliases"], B[o - 1]["model_answer"], ""] for n, o in enumerate(pq, 1)]
    return {"val": val, "q": q, "val_key": [(f"V{n:03d}", o) for n, o in enumerate(pv, 1)], "q_key": [(f"Q{n:02d}", o) for n, o in enumerate(pq, 1)]}


def check_blind_and_keys(P, A, B):
    """BLIND and KEY files against the originals (non-label columns only) and the recomputed shuffle. Returns nothing; stops on any difference."""
    exp = build_blind(A, B)
    for tag, bp, kp in (("val", P["val_blind"], P["val_key"]), ("q", P["q_blind"], P["q_key"])):
        got = [[r[c] for c in COLS] for r in read_csv(bp)]
        if got != exp[tag]:
            raise SystemExit(f"STOP: {bp} differs from the rows rebuilt from the originals and the shuffle (seed {SEED})")
        key = [(r["row_id"], int(r["orig_row"])) for r in read_csv(kp, skip_comments=True)]
        if key != exp[tag + "_key"]:
            raise SystemExit(f"STOP: {kp} differs from the shuffle (seed {SEED})")


def read_new_labels(labels_path, blind_path, key_path):
    """{orig_row: label}. The labelled file must equal the BLIND file in every column but hand_label, and every hand_label must be correct / incorrect / ambiguous."""
    lab, blind = read_csv(labels_path), read_csv(blind_path)
    if len(lab) != len(blind):
        raise SystemExit(f"STOP: {labels_path} has {len(lab)} rows, {blind_path} has {len(blind)}")
    out = {}
    key = {r["row_id"]: int(r["orig_row"]) for r in read_csv(key_path, skip_comments=True)}
    for x, b in zip(lab, blind):
        if any(x[c] != b[c] for c in COLS[:5]):
            raise SystemExit(f"STOP: row {b['row_id']} of {labels_path} differs from the BLIND file in a column other than hand_label")
        v = (x["hand_label"] or "").strip().lower()
        if v not in LABELS:
            raise SystemExit(f"STOP: row {b['row_id']} has hand_label {v!r}; every row needs correct / incorrect / ambiguous")
        out[key[b["row_id"]]] = v
    return out


def kappa_report(old, new, kappa):
    """old, new: label lists in the same row order. Cohen's kappa 3-class and correct-vs-rest, old-by-new table, changed rows."""
    ob, nb = ["correct" if x == "correct" else "not" for x in old], ["correct" if x == "correct" else "not" for x in new]
    table = {f"old={a}": {f"new={b}": sum(x == a and y == b for x, y in zip(old, new)) for b in LABELS} for a in LABELS}
    return {"n": len(old), "kappa_3class": kappa(old, new, LABELS), "kappa_correct_vs_rest": kappa(ob, nb, ("correct", "not")),
            "agree_3class": sum(x == y for x, y in zip(old, new)) / len(old), "changed": sum(x != y for x, y in zip(old, new)), "table_old_by_new": table,
            "counts_old": {l: old.count(l) for l in LABELS}, "counts_new": {l: new.count(l) for l in LABELS}}


def kappa_lines(k):
    t = k["table_old_by_new"]
    L = [f"n = {k['n']}; labels changed: {k['changed']} ({100 * k['changed'] / k['n']:.1f}%); 3-class agreement {100 * k['agree_3class']:.1f}%",
         f"Cohen's kappa old vs new: 3-class {k['kappa_3class']:.3f}; correct-vs-rest {k['kappa_correct_vs_rest']:.3f}",
         f"counts old {k['counts_old']} / new {k['counts_new']}", "", "| old \\ new | correct | incorrect | ambiguous |", "|---|---:|---:|---:|"]
    for a in LABELS:
        L.append(f"| {a} | " + " | ".join(str(t[f'old={a}'][f'new={b}']) for b in LABELS) + " |")
    return L


def same_json(a, b, tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_json(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol
        return False
    return a == b


# ------------------------------------------------------------------ (a) judge validation
def judge_eval_on(exp1, rows, out_dir, tag):
    """Runs the unchanged exp1.cmd_judge_eval on `rows` (dicts with model, hand_label, llm_judge). Returns (printed text, parsed judge_eval.json)."""
    d = tempfile.mkdtemp(prefix="relabel_je_")
    p = os.path.join(d, "in.csv")
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["model", "hand_label", "llm_judge"]); w.writeheader()
        w.writerows([{k: r[k] for k in ("model", "hand_label", "llm_judge")} for r in rows])
    od = os.path.join(out_dir, "judge_eval_" + tag)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exp1.cmd_judge_eval(SimpleNamespace(labels=p, out=od))
    os.remove(p); os.rmdir(d)
    return buf.getvalue(), json.load(open(os.path.join(od, "judge_eval.json"), encoding="utf-8"))


def score_validation(P, exp1, out_dir, new_by_orig):
    old = read_csv(P["val_old"])
    judged = read_csv(P["val_judged"])
    fields = ("item_id", "model", "question", "gold_value", "gold_aliases_raw", "terse_answer_example")
    if len(old) != len(judged) or any(any(a[c] != b[c] for c in fields) for a, b in zip(old, judged)):
        raise SystemExit("STOP: the judged file is not row-by-row the same audit as trivia_audit_labeled.csv")
    if any(a["hand_label"] != b["hand_label"] for a, b in zip(old, judged)):
        raise SystemExit("STOP: hand_label differs between trivia_audit_labeled.csv and the judged file")
    if any(not (b["llm_judge"] or "").strip() for b in judged):
        raise SystemExit("STOP: the judged file has an empty llm_judge")
    if sorted(new_by_orig) != list(range(1, len(old) + 1)):
        raise SystemExit("STOP: new labels do not cover original rows 1..150")
    rows_old = [{"model": b["model"], "hand_label": b["hand_label"].strip().lower(), "llm_judge": b["llm_judge"]} for b in judged]
    rows_new = [dict(r, hand_label=new_by_orig[i]) for i, r in enumerate(rows_old, 1)]
    txt_old, js_old = judge_eval_on(exp1, rows_old, out_dir, "old_labels")
    txt_new, js_new = judge_eval_on(exp1, rows_new, out_dir, "new_labels_HUMAN_ONLY")
    repro = None
    if P.get("val_stored_eval") and os.path.exists(P["val_stored_eval"]):
        repro = same_json(js_old, json.load(open(P["val_stored_eval"], encoding="utf-8")))
    k = kappa_report([r["hand_label"] for r in rows_old], [r["hand_label"] for r in rows_new], exp1._kappa)
    return {"txt_old": txt_old, "txt_new": txt_new, "eval_old": js_old, "eval_new": js_new, "kappa": k, "old_reproduces_stored_judge_eval": repro}


# ------------------------------------------------------------------ (b) Qwen3 audit
def score_qwen3(P, out_dir, new_by_orig, boot):
    import qwen3_trivia_audit as Q
    old = read_csv(P["q_old"])
    old_by_orig = {int(r["row"]): (r["hand_label"] or "").strip().lower() for r in old}
    if sorted(new_by_orig) != sorted(old_by_orig):
        raise SystemExit("STOP: new labels do not cover the 80 original rows")
    d = tempfile.mkdtemp(prefix="relabel_q_")
    lp = os.path.join(d, "labels.csv")
    with open(lp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["row", "hand_label"]); w.writerows([[o, new_by_orig[o]] for o in sorted(new_by_orig)])
    out_md = os.path.join(out_dir, "RELABEL_QWEN3_RESULTS_HUMAN_ONLY.md")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        Q.cmd_score(SimpleNamespace(labels=lp, key=P["q_orig_key"], roots=None, judge_cache=None, boot=boot, out_md=out_md))
    os.remove(lp); os.rmdir(d)
    new = json.load(open(out_md.replace(".md", ".json"), encoding="utf-8"))
    pre = json.load(open(P["q_prereg"], encoding="utf-8")) if P.get("q_prereg") and os.path.exists(P["q_prereg"]) else None
    rows = sorted(old_by_orig)
    import exp1
    k = kappa_report([old_by_orig[o] for o in rows], [new_by_orig[o] for o in rows], exp1._kappa)
    return {"new": new, "prereg": pre, "kappa": k, "printed": buf.getvalue(), "out_md": out_md}


def pct(x):
    return f"{100 * x:.1f}%"


def qwen3_side_by_side(r):
    n, p = r["new"], r["prereg"]
    pc = lambda s: f"{pct(s['precision'])} [{pct(s['precision_ci'][0])[:-1]}, {pct(s['precision_ci'][1])}]"
    def corr(c, key):   # d_trivia / h8 are stored in fractions by qwen3_trivia_audit.correction (printed with 100 * x)
        return f"{100 * c[key]:+.1f} [{100 * c[key + '_ci'][0]:+.1f}, {100 * c[key + '_ci'][1]:+.1f}]"
    L = ["| quantity | preregistered (original labels) | human-only relabel (check) |", "|---|---|---|"]
    for a in ("think", "cot"):
        so, sn = (p["arms"][a] if p else None), n["arms"][a]
        L.append(f"| {a}: correct / incorrect / ambiguous | " + (f"{so['correct']} / {so['incorrect']} / {so['ambiguous']}" if so else "n/a") + f" | {sn['correct']} / {sn['incorrect']} / {sn['ambiguous']} |")
        L.append(f"| {a}: judge precision [Wilson 95% CI] | " + (pc(so) if so else "n/a") + f" | {pc(sn)} |")
        L.append(f"| {a}: false-accept [Wilson 95% CI] | " + (f"{pct(so['false_accept'])} [{pct(so['false_accept_ci'][0])[:-1]}, {pct(so['false_accept_ci'][1])}]" if so else "n/a")
                 + f" | {pct(sn['false_accept'])} [{pct(sn['false_accept_ci'][0])[:-1]}, {pct(sn['false_accept_ci'][1])}] |")
    L.append("| FA difference think - CoT [Newcombe] | " + (f"{100 * p['fa_diff_think_minus_cot']:+.1f} [{100 * p['fa_diff_ci'][0]:+.1f}, {100 * p['fa_diff_ci'][1]:+.1f}] pp" if p else "n/a")
             + f" | {100 * n['fa_diff_think_minus_cot']:+.1f} [{100 * n['fa_diff_ci'][0]:+.1f}, {100 * n['fa_diff_ci'][1]:+.1f}] pp |")
    L.append("| corrected d_trivia [95% CI] pp | " + (corr(p["corrected"], "d_trivia") if p else "n/a") + f" | {corr(n['corrected'], 'd_trivia')} |")
    L.append("| corrected H8 [95% CI] pp | " + (corr(p["corrected"], "h8") if p else "n/a") + f" | {corr(n['corrected'], 'h8')} |")
    L.append("| decision of the protocol | " + (p["audit_label"] if p else "n/a") + f" | {n['audit_label']} |")
    L.append("| sensitivity, ambiguous = correct: d_trivia / H8 | " + (f"{corr(p['sensitivity_ambiguous_correct'], 'd_trivia')} / {corr(p['sensitivity_ambiguous_correct'], 'h8')}" if p else "n/a")
             + f" | {corr(n['sensitivity_ambiguous_correct'], 'd_trivia')} / {corr(n['sensitivity_ambiguous_correct'], 'h8')} |")
    return L


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k, v in D.items():
        ap.add_argument("--" + k, default=v)
    ap.add_argument("--out_dir", default=HERE)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws of the Qwen3 scoring code (protocol: 2000)")
    ap.add_argument("--check_only", action="store_true", help="check BLIND / KEY files against the originals and the shuffle; read no label and no verdict")
    ap.add_argument("--skip_qwen3", action="store_true", help="test helper: skip part (b)")
    a = ap.parse_args(argv)
    P = {k: getattr(a, k) for k in D}
    sha = check_protocol(P["protocol"], P["protocol_sha"])
    A = [{c: r[c] for c in ("question", "gold_value", "gold_aliases_raw", "terse_answer_example")} for r in read_csv(P["val_old"])]
    B = read_csv(P["q_orig_sheet"])
    check_blind_and_keys(P, A, B)
    print(f"protocol sha256 {sha}: matches the record\nBLIND and KEY files: match the originals and the shuffle (seed {SEED})")
    if a.check_only:
        return
    import exp1
    os.makedirs(a.out_dir, exist_ok=True)
    lab_sha = {n: sha256_file(P[n]) for n in ("val_labels", "q_labels")}
    print("sha256 of the label files:", lab_sha)
    new_val = read_new_labels(P["val_labels"], P["val_blind"], P["val_key"])
    new_q = read_new_labels(P["q_labels"], P["q_blind"], P["q_key"])
    RV = score_validation(P, exp1, a.out_dir, new_val)
    md = ["# Human-only relabelling: results", "", f"Protocol `notes/RELABEL_PROTOCOL_HUMAN_ONLY.md`, sha256 {sha} (matches its record). Label files: " + ", ".join(f"`{os.path.basename(P[n])}` sha256 {s}" for n, s in lab_sha.items()) + ".", "",
          "## (a) 150-row TriviaQA judge validation (main numbers: human-only labels; old AI-assisted numbers beside them)", "",
          "Judge verdicts: stored Llama-3.1-8B-Instruct `llm_judge` column, unchanged. Table: unchanged `exp1.cmd_judge_eval`.", "",
          "### New labels (human-only)", "", "```", RV["txt_new"].rstrip(), "```", "", "### Old labels (AI-assisted), same function", "", "```", RV["txt_old"].rstrip(), "```", ""]
    if RV["old_reproduces_stored_judge_eval"] is not None:
        md += [f"Old numbers reproduce the stored `judge_eval.json`: **{RV['old_reproduces_stored_judge_eval']}**.", ""]
    md += ["### Old vs new labels", ""] + kappa_lines(RV["kappa"]) + [""]
    print("\n".join(md))
    summary = {"protocol_sha256": sha, "label_files_sha256": lab_sha, "validation": {k: RV[k] for k in ("eval_old", "eval_new", "kappa", "old_reproduces_stored_judge_eval")}}
    n_a = len(md)
    if not a.skip_qwen3:
        RQ = score_qwen3(P, a.out_dir, new_q, a.boot)
        md += ["## (b) 80-row Qwen3 trivia audit (the preregistered result stays as preregistered; the human-only relabel is a check)", "",
               f"Scoring code: `qwen3_trivia_audit.py` (unchanged), bootstrap {a.boot} draws; full output of the relabel scoring: `{os.path.basename(RQ['out_md'])}`.", ""] + qwen3_side_by_side(RQ) + ["", "### Old vs new labels", ""] + kappa_lines(RQ["kappa"]) + [""]
        summary["qwen3"] = {"kappa": RQ["kappa"], "new": RQ["new"], "prereg": RQ["prereg"]}
        print("\n".join(md[n_a:]))
    open(os.path.join(a.out_dir, "RELABEL_RESULTS_HUMAN_ONLY.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md))
    json.dump(summary, open(os.path.join(a.out_dir, "RELABEL_RESULTS_HUMAN_ONLY.json"), "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", os.path.join(a.out_dir, "RELABEL_RESULTS_HUMAN_ONLY.md"))


if __name__ == "__main__":
    main()
