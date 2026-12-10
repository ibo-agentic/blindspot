"""Blind judge audit for amendment 8, trivia only (AUDIT_QWEN3_TRIVIA_PROTOCOL.md). Zero GPU; reads stored runs only; changes none of them and does not touch
amendment 8, qwen3_think_vs_cot_analysis.py or its results. Two commands; both refuse to run if the protocol does not match its recorded sha256.

  make  : population = judge-only accepts (v2 wrong, v2 + judge correct) among samples 9-16 of direct_think and cot_nothink on the 213 main-grader selected trivia items.
          40 rows per arm (random.Random(20261210): think, then CoT, then one shuffle of the 80). Writes qwen3_trivia_blind_audit.csv (row, question, gold_value,
          gold_aliases, model_answer, hand_label empty; same format as mixed_blind_audit.csv), qwen3_trivia_blind_audit_KEY.csv (arm and judge info; do not open before
          labelling) and a README. Prints population sizes only: no repair or d number.
  score : refuses until every hand_label is correct / incorrect / ambiguous. Per arm: precision and false-accept with Wilson 95% CIs, FA difference (Newcombe);
          corrected d_trivia (judge-only pairs kept with the arm's hand precision) and corrected H8 with a bootstrap over items and labels; the decision of the protocol.
usage: python qwen3_trivia_audit.py make  [--roots ...] [--judge_cache ...] [--out_dir DIR]
       python qwen3_trivia_audit.py score [--labels CSV] [--key CSV] [--roots ...] [--judge_cache ...] [--out_md AUDIT_QWEN3_TRIVIA_RESULTS.md]"""
import argparse, csv, hashlib, json, math, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import qwen3_think_vs_cot_analysis as QA  # noqa: E402  (frozen amendment-8 code, imported unchanged)

exp1, CA = QA.exp1, QA.CA
MC = CA.MC
PROTOCOL = "AUDIT_QWEN3_TRIVIA_PROTOCOL.md"
PROTOCOL_SHA = "AUDIT_QWEN3_TRIVIA_PROTOCOL.sha256.txt"
TASK = "trivia"
ARMS = ("think", "cot")
N_PER_ARM, SAMPLE_SEED = 40, 20261210
BOOT, BOOT_SEED = 2000, 1
Z = 1.959963984540054
LABELS = ("correct", "incorrect", "ambiguous")
BLIND = "qwen3_trivia_blind_audit.csv"
KEY = "qwen3_trivia_blind_audit_KEY.csv"
L_SURVIVES = "trivia advantage survives the audit"
L_DEPENDS = "trivia advantage depends on judge accepts"
ROOTS_DEFAULT = QA.STORED_DEFAULT + [os.path.join("runs_combined", "qwen3_full", "A", "runs_QWEN3_FULL_A"), os.path.join("runs_combined", "qwen3_full", "B", "runs_QWEN3_FULL_B")]
JUDGE_DEFAULT = [os.path.join("run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"),
                 os.path.join("runs_combined", "qwen3_full", "A", "runs_QWEN3_FULL_A", "judge", "judge_cache.json")]


def check_protocol(here=HERE):
    sha = hashlib.sha256(open(os.path.join(here, PROTOCOL), "rb").read()).hexdigest()
    rec = [l.split(":", 1)[1].strip() for l in open(os.path.join(here, PROTOCOL_SHA), encoding="utf-8") if l.startswith("sha256:")]
    if not rec or rec[0] != sha:
        raise SystemExit(f"STOP: {PROTOCOL} sha256 {sha} does not match the record {rec}")
    return sha


# ------------------------------------------------------------------ population and sample
def answer_shown(text):
    """The answer the grader and the judge read: text after the LAST </think> (think arm), then the ANSWER line (exp1.judge_answer_text), as in mixed_blind_audit.csv."""
    t = text or ""
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    return exp1.judge_answer_text(t)


def judge_only(km, kv, truth):
    """True for a sample the main grader (v2 + judge) accepts but the v2 alias grader alone rejects."""
    return km == truth and kv is not None and kv != truth


def population(rows, keys_main, keys_v2, sel_ids):
    """rows / keys_*: {arm: ...}; sel_ids: the main-grader selected item ids. Returns {arm: [record]} over samples 9-16 (index 8..15) of each arm."""
    pop = {a: [] for a in ARMS}
    terse = {r["id"]: r for r in rows["terse"]}
    for a in ARMS:
        for r in sorted(rows[a], key=lambda r: r["id"]):
            if r["id"] not in sel_ids:
                continue
            t, meta = r["truth"], terse[r["id"]].get("meta", {})
            for j in range(8, min(16, len(r["samples"]))):
                km, kv = keys_main[a][r["id"]][j], keys_v2[a][r["id"]][j]
                if judge_only(km, kv, t):
                    pop[a].append({"arm": a, "item_id": r["id"], "qid": meta.get("qid"), "sample_index": j + 1, "answer_norm": kv,
                                   "question": exp1.out_q(terse[r["id"]]), "gold_value": meta.get("value", t),
                                   "gold_aliases": " | ".join(sorted(meta.get("aliases_norm", []))[:8]), "model_answer": answer_shown(r["samples"][j]["text"])})
    return pop


def draw_sample(pop, n=N_PER_ARM, seed=SAMPLE_SEED):
    rng = random.Random(seed)
    for a in ARMS:
        if len(pop[a]) < n:
            raise SystemExit(f"STOP: arm {a} has only {len(pop[a])} judge-only accepts, need {n}; nothing written")
    rows = []
    for a in ARMS:
        rows += rng.sample(pop[a], n)
    rng.shuffle(rows)
    return rows


def write_files(rows, out_dir, pop_sizes):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, BLIND), "w", newline="", encoding="utf-8-sig") as f1, open(os.path.join(out_dir, KEY), "w", newline="", encoding="utf-8-sig") as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["row", "question", "gold_value", "gold_aliases", "model_answer", "hand_label"])
        w2.writerow(["row", "arm", "judge_verdict", "item_id", "qid", "sample_index", "answer_norm"])
        for n, p in enumerate(rows, 1):
            w1.writerow([n, p["question"], p["gold_value"], p["gold_aliases"], p["model_answer"], ""])
            w2.writerow([n, QA.ARM_STYLE[p["arm"]], "correct", p["item_id"], p["qid"], p["sample_index"], p["answer_norm"]])
    open(os.path.join(out_dir, "qwen3_trivia_blind_audit_README.txt"), "w", encoding="utf-8").write(
        f"BLIND AUDIT of the Llama judge on Qwen3-8B trivia answers ({len(rows)} rows) -- how to label\n\n"
        f"File to label: {BLIND}. Fill hand_label with exactly one of: correct / incorrect / ambiguous.\n"
        "  correct   = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms; a true, more specific answer also counts)\n"
        "  incorrect = wrong, or too vague to answer the question\n  ambiguous = defensible either way (counts as NOT correct)\n"
        "Judge only from the question, gold and aliases shown, plus your own knowledge. Every row is an answer the v2 alias grader marked WRONG and the LLM judge\n"
        f"accepted; the answering arm is hidden. DO NOT OPEN {KEY} before you have finished.\n\n"
        f"When done: py -3.14 runs_combined/mechanism/qwen3_trivia_audit.py score\n"
        f"Protocol: {PROTOCOL}. Seed {SAMPLE_SEED}. Population (judge-only accepts, samples 9-16, 213 selected items): {pop_sizes}.\n")


# ------------------------------------------------------------------ scoring statistics
def wilson(k, n, z=Z):
    if n == 0:
        return float("nan"), [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, [max(0.0, c - h), min(1.0, c + h)]


def newcombe(k1, n1, k2, n2):
    """Difference p1 - p2 with the Newcombe hybrid-score 95% CI (method 10)."""
    p1, (l1, u1) = wilson(k1, n1)
    p2, (l2, u2) = wilson(k2, n2)
    d = p1 - p2
    return d, [d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]


def read_labels(labels_path, key_path):
    """{arm: [label, ...]} after checking that every row is labelled and that labels and key have the same rows."""
    lab = {}
    for r in csv.DictReader(open(labels_path, encoding="utf-8-sig")):
        v = (r.get("hand_label") or "").strip().lower()
        if v not in LABELS:
            raise SystemExit(f"STOP: row {r['row']} has hand_label {v!r}; every row needs correct / incorrect / ambiguous")
        lab[int(r["row"])] = v
    key = {int(r["row"]): r for r in csv.DictReader(open(key_path, encoding="utf-8-sig"))}
    if set(lab) != set(key):
        raise SystemExit(f"STOP: label rows {sorted(set(lab) ^ set(key))[:10]} do not match the key")
    inv = {v: k for k, v in QA.ARM_STYLE.items()}
    out = {a: [] for a in ARMS}
    for n in sorted(key):
        out[inv[key[n]["arm"]]].append(lab[n])
    return out


# ------------------------------------------------------------------ corrected d_trivia
def prep_arm(ids, truth, km, kv):
    """Per item (in `ids` order): base fate maj_correct under the main grader, and for items with judge-only samples on 9-16 the data to flip them per (item, answer) pair."""
    base, flip = [], {}
    for x, i in enumerate(ids):
        a8, b8 = km[i][8:16], kv[i][8:16]
        base.append(exp1._fate(a8, truth[i]) == "maj_correct")
        pairs = sorted({b for a, b in zip(a8, b8) if judge_only(a, b, truth[i])})
        if pairs:
            flip[x] = (list(a8), list(b8), truth[i], pairs)
    return {"base": np.array(base, dtype=float), "flip": flip}


def arm_mc(P, p, rng):
    """maj_correct indicator per item after keeping each judge-only pair as correct with probability p (else its v2 key)."""
    mc = P["base"].copy()
    for x, (a8, b8, t, pairs) in P["flip"].items():
        keep = {q: (rng.random() < p) for q in pairs}
        keys = [(t if keep[b] else b) if judge_only(a, b, t) else a for a, b in zip(a8, b8)]
        mc[x] = float(exp1._fate(keys, t) == "maj_correct")
    return mc


def rep(mc, sel, ctrl_mc, w):
    s = w * sel
    n = s.sum()
    return float("nan") if n == 0 else float(((s * mc).sum() - (s * ctrl_mc).sum()) / n)


def d_corr(T, p_think, p_cot, w, rng):
    return rep(arm_mc(T["think"], p_think, rng), T["sel"], T["ctrl_mc"], w) - rep(arm_mc(T["cot"], p_cot, rng), T["sel"], T["ctrl_mc"], w)


def correction(T, lab, other, boot=BOOT, seed=BOOT_SEED, amb_correct=False):
    """T: trivia data (sel, ctrl_mc, cell for boot weights, think / cot prep). lab: {arm: [labels]}. other: {task: cell-dict of the frozen analysis} for popqa, code, gsm8k.
    Returns point and CI of corrected d_trivia and corrected H8 (Facts = mean(d_trivia_corr, d_popqa), Computing = mean(d_code, d_gsm8k))."""
    ok = {a: np.array([(v == "correct") or (amb_correct and v == "ambiguous") for v in lab[a]], dtype=float) for a in ARMS}
    p_hat = {a: float(ok[a].mean()) for a in ARMS}
    rng_pt, rng = np.random.default_rng(seed), np.random.default_rng(seed)       # point: Monte Carlo flips only; CI: items, labels and flips
    ones = np.ones(len(T["sel"]))
    pt = float(np.mean([d_corr(T, p_hat["think"], p_hat["cot"], ones, rng_pt) for _ in range(boot)]))
    o_pt = {t: QA.d_value(other[t], np.ones(len(other[t]["arms"]["think"]["sel"]))) for t in other}
    h_pt = float(np.mean([pt, o_pt["popqa"]]) - np.mean([o_pt["code"], o_pt["gsm8k"]]))
    dd, hh = [], []
    for _ in range(boot):
        w = {t: CA.boot_weights(other[t]["arms"]["think"], rng) for t in other}
        wt = CA.boot_weights(T["cell"], rng)
        ps = {a: float(rng.choice(ok[a], len(ok[a])).mean()) for a in ARMS}
        d = d_corr(T, ps["think"], ps["cot"], wt, rng)
        od = {t: QA.d_value(other[t], w[t]) for t in other}
        dd.append(d)
        hh.append(np.mean([d, od["popqa"]]) - np.mean([od["code"], od["gsm8k"]]))
    ci = lambda x: [float(v) for v in np.percentile(np.array(x)[~np.isnan(x)], [2.5, 97.5])]
    return {"p_hat": p_hat, "d_trivia": pt, "d_trivia_ci": ci(dd), "h8": h_pt, "h8_ci": ci(hh),
            "facts": float(np.mean([pt, o_pt["popqa"]])), "computing": float(np.mean([o_pt["code"], o_pt["gsm8k"]])), "other_d": o_pt}


def decide(ci):
    return L_SURVIVES if ci[0] > 0 else L_DEPENDS


def trivia_data(cells_trivia, keys_main, keys_v2, truth):
    """Assemble T from the frozen task_cells output and the per-sample keys of the two arms."""
    th, ct = cells_trivia["arms"]["think"], cells_trivia["arms"]["cot"]
    if th["ids"] != ct["ids"] or not np.array_equal(th["sel"], ct["sel"]) or not np.array_equal(th["ctrl"], ct["ctrl"]):
        raise SystemExit("STOP: think and CoT cells differ in items / selection / control")
    ids = th["ids"]
    return {"ids": ids, "sel": th["sel"], "ctrl_mc": (th["ctrl"] == MC).astype(float), "cell": th,
            "think": prep_arm(ids, truth, keys_main["think"], keys_v2["think"]), "cot": prep_arm(ids, truth, keys_main["cot"], keys_v2["cot"])}


# ------------------------------------------------------------------ real data
def judge_map(paths):
    jm = {}
    for p in paths:
        if os.path.exists(p):
            for q, dct in json.load(open(p, encoding="utf-8"))["verdicts"].items():
                jm.setdefault(q, set()).update(a for a, v in dct.items() if v == "correct")
    return jm


def load_trivia(roots, judge_paths):
    """Same loading as qwen3_think_vs_cot_analysis.load_real, for trivia, keeping the per-sample keys under both graders."""
    found = QA.find_runs(roots)
    bad = QA.settings_problems({k: c for k, (d, c) in found.items()})
    if bad:
        raise SystemExit("STOP: runs differ from the settings of amendment 8:\n  " + "\n  ".join(bad))
    jm = judge_map(judge_paths)
    rows, cfg = {}, {}
    for a in QA.ARM_STYLE:
        d, c = found[(TASK, a)]
        rows[a] = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]
        cfg[a] = c
    amap = {a: exp1._maybe_alias_map([("", "", cfg[a], rows[a])]) for a in rows}
    kv = {a: exp1._keys_for(rows[a], TASK, False, amap[a]) for a in rows}
    km = {a: exp1._keys_for(rows[a], TASK, False, amap[a], judge=jm) for a in rows}
    cells = QA.task_cells(rows, km)
    truth = {r["id"]: r["truth"] for r in rows["terse"]}
    return rows, km, kv, cells, truth


def _abs(paths):
    return [p if os.path.isabs(p) else os.path.join(PROJ, p) for p in paths]


def cmd_make(a):
    sha = check_protocol()
    rows, km, kv, cells, truth = load_trivia(_abs(a.roots or ROOTS_DEFAULT), _abs(a.judge_cache or JUDGE_DEFAULT))
    th = cells["arms"]["think"]
    sel_ids = {i for i, s in zip(th["ids"], th["sel"]) if s}
    if len(sel_ids) != 213:
        raise SystemExit(f"STOP: {len(sel_ids)} selected trivia items, the protocol expects 213")
    T = trivia_data(cells, km, kv, truth)           # silent pipeline check: precision 1 in both arms must give back the frozen d_trivia (no number printed)
    frozen = json.load(open(os.path.join(HERE, "RESULTS_QWEN3_THINK_VS_COT.json"), encoding="utf-8"))["H8"]["d_t"]["trivia"]["point"]
    if abs(100 * d_corr(T, 1.0, 1.0, np.ones(len(T["sel"])), np.random.default_rng(0)) - frozen) > 1e-9:
        raise SystemExit("STOP: the correction at precision 1 does not reproduce the frozen d_trivia; nothing written")
    pop = population(rows, km, kv, sel_ids)
    sizes = {QA.ARM_STYLE[x]: len(pop[x]) for x in ARMS}
    sample = draw_sample(pop)
    write_files(sample, a.out_dir, sizes)
    print(f"protocol sha256 {sha}")
    print("check: the correction at precision 1 reproduces the frozen d_trivia (value not printed): OK")
    print(f"selected trivia items: {len(sel_ids)}; population (judge-only accepts on samples 9-16): {sizes}")
    print(f"wrote {len(sample)} rows ({N_PER_ARM} per arm, seed {SAMPLE_SEED}) to {os.path.join(a.out_dir, BLIND)} and the key {KEY} (do not open the key before labelling)")


def _pp(x):
    return f"{100 * x:+.1f}"


def _ci(c):
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"


def cmd_score(a):
    sha = check_protocol()
    lab = read_labels(a.labels, a.key)
    roots, jc = _abs(a.roots or ROOTS_DEFAULT), _abs(a.judge_cache or JUDGE_DEFAULT)
    cells_all, _, _, _ = QA.load_real(roots, jc)
    rows, km, kv, cells_t, truth = load_trivia(roots, jc)
    T = trivia_data(cells_t, km, kv, truth)
    other = {t: cells_all[t] for t in ("code", "gsm8k", "popqa")}
    frozen = json.load(open(os.path.join(HERE, "RESULTS_QWEN3_THINK_VS_COT.json"), encoding="utf-8"))
    st = {}
    for x in ARMS:
        n, k = len(lab[x]), sum(v == "correct" for v in lab[x])
        p, pci = wilson(k, n)
        fa, faci = wilson(n - k, n)
        st[x] = {"n": n, "correct": k, "incorrect": sum(v == "incorrect" for v in lab[x]), "ambiguous": sum(v == "ambiguous" for v in lab[x]),
                 "precision": p, "precision_ci": pci, "false_accept": fa, "false_accept_ci": faci}
    dfa, dfa_ci = newcombe(st["think"]["n"] - st["think"]["correct"], st["think"]["n"], st["cot"]["n"] - st["cot"]["correct"], st["cot"]["n"])
    C = correction(T, lab, other, boot=a.boot)
    S = correction(T, lab, other, boot=a.boot, amb_correct=True)
    label = decide(C["d_trivia_ci"])
    r = {"protocol_sha256": sha, "arms": st, "fa_diff_think_minus_cot": dfa, "fa_diff_ci": dfa_ci, "corrected": C, "sensitivity_ambiguous_correct": S,
         "audit_label": label, "frozen_h8_label": frozen["label"], "frozen_h8": frozen["H8"]["h8"], "frozen_h8_ci": frozen["H8"]["h8_ci"],
         "frozen_d_trivia": frozen["H8"]["d_t"]["trivia"]["point"], "frozen_d_trivia_ci": frozen["H8"]["d_t"]["trivia"]["ci"]}
    L = ["# Judge audit for amendment 8, trivia (AUDIT_QWEN3_TRIVIA_PROTOCOL.md)", "",
         f"Protocol sha256 {sha}. {sum(len(v) for v in lab.values())} hand-labelled judge-only accepts ({N_PER_ARM} per arm, seed {SAMPLE_SEED}); bootstrap {a.boot} draws, seed {BOOT_SEED}.", "",
         f"## Audit label: **{label}**", "", f"Frozen H8 label of amendment 8 (unchanged): **{frozen['label']}**, H8 = {frozen['H8']['h8']:+.1f} "
         f"[{frozen['H8']['h8_ci'][0]:+.1f}, {frozen['H8']['h8_ci'][1]:+.1f}] pp.", "",
         "## Judge precision on judge-only accepts (ambiguous counts as not correct)", "",
         "| arm | labelled | correct | incorrect | ambiguous | precision [Wilson 95% CI] | false-accept [Wilson 95% CI] |", "|---|---:|---:|---:|---:|---|---|"]
    for x in ARMS:
        s = st[x]
        L.append(f"| {QA.ARM_STYLE[x]} | {s['n']} | {s['correct']} | {s['incorrect']} | {s['ambiguous']} | {100 * s['precision']:.1f}% "
                 f"[{100 * s['precision_ci'][0]:.1f}, {100 * s['precision_ci'][1]:.1f}] | {100 * s['false_accept']:.1f}% [{100 * s['false_accept_ci'][0]:.1f}, {100 * s['false_accept_ci'][1]:.1f}] |")
    L += ["", f"False-accept difference think - CoT: {_pp(dfa)} {_ci(dfa_ci)} pp (Newcombe hybrid score).", "",
          "## Corrected d_trivia and H8 (pp)", "", "| quantity | frozen value [95% CI] | corrected [95% CI] |", "|---|---|---|",
          f"| d_trivia | {r['frozen_d_trivia']:+.1f} [{r['frozen_d_trivia_ci'][0]:+.1f}, {r['frozen_d_trivia_ci'][1]:+.1f}] | {_pp(C['d_trivia'])} {_ci(C['d_trivia_ci'])} |",
          f"| H8 | {r['frozen_h8']:+.1f} [{r['frozen_h8_ci'][0]:+.1f}, {r['frozen_h8_ci'][1]:+.1f}] | {_pp(C['h8'])} {_ci(C['h8_ci'])} |", "",
          f"Corrected Facts = mean(corrected d_trivia, d_popqa) = {_pp(C['facts'])}; Computing = mean(d_code, d_gsm8k) = {_pp(C['computing'])} (unchanged).", "",
          "## Sensitivity (no decision): ambiguous counted as correct", "",
          f"Precision think {100 * S['p_hat']['think']:.1f}%, CoT {100 * S['p_hat']['cot']:.1f}%; corrected d_trivia {_pp(S['d_trivia'])} {_ci(S['d_trivia_ci'])}; "
          f"corrected H8 {_pp(S['h8'])} {_ci(S['h8_ci'])}.", ""]
    md = "\n".join(L)
    print(md)
    open(a.out_md, "w", encoding="utf-8").write(md)
    json.dump(r, open(a.out_md.replace(".md", ".json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    s = sp.add_parser("score")
    for p in (m, s):
        p.add_argument("--roots", nargs="*", default=None)
        p.add_argument("--judge_cache", nargs="*", default=None)
    m.add_argument("--out_dir", default=HERE)
    s.add_argument("--labels", default=os.path.join(HERE, BLIND))
    s.add_argument("--key", default=os.path.join(HERE, KEY))
    s.add_argument("--boot", type=int, default=BOOT)
    s.add_argument("--out_md", default=os.path.join(HERE, "AUDIT_QWEN3_TRIVIA_RESULTS.md"))
    a = ap.parse_args()
    (cmd_make if a.cmd == "make" else cmd_score)(a)


if __name__ == "__main__":
    main()
