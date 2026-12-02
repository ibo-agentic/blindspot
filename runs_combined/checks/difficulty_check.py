"""Difficulty inside the computing cells (EXPLORATORY; CPU only; reads stored runs, changes nothing).
Same pairing / grading / selection / repaired definition as the master table (see runs_combined/examples/make_examples.py and phase2/paper_analysis.py):
terse style per family as paper_analysis.STY, partner = `cot`, strict grading, selected = terse samples 1-8 unanimous and wrong,
repaired = cot samples 9-16 majority-correct share minus the terse-control (9-16) share, item/group bootstrap (selection re-applied), 2000 draws, seed 0.
Bins: GSM8K = number of "<<...>>" calculation annotations in the gold solution (1-2 / 3-4 / 5+); CRUXEval = lines of code of the function (tertiles over the run's items);
code / strings / lists = statement template (canonical form) and a coarser operation family.
usage: py -3.13 -I runs_combined/checks/difficulty_check.py   -> DIFFICULTY_CHECK.md, difficulty_check.json (next to this file)"""
import glob, json, os, re, sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import numpy as np
import exp1

NBOOT = 2000
ROOTS = open(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")).read().split()
MODEL = {"Qwen2.5": "Qwen2.5-7B-Instruct", "Llama": "Llama-3.1-8B-Instruct"}
STY = {"Qwen2.5": {"code": "direct", "strings": "direct", "lists": "direct", "gsm8k": "direct", "cruxeval": "default"},
       "Llama": {t: "direct" for t in ("code", "strings", "lists", "gsm8k", "cruxeval")}}
MC = exp1.FATES.index("maj_correct")


def find_runs():
    runs = {}
    for r in ROOTS:
        for cp in sorted(glob.glob(os.path.join(PROJ, r, "*", "sample_config.json"))):
            c = json.load(open(cp))
            runs.setdefault((c["model"].split("/")[-1], c["task"], c.get("prompt_style") or "default"), os.path.dirname(cp))
    return runs


RUNS = find_runs()


# ------------------------------------------------------------------ difficulty features
def gsm_steps():
    """Gold solutions of GSM8K test from the local HF cache (read with pyarrow; same row order as exp1._load_gsm8k_items, idx = row number)."""
    import pyarrow.parquet as pq
    p = glob.glob(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub", "datasets--openai--gsm8k", "snapshots", "*", "main", "test-*.parquet"))[0]
    ans = pq.read_table(p, columns=["answer"]).column("answer").to_pylist()
    return {f"gsm8k_test{i}": len(re.findall(r"<<.*?>>", a)) for i, a in enumerate(ans)}


def crux_lines(row):
    return len([l for l in row["meta"]["code"].strip().split("\n") if l.strip()])


def canon(line):
    s = line.split(" = ", 1)[1] if re.match(r"^\w+ = ", line) and not line.startswith(("v = ", "ys = ")) else line
    s = line if re.match(r"^(v|ys) = ", line) else s
    s = re.sub(r"'[^']*'", "'S'", s)
    s = re.sub(r"(?<![\w.])-?\d+", "N", s)
    s = re.sub(r"\b[stu]\b(?!\()", "V", s)
    s = re.sub(r"\bx0\b", "N", s)
    return s


def code_template(line):
    s = line.split(" = ", 1)[1]
    s = re.sub(r"\b[a-e]\b", "v", s)
    return re.sub(r"(?<![\w])\d+", "N", s)


def strings_family(c):
    if "replace" in c:
        return "replace"
    if "find" in c or "count" in c:
        return "find / count"
    if "split" in c or "join" in c or "w[" in c:
        return "split / join"
    if "upper" in c or "lower" in c:
        return "case"
    if "[" in c and "+" in c:
        return "concat + slice"
    return "slice"


def lists_family(c):
    if "sorted" in c or ".sort" in c:
        return "sort (key)"
    if "d." in c:
        return "dict"
    if any(k in c for k in ("append", "insert", ".pop", "extend", "reverse")) and "sum" not in c:
        return "mutate (append / insert / pop / extend / reverse)"
    if "sum" in c or "count" in c or "index" in c:
        return "aggregate (sum / count / index)"
    return "slice"


# ------------------------------------------------------------------ statistics
def load_pair(fam, task):
    kt_ = (MODEL[fam], task, STY[fam][task])
    kc_ = (MODEL[fam], task, "cot")
    out = []
    for key in (kt_, kc_):
        d = RUNS[key]
        out.append((json.load(open(os.path.join(d, "sample_config.json"))), exp1.load_samples(d)))
    (cfg_t, rows_t), (cfg_c, rows_c) = out
    kt = exp1._keys_for(rows_t, task, False, None)
    kc = exp1._keys_for(rows_c, task, False, None)
    byc = {r["id"] for r in rows_c}
    rows = [r for r in rows_t if r["id"] in byc]
    truth = {r["id"]: r["truth"] for r in rows}
    ids = [r["id"] for r in rows]
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    grp = np.unique([r["group"] for r in rows], return_inverse=True)[1]
    # terse per-sample error rate (valid samples only) and item-level majority wrong
    err = []
    for r in rows:
        v = [k for k in kt[r["id"]] if k is not None]
        err.append(np.nan if not v else float(np.mean([k != truth[r["id"]] for k in v])))
    return dict(rows=rows, ids=ids, sel=sel.astype(float), ctrl=ctrl, cot=cot, grp=grp, err=np.array(err))


def rep_eff(sel, ctrl, cot, w):
    ws = w * sel
    n = ws.sum()
    return np.nan if n == 0 else ((ws * (cot == MC)).sum() - (ws * (ctrl == MC)).sum()) / n


def bin_stats(A, mask, rng_seed=0, extra_masks=None):
    sel = A["sel"] * mask
    n_items = int(mask.sum())
    n_sel = int(sel.sum())
    rec = dict(n_items=n_items, n_sel=n_sel, uw_rate=n_sel / n_items if n_items else np.nan,
               terse_err=float(np.nanmean(A["err"][mask])) if n_items else np.nan,
               raw_cot_ok=float(((A["cot"] == MC) * sel).sum() / n_sel) if n_sel else np.nan,
               raw_ctrl_ok=float(((A["ctrl"] == MC) * sel).sum() / n_sel) if n_sel else np.nan)
    if n_sel == 0:
        rec.update(rep=np.nan, lo=np.nan, hi=np.nan)
        return rec
    ng = int(A["grp"].max()) + 1
    rng = np.random.default_rng(rng_seed)
    draws = []
    for _ in range(NBOOT):
        w = np.bincount(rng.integers(0, ng, ng), minlength=ng)[A["grp"]].astype(float)
        draws.append(rep_eff(sel, A["ctrl"], A["cot"], w))
    d = np.array(draws)
    d = d[~np.isnan(d)]
    rec.update(rep=float(rep_eff(sel, A["ctrl"], A["cot"], np.ones(len(sel)))), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    return rec


def diff_stats(A, m_hi, m_lo, seed=0):
    """repaired(m_hi bin) - repaired(m_lo bin), same bootstrap draws for both bins."""
    s_hi, s_lo = A["sel"] * m_hi, A["sel"] * m_lo
    ng = int(A["grp"].max()) + 1
    rng = np.random.default_rng(seed)
    f = lambda w: rep_eff(s_hi, A["ctrl"], A["cot"], w) - rep_eff(s_lo, A["ctrl"], A["cot"], w)
    pt = f(np.ones(len(s_hi)))
    d = np.array([f(np.bincount(rng.integers(0, ng, ng), minlength=ng)[A["grp"]].astype(float)) for _ in range(NBOOT)])
    d = d[~np.isnan(d)]
    return float(pt), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.0f}"


def cell(r):
    if r["n_sel"] == 0:
        return "0 | –"
    flag = " †" if r["n_sel"] < 10 else ""
    return f"{r['n_sel']}{flag} | {pct(r['rep'])} [{pct(r['lo'])}, {pct(r['hi'])}]"


RES = {}
LINES = []


def table(title, task, bins, binlabel, A_by_model, mask_by_model, note=""):
    LINES.append(f"### {title}\n")
    if note:
        LINES.append(note + "\n")
    LINES.append(f"| {binlabel} | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |")
    LINES.append("|---|---|---:|---:|---:|---:|---|")
    for b in bins:
        for fam in ("Qwen2.5", "Llama"):
            r = bin_stats(A_by_model[fam], mask_by_model[fam][b])
            RES[f"{task}|{fam}|{b}"] = r
            c = cell(r).split(" | ")
            LINES.append(f"| {b} | {fam} | {r['n_items']} | {100 * r['terse_err']:.1f}% | {100 * r['uw_rate']:.1f}% | {c[0]} | {c[1]} |")
    LINES.append("")


def main():
    LINES.append("# DIFFICULTY CHECK: does repair depend on item difficulty inside the computing cells?\n")
    LINES.append("**Exploratory, existing data, CPU only. Nothing here is a pre-registered test, and no frozen file was changed.** "
                 "Pairing, strict grading, selection and the *repaired* definition are the master table's: selected = terse samples 1-8 unanimous and wrong; "
                 "repaired = share of selected items whose cot samples 9-16 are majority-correct, minus the same share for terse samples 9-16 (control); "
                 "95% CI = bootstrap over items (programs for code / strings / lists) with the selection re-applied in every draw, 2,000 draws, seed 0, percentile. "
                 "Terse styles per family as in `paper_analysis.py` (Qwen2.5: direct, CRUXEval default; Llama: direct).\n")
    LINES.append("Columns: *terse sample error* = share of valid terse samples that are wrong, over all items of the bin; *UW-selected share* = selected items / items of the bin; "
                 "† = fewer than 10 selected items (read as anecdote).\n")
    # ---------------- GSM8K
    steps = gsm_steps()
    A = {f: load_pair(f, "gsm8k") for f in MODEL}
    M = {}
    labs = ["1-2 steps", "3-4 steps", "5+ steps"]
    for f in MODEL:
        s = np.array([steps[i] for i in A[f]["ids"]])
        M[f] = {"1-2 steps": (s >= 1) & (s <= 2), "3-4 steps": (s >= 3) & (s <= 4), "5+ steps": s >= 5}
        RES[f"gsm8k|{f}|zero_step_items"] = int((s == 0).sum())
        RES[f"gsm8k|{f}|steps_dist"] = {str(k): int(v) for k, v in sorted(Counter(s.tolist()).items())}
    tot = {f: bin_stats(A[f], np.ones(len(A[f]["ids"]), bool)) for f in MODEL}
    table("GSM8K: calculation steps in the gold solution", "gsm8k", labs, "steps", A, M,
          "Steps = number of `<<...>>` calculator annotations in the gold solution. " + "; ".join(
              f"{f}: step counts {RES[f'gsm8k|{f}|steps_dist']}" for f in MODEL))
    for f in MODEL:
        pt, lo, hi = diff_stats(A[f], M[f]["5+ steps"], M[f]["1-2 steps"])
        RES[f"gsm8k|{f}|diff_5plus_minus_1to2"] = [pt, lo, hi]
        LINES.append(f"* {f}: repaired(5+ steps) − repaired(1-2 steps) = {pct(pt)} pp [{pct(lo)}, {pct(hi)}]  (all bins together: {pct(tot[f]['rep'])} pp [{pct(tot[f]['lo'])}, {pct(tot[f]['hi'])}], n selected {tot[f]['n_sel']})")
    LINES.append("")
    # ---------------- CRUXEval
    A = {f: load_pair(f, "cruxeval") for f in MODEL}
    M = {}
    nl = {f: np.array([crux_lines(r) for r in A[f]["rows"]]) for f in MODEL}
    ref = nl["Llama"]
    q1, q2 = np.percentile(ref, [100 / 3, 200 / 3])
    LINES.append("")
    labs = [f"T1: <= {int(q1)} lines", f"T2: {int(q1) + 1}-{int(q2)} lines", f"T3: >= {int(q2) + 1} lines"]
    for f in MODEL:
        s = nl[f]
        M[f] = {labs[0]: s <= q1, labs[1]: (s > q1) & (s <= q2), labs[2]: s > q2}
    table("CRUXEval: lines of code in the function (tertiles)", "cruxeval", labs, "lines", A, M,
          f"Lines = non-empty lines of the function incl. the `def` line. Tertile cut points {q1:.0f} / {q2:.0f} are taken over the run's items (same 800 items for both models; "
          f"line counts range {int(ref.min())}-{int(ref.max())}, median {np.median(ref):.0f}); the three bins are not exactly equal in size because of ties.")
    for f in MODEL:
        pt, lo, hi = diff_stats(A[f], M[f][labs[2]], M[f][labs[0]])
        RES[f"cruxeval|{f}|diff_T3_minus_T1"] = [pt, lo, hi]
        LINES.append(f"* {f}: repaired(T3) − repaired(T1) = {pct(pt)} pp [{pct(lo)}, {pct(hi)}]")
    LINES.append("")
    # ---------------- code / strings / lists
    for task, label in (("code", "code (arithmetic statement)"), ("strings", "strings (string operation)"), ("lists", "lists / dicts (list or dict operation)")):
        A = {f: load_pair(f, task) for f in MODEL}
        feats = {}
        for f in MODEL:
            if task == "code":
                feats[f] = [code_template(r["meta"]["line"]) for r in A[f]["rows"]]
            else:
                feats[f] = [canon(r["meta"]["line"]) for r in A[f]["rows"]]
        allt = Counter(t for f in MODEL for t in feats[f])
        if task == "code":
            fam_of = lambda t: None
        else:
            fam_of = strings_family if task == "strings" else lists_family
        if task != "code":
            fams = sorted({fam_of(t) for t in allt})
            Mf = {f: {fm: np.array([fam_of(t) == fm for t in feats[f]]) for fm in fams} for f in MODEL}
            table(f"{label}: operation family", task + "_family", fams, "family", A, Mf,
                  "Families group the generator's statement templates by the operation they exercise (grouping defined in `difficulty_check.py`, fixed before looking at repair).")
        tmpls = [t for t, _ in sorted(allt.items(), key=lambda kv: -kv[1])]
        Mt = {f: {t: np.array([x == t for x in feats[f]]) for t in tmpls} for f in MODEL}
        table(f"{label}: statement template (canonical form)", task + "_template", tmpls, "template", A, Mt,
              f"{len(tmpls)} templates ({'N = a number, v = a variable' if task == 'code' else 'N = a number, S = a string literal, V = s/t/u'}). Many bins are small: † marks fewer than 10 selected items. "
              "A template with 0 selected items is shown with 0 and no estimate.")
        tot = {f: bin_stats(A[f], np.ones(len(A[f]["ids"]), bool)) for f in MODEL}
        LINES.append("* all templates: " + "; ".join(f"{f} {pct(tot[f]['rep'])} pp [{pct(tot[f]['lo'])}, {pct(tot[f]['hi'])}], n selected {tot[f]['n_sel']}" for f in MODEL) + "\n")
    json.dump(RES, open(os.path.join(HERE, "difficulty_check.json"), "w"), indent=1, default=float)
    return RES


if __name__ == "__main__":
    main()
    open(os.path.join(HERE, "difficulty_check_tables.md"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")
    print("\n".join(LINES))
