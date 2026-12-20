"""EXPLORATORY (not preregistered). Review round 3 checks 1-3 (notes/REVIEW3_CHECKS_EXPLORATORY.md). Read-only; writes only the --out markdown (refuses to overwrite) and a keys cache in %TEMP%.
Uses the Result 1 code unchanged (exp1._keys_for / _fate / split_half_arrays, conversion_analysis.build_cell via scripts/exploratory/common_EXPLORATORY.py).
10,000 bootstrap draws, seed 0, items (facts, 2Wiki) or `group` (computing) resampled with replacement, selection re-applied inside every draw (the Result 1 convention).
No model output text is printed or written: only counts and shares.

  1  wording variants of the selected wrong answer W among the CoT samples 9-16 (and the terse control samples 9-16): a stored key k != truth counts as W when, after the v2 normalisation (the keys are
     already normalised), (a) one contains the other as a contiguous word sequence, or (b) the word sets have Jaccard overlap >= 0.8, or (c) they are equal after removing leading titles
     (articles are already removed by the normalisation). The stricter rule changes ONLY the still_uw decision (broken). Repaired is computed from the original keys, so it cannot change;
     a diagnostic counts the items whose maj_correct fate would differ if the merged keys were used for it too.
  2  share of selected items still unanimous-wrong (fate still_uw, any wrong answer) on CoT samples 9-16, next to the terse control samples 9-16.
  3  split-sample reach (CoT samples 1-8) and conversion (CoT samples 9-16, strict plurality, >= 6 valid of 8), by domain as in Table 2, next to the same-sample version (16 samples, min_valid 12).
usage: py -3.14 scripts/exploratory/review3_EXPLORATORY.py --out notes/REVIEW3_CHECKS_EXPLORATORY.md"""
import argparse, math, os, sys, time
from collections import Counter
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_EXPLORATORY as C  # noqa: E402
import third_family_analysis as TF  # noqa: E402
exp1, CA = C.exp1, C.CA
BOOT, SEED = C.BOOT, C.SEED
UW, MW, MC, LOW = C.UW, C.MW, C.MC, C.LOW

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("REFUSED: " + a.out + " exists")

MIXED_ROOT = os.path.join(C.PROJ, "run-pilot-results", "unzipped_MIXED", "runs_MIXED")
MIXED_JUDGE = os.path.join(MIXED_ROOT, "judge", "judge_cache.json")


# ------------------------------------------------------------------ wording variants
TITLES = {"mr", "mrs", "ms", "miss", "dr", "prof", "professor", "sir", "dame", "lord", "lady", "king", "queen", "prince", "princess", "saint", "st", "president", "general", "captain",
          "colonel", "major", "sergeant", "reverend", "rev", "father", "brother", "sister", "mount", "mt", "lake", "river", "emperor", "duke", "duchess", "earl", "count", "baron", "pope"}


def _contig(small, big):
    n = len(small)
    return n > 0 and any(big[i:i + n] == small for i in range(len(big) - n + 1))


def strip_titles(tok):
    i = 0
    while i < len(tok) - 1 and tok[i] in TITLES:
        i += 1
    return tok[i:]


def variant_rule(k, w):
    """Which wording-variant rule (if any) makes the normalised answer k a variant of the normalised wrong answer w; None if none. Order: title, containment, Jaccard."""
    if k == w:
        return "equal"
    tk, tw = k.split(), w.split()
    if not tk or not tw:
        return None
    if strip_titles(tk) == strip_titles(tw):
        return "title"
    if _contig(tk, tw) or _contig(tw, tk):
        return "contains"
    s1, s2 = set(tk), set(tw)
    if len(s1 & s2) / len(s1 | s2) >= 0.8:
        return "jaccard>=0.8"
    return None


def merge_keys(keys, w, truth, counter=None):
    """Replace every key (not None, not truth) that is a wording variant of w by w."""
    out = []
    for k in keys:
        if k is not None and k != truth and k != w:
            r = variant_rule(k, w)
            if r is not None:
                if counter is not None:
                    counter[r] += 1
                k = w
        out.append(k)
    return out


# ------------------------------------------------------------------ cells
class MixedCell:
    """2Wiki (mixed task, terse `direct` vs `cot`) of one model, same attributes as common_EXPLORATORY.Cell."""

    def __init__(self, m, grader):
        self.m, self.t, self.s1, self.s2, self.grader = m, "mixed", "direct", "cot", grader
        ct, rt = TF.load_run(os.path.join(MIXED_ROOT, f"{m}__mixed__direct"))
        cc, rc = TF.load_run(os.path.join(MIXED_ROOT, f"{m}__mixed__cot"))
        j = TF.judge_map([MIXED_JUDGE]) if grader == "v2+judge" else None
        self.kt = exp1._keys_for(rt, "mixed", False, None, judge=j)
        self.kc = exp1._keys_for(rc, "mixed", False, None, judge=j)
        self.rows_t = rt
        self.rows_c = {r["id"]: r for r in rc}
        self.truth = {r["id"]: r["truth"] for r in rt}
        self.ids = [r["id"] for r in rt if r["id"] in self.rows_c]
        self.g = np.arange(len(self.ids))
        self.sel, self.ctrl, self.cot = exp1.split_half_arrays(self.kt, self.kc, self.truth, self.ids, "b")
        self.n_terse_items, self.n_cot_items = len(rt), len(rc)

    def name(self):
        return f"{self.m.split('-')[0]} 2Wiki (direct)"


def get_cell(kind, m, t, s1, grader):
    return MixedCell(m, grader) if kind == "mixed" else C.cell(m, t, s1, "cot", grader)


FACT_CELLS = [("Llama-3.1-8B-Instruct", "trivia", "direct"), ("Qwen2.5-7B-Instruct", "trivia", "default"), ("Qwen2.5-7B-Instruct", "trivia", "direct"),
              ("Llama-3.1-8B-Instruct", "popqa", "direct"), ("Qwen2.5-7B-Instruct", "popqa", "default")]
MIXED_MODELS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
LADDER_FACT = {"Qwen2.5": {"trivia": ("Qwen2.5-7B-Instruct", "trivia", "direct"), "popqa": ("Qwen2.5-7B-Instruct", "popqa", "default")},
               "Llama": {"trivia": ("Llama-3.1-8B-Instruct", "trivia", "direct"), "popqa": ("Llama-3.1-8B-Instruct", "popqa", "direct")}}
f1 = lambda x: "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.1f}"
f1u = lambda x: "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"
ci_s = lambda ci, signed=True: "[" + ", ".join((f1 if signed else f1u)(v) for v in ci) + "]"
L = []


def out(s=""):
    L.append(s)
    print(s, flush=True)


# ------------------------------------------------------------------ part 1 and 2
def part12(cell, W):
    """Item-level arrays under the original and the stricter rule; counts; bootstrap results. Returns dict."""
    sel = cell.sel.astype(float)
    n = len(cell.ids)
    ctrl_uw = (cell.ctrl == UW).astype(float)
    cot_uw = (cell.cot == UW).astype(float)
    cot_mc = (cell.cot == MC).astype(float)
    ctrl_mc = (cell.ctrl == MC).astype(float)
    cot_uw_s, ctrl_uw_s = cot_uw.copy(), ctrl_uw.copy()
    cnt_cot, cnt_ctrl = Counter(), Counter()
    items_cot_rule = Counter()          # per item: first-listed rule that fired in the item (for the 'because of' split)
    diag_mc = 0                           # items whose maj_correct (cot) would differ if the merged keys were used
    diag_mc_ctrl = 0
    for n_i, i in enumerate(cell.ids):
        if not cell.sel[n_i]:
            continue
        t, w = cell.truth[i], cell.kt[i][0]
        kc9, kt9 = cell.kc[i][8:16], cell.kt[i][8:16]
        c_cot, c_ctrl = Counter(), Counter()
        m_cot, m_ctrl = merge_keys(kc9, w, t, c_cot), merge_keys(kt9, w, t, c_ctrl)
        fate_cot_s, fate_ctrl_s = exp1._fate(m_cot, t, 6), exp1._fate(m_ctrl, t, 6)
        cot_uw_s[n_i] = float(fate_cot_s == "still_uw")
        ctrl_uw_s[n_i] = float(fate_ctrl_s == "still_uw")
        cnt_cot.update(c_cot)
        cnt_ctrl.update(c_ctrl)
        if cell.cot[n_i] == MW and fate_cot_s == "still_uw" and c_cot:
            items_cot_rule[min(c_cot, key=lambda r: ("title", "contains", "jaccard>=0.8").index(r))] += 1
        diag_mc += int((fate_cot_s == "maj_correct") != (cell.cot[n_i] == MC))
        diag_mc_ctrl += int((fate_ctrl_s == "maj_correct") != (cell.ctrl[n_i] == MC))
    # items where the control was UW originally but not strictly (cannot happen: merging only reduces distinct keys) and vice versa
    r = {}
    r["n_sel"] = int(sel.sum())
    r["broken_items_cot_orig"] = int((sel * (1 - cot_uw)).sum())                      # cot fate != still_uw (low_valid counts as broken, as conversion_analysis.broken)
    r["became_not_broken_cot"] = int((sel * (cot_uw_s - cot_uw)).sum())               # mixed_wrong -> still_uw under the stricter rule
    r["became_not_broken_by_rule"] = dict(items_cot_rule)
    r["ctrl_uw_orig"] = int((sel * ctrl_uw).sum())
    r["ctrl_uw_strict"] = int((sel * ctrl_uw_s).sum())
    r["samples_merged_cot"] = dict(cnt_cot)
    r["samples_merged_ctrl"] = dict(cnt_ctrl)
    r["diag_maj_correct_changes_cot"] = diag_mc
    r["diag_maj_correct_changes_ctrl"] = diag_mc_ctrl
    # bootstrap statistics (Result 1 convention): share among selected, selection re-applied in each draw
    st = {}
    st["broken_orig"] = C.share_diff(W, sel, ctrl_uw, cot_uw)
    st["broken_strict"] = C.share_diff(W, sel, ctrl_uw_s, cot_uw_s)
    st["repaired"] = C.share_diff(W, sel, cot_mc, ctrl_mc)
    for k in ("broken_orig", "broken_strict"):
        d = st[k][3] - st["repaired"][3]
        st["D_" + k.split("_")[1]] = (st[k][0], st[k][1] - st["repaired"][1], C.pct(d), d)
    st["ctrl_uw"] = C.ratio(W, sel * ctrl_uw, sel)
    st["cot_uw"] = C.ratio(W, sel * cot_uw, sel)
    st["cot_uw_strict"] = C.ratio(W, sel * cot_uw_s, sel)
    st["ctrl_uw_strict"] = C.ratio(W, sel * ctrl_uw_s, sel)
    r["stats"] = st
    return r


t0 = time.time()
out("# REVIEW3 checks 1-3 (EXPLORATORY, not preregistered)")
out()
out(f"Generated by `scripts/exploratory/review3_EXPLORATORY.py` (reads stored runs only; no model text is printed or stored). **{BOOT:,} bootstrap draws, seed {SEED}**, items (TriviaQA, PopQA, 2Wiki) or `group` (computing) resampled with replacement, selection re-applied in every draw (the Result 1 convention of `exp1.regress_stats`), percentile 95% CIs. Everything below is EXPLORATORY.")
out()
res12 = {}
for grader in ("v2", "v2+judge"):
    for kind, m, t, s1 in [("fact",) + c for c in FACT_CELLS] + [("mixed", m, "mixed", "direct") for m in MIXED_MODELS]:
        cell = get_cell(kind, m, t, s1, grader)
        W = C.weights(cell.g)
        res12[(grader, kind, m, t, s1)] = (cell, part12(cell, W))
        print("done", grader, m, t, s1, round(time.time() - t0), flush=True)

SRC = {"fact": "stored runs of `runs_combined/phase2/roots.txt` (first root wins, as `exp1._terse_cot_pairs`)", "mixed": "`run-pilot-results/unzipped_MIXED/runs_MIXED` (terse `mixed__direct`, `mixed__cot`; judge cache in the same run)"}

out("## 1. Wording variants of the selected wrong answer W among the CoT samples 9-16")
out()
out("**Rule.** For a selected item (unanimous-wrong on terse samples 1-8 with answer W), a stored sample key k (already v2-normalised: lower case, accents folded, punctuation and the articles a / an / the removed) that is not the truth key counts as W if (i) k and W are equal after also removing leading titles (Mr, Dr, Sir, Saint, King, ...), or (ii) one contains the other as a contiguous word sequence, or (iii) their word sets have Jaccard overlap >= 0.8. The rule is applied to the CoT samples 9-16 and to the terse control samples 9-16. It changes only the still_uw decision. **Repaired is computed from the original keys and is therefore identical in both columns by construction**; the last column of the count table checks whether it would have moved anyway.")
out()
out("Definitions as in `conversion_analysis.py`: broken = share still_uw in the control minus share still_uw under CoT (positive = the wrong consensus broke; the paper's Table 1 prints the negative of it), repaired = share maj_correct under CoT minus control, D = broken - repaired. A selected item whose CoT fate is `low_valid` counts as broken (it is not still_uw), as in the frozen function. Strict-plurality fates need >= 6 valid samples of 8 (`exp1._fate`).")
out()
for grader in ("v2", "v2+judge"):
    out(f"### 1.{1 if grader == 'v2' else 2} Grader {grader}")
    out()
    out("Counts (CoT samples 9-16 unless marked control). `broken items` = selected items whose CoT fate is not still_uw. `would become NOT broken` = broken items whose CoT fate turns into still_uw once variants count as W (all of them were mixed_wrong: a wrong answer plus variants of it).")
    out()
    out("| cell | n selected | broken items | would become NOT broken | of which by rule (title / contains / jaccard) | control UW items orig -> stricter | samples merged CoT / control | repaired: items whose maj_correct would differ (CoT / control) |")
    out("|---|---|---|---|---|---|---|---|")
    for (g2, kind, m, t, s1), (cell, r) in res12.items():
        if g2 != grader:
            continue
        br = r["became_not_broken_by_rule"]
        sm_c, sm_t = sum(r["samples_merged_cot"].values()), sum(r["samples_merged_ctrl"].values())
        out(f"| {cell.name()} | {r['n_sel']} | {r['broken_items_cot_orig']} | {r['became_not_broken_cot']} | {br.get('title', 0)} / {br.get('contains', 0)} / {br.get('jaccard>=0.8', 0)} | {r['ctrl_uw_orig']} -> {r['ctrl_uw_strict']} | {sm_c} / {sm_t} | {r['diag_maj_correct_changes_cot']} / {r['diag_maj_correct_changes_ctrl']} |")
    out()
    out("Broken, repaired and D = broken - repaired in percentage points (pp) among the selected items, 95% CI (10,000 draws, seed 0):")
    out()
    out("| cell | n | broken (original) | broken (stricter) | broken orig - stricter | repaired (identical in both) | D original | D stricter |")
    out("|---|---|---|---|---|---|---|---|")
    for (g2, kind, m, t, s1), (cell, r) in res12.items():
        if g2 != grader:
            continue
        s = r["stats"]
        dd = s["broken_orig"][3] - s["broken_strict"][3]
        out(f"| {cell.name()} | {r['n_sel']} | {f1(s['broken_orig'][1])} {ci_s(s['broken_orig'][2])} | {f1(s['broken_strict'][1])} {ci_s(s['broken_strict'][2])} | {f1(s['broken_orig'][1] - s['broken_strict'][1])} {ci_s(C.pct(dd))} | {f1(s['repaired'][1])} {ci_s(s['repaired'][2])} | {f1(s['D_orig'][1])} {ci_s(s['D_orig'][2])} | {f1(s['D_strict'][1])} {ci_s(s['D_strict'][2])} |")
    out()
    out("Main-ladder pooled D (mean of the TriviaQA and PopQA cells of the model, as in Amendment 10: Qwen2.5 TriviaQA direct + PopQA default; Llama both direct; draws averaged cell by cell):")
    out()
    out("| model | D original | D stricter |")
    out("|---|---|---|")
    for fam, cells in LADDER_FACT.items():
        ds = {k: np.mean([res12[(grader, "fact") + cells[t]][1]["stats"]["D_" + k][3] for t in ("trivia", "popqa")], axis=0) for k in ("orig", "strict")}
        ps = {k: np.mean([res12[(grader, "fact") + cells[t]][1]["stats"]["D_" + k][1] for t in ("trivia", "popqa")]) for k in ("orig", "strict")}
        out(f"| {fam} | {f1(ps['orig'])} {ci_s(C.pct(ds['orig']))} | {f1(ps['strict'])} {ci_s(C.pct(ds['strict']))} |")
    out()
out(f"Source: {SRC['fact']}; 2Wiki: {SRC['mixed']}. Judge caches: `{C.rel(C.JC_LLAMA)}` (TriviaQA / PopQA), `{C.rel(MIXED_JUDGE)}` (2Wiki). Code: this script (`variant_rule`, `merge_keys`, `part12`).")
out()

out("## 2. The blind spot that remains under CoT")
out()
out("Share of the selected items (unanimous-wrong on terse samples 1-8) that are still unanimous-wrong on 8 fresh samples (fate `still_uw`: at least 6 valid samples, all valid samples identical and wrong, **any** wrong answer), under CoT (samples 9-16) and in the terse control (samples 9-16), % [95% CI]. Fact and 2Wiki cells repeat the section 1 arrays; computing cells are added. The CoT column is the share that stays blind; `control` is the same share without CoT.")
out()
out("| cell | grader | n selected | CoT still UW | control still UW | CoT - control (pp) |")
out("|---|---|---|---|---|---|")
cells2 = []
for (grader, kind, m, t, s1), (cell, r) in res12.items():
    s = r["stats"]
    d = s["cot_uw"][3] - s["ctrl_uw"][3]
    cells2.append((cell.name(), grader, r["n_sel"], s))
    out(f"| {cell.name()} | {grader} | {r['n_sel']} | {f1u(s['cot_uw'][0])} {ci_s(s['cot_uw'][1], False)} | {f1u(s['ctrl_uw'][0])} {ci_s(s['ctrl_uw'][1], False)} | {f1(s['cot_uw'][0] - s['ctrl_uw'][0])} {ci_s(C.pct(d))} |")
for (m, t, s1, s2) in C.MAIN:
    if t in C.FACT:
        continue
    cell = C.cell(m, t, s1, s2, "strict")
    W = C.weights(cell.g)
    sel = cell.sel.astype(float)
    cu, ct = (cell.ctrl == UW).astype(float), (cell.cot == UW).astype(float)
    rc, rt = C.ratio(W, sel * ct, sel), C.ratio(W, sel * cu, sel)
    d = C.share_diff(W, sel, ct, cu)
    out(f"| {cell.name()} | strict | {int(sel.sum())} | {f1u(rc[0])} {ci_s(rc[1], False)} | {f1u(rt[0])} {ci_s(rt[1], False)} | {f1(d[1])} {ci_s(d[2])} |")
    print("done", cell.name(), round(time.time() - t0), flush=True)
out()
out("Source: same runs as Table 1 (`runs_combined/phase2/roots.txt`, first root wins), fates from `exp1.split_half_arrays`; computing cells use `group` bootstrap, fact cells item bootstrap. Qwen2.5 appears with both styles where Table 1 has both rows (GSM8K / Code / TriviaQA default and direct).")
out()

# ------------------------------------------------------------------ part 3
out("## 3. Split-sample reach and conversion (by domain, as in Table 2)")
out()
out("Definitions. Selected items as in Result 1 (unanimous-wrong on terse samples 1-8). **Same-sample version (preregistered, Amendment 7):** reach = share of selected items with >= 1 correct sample among all 16 stored CoT samples; conversion = converted / reachable, converted = correct is the strict plurality of the 16 CoT samples with >= 12 valid (`conversion_analysis.conv_rate`). **Split-sample version (this check):** reach = share of selected items with >= 1 correct sample among CoT samples 1-8; conversion = among those reachable items, share where the correct answer is the strict plurality of the 8 CoT samples 9-16 with >= 6 valid (`exp1._fate`). Because reach and conversion now use disjoint samples, a reachable item cannot be 'converted' by the same samples that made it reachable.")
out()
STY = CA.STY
TASKS, COMPUTING = CA.TASKS, CA.COMPUTING


def build(fam, t, grader):
    m = "Llama-3.1-8B-Instruct" if fam == "Llama" else "Qwen2.5-7B-Instruct"
    s1 = STY[fam][t]
    g = grader if t in C.FACT else "strict"
    cell = C.cell(m, t, s1, "cot", g)
    rows_t = [cell.rows_t[i] for i in cell.ids]
    rows_c = [cell.rows_c[i] for i in cell.ids]
    A = CA.build_cell(rows_t, rows_c, cell.kt, cell.kc)
    r8, c8 = [], []
    for i in A["ids"]:
        keys, tr = cell.kc[i], cell.truth[i]
        r8.append(any(k == tr for k in keys[:8] if k is not None))
        c8.append(exp1._fate(keys[8:16], tr, 6) == "maj_correct")
    A["reach8"], A["conv8"] = np.array(r8, dtype=float), np.array(c8, dtype=float)
    return A


def stat(A, w, kind):
    s = w * A["sel"]
    n = s.sum()
    if kind == "reach16":
        return float("nan") if n == 0 else (s * A["reach"]).sum() / n
    if kind == "reach8":
        return float("nan") if n == 0 else (s * A["reach8"]).sum() / n
    if kind == "conv16":
        d = (s * A["reach"]).sum()
        return float("nan") if d == 0 else (s * A["reach"] * A["conv"]).sum() / d
    d = (s * A["reach8"]).sum()
    return float("nan") if d == 0 else (s * A["reach8"] * A["conv8"]).sum() / d


KINDS = ("reach16", "conv16", "reach8", "conv8")
for grader in ("v2+judge", "v2"):
    out(f"### 3.{1 if grader == 'v2+judge' else 2} Facts graded {grader} (computing: strict)")
    out()
    cellsA = {(f, t): build(f, t, grader) for f in CA.FAMS for t in TASKS}
    pts = {(f, t): {k: stat(cellsA[(f, t)], np.ones(len(cellsA[(f, t)]["sel"])), k) for k in KINDS} for f in CA.FAMS for t in TASKS}
    rng = np.random.default_rng(SEED)
    dr = {(f, t): {k: np.empty(BOOT) for k in KINDS} for f in CA.FAMS for t in TASKS}
    for b in range(BOOT):
        for f in CA.FAMS:
            for t in TASKS:
                w = CA.boot_weights(cellsA[(f, t)], rng)
                for k in KINDS:
                    dr[(f, t)][k][b] = stat(cellsA[(f, t)], w, k)
    print("part 3", grader, round(time.time() - t0), flush=True)

    def macro_pt(f, k):
        return float(np.nanmean([pts[(f, t)][k] for t in COMPUTING]))

    def macro_dr(f, k):
        return np.nanmean(np.vstack([dr[(f, t)][k] for t in COMPUTING]), axis=0)

    rung = {}
    for k in KINDS:
        for f in CA.FAMS:
            rung[(f, "computing", k)] = (macro_pt(f, k), macro_dr(f, k))
            for t in ("trivia", "popqa"):
                rung[(f, t, k)] = (pts[(f, t)][k], dr[(f, t)][k])
        for r_ in ("computing", "trivia", "popqa"):
            rung[("pooled", r_, k)] = (float(np.mean([rung[(f, r_, k)][0] for f in CA.FAMS])), np.mean([rung[(f, r_, k)][1] for f in CA.FAMS], axis=0))
    out("Pooled by rung (mean of the two models; computing = macro-average of the 5 tasks within a model), % [95% CI]:")
    out()
    out("| rung | reach, same-sample (16) | reach, split (CoT 1-8) | conversion, same-sample (16, >= 12 valid) | conversion, split (CoT 9-16, >= 6 valid) |")
    out("|---|---|---|---|---|")
    for r_ in ("computing", "trivia", "popqa"):
        cols = []
        for k in ("reach16", "reach8", "conv16", "conv8"):
            p, d = rung[("pooled", r_, k)]
            cols.append(f"{f1u(p)} {ci_s(C.pct(d), False)}")
        out(f"| {r_} | " + " | ".join(cols) + " |")
    out()
    out("Conversion gaps (pp) with 95% CI; label rule of Amendment 7 (domain effect beyond reachability iff the pooled CI lower bound > 0 and the point estimate > 0 in both models):")
    out()
    out("| gap | version | pooled | Qwen2.5 | Llama | label |")
    out("|---|---|---|---|---|---|")
    for gname, (hi, lo) in (("computing - TriviaQA", ("computing", "trivia")), ("TriviaQA - PopQA", ("trivia", "popqa"))):
        for k, vname in (("conv16", "same-sample (preregistered)"), ("conv8", "split-sample")):
            pooled = rung[("pooled", hi, k)][0] - rung[("pooled", lo, k)][0]
            pci = C.pct(rung[("pooled", hi, k)][1] - rung[("pooled", lo, k)][1])
            fam = {f: (rung[(f, hi, k)][0] - rung[(f, lo, k)][0], C.pct(rung[(f, hi, k)][1] - rung[(f, lo, k)][1])) for f in CA.FAMS}
            ok = pci[0] > 0 and pooled > 0 and all(v[0] > 0 for v in fam.values())
            lab = "domain effect beyond reachability" if ok else "reachability ladder (no extra domain effect shown)"
            out(f"| {gname} | {vname} | {f1(pooled)} {ci_s(pci)} | {f1(fam['Qwen2.5'][0])} {ci_s(fam['Qwen2.5'][1])} | {f1(fam['Llama'][0])} {ci_s(fam['Llama'][1])} | {lab} |")
    out()
    out("Per model and task (n = selected; reachable = reach8 x n; point % [95% CI]):")
    out()
    out("| model | task | n selected | reachable (16) / (CoT 1-8) | reach 16 | reach 1-8 | conversion 16 | conversion 9-16 |")
    out("|---|---|---|---|---|---|---|---|")
    for f in CA.FAMS:
        for t in TASKS:
            A = cellsA[(f, t)]
            n = int(A["sel"].sum())
            nr16, nr8 = int((A["sel"] * A["reach"]).sum()), int((A["sel"] * A["reach8"]).sum())
            cols = [f"{f1u(pts[(f, t)][k])} {ci_s(C.pct(dr[(f, t)][k]), False)}" for k in KINDS]
            out(f"| {f} | {t} | {n} | {nr16} / {nr8} | {cols[0]} | {cols[2]} | {cols[1]} | {cols[3]} |")
    out()
out("Preregistered same-sample numbers as printed (2,000 draws, seed 1): `runs_combined/mechanism/RESULTS_CONVERSION.md` (section B and A). The rows 'same-sample' above are recomputed with the same functions at 10,000 draws, seed 0; they differ from the printed values only by the draw count and seed (point estimates equal).")
out()
out("## 4. Number checks")
out()
import json as _json
_R = os.path.join(C.PROJ, "runs_combined", "lcb_full", "runs_LCB")
_ct, _rt = TF.load_run(os.path.join(_R, "Qwen2.5-7B-Instruct__lcbexec__direct"))
_cc, _rc = TF.load_run(os.path.join(_R, "Qwen2.5-7B-Instruct__lcbexec__cot"))
_st = _json.load(open(os.path.join(_R, "stage_ids", "lcbexec_Qwen2.5-7B-Instruct.json")))
_kt = exp1._keys_for(_rt, "lcbexec", False, None)
_tr = {r["id"]: r["truth"] for r in _rt}
_sel = [r["id"] for r in _rt if exp1._selected(_kt[r["id"]][:8], _tr[r["id"]])]
_cid = {r["id"] for r in _rc}
out("### 4.1 LiveCodeBench item count: 479 vs 246")
out()
out("| quantity | value | source |")
out("|---|---|---|")
out(f"| items in the terse (`direct`) run = the whole pinned pool | {len(_rt)} items from {len({r['group'] for r in _rt})} problems | `runs_combined/lcb_full/runs_LCB/Qwen2.5-7B-Instruct__lcbexec__direct` (recomputed here) |")
out(f"| items in the CoT run | {len(_rc)} items from {len({r['group'] for r in _rc})} problems | `...__lcbexec__cot` (recomputed here) |")
out(f"| items in both runs (= the Result 1 item set) | {len({r['id'] for r in _rt} & _cid)} | recomputed here |")
out(f"| selected (unanimous-wrong on terse samples 1-8) | {len(_sel)} (all {len([i for i in _sel if i in _cid])} are in the CoT run) | `exp1._selected`, recomputed here |")
out(f"| composition of the 246 | {_st['n_selected']} selected + {_st['n_control']} seeded controls - {_st['overlap']} items that are both = {len(_st['ids'])} | `stage_ids/lcbexec_Qwen2.5-7B-Instruct.json` |")
out()
out("**479 is the size of the pinned pool and of the terse run; 246 is the number of items that have a CoT run (the selected items plus the seeded controls), i.e. the Result 1 item set.** Both are correct; they answer different questions. `notes/NARRATIVE_FACTS_EXPLORATORY.md` prints 246 in table A1 (Result 1 item set, `items` column) and 479 in table A2 (whole terse run); `runs_combined/FACTS_FOR_HANDOFF_v3.md:701` says 'n_terse 479, n_cot 246'. The selected count is 88 in both. If the paper's Table A1 has a column 'items' for the other cells, the other rows count items present in both arms (e.g. 800 for CRUXEval), so LiveCodeBench belongs under the same definition = 246; 479 is right only in a column that says 'items run' or 'pool size'. The paper text is not in the repository, so I could not check which of the two numbers its Table A1 prints.")
out()
out("### 4.2 'Table B1' for prompt styles")
out()
out("The paper text is not in the repository, so I cannot see the Method sentence. What the files show:")
out()
out("* `runs_combined/paper/table1_v2_appendix.tex` (`\\label{tab:main-v2}`, the v2-grader version of Table 1) is what `notes/BOOTSTRAP_10K_REPLACEMENTS.md` assumes to be Table B1. It lists the prompt style only as a label in each row ('(default)', '(direct)'), not the prompt wording, so it is the right pointer for 'which cells use which terse prompt' but not for 'what the prompts say'.")
out("* The prompt sentences (default, direct, cot, think) of every task are compared and checked against the stored prompts in `notes/FINAL_CHECKS_4.md` section 1 (a notes file, not a paper table). The per-run settings (prompt style, temperature, K, max new tokens, seed, backend) are in `runs_combined/mechanism/RESULTS_CONVERSION.md` section D ('Settings audit (every stored run)').")
out("* So a Method sentence 'prompt styles are listed in Table B1' is only correct if Table B1 is the appendix table that carries the style label per row (`tab:main-v2`); if it is meant to give the prompt wording, it needs its own table (built from `FINAL_CHECKS_4.md` section 1) or should point to the settings audit. I could not verify what the appendix numbering is.")
out()
out("### 4.3 The recognition-test figure 65.7%")
out()
out("* **What it is:** the share of PopQA 'unrepaired' selected items (unanimous-wrong on terse samples 1-8, v2+judge, still not repaired under CoT) for which the mean per-token log-probability of the gold answer exceeds that of a same-type foil: **65.7% [58.7, 72.1], n = 201** (Qwen2.5 and Llama pooled).")
out("* **Source:** `runs_combined/mechanism/RESULTS_RECOG.md` lines 15, 32 and 89 (same numbers in `recognition_results.md` lines 8 and 14); frozen analysis `runs_combined/mechanism/recognition_analysis.py`, decision INCONCLUSIVE (reported as is). Comparators in the same file: PopQA always-correct 96.2% [94.2, 98.0] (n 400), TriviaQA repaired 93.2% (n 74), within-PopQA gap unrepaired - always-correct -30.6 pp [-37.3, -23.9].")
out("* **In the paper table:** `runs_combined/paper/table_recognition.tex`, row 'PopQA, unrepaired', column 'Both', prints it rounded as **66 [59, 72] (201)**; the 65.7 itself appears only in the text sources above. By model the table has 60 [49, 70] (89) for Qwen2.5 and 71 [62, 79] (112) for Llama.")
out("* **Do not confuse with:** the 65.7% in `notes/CITATION_EXTRACT.md` line 285 (a cited voting paper's pooled backfire rate for Llama, 95% CI [59.1, 71.7], p5), which is a different quantity from a different paper.")
out()
out(f"Total run time {round(time.time() - t0)} s.")
open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
