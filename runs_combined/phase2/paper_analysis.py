"""Final paper analysis (CPU only; reads existing results, changes none of them).
 1. figures/decodability_vs_repair_{main,v2}.{pdf,png}: x = Type A [CI], y = repaired [CI] (split-half majority-correct gain); one dot per model x task x prompt.
 2. ordering test repaired(computing) > repaired(trivia) > repaired(PopQA), per model family, v2 and v2+judge, bootstrap CIs of the two gaps.
 3. popularity trend: logistic regression of 'repaired' on log10(s_pop) with a model-family term (PopQA), slope + CI.
 4. Spearman(Type A, repaired) across cells with hidden states, bootstrap CIs.
 5. probe vs text TF-IDF vs output vs placebo on trivia / PopQA (paired numbers).
usage: python paper_analysis.py --judge_cache <llama judge_cache.json>   -> paper_numbers.txt / .json, figures/"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1
from exp1 import FATES
ap = argparse.ArgumentParser()
ap.add_argument("--judge_cache", required=True)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--figures_only", action="store_true")
args = ap.parse_args()
MC = FATES.index("maj_correct")
JM = {q: {x for x, v in d.items() if v == "correct"} for q, d in json.load(open(args.judge_cache))["verdicts"].items()}
OUT, RES = [], {}


def P(*x):
    s = " ".join(str(i) for i in x)
    print(s, flush=True)
    OUT.append(s)


rows = json.load(open(os.path.join(HERE, "master_table.json")))
FAM = lambda m: "Llama" if m.startswith("Llama") else ("Qwen3" if m.startswith("Qwen3") else "Qwen2.5")
TT = lambda t: {"code": "execution", "strings": "execution", "lists": "execution"}.get(t, t)
COMPUTING = ("code", "strings", "lists", "gsm8k", "cruxeval")

# ---------------------------------------------------------------- 1. figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

COL = {"execution": "#2a78d6", "gsm8k": "#eb6834", "cruxeval": "#1baf7a", "trivia": "#eda100", "popqa": "#e87ba4"}
MK = {"Qwen2.5": "o", "Llama": "s"}
INK, MUTED, SURF = "#0b0b0b", "#898781", "#fcfcfb"
XSPLIT = 0.25


def cells(version):
    out = []
    for r in rows:
        if not r["dec"] or not r["fix"]:
            continue
        g = r["grader"]
        if r["task"] in ("trivia", "popqa"):
            if (version == "main") != ("main" in g):
                continue
        out.append(r)
    return out


def short(r):
    f = "Q" if FAM(r["model"]) == "Qwen2.5" else "L"
    s = {"default": "", "direct": ""}.get(r["style"], "")
    t = {"cruxeval": "crux", "popqa": "popqa"}.get(r["task"], r["task"])
    if r["task"] in ("gsm8k", "trivia") and FAM(r["model"]) == "Qwen2.5":
        t += "-" + ("def" if r["style"] == "default" else "dir")
    return f"{f} {t}"


def figure(version, title):
    import matplotlib.patheffects as pe
    fig, ax = plt.subplots(figsize=(7.6, 5.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    ax.fill_between([0, 1.0], 40, 105, color="#cfe0f7", alpha=0.55, lw=0)              # repairable: SLIP (filled) / UNCOMPUTED (hollow)
    ax.fill_between([0, 1.0], 20, 40, color="#dddcd5", alpha=0.40, lw=0)               # intermediate
    ax.fill_between([0, 1.0], -5, 20, color="#e6d9f7", alpha=0.55, lw=0)               # not repairable: UNKNOWN (filled) / not observed (hollow)
    ax.text(0.995, 103.5, "repairable (>= +40 pp):  filled = SLIP,  hollow = UNCOMPUTED", ha="right", va="top", color="#184f95", fontsize=8.6, weight="bold")
    ax.text(0.995, 38.5, "intermediate repair: unclassified", ha="right", va="top", color="#6b6a65", fontsize=8.2, style="italic")
    ax.text(0.995, -3.0, "not repairable (<= +20 pp):  filled = UNKNOWN,  hollow = not observed", ha="right", va="bottom", color="#4a3aa7", fontsize=8.6, weight="bold")
    for y in (20, 40):
        ax.axhline(y, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    used = []
    for r in cells(version):
        x, xl, xh = r["dec"]["typeA"]
        y, yl, yh = (100 * v for v in r["fix"]["maj"])
        c = COL[TT(r["task"])]
        fam = FAM(r["model"])
        ax.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt="none", ecolor=c, elinewidth=0.9, alpha=0.55, capsize=0, zorder=2)
        ax.scatter([x], [y], s=64, marker=MK[fam], facecolor=c if r["dec"]["high"] else SURF, edgecolor=c, linewidth=1.7, zorder=3)
        used.append((x, y, short(r)))
    OFF = {"L gsm8k": (0.014, 3.0), "Q gsm8k-def": (-0.035, -6.5), "Q gsm8k-dir": (0.014, 2.0), "L code": (0.014, 2.0), "Q code": (0.014, 2.0), "Q strings": (-0.075, 3.0),
           "L lists": (0.014, 3.0), "Q lists": (0.022, 0.5), "L strings": (0.016, -1.5), "L crux": (-0.09, 2.5), "Q crux": (0.016, -1.0), "L trivia": (-0.075, 2.5),
           "Q trivia-def": (0.012, -6.5), "Q trivia-dir": (0.014, 2.0), "Q popqa": (0.014, 1.5), "L popqa": (-0.075, -1.5)}
    for x, y, s_ in used:
        dx, dy = OFF.get(s_, (0.014, 2.0))
        t_ = ax.text(x + dx, y + dy, s_, fontsize=7, color="#3a3935", va="bottom", zorder=5)
        t_.set_path_effects([pe.withStroke(linewidth=2.2, foreground=SURF)])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Decodability: Type A share (headline probe, 95% CI)", color=INK)
    ax.set_ylabel("Repaired: split-half gain in majority-correct, pp (95% CI)", color=INK)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.tick_params(colors="#52514e", labelsize=8.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color("#c3c2b7")
    h = [Line2D([], [], marker="o", ls="", color=COL[k], markersize=7, label=l) for k, l in (("execution", "code / strings / lists"), ("gsm8k", "gsm8k"), ("cruxeval", "CRUXEval"), ("trivia", "trivia"), ("popqa", "PopQA"))]
    h += [Line2D([], [], marker="o", ls="", color="#52514e", markersize=7, label="Qwen2.5-7B"), Line2D([], [], marker="s", ls="", color="#52514e", markersize=7, label="Llama-3.1-8B"),
          Line2D([], [], marker="o", ls="", markerfacecolor="#52514e", markeredgecolor="#52514e", markersize=7, label="filled: decodable"),
          Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor="#52514e", markersize=7, label="hollow: not decodable")]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
    fig.text(0.01, 0.012, "Decodable = probe beats placebo AND output baseline (paired 95% CI > 0); this is not a function of Type A alone, hence filled / hollow markers.\n"
             "Repairable >= +40 pp, not repairable <= +20 pp. Qwen2.5 code (default) and Qwen3 have no hidden states and are not plotted.", fontsize=6.4, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "figures", f"decodability_vs_repair_{version}.{ext}"), dpi=220, facecolor=SURF)
    plt.close(fig)


figure("main", "Decodability vs repair (trivia / PopQA: v2+judge)")
figure("v2", "Decodability vs repair (trivia / PopQA: v2 grading; appendix)")
if "--figures_only" in sys.argv:
    sys.exit(0)
P("1. figures written to runs_combined/phase2/figures/ (decodability_vs_repair_main / _v2, .pdf + .png).")
miss = [f"{r['model'][:6]} {r['task']} ({r['style']})" for r in rows if (not r["dec"] or not r["fix"]) and r["grader"] in ("strict", "v2+judge (main)")]
P("   not plotted (no hidden states -> no Type A):", ", ".join(sorted(set(miss))))

# ---------------------------------------------------------------- label arrays
ROOTS = open(os.path.join(HERE, "roots.txt")).read().split()
loaded = exp1._discover_runs([os.path.join(PROJ, r) for r in ROOTS])
PAIRS = {}
for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
    PAIRS[(exp1.model_family(m) if False else FAM(m), t, s1)] = (m, cfg_t, rows_t, cfg_c, rows_c)


def arrays(fam, t, s1, grader):
    m, cfg_t, rows_t, cfg_c, rows_c = PAIRS[(fam, t, s1)]
    j = grader == "v2+judge"
    am = exp1._maybe_alias_map([("", "", cfg_t, rows_t)])
    kt = exp1._keys_for(rows_t, t, False, am, judge=JM if j else None)
    am2 = exp1._maybe_alias_map([("", "", cfg_c, rows_c)])
    kc = exp1._keys_for(rows_c, t, False, am2, judge=JM if j else None)
    cm = {r["id"] for r in rows_c}
    ids = [r["id"] for r in rows_t if r["id"] in cm]
    truth = {r["id"]: r["truth"] for r in rows_t}
    grp = {r["id"]: r["group"] for r in rows_t}
    meta = {r["id"]: r.get("meta", {}) for r in rows_t}
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    g = np.unique([grp[i] for i in ids], return_inverse=True)[1]
    return dict(ids=ids, sel=sel.astype(float), ctrl=ctrl, cot=cot, g=g, meta=[meta[i] for i in ids])


def repaired(A, w):
    ws = w * A["sel"]
    n = ws.sum()
    return np.nan if n == 0 else ((ws * (A["cot"] == MC)).sum() - (ws * (A["ctrl"] == MC)).sum()) / n


def boot_weights(A, rng):
    ng = int(A["g"].max()) + 1
    return np.bincount(rng.integers(0, ng, ng), minlength=ng)[A["g"]].astype(float)


# ---------------------------------------------------------------- 2. ordering test
P("\n2. ORDERING TEST: repaired(computing) > repaired(trivia) > repaired(PopQA), per model family")
P("   computing = macro-average over code, strings, lists, gsm8k, CRUXEval (execution + gsm8k + CRUXEval); items resampled by group inside each task; gaps in pp, 95% bootstrap CIs.")
STY = {"Qwen2.5": {"code": "direct", "strings": "direct", "lists": "direct", "gsm8k": "direct", "cruxeval": "default", "trivia": "direct", "popqa": "default"},
       "Llama": {t: "direct" for t in ("code", "strings", "lists", "gsm8k", "cruxeval", "trivia", "popqa")}}
rng = np.random.default_rng(1)
for grader in ("v2", "v2+judge"):
    for fam in ("Qwen2.5", "Llama"):
        for trivia_style in (("direct", "default") if fam == "Qwen2.5" else ("direct",)):
            sty = dict(STY[fam], trivia=trivia_style)
            A = {}
            for t, s in sty.items():
                A[t] = arrays(fam, t, s, grader if t in ("trivia", "popqa") else "v2")
            pt = {t: repaired(A[t], np.ones(len(A[t]["sel"]))) for t in A}
            comp_pt = np.mean([pt[t] for t in COMPUTING])
            d1, d2, rc, rt, rp = [], [], [], [], []
            for _ in range(args.boot):
                r_ = {t: repaired(A[t], boot_weights(A[t], rng)) for t in A}
                c_ = np.nanmean([r_[t] for t in COMPUTING])
                d1.append(c_ - r_["trivia"])
                d2.append(r_["trivia"] - r_["popqa"])
                rc.append(c_)
                rt.append(r_["trivia"])
                rp.append(r_["popqa"])
            ci = lambda v: tuple(100 * x for x in np.nanpercentile(v, [2.5, 97.5]))
            p1, p2 = float(np.nanmean(np.array(d1) > 0)), float(np.nanmean(np.array(d2) > 0))
            tag = f"{fam}{' trivia-' + trivia_style if fam == 'Qwen2.5' else ''}"
            P(f"   [{grader:8s}] {tag:22s} computing {100 * comp_pt:+5.1f}pp [{ci(rc)[0]:+.1f},{ci(rc)[1]:+.1f}] | trivia {100 * pt['trivia']:+5.1f} [{ci(rt)[0]:+.1f},{ci(rt)[1]:+.1f}] | PopQA {100 * pt['popqa']:+5.1f} [{ci(rp)[0]:+.1f},{ci(rp)[1]:+.1f}]"
              f" | gap computing-trivia {100 * (comp_pt - pt['trivia']):+5.1f} [{ci(d1)[0]:+.1f},{ci(d1)[1]:+.1f}] (P>0 {p1:.3f}) | gap trivia-PopQA {100 * (pt['trivia'] - pt['popqa']):+5.1f} [{ci(d2)[0]:+.1f},{ci(d2)[1]:+.1f}] (P>0 {p2:.3f})"
              f" | min computing task {100 * min(pt[t] for t in COMPUTING):+.0f}pp ({min(COMPUTING, key=lambda t: pt[t])})")
            RES[f"order_{grader}_{tag}"] = dict(point={k: v for k, v in pt.items()}, gap_comp_trivia=[100 * (comp_pt - pt['trivia']), *ci(d1)], gap_trivia_popqa=[100 * (pt['trivia'] - pt['popqa']), *ci(d2)])

# ---------------------------------------------------------------- 3. popularity trend
P("\n3. POPULARITY TREND (PopQA; outcome = selected terse-unanimous-wrong item becomes majority-correct under cot, samples 9-16; the control is 0% majority-correct by construction)")
import statsmodels.api as sm
BINS = {}
for grader in ("v2", "v2+judge"):
    X, Y, F, B = [], [], [], []
    for fam in ("Qwen2.5", "Llama"):
        a = arrays(fam, "popqa", "default" if fam == "Qwen2.5" else "direct", grader)
        for k in np.where(a["sel"] > 0)[0]:
            X.append(np.log10(max(float(a["meta"][k].get("s_pop", 1)), 1.0)))
            Y.append(1.0 if a["cot"][k] == MC else 0.0)
            F.append(1.0 if fam == "Llama" else 0.0)
            B.append(int(a["meta"][k].get("pop_bin", -1)))
    X, Y, F, B = map(np.array, (X, Y, F, B))
    D = sm.add_constant(np.column_stack([X, F]))
    fit = sm.Logit(Y, D).fit(disp=0)
    ci = fit.conf_int()[1]
    rngb = np.random.default_rng(2)
    bs = []
    for _ in range(args.boot):
        i = rngb.integers(0, len(Y), len(Y))
        try:
            bs.append(sm.Logit(Y[i], D[i]).fit(disp=0).params[1])
        except Exception:
            pass
    # per family slope, plain
    per = {}
    for fam, f in (("Qwen2.5", 0.0), ("Llama", 1.0)):
        mk = F == f
        try:
            ft = sm.Logit(Y[mk], sm.add_constant(X[mk])).fit(disp=0)
            per[fam] = (float(ft.params[1]), [float(v) for v in ft.conf_int()[1]], int(mk.sum()), int(Y[mk].sum()))
        except Exception as e:
            per[fam] = str(e)[:50]
    bins = {int(b): (int((B == b).sum()), int(Y[B == b].sum())) for b in sorted(set(B))}
    # Cochran-Armitage-like trend check: Spearman between bin and outcome
    from scipy.stats import spearmanr
    rho, pv = spearmanr(X, Y)
    P(f"   [{grader:8s}] pooled (n={len(Y)} selected items, {int(Y.sum())} repaired): slope per +1 log10(s_pop) = {fit.params[1]:+.3f} log-odds, Wald 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}], p={fit.pvalues[1]:.3f}; "
      f"bootstrap 95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]; odds ratio per decade {np.exp(fit.params[1]):.2f} [{np.exp(ci[0]):.2f}, {np.exp(ci[1]):.2f}]; family term (Llama vs Qwen) {fit.params[2]:+.2f}; Spearman(item outcome, log s_pop) {rho:+.3f} (p={pv:.3f})")
    P(f"              per family: {per}")
    P(f"              repaired / selected by popularity bin (0 rare ... 4 famous), pooled over both models: " + ", ".join(f"bin {b}: {y}/{n} = {100 * y / max(n, 1):.0f}%" for b, (n, y) in bins.items()))
    RES[f"pop_{grader}"] = dict(n=len(Y), repaired=int(Y.sum()), slope=float(fit.params[1]), wald_ci=[float(ci[0]), float(ci[1])], boot_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p=float(fit.pvalues[1]), per=per, bins=bins)

# ---------------------------------------------------------------- 4. Spearman
P("\n4. DECODABILITY vs REPAIR: Spearman(Type A, repaired) across cells with hidden states")
from scipy.stats import spearmanr
for version in ("main", "v2"):
    cs = cells(version)
    x = np.array([c["dec"]["typeA"][0] for c in cs])
    y = np.array([c["fix"]["maj"][0] for c in cs])
    sx = np.array([(c["dec"]["typeA"][2] - c["dec"]["typeA"][1]) / 3.92 for c in cs])
    sy = np.array([(c["fix"]["maj"][2] - c["fix"]["maj"][1]) / 3.92 for c in cs])
    rho = spearmanr(x, y)[0]
    rb = np.random.default_rng(3)
    bc, be = [], []
    for _ in range(args.boot * 2):
        i = rb.integers(0, len(x), len(x))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            bc.append(spearmanr(x[i], y[i])[0])
        i2 = rb.integers(0, len(x), len(x))
        xe, ye = x[i2] + rb.normal(0, sx[i2]), y[i2] + rb.normal(0, sy[i2])
        if len(set(xe)) > 1:
            be.append(spearmanr(xe, ye)[0])
    sub = lambda mask: (spearmanr(x[mask], y[mask])[0], int(mask.sum()))
    comp = np.array([c["task"] in COMPUTING for c in cs])
    P(f"   [{version:4s}] {len(cs)} cells: rho = {rho:+.2f}; cell-bootstrap 95% CI [{np.nanpercentile(bc, 2.5):+.2f}, {np.nanpercentile(bc, 97.5):+.2f}]; with measurement error (CIs as SD) [{np.nanpercentile(be, 2.5):+.2f}, {np.nanpercentile(be, 97.5):+.2f}]; "
      f"computing cells only (n={int(comp.sum())}) rho {sub(comp)[0]:+.2f}; knowledge cells only (n={int((~comp).sum())}) rho {sub(~comp)[0]:+.2f}; Pearson {np.corrcoef(x, y)[0, 1]:+.2f}")
    RES[f"spearman_{version}"] = dict(n=len(cs), rho=float(rho), ci=[float(np.nanpercentile(bc, 2.5)), float(np.nanpercentile(bc, 97.5))], ci_me=[float(np.nanpercentile(be, 2.5)), float(np.nanpercentile(be, 97.5))])

# ---------------------------------------------------------------- 5. text vs probe
P("\n5. PROBE vs TEXT (TF-IDF of the reply text) vs OUTPUT vs PLACEBO on trivia / PopQA (unanimous-only fits, AUROC [95% CI]; paired differences probe - baseline)")
import glob
RL = os.path.join(PROJ, "run-pilot-results", "relabel_judge")
for r in rows:
    if r["task"] not in ("trivia", "popqa") or not r["dec"] or "main" not in r["grader"]:
        continue
    pa = glob.glob(os.path.join(RL, "*", f"*{r['model'].split('/')[-1]}__{r['task']}" + ("" if r["style"] == "default" else "__" + r["style"]), "analysis.json"))
    a = json.load(open(pa[0]))
    pr = {p["probe"]: p for p in a["probes"]}
    f = lambda k: f"{pr[k]['auroc_unan']:.3f} [{pr[k]['auroc_unan_ci'][0]:.3f},{pr[k]['auroc_unan_ci'][1]:.3f}] (Type A {pr[k]['typeA_share_corrected']:.2f})"
    d = r["dec"]["d"]
    g = lambda k: f"{d[k]['auroc_diff']:+.3f} [{d[k]['auroc_diff_ci'][0]:+.3f},{d[k]['auroc_diff_ci'][1]:+.3f}]"
    P(f"   {r['model'][:6]:6s} {r['task']:6s} {r['style']:8s}: probe {f('real_post_linear_unanonly')} | text {f('text_post_tfidf_unanonly')} | output {f('output_len_logprob_unanonly')} | placebo {f('placebo_post_linear_unanonly')}")
    P(f"       probe - text {g('text')} | probe - output {g('output')} | probe - placebo {g('placebo')}")
open(os.path.join(HERE, "paper_numbers.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
json.dump(RES, open(os.path.join(HERE, "paper_numbers.json"), "w"), indent=1, default=str)
