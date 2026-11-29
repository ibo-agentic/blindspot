"""Robustness checks (CPU only; reads saved results, changes none). Writes robustness.md and robustness.json next to this file.
 1. box thresholds: fixable >= +30/+40/+50 (CI lower bound > cutoff - 20), not fixable <= +15/+20/+25: cells that change box, ladder by class.
 2. Llama cot non-completion on trivia / PopQA: cap hits vs self-stopped without ANSWER vs give-up phrases; share of selected UW items affected; repaired bounds; GPU estimate of a 2048-token rerun.
 3. confound: repaired ~ terse error rate + knowledge indicator across cells; popularity result restated.
 4. Spearman(Type A, repaired): leave-one-cell-out, collapsed duplicate prompts, counts.
usage: python robustness.py --judge_cache <llama judge_cache.json> [--boot 2000]"""
import argparse, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1
from exp1 import FATES
ap = argparse.ArgumentParser()
ap.add_argument("--judge_cache", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
MC, LV = FATES.index("maj_correct"), FATES.index("low_valid")
JM = {q: {x for x, v in d.items() if v == "correct"} for q, d in json.load(open(args.judge_cache))["verdicts"].items()}
rows = json.load(open(os.path.join(HERE, "master_table.json")))
EX = json.load(open(os.path.join(HERE, "extra_checks.json")))
PN = json.load(open(os.path.join(HERE, "paper_numbers.json")))
FAM = lambda m: "Llama" if m.startswith("Llama") else ("Qwen3" if m.startswith("Qwen3") else "Qwen2.5")
COMPUTING = ("code", "strings", "lists", "gsm8k", "cruxeval")
cls = lambda t: "computing" if t in COMPUTING else t
MD, RES = ["# Robustness checks (Phase 2)", "", "CPU only, from saved results; no existing number was changed. Cells = model x task x prompt with hidden states (the cells of the master table); trivia / PopQA under v2+judge unless stated.", ""], {}


def main_cells():
    return [r for r in rows if r["dec"] and r["fix"] and (r["task"] not in ("trivia", "popqa") or "main" in r["grader"])]


# ================================================================ 1. thresholds
def box(r, fixc, notc):
    maj = r["fix"]["maj"]
    rep = maj[0] >= fixc and maj[1] > fixc - 0.20
    notrep = maj[0] <= notc
    hi = r["dec"]["high"]
    if rep:
        return "SLIP" if hi else "UNCOMPUTED"
    if notrep:
        return "UNKNOWN" if hi else "not observed"
    return "unclassified"


cells = main_cells()
base = {id(r): box(r, 0.40, 0.20) for r in cells}
MD += ["## 1. Threshold sensitivity of the boxes", "",
       f"{len(cells)} cells. Baseline = fixable >= +40 pp with CI lower bound > +20 pp, not fixable <= +20 pp. For another fixable cutoff c the CI rule moves with it (lower bound > c - 20 pp). "
       "Decodability (the paired-baseline criterion) does not depend on these cutoffs. The ordering test (repaired(computing) > repaired(trivia) > repaired(PopQA), `paper_numbers.txt`) compares repair rates directly and uses **no cutoff**, so it is unaffected by construction. "
       "The last three columns give the ladder at the box level: how many cells of each class are *repairable* / *intermediate* / *not repairable* under that cutoff pair.", "",
       "| fixable >= | not fixable <= | cells changing box | which (baseline -> new) | computing R/I/N (of 11) | trivia R/I/N (of 3) | PopQA R/I/N (of 2) | box-level ladder computing > trivia > PopQA |", "|---|---|---|---|---|---|---|---|"]
T1 = {}
for fc in (0.30, 0.40, 0.50):
    for nc in (0.15, 0.20, 0.25):
        ch, cnt = [], {"computing": [0, 0, 0], "trivia": [0, 0, 0], "popqa": [0, 0, 0]}
        for r in cells:
            b = box(r, fc, nc)
            maj = r["fix"]["maj"]
            k = 0 if (maj[0] >= fc and maj[1] > fc - 0.20) else (2 if maj[0] <= nc else 1)
            cnt[cls(r["task"])][k] += 1
            if b != base[id(r)]:
                ch.append(f"{r['model'][:5]} {r['task']} ({r['style']}) {base[id(r)]} -> {b}")
        share = {c: v[0] / max(sum(v), 1) for c, v in cnt.items()}
        ladder = "yes" if share["computing"] > share["trivia"] >= share["popqa"] else "no"
        if share["trivia"] == share["popqa"]:
            ladder += " (trivia = PopQA repairable share)"
        MD.append(f"| +{int(fc * 100)} | +{int(nc * 100)} | {len(ch)} | {'; '.join(ch) if ch else '-'} | {'/'.join(map(str, cnt['computing']))} | {'/'.join(map(str, cnt['trivia']))} | {'/'.join(map(str, cnt['popqa']))} | {ladder} |")
        T1[f"{fc}_{nc}"] = dict(changed=len(ch), which=ch, counts=cnt)
RES["thresholds"] = T1
MD.append("")

# ================================================================ 2. Llama non-completion
ROOTS = open(os.path.join(HERE, "roots.txt")).read().split()
loaded = exp1._discover_runs([os.path.join(PROJ, r) for r in ROOTS])
PAIR = {}
for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
    PAIR[(FAM(m), t, s1)] = (cfg_t, rows_t, cfg_c, rows_c)
GIVEUP = re.compile(r"unable to|i don['’]?t know|i do not know|cannot determine|can['’]?t determine|not sure", re.I)
MD += ["## 2. Llama-3.1-8B cot non-completion (trivia, PopQA)", "",
       "A cot sample is *invalid* when no answer was parsed (key = None). Causes: (a) generation hit the token cap (finish = length, 1024 tokens), (b) the model stopped on its own (finish = stop) without a usable `ANSWER:` line, (c) of (b), the reply contains an explicit give-up phrase (\"unable to\", \"I don't know\"/\"I do not know\", \"cannot determine\", \"not sure\").", "",
       "| task | cot samples | invalid | (a) cap hit | (b) stopped, no ANSWER | (c) of (b) with give-up phrase | items with >= 1 invalid sample | selected UW items (v2+judge) | selected items with cot fate = low-valid | of those, mostly cap hits |", "|---|---|---|---|---|---|---|---|---|---|"]
S2 = {}
for t in ("trivia", "popqa"):
    cfg_t, rows_t, cfg_c, rows_c = PAIR[("Llama", t, "direct")]
    n = inv = a = b = c = 0
    items_inv = 0
    per_item = {}
    for r in rows_c:
        ia = ib = ic = 0
        for x in r["samples"]:
            n += 1
            if x["key"] is None:
                inv += 1
                if x["finish"] == "length":
                    a += 1
                    ia += 1
                else:
                    b += 1
                    ib += 1
                    if GIVEUP.search(x["text"]):
                        c += 1
                        ic += 1
        per_item[r["id"]] = (ia, ib, ic)
        items_inv += (ia + ib) > 0
    # selected items under v2+judge, cot samples 9-16
    am = exp1._maybe_alias_map([("", "", cfg_t, rows_t)])
    kt = exp1._keys_for(rows_t, t, False, am, judge=JM)
    am2 = exp1._maybe_alias_map([("", "", cfg_c, rows_c)])
    kc = exp1._keys_for(rows_c, t, False, am2, judge=JM)
    cm = {r["id"]: r for r in rows_c}
    ids = [r["id"] for r in rows_t if r["id"] in cm]
    truth = {r["id"]: r["truth"] for r in rows_t}
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    nsel = int(sel.sum())
    lvm = [i for i, s_, f in zip(ids, sel, cot) if s_ and f == LV]
    mostly_cap = 0
    for i in lvm:
        inv9 = [x for x in cm[i]["samples"][8:16] if x["key"] is None]
        mostly_cap += sum(1 for x in inv9 if x["finish"] == "length") * 2 >= max(len(inv9), 1)
    S2[t] = dict(n=n, invalid=inv, cap=a, stopped=b, giveup=c, items_inv=items_inv, nsel=nsel, nlv=len(lvm), mostly_cap=mostly_cap)
    MD.append(f"| {t} | {n} | {inv} ({100 * inv / n:.1f}%) | {a} ({100 * a / max(inv, 1):.0f}% of invalid) | {b} ({100 * b / max(inv, 1):.0f}%) | {c} ({100 * c / max(b, 1):.0f}% of (b); {100 * c / max(inv, 1):.1f}% of invalid) | {items_inv} of {len(rows_c)} ({100 * items_inv / len(rows_c):.0f}%) | {nsel} | {len(lvm)} ({100 * len(lvm) / max(nsel, 1):.0f}%) | {mostly_cap} of {len(lvm)} |")
MD += ["", "**Repaired, all selected vs finished-only, with bounds (Llama; split-half, cot samples 9-16).** Lower bound = unfinished items counted as not repaired (the table value); finished-only = unfinished items dropped; upper bound = every unfinished selected item would have been repaired.", "",
       "| task | grader | n selected | unfinished | repaired (lower bound) | repaired, finished only | repaired (upper bound) |", "|---|---|---|---|---|---|---|"]
for t in ("trivia", "popqa"):
    cfg_t, rows_t, cfg_c, rows_c = PAIR[("Llama", t, "direct")]
    for grader in ("v2+judge", "v2"):
        j = grader == "v2+judge"
        am = exp1._maybe_alias_map([("", "", cfg_t, rows_t)])
        kt = exp1._keys_for(rows_t, t, False, am, judge=JM if j else None)
        am2 = exp1._maybe_alias_map([("", "", cfg_c, rows_c)])
        kc = exp1._keys_for(rows_c, t, False, am2, judge=JM if j else None)
        cm = {r["id"] for r in rows_c}
        ids = [r["id"] for r in rows_t if r["id"] in cm]
        truth = {r["id"]: r["truth"] for r in rows_t}
        sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
        ns = sel.sum()
        lo = ((sel * (cot == MC)).sum() - (sel * (ctrl == MC)).sum()) / ns
        up = ((sel * ((cot == MC) | (cot == LV))).sum() - (sel * (ctrl == MC)).sum()) / ns
        key = [k for k in EX if k.startswith("nc_Llama") and f"_{t}_" in k and k.endswith("_" + grader)][0]
        fo = EX[key]["repaired_fin"]
        MD.append(f"| {t} | {grader} | {int(ns)} | {int((sel * (cot == LV)).sum())} ({100 * (sel * (cot == LV)).sum() / ns:.0f}%) | {100 * lo:+.0f} pp | {100 * fo[0]:+.0f} pp [{100 * fo[1]:+.0f}, {100 * fo[2]:+.0f}] | {100 * up:+.0f} pp |")
        RES[f"nc_{t}_{grader}"] = dict(lower=lo, finished=fo, upper=up)
# GPU estimate
MD += ["", "**GPU estimate for re-running only the cap-hit samples with max_tokens = 2048 (not run).** Throughput is taken from each stored run (generated tokens / (sampling_seconds - start-up), 16 samples per item, vLLM on 2 x T4). "
       "A cap-hit sample cannot be resumed: it is regenerated from the prompt, so its cost is its full new length, assumed 1536 tokens on average (range 1100-2048). Throughput at 2048 tokens is probably lower than at 1024 (KV cache), so the upper figure is the safer budget. "
       "Option A = regenerate only those samples; option B = regenerate every sample of the items that had >= 1 cap hit (the current sampler works item by item, so B needs no new code, A needs a small change).", "",
       "| task | run tokens/s | cap-hit samples | option A: GPU time (1100 / 1536 / 2048 tokens each) | items with >= 1 cap hit | option B: GPU time (same assumption) |", "|---|---|---|---|---|---|"]
for t in ("trivia", "popqa"):
    cfg_t, rows_t, cfg_c, rows_c = PAIR[("Llama", t, "direct")]
    tot_tok = sum(x["n_tokens"] for r in rows_c for x in r["samples"])
    secs = max(cfg_c["sampling_seconds"] - (cfg_c.get("startup_s") or 0), 1.0)
    tps = tot_tok / secs
    capn = sum(1 for r in rows_c for x in r["samples"] if x["finish"] == "length")
    itcap = [r for r in rows_c if any(x["finish"] == "length" for x in r["samples"])]
    A = [capn * k / tps / 60 for k in (1100, 1536, 2048)]
    Bb = []
    for k in (1100, 1536, 2048):
        tok = sum((k if x["finish"] == "length" else x["n_tokens"]) for r in itcap for x in r["samples"])
        Bb.append(tok / tps / 60)
    MD.append(f"| {t} | {tps:.0f} | {capn} | {A[0]:.0f} / {A[1]:.0f} / {A[2]:.0f} min | {len(itcap)} of {len(rows_c)} | {Bb[0]:.0f} / {Bb[1]:.0f} / {Bb[2]:.0f} min |")
    RES[f"gpu_{t}"] = dict(tps=tps, cap=capn, A_min=A, items=len(itcap), B_min=Bb)
MD += ["", "Plus about 7 min start-up per notebook session (model load); both tasks together fit in one session in either option (option A about 1.3 h in total at 1536 tokens, option B about 2.3 h). "
       "Note what this would and would not fix: only " + f"{100 * S2['trivia']['cap'] / S2['trivia']['invalid']:.0f}% (trivia) and {100 * S2['popqa']['cap'] / S2['popqa']['invalid']:.0f}% (PopQA)" + " of the invalid samples hit the cap; the rest stopped on their own without an `ANSWER:` line, so a larger cap leaves most unfinished samples unfinished "
       "(and of the selected UW items with an unfinished cot fate, only " + f"{S2['trivia']['mostly_cap']} of {S2['trivia']['nlv']} (trivia) and {S2['popqa']['mostly_cap']} of {S2['popqa']['nlv']} (PopQA)" + " are mostly cap hits). A cheaper alternative that needs no new sampling is the finished-only bound above.", ""]

# ================================================================ 3. confound
import statsmodels.api as sm
MD += ["## 3. Confound check: does task type matter after the terse error rate?", ""]
paths = {}
for r in ROOTS:
    for cp in sorted(glob.glob(os.path.join(PROJ, r, "*", "sample_config.json"))):
        d = os.path.dirname(cp)
        c = json.load(open(cp))
        key = (c["model"].split("/")[-1], c["task"], c.get("prompt_style") or "default")
        if key not in paths:
            paths[key] = d
X, Y, K, L, LAB = [], [], [], [], []
for r in cells:
    key = (r["model"], r["task"], r["style"])
    d = paths[key]
    if r["task"] in ("trivia", "popqa"):
        rl = glob.glob(os.path.join(PROJ, "run-pilot-results", "relabel_judge", "*", os.path.basename(d), "analysis.json"))
        a = json.load(open(rl[0]))
    else:
        a = json.load(open(os.path.join(d, "analysis.json")))
    X.append(1 - a["vote_acc"])
    Y.append(100 * r["fix"]["maj"][0])
    K.append(0.0 if r["task"] in COMPUTING else 1.0)
    L.append(1.0 if r["model"].startswith("Llama") else 0.0)
    LAB.append(f"{r['model'][:5]} {r['task']} ({r['style']})")
X, Y, K, L = map(np.array, (X, Y, K, L))


def ols(cols, names, boot=args.boot):
    D = sm.add_constant(np.column_stack(cols))
    f = sm.OLS(Y, D).fit()
    rng = np.random.default_rng(7)
    bs = []
    for _ in range(boot):
        i = rng.integers(0, len(Y), len(Y))
        try:
            bs.append(sm.OLS(Y[i], D[i]).fit().params)
        except Exception:
            pass
    bs = np.array(bs)
    out = {}
    for k, n in enumerate(["intercept"] + names):
        out[n] = (float(f.params[k]), float(np.nanpercentile(bs[:, k], 2.5)), float(np.nanpercentile(bs[:, k], 97.5)))
    return out, float(f.rsquared)


m1, r1 = ols([X * 100], ["terse error rate (per pp)"])
m2, r2 = ols([X * 100, K], ["terse error rate (per pp)", "knowledge (vs computing), pp"])
m3, r3 = ols([X * 100, K, L], ["terse error rate (per pp)", "knowledge (vs computing), pp", "Llama (vs Qwen), pp"])
f3 = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
MD += [f"{len(Y)} cells (trivia / PopQA v2+judge); outcome = repaired (pp, split-half majority-correct gain); predictor = terse error rate = 1 - vote accuracy of the terse run on the same labels (in pp); OLS, 95% CIs by bootstrap over cells.", "",
       "| model | terse error rate (per +1 pp) | knowledge term (pp) | Llama term (pp) | R^2 |", "|---|---|---|---|---|",
       f"| repaired ~ error rate | {f3(m1['terse error rate (per pp)'])} | - | - | {r1:.2f} |",
       f"| + knowledge indicator | {f3(m2['terse error rate (per pp)'])} | {f3(m2['knowledge (vs computing), pp'])} | - | {r2:.2f} |",
       f"| + knowledge + family | {f3(m3['terse error rate (per pp)'])} | {f3(m3['knowledge (vs computing), pp'])} | {f3(m3['Llama (vs Qwen), pp'])} | {r3:.2f} |", ""]
from scipy.stats import spearmanr
MD.append(f"Raw association: Spearman(terse error rate, repaired) = {spearmanr(X, Y)[0]:+.2f} over all cells; within computing cells (n={int((K == 0).sum())}) {spearmanr(X[K == 0], Y[K == 0])[0]:+.2f}; within knowledge cells (n={int((K == 1).sum())}) {spearmanr(X[K == 1], Y[K == 1])[0]:+.2f}.")
MD.append("")
MD.append("Reading: the error-rate slope shrinks from +0.94 to +0.23 per pp once task type is in the model and the knowledge term stays large (about -48 pp, CI [-66, +2]: its upper end only just reaches 0, because only 5 cells are knowledge cells). Within computing cells repair rises with error rate (hard tasks such as gsm8k are repaired most); within the 5 knowledge cells it falls (-0.80, n = 5, descriptive only). "
         "The clearest contrast needs no model: PopQA (Qwen 74%, Llama 61% terse error rate) and code / gsm8k / strings (Qwen code 72%, Llama code 74%, Qwen gsm8k 75-81%, Llama strings 58%) have the same error rate but repair rates of +5 to +9 pp versus +55 to +92 pp, so the error rate alone does not explain the gap; task type does.")
MD.append("")
MD.append("Cell values (terse error rate, repaired): " + "; ".join(f"{l}: {100 * x:.0f}%, {y:+.0f}" for l, x, y in zip(LAB, X, Y)) + ".")
RES["confound"] = dict(n=len(Y), m1=m1, m2=m2, m3=m3, r2=[r1, r2, r3])
pv = PN["pop_v2+judge"]
MD += ["", "**PopQA popularity (cleanest within-task evidence: same task, same prompt and answer format, only the item's popularity varies).** Pooled over both models, v2+judge: repaired rises with log10(s_pop), slope "
       f"{pv['slope']:+.2f} log-odds per decade, 95% CI [{pv['wald_ci'][0]:+.2f}, {pv['wald_ci'][1]:+.2f}] (bootstrap [{pv['boot_ci'][0]:+.2f}, {pv['boot_ci'][1]:+.2f}]), odds ratio {np.exp(pv['slope']):.2f} per decade; "
       "repaired / selected by bin (rare -> famous): " + ", ".join(f"{v[1]}/{v[0]} ({100 * v[1] / v[0]:.0f}%)" for v in pv["bins"].values()) + f"; {pv['n']} selected items, {pv['repaired']} repaired. "
       "Under v2 the slope is +0.52 [+0.01, +1.03] (bootstrap [-0.03, +1.07]). Caveat: within PopQA the terse error rate also falls with popularity (Qwen terse accuracy 0.14 -> 0.39, Llama 0.14 -> 0.57 from rare to famous), so this shows that repair tracks how much the model plausibly knows, but it cannot separate popularity from error rate; it does hold the task and format fixed, which the cross-task regression above cannot.", ""]

# ================================================================ 4. Spearman, leave-one-out
MD += ["## 4. Decodability vs repair: how weak is the evidence?", ""]
from scipy.stats import spearmanr
for version in ("main", "v2"):
    cs = [r for r in rows if r["dec"] and r["fix"] and (r["task"] not in ("trivia", "popqa") or (("main" in r["grader"]) == (version == "main")))]
    x = np.array([c["dec"]["typeA"][0] for c in cs])
    y = np.array([c["fix"]["maj"][0] for c in cs])
    rho = spearmanr(x, y)[0]
    loo = []
    for k in range(len(cs)):
        m = np.arange(len(cs)) != k
        loo.append((spearmanr(x[m], y[m])[0], f"{cs[k]['model'][:5]} {cs[k]['task']} ({cs[k]['style']})"))
    lo_, hi_ = min(loo), max(loo)
    keep = [i for i, c in enumerate(cs) if not (c["model"].startswith("Qwen") and c["style"] == "default" and c["task"] in ("gsm8k", "trivia"))]
    rho_c = spearmanr(x[keep], y[keep])[0]
    # leave-one-task-out
    lot = {}
    for t in sorted({c["task"] for c in cs}):
        m = np.array([c["task"] != t for c in cs])
        lot[t] = spearmanr(x[m], y[m])[0]
    ntasks = len({(c["model"], c["task"]) for c in cs})
    MD.append(f"* **{version}** ({'trivia / PopQA v2+judge' if version == 'main' else 'trivia / PopQA v2'}): {len(cs)} cells = {ntasks} distinct model x task combinations (Qwen gsm8k and trivia appear with two prompts). rho = {rho:+.2f}. "
              f"Leave-one-cell-out: range {lo_[0]:+.2f} (without {lo_[1]}) to {hi_[0]:+.2f} (without {hi_[1]}); sign changes in {sum(1 for v, _ in loo if np.sign(v) != np.sign(rho))} of {len(loo)}. "
              f"Duplicate prompts collapsed ({len(keep)} cells): rho = {rho_c:+.2f}. Leave-one-task-out: " + ", ".join(f"{t} {v:+.2f}" for t, v in lot.items()) + ".")
    RES[f"spearman_loo_{version}"] = dict(n=len(cs), rho=float(rho), loo=[(float(v), n) for v, n in loo], collapsed=float(rho_c), lot={k: float(v) for k, v in lot.items()})
MD += ["", "With 16 cells (14 distinct model x task combinations, two model families, 5 task classes) and bootstrap CIs of about [-0.6, +0.6] (`paper_numbers.txt`), the data cannot show any monotone relation between Type A and repair, in either direction: the honest statement is "
       "\"no detectable association (rho = -0.1 [-0.62, +0.55]); decodability and repair look independent, but 16 cells cannot rule out a moderate correlation\". The two dissociations are the evidence for independence, not the correlation: gsm8k (repaired 87-94%, not decodable) and PopQA (decodable, repaired 5-9%).", ""]
open(os.path.join(HERE, "robustness.md"), "w", encoding="utf-8").write("\n".join(MD) + "\n")
json.dump(RES, open(os.path.join(HERE, "robustness.json"), "w"), indent=1, default=float)
print("\n".join(MD))
