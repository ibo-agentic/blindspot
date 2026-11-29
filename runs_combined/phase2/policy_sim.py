"""Practical policy simulation (CPU only, saved samples): never think / always think / think only on computing tasks, per model family, on the mixed pool of
code, strings, lists, gsm8k, CRUXEval, trivia, PopQA. Writes policy_sim.md and policy_sim.json next to this file.
 accuracy      : item vote over all 16 samples is correct (low-valid items / ties count as WRONG; end-to-end accuracy).
 UW accuracy   : items selected as unanimous-wrong on terse samples 1-8 (split-half); never-think is scored on terse samples 9-16 (control), always-think on cot samples 9-16.
 GPU s / item  : (sampling_seconds - startup_s) / n_steps of the stored runs (16 samples per item, vLLM, 2 x T4); one measurement per run, no sampling variance.
 CIs           : 95% bootstrap, items resampled by group inside each task (paired across policies); time CIs only reflect the pool composition.
usage: python policy_sim.py --judge_cache <llama judge_cache.json> [--boot 2000]"""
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
args = ap.parse_args()
MC = FATES.index("maj_correct")
JM = {q: {x for x, v in d.items() if v == "correct"} for q, d in json.load(open(args.judge_cache))["verdicts"].items()}
COMPUTING = ("code", "strings", "lists", "gsm8k", "cruxeval")
TASKS = COMPUTING + ("trivia", "popqa")
FAM = lambda m: "Llama" if m.startswith("Llama") else ("Qwen3" if m.startswith("Qwen3") else "Qwen2.5")
STY = {"Qwen2.5": {"code": "direct", "strings": "direct", "lists": "direct", "gsm8k": "direct", "cruxeval": "default", "trivia": "direct", "popqa": "default"},
       "Llama": {t: "direct" for t in TASKS}}
ROOTS = open(os.path.join(HERE, "roots.txt")).read().split()
loaded = exp1._discover_runs([os.path.join(PROJ, r) for r in ROOTS])
PAIRS = {}
for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
    PAIRS[(FAM(m), t, s1)] = (m, cfg_t, rows_t, cfg_c, rows_c)


def sec_per_item(cfg):
    return max(0.0, cfg["sampling_seconds"] - (cfg.get("startup_s") or 0.0)) / cfg["n_steps"]


def task_arrays(fam, t, grader):
    m, cfg_t, rows_t, cfg_c, rows_c = PAIRS[(fam, t, STY[fam][t])]
    j = grader == "v2+judge" and t in ("trivia", "popqa")
    am = exp1._maybe_alias_map([("", "", cfg_t, rows_t)])
    kt = exp1._keys_for(rows_t, t, False, am, judge=JM if j else None)
    am2 = exp1._maybe_alias_map([("", "", cfg_c, rows_c)])
    kc = exp1._keys_for(rows_c, t, False, am2, judge=JM if j else None)
    cm = {r["id"] for r in rows_c}
    ids = [r["id"] for r in rows_t if r["id"] in cm]
    truth = {r["id"]: r["truth"] for r in rows_t}
    grp = {r["id"]: r["group"] for r in rows_t}

    def ok(k, i):
        v = exp1.item_vote(k[i], truth[i])
        return 1.0 if (v["n_valid"] >= 12 and v["correct"]) else 0.0
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    g = np.unique([grp[i] for i in ids], return_inverse=True)[1]
    return dict(n=len(ids), g=g, acc_terse=np.array([ok(kt, i) for i in ids]), acc_cot=np.array([ok(kc, i) for i in ids]), sel=sel.astype(float),
                uw_terse=(ctrl == MC).astype(float), uw_cot=(cot == MC).astype(float), s_terse=sec_per_item(cfg_t), s_cot=sec_per_item(cfg_c), style=STY[fam][t],
                lv_cot=float(np.mean([exp1.item_vote(kc[i], truth[i])["n_valid"] < 12 for i in ids])))


def weights(A, rng):
    if rng is None:
        return np.ones(A["n"])
    ng = int(A["g"].max()) + 1
    return np.bincount(rng.integers(0, ng, ng), minlength=ng)[A["g"]].astype(float)


POLICIES = (("never think (terse)", lambda t: False), ("always think (cot)", lambda t: True), ("think only on computing", lambda t: t in COMPUTING))


def metrics(D, w):
    """D: {task: arrays}, w: {task: weights}. Returns {policy: dict}. Pooled = weighted over items as sampled; macro = equal weight per task."""
    out = {}
    for name, think in POLICIES:
        acc_p, n_p, uw_p, nuw_p, sec_p = 0.0, 0.0, 0.0, 0.0, 0.0
        acc_t, uw_t, sec_t = [], [], []
        for t, A in D.items():
            c = think(t)
            a = A["acc_cot"] if c else A["acc_terse"]
            u = A["uw_cot"] if c else A["uw_terse"]
            s = A["s_cot"] if c else A["s_terse"]
            wt, ws = w[t], w[t] * A["sel"]
            acc_p += (wt * a).sum()
            n_p += wt.sum()
            uw_p += (ws * u).sum()
            nuw_p += ws.sum()
            sec_p += wt.sum() * s
            acc_t.append((wt * a).sum() / wt.sum())
            uw_t.append((ws * u).sum() / ws.sum() if ws.sum() > 0 else np.nan)
            sec_t.append(s)
        out[name] = dict(acc=acc_p / n_p, acc_macro=float(np.mean(acc_t)), uw=uw_p / nuw_p, uw_macro=float(np.nanmean(uw_t)), sec=sec_p / n_p, sec_macro=float(np.mean(sec_t)))
    return out


def run(fam, grader, rng_seed=0):
    D = {t: task_arrays(fam, t, grader) for t in TASKS}
    pt = metrics(D, {t: np.ones(D[t]["n"]) for t in D})
    rng = np.random.default_rng(rng_seed)
    draws = []
    for _ in range(args.boot):
        draws.append(metrics(D, {t: weights(D[t], rng) for t in D}))
    return D, pt, draws


def ci(v):
    v = np.array(v, float)
    return np.nanpercentile(v, [2.5, 97.5])


def cell(pt, draws, key, fmt, scale=1.0, pol=None):
    p = pt[pol][key] * scale
    lo, hi = ci([d[pol][key] * scale for d in draws])
    return fmt.format(p, lo, hi)


MD = ["# Practical policy simulation (never think / always think / think only on computing tasks)", "",
      "CPU-only simulation on the saved samples (no new sampling). Pool = code, strings, lists, gsm8k, CRUXEval, trivia, PopQA, per model family; items with both a terse and a cot run "
      "(code / strings / lists: 400 items, gsm8k: 1319, CRUXEval: 800, trivia / PopQA: 2000). Terse style = the hidden-state prompt (`direct`; CRUXEval and Qwen PopQA: `default`). "
      "Trivia / PopQA are graded with **v2+judge** (main); a v2 table is the sensitivity.", "",
      "Definitions. *Accuracy* = the 16-sample item vote is correct (an item with < 12 valid samples, e.g. an unfinished cot answer, or a tie counts as **wrong**: end-to-end accuracy). "
      "*Pooled* weights every item equally (dominated by trivia / PopQA, 4000 of ~5500 items); *task-balanced* gives every task the same weight (the comparison that does not depend on how many "
      "items each task happens to have). *UW accuracy* = accuracy on the items selected as unanimous-wrong on terse samples 1-8, scored on fresh samples 9-16 (never think = terse 9-16, always think = cot 9-16), "
      "i.e. the split-half 'repaired' rate (the terse value is ~0 by construction). *GPU s / item* = (sampling_seconds - startup_s) / n_steps of the stored runs (16 samples per item, vLLM, 2 x T4; one measurement per run, no "
      "sampling variance, runs may differ in session load). 95% CIs: bootstrap over items resampled by group inside each task (paired across policies); the GPU-second CIs only reflect the pool composition.", ""]
RES = {}
for grader, tag in (("v2+judge", "main: trivia / PopQA v2+judge"), ("v2", "sensitivity: trivia / PopQA v2")):
    MD += [f"## {tag}", ""]
    for fam in ("Qwen2.5", "Llama"):
        D, pt, draws = run(fam, grader)
        names = [p[0] for p in POLICIES]
        MD += [f"### {fam}", "", "| policy | accuracy, task-balanced [95% CI] | accuracy, pooled [95% CI] | UW accuracy (repaired), task-balanced | UW accuracy, pooled | GPU s / item, task-balanced | GPU s / item, pooled |", "|---|---|---|---|---|---|---|"]
        for n in names:
            MD.append(f"| {n} | " + " | ".join([cell(pt, draws, "acc_macro", "{:.1f}% [{:.1f}, {:.1f}]", 100, n), cell(pt, draws, "acc", "{:.1f}% [{:.1f}, {:.1f}]", 100, n),
                                                 cell(pt, draws, "uw_macro", "{:.1f}% [{:.1f}, {:.1f}]", 100, n), cell(pt, draws, "uw", "{:.1f}% [{:.1f}, {:.1f}]", 100, n),
                                                 cell(pt, draws, "sec_macro", "{:.1f} [{:.1f}, {:.1f}]", 1, n), cell(pt, draws, "sec", "{:.1f} [{:.1f}, {:.1f}]", 1, n)]) + " |")
        P1, P2, P3 = names
        g = {}
        for key, lab, scale in (("acc_macro", "task-balanced", 100), ("acc", "pooled", 100)):
            gap = [(d[P2][key] - d[P3][key]) * scale for d in draws]
            cl = [(d[P3][key] - d[P1][key]) / max(d[P2][key] - d[P1][key], 1e-9) for d in draws]
            sv = [(1 - d[P3]["sec" + key[3:]] / d[P2]["sec" + key[3:]]) * 100 for d in draws]
            ptgap = (pt[P2][key] - pt[P3][key]) * scale
            ptcl = (pt[P3][key] - pt[P1][key]) / (pt[P2][key] - pt[P1][key])
            ptsv = (1 - pt[P3]["sec" + key[3:]] / pt[P2]["sec" + key[3:]]) * 100
            g[lab] = dict(gap_pp=[ptgap, *ci(gap)], closes_share=[ptcl * 100, *(100 * ci(cl))], gpu_saving_pct=[ptsv, *ci(sv)])
        MD += ["", f"**Policy 3 vs always-think ({fam}, {grader})**", "", "| weighting | accuracy gap always-think minus policy 3 (pp) | share of the always-think gain over never-think that policy 3 keeps | GPU time saved by policy 3 vs always-think |", "|---|---|---|---|"]
        for lab, v in g.items():
            MD.append(f"| {lab} | {v['gap_pp'][0]:.1f} [{v['gap_pp'][1]:.1f}, {v['gap_pp'][2]:.1f}] | {v['closes_share'][0]:.0f}% [{v['closes_share'][1]:.0f}, {v['closes_share'][2]:.0f}] | {v['gpu_saving_pct'][0]:.0f}% [{v['gpu_saving_pct'][1]:.0f}, {v['gpu_saving_pct'][2]:.0f}] |")
        # by task
        MD += ["", f"By task type ({fam}, {grader}); GPU cost of thinking = cot s/item / terse s/item:", "",
               "| task | n items | acc terse | acc cot | gain (pp) [CI] | UW acc terse -> cot (repaired) | cot low-valid | s/item terse | s/item cot | cost x | extra GPU s per +1 pp of accuracy | policy 3 thinks? |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        bt = {}
        rng = np.random.default_rng(5)
        for t in TASKS:
            bt[t] = []
        for _ in range(args.boot):
            for t in TASKS:
                w = weights(D[t], rng)
                bt[t].append(((w * D[t]["acc_cot"]).sum() / w.sum() - (w * D[t]["acc_terse"]).sum() / w.sum(),
                              (w * D[t]["sel"] * D[t]["uw_cot"]).sum() / max((w * D[t]["sel"]).sum(), 1e-9)))
        for t in TASKS:
            A = D[t]
            at, ac = A["acc_terse"].mean(), A["acc_cot"].mean()
            lo, hi = ci([b[0] for b in bt[t]])
            ulo, uhi = ci([b[1] for b in bt[t]])
            uw_c = (A["sel"] * A["uw_cot"]).sum() / A["sel"].sum()
            uw_t = (A["sel"] * A["uw_terse"]).sum() / A["sel"].sum()
            gain = (ac - at) * 100
            MD.append(f"| {t} | {A['n']} | {100 * at:.1f}% | {100 * ac:.1f}% | {gain:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | {100 * uw_t:.0f}% -> {100 * uw_c:.0f}% [{100 * ulo:.0f}, {100 * uhi:.0f}] | {100 * A['lv_cot']:.0f}% | "
                      f"{A['s_terse']:.2f} | {A['s_cot']:.2f} | {A['s_cot'] / A['s_terse']:.1f}x | {((A['s_cot'] - A['s_terse']) / gain if gain > 0.5 else float('nan')):.2f} | {'yes' if t in COMPUTING else 'no'} |")
        MD.append("")
        RES[f"{fam}_{grader}"] = dict(point=pt, policy3_vs_always=g)
open(os.path.join(HERE, "policy_sim.json"), "w").write(json.dumps(RES, indent=1, default=float))
open(os.path.join(HERE, "policy_sim.md"), "w", encoding="utf-8").write("\n".join(MD) + "\n")
print("\n".join(MD))
