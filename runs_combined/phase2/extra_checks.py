"""Extra Phase-2 checks (CPU only, labels only, no probes):
 A. Qwen3-8B trivia thinking OFF vs ON under v2 and v2+judge (UW share, consensus broken, repaired).
 B. Temperature T=1.0 (p2e) vs T=0.7 on the SAME item ids: consensus broken and repaired per task (split-half), same graders.
 C. Llama non-completion: 'repaired' computed only on selected items where the cot run FINISHED (cot fate != low_valid), control on the same items.
usage: python extra_checks.py --judge_cache <llama judge_cache.json>   -> extra_checks.txt / extra_checks.json next to this file"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1
from exp1 import FATES
R = os.path.join(PROJ, "run-pilot-results")
ap = argparse.ArgumentParser()
ap.add_argument("--judge_cache", required=True)
a = ap.parse_args()
jc = json.load(open(a.judge_cache))
JM = {q: {x for x, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
OUT, RES = [], {}


def P(*x):
    s = " ".join(str(i) for i in x)
    print(s, flush=True)
    OUT.append(s)


def load(root, name):
    d = os.path.join(R, root, name)
    cfg = json.load(open(os.path.join(d, "sample_config.json")))
    return cfg, exp1.load_samples(d)


def keys(cfg, rows, judge):
    am = exp1._maybe_alias_map([("", "", cfg, rows)])
    return exp1._keys_for(rows, cfg["task"], False, am, judge=JM if judge else None)


def split(kt, kc, truth, ids, groups, n_boot=1000):
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
    gi = np.unique([groups[i] for i in ids], return_inverse=True)[1]
    return sel, ctrl, cot, gi, exp1.regress_stats(sel, ctrl, cot, gi, n_boot=n_boot)


def fmt(b):
    if b is None:
        return "n/a"
    e, c = b["effect"], b["effect_ci"]
    return (f"n_sel {b['n_selected']:3d} | broken {100 * e['still_uw']:+4.0f}pp [{100 * c['still_uw'][0]:+4.0f},{100 * c['still_uw'][1]:+4.0f}] | "
            f"repaired {100 * e['maj_correct']:+4.0f}pp [{100 * c['maj_correct'][0]:+4.0f},{100 * c['maj_correct'][1]:+4.0f}] | cot low_valid {100 * b['cot']['low_valid']:.0f}%")


def uw_share(k, truth, ids, mv=12):
    v = {i: exp1.item_vote(k[i], truth[i]) for i in ids}
    ok = [i for i in ids if v[i]["n_valid"] >= mv]
    uw = [i for i in ok if v[i]["share"] == 1.0 and not v[i]["correct"]]
    return len(uw), len(ok), float(np.mean([v[i]["correct"] for i in ok]))


# ---------------- A ----------------
P("=== A. Qwen3-8B trivia, thinking OFF -> ON, full size (2000 items) ===")
cfg0, r0 = load("unzipped_S1/runs_S1/p2b", "Qwen3-8B__trivia__direct_nothink")
cfg1, r1 = load("unzipped_S1/runs_S1/p2b", "Qwen3-8B__trivia__direct_think")
t0 = {r["id"]: r["truth"] for r in r0}
g0 = {r["id"]: r["group"] for r in r0}
ids = [r["id"] for r in r0 if r["id"] in {x["id"] for x in r1}]
for lab, j in (("v2", False), ("v2+judge", True)):
    k0, k1 = keys(cfg0, r0, j), keys(cfg1, r1, j)
    u0, n0, a0 = uw_share(k0, t0, ids)
    u1, n1, a1 = uw_share(k1, t0, ids)
    b = split(k0, k1, t0, ids, g0)[4]
    P(f"  {lab:9s} acc OFF {a0:.3f} ON {a1:.3f} | UW share OFF {100 * u0 / n0:.1f}% ({u0}) ON {100 * u1 / n1:.1f}% ({u1}) | {fmt(b)}")
    RES[f"qwen3_trivia_{lab}"] = dict(acc_off=a0, acc_on=a1, uw_off=[u0, n0], uw_on=[u1, n1], split=b)

# ---------------- B ----------------
P("\n=== B. Temperature: Qwen2.5-7B, T=1.0 (p2e) vs T=0.7, same item ids, terse direct -> cot split-half ===")
SRC = {"code": ("unzipped_reasoningpilot/runs_reasoning", "Qwen2.5-7B-Instruct__code__cot"), "gsm8k": ("unzipped_knowledgefull/runs_knowledgefull", "Qwen2.5-7B-Instruct__gsm8k__cot"),
       "trivia": ("unzipped_knowledgefull/runs_knowledgefull", "Qwen2.5-7B-Instruct__trivia__cot")}
for t in ("code", "gsm8k", "trivia"):
    c_td, r_td = load("unzipped_S1/runs_S1/p2e", f"Qwen2.5-7B-Instruct__{t}__direct")
    c_tc, r_tc = load("unzipped_S1/runs_S1/p2e", f"Qwen2.5-7B-Instruct__{t}__cot")
    c_ad, r_ad = load("unzipped_S1/runs_S1/p2a", f"Qwen2.5-7B-Instruct__{t}__direct")
    c_ac, r_ac = load(*SRC[t])
    idset = set(r["id"] for r in r_td) & set(r["id"] for r in r_tc) & set(r["id"] for r in r_ad) & set(r["id"] for r in r_ac)
    ids = sorted(idset)
    truth = {r["id"]: r["truth"] for r in r_td}
    grp = {r["id"]: r["group"] for r in r_td}
    for lab, j in (("strict", False),) if t != "trivia" else (("v2", False), ("v2+judge", True)):
        for T, (ct, rt, cc, rc) in (("T=1.0", (c_td, r_td, c_tc, r_tc)), ("T=0.7", (c_ad, r_ad, c_ac, r_ac))):
            b = split(keys(ct, rt, j), keys(cc, rc, j), truth, ids, grp)[4]
            P(f"  {t:7s} {lab:9s} {T} ids {len(ids):3d} | {fmt(b)}")
            RES[f"temp_{t}_{lab}_{T}"] = b

# ---------------- C ----------------
P("\n=== C. Non-completion sensitivity: repaired among selected items where the cot run FINISHED (cot fate != low_valid); control on the same items ===")
roots = [f"{R}/unzipped_S1/runs_S1/p2a", f"{R}/unzipped_S1/runs_S1/p2b", f"{R}/unzipped_S2/runs_S2/p2b", f"{R}/unzipped_S3/runs_S3/p2d", f"{R}/unzipped_knowledgefull/runs_knowledgefull",
         f"{R}/unzipped_tacl/runs_tacl", f"{R}/unzipped_tacl_fix/runs_tacl_fix"]
loaded = exp1._discover_runs(roots)
LV = FATES.index("low_valid")
MC = FATES.index("maj_correct")
for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in exp1._terse_cot_pairs(loaded):
    if t not in ("trivia", "popqa"):
        continue
    truth = {r["id"]: r["truth"] for r in rows_t}
    grp = {r["id"]: r["group"] for r in rows_t}
    cm = {r["id"] for r in rows_c}
    ids = [r["id"] for r in rows_t if r["id"] in cm]
    for lab, j in (("v2", False), ("v2+judge", True)):
        kt, kc = keys(cfg_t, rows_t, j), keys(cfg_c, rows_c, j)
        sel, ctrl, cot, gi, b = split(kt, kc, truth, ids, grp)
        fin = sel & (cot != LV)
        rng = np.random.default_rng(0)
        ng = int(gi.max()) + 1

        def stat(w):
            ws = w * fin
            n = ws.sum()
            return None if n == 0 else ((ws * (cot == MC)).sum() / n - (ws * (ctrl == MC)).sum() / n)
        pt = stat(np.ones(len(sel)))
        draws = [x for x in (stat(np.bincount(rng.integers(0, ng, ng), minlength=ng)[gi].astype(float)) for _ in range(1000)) if x is not None]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        P(f"  {m[:6]:6s} {t:6s} {lab:9s} | all selected: {fmt(b)} | finished-only: n {int(fin.sum()):3d} of {int(sel.sum()):3d} selected, repaired {100 * pt:+4.0f}pp [{100 * lo:+4.0f},{100 * hi:+4.0f}]")
        RES[f"nc_{m}_{t}_{s1}_{lab}"] = dict(n_sel=int(sel.sum()), n_fin=int(fin.sum()), repaired_all=b["effect"]["maj_correct"] if b else None, repaired_fin=[float(pt), float(lo), float(hi)])
open(os.path.join(HERE, "extra_checks.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
json.dump(RES, open(os.path.join(HERE, "extra_checks.json"), "w"), indent=1, default=str)
