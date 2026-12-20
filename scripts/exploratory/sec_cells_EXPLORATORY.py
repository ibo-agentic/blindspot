"""EXPLORATORY (not preregistered). Per-cell review analyses A, B, D, E, G, I, K, L, M. Writes fragments to the scratch folder given as argv[1]:
frag_<X>.md and nums.json. Same sampling, validity rules (>= 6 valid of 8), graders and bootstrap convention as Result 1 (see common_EXPLORATORY.py), 10,000 draws, seed 0."""
import json, os, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common_EXPLORATORY as C
from common_EXPLORATORY import fmt, fmt_ci, pc, wm, share_diff, ratio, pct

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
EXP1 = C.exp1
MC, UW, MW, LOW = C.MC, C.UW, C.MW, C.LOW
NUMS = []          # headline numbers: (section, label, value text, anchor text that appears in the md row)
t0 = time.time()


def gname(g):
    return g


def cell_label(c):
    return f"{c.m.split('-')[0]} {c.t} ({c.s1})" + ("" if c.grader == "strict" else f" [{c.grader}]")


def masks(c):
    k8 = [c.kt[i][:8] for i in c.ids]
    T = [c.truth[i] for i in c.ids]
    valid8 = np.array([all(x is not None for x in k) for k in k8])
    uc = np.array([bool(v) and len(set(k)) == 1 and k[0] == t for k, t, v in zip(k8, T, valid8)])
    uw = np.asarray(c.sel, dtype=bool)
    near7 = np.zeros(len(T), dtype=bool)
    for j, (k, t, v) in enumerate(zip(k8, T, valid8)):
        if v:
            top, n = Counter(k).most_common(1)[0]
            near7[j] = (n == 7 and top != t)
    return uc, uw, near7, k8, T


def plural(keys, need=6):
    """strict plurality key among the valid keys (None if < need valid or tied top)"""
    v = [x for x in keys if x is not None]
    if len(v) < need:
        return None
    c = Counter(v).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None
    return c[0][0]


def ntok(c, which, lo=8, hi=16):
    rows = c.rows_t if which == "t" else c.rows_c
    return np.array([[s["n_tokens"] for s in rows[i]["samples"][lo:hi]] for i in c.ids], dtype=float)


def fin(c, which, lo=8, hi=16):
    rows = c.rows_t if which == "t" else c.rows_c
    return np.array([[s["finish"] == "length" for s in rows[i]["samples"][lo:hi]] for i in c.ids])


FA, FB, FD, FE, FG, FI, FK, FL, FM = ([] for _ in range(9))
DRAWS = {}          # (key) -> dict of draw vectors for pooled analyses
RES = {}
frozen = {(r["model"], r["task"], r["style"], r["grader"].split(" ")[0]): r.get("fix") for r in json.load(open(os.path.join(C.PROJ, "runs_combined", "phase2", "master_table.json")))}
STY = C.CA.STY                      # amendment-7 cells (main style per task)
POOL_KEYS = {(C.CA.FAM(m) if False else m, t, s) for (m, t, s, _) in []}


def run_cell(m, t, s1, s2, grader):
    c = C.cell(m, t, s1, s2, grader)
    W = C.weights(c.g)
    uc, uw, near7, k8, T = masks(c)
    n_pool = len(c.ids)
    lab = cell_label(c)
    sel = c.sel.astype(float)
    ctrl, cot = c.ctrl, c.cot
    # ---------------- Result 1 quantities (break / repair) at 10,000 draws; cross-checked against exp1.regress_stats
    fe = C.fate_effect(c, sel, ctrl, cot, W)
    n_sel = fe["n"]
    key = (m, t, s1, grader)
    RES[key] = {"n_pool": n_pool, "n_sel": n_sel, "break": fe["still_uw"]["effect"], "break_ci": fe["still_uw"]["ci"], "repair": fe["maj_correct"]["effect"], "repair_ci": fe["maj_correct"]["ci"]}
    # ---------------- E
    if t in C.FACT and n_sel:
        r1 = EXP1.regress_stats(c.sel, c.ctrl, c.cot, c.g, n_boot=C.BOOT, seed=C.SEED)
        same = abs(r1["effect"]["still_uw"] - fe["still_uw"]["effect"]) < 1e-12 and np.allclose(r1["effect_ci"]["still_uw"], fe["still_uw"]["ci"], atol=1e-9) \
            and np.allclose(r1["effect_ci"]["maj_correct"], fe["maj_correct"]["ci"], atol=1e-9)
        fz = frozen.get((m, t, s1, grader))
        r5 = EXP1.regress_stats(c.sel, c.ctrl, c.cot, c.g, n_boot=500, seed=0)
        FE.append({"label": lab, "n": n_sel, "same_as_exp1_regress_stats": bool(same),
                   "break": [fe["still_uw"]["effect"], *fe["still_uw"]["ci"]], "repair": [fe["maj_correct"]["effect"], *fe["maj_correct"]["ci"]],
                   "frozen_break": list(fz["still"]) if fz else None, "frozen_repair": list(fz["maj"]) if fz else None,
                   "at500_break": [r5["effect"]["still_uw"], *r5["effect_ci"]["still_uw"]], "at500_repair": [r5["effect"]["maj_correct"], *r5["effect_ci"]["maj_correct"]]})
    # ---------------- K: invalid vs disagreement
    if n_sel:
        a_n, a_e, a_ci, a_d = share_diff(W, sel, cot == LOW, ctrl == LOW)
        b_n, b_e, b_ci, b_d = share_diff(W, sel, (cot == MW) | (cot == MC), (ctrl == MW) | (ctrl == MC))
        tot = -fe["still_uw"]["effect"]
        FK.append({"label": lab, "n": n_sel, "total": tot, "total_ci": [-fe["still_uw"]["ci"][1], -fe["still_uw"]["ci"][0]],
                   "a": a_e, "a_ci": a_ci, "b": b_e, "b_ci": b_ci,
                   "ctrl_low": float((sel * (ctrl == LOW)).sum() / n_sel), "cot_low": float((sel * (cot == LOW)).sum() / n_sel), "check": abs(tot - a_e - b_e) < 1e-9})
    # ---------------- L: near-unanimous (exactly 7 of 8 give the same wrong answer, all 8 valid)
    sel7 = near7.astype(float)
    n7 = int(sel7.sum())
    if n7:
        fe7 = C.fate_effect(c, sel7, ctrl, cot, W)
        _, _, _, d_rep = share_diff(W, sel7, cot == MC, ctrl == MC)
        FL.append({"label": lab, "n": n7, "key": key, "break": fe7["still_uw"]["effect"], "break_ci": fe7["still_uw"]["ci"], "repair": fe7["maj_correct"]["effect"], "repair_ci": fe7["maj_correct"]["ci"],
                   "ctrl_uw": fe7["still_uw"]["control"], "cot_uw": fe7["still_uw"]["cot"], "ctrl_mc": fe7["maj_correct"]["control"], "cot_mc": fe7["maj_correct"]["cot"]})
        DRAWS[("L", key)] = {"rep": d_rep, "rep_pt": fe7["maj_correct"]["effect"], "n": n7, "sel_orig_rep": RES[key]["repair"]}
    else:
        FL.append({"label": lab, "n": 0, "key": key})
    # ---------------- M: within-domain length (fact cells, selected items)
    if t in C.FACT and n_sel:
        L_i = ntok(c, "c").mean(1)
        med = float(np.median(L_i[c.sel]))
        hi_ = c.sel & (L_i > med)
        lo_ = c.sel & (L_i <= med)
        nh, eh, cih, dh = share_diff(W, hi_.astype(float), cot == MC, ctrl == MC)
        nl, el, cil, dl = share_diff(W, lo_.astype(float), cot == MC, ctrl == MC)
        dd = dh - dl
        FM.append({"label": lab, "n_sel": n_sel, "median_len": med, "n_hi": nh, "n_lo": nl, "rep_hi": eh, "rep_hi_ci": cih, "rep_lo": el, "rep_lo_ci": cil,
                   "diff": eh - el, "diff_ci": pct(dd), "len_hi": float(np.mean(L_i[hi_])) if nh else float("nan"), "len_lo": float(np.mean(L_i[lo_])) if nl else float("nan")})
    # ---------------- A: harm side
    if True:
        lost_cot, lost_ctrl = (cot != MC), (ctrl != MC)
        n_uc = int(uc.sum())
        ln, le, lci, ld = share_diff(W, uc.astype(float), lost_cot, lost_ctrl)
        l_cot = float((uc * lost_cot).sum() / max(1, n_uc)); l_ctrl = float((uc * lost_ctrl).sum() / max(1, n_uc))
        rep_cnt = (sel * ((cot == MC).astype(float) - (ctrl == MC).astype(float)))          # repaired UW items, CoT minus control (counts)
        lost_cnt = (uc * (lost_cot.astype(float) - lost_ctrl.astype(float)))                # lost UC items, CoT minus control (counts)
        den = wm(W, np.ones(n_pool))
        rep100, lost100 = 100 * wm(W, rep_cnt) / den, 100 * wm(W, lost_cnt) / den
        net_d = rep100 - lost100
        FA.append({"label": lab, "n_pool": n_pool, "n_terse_items": c.n_terse_items, "n_cot_items": c.n_cot_items, "n_uw": n_sel, "n_uc": n_uc,
                   "lost_cot": l_cot, "lost_ctrl": l_ctrl, "lost_diff": le, "lost_diff_ci": lci,
                   "rep100": 100 * rep_cnt.sum() / n_pool, "rep100_ci": pct(rep100), "lost100": 100 * lost_cnt.sum() / n_pool, "lost100_ci": pct(lost100),
                   "net100": 100 * (rep_cnt.sum() - lost_cnt.sum()) / n_pool, "net100_ci": pct(net_d)})
    # ---------------- B: detector among unanimous items
    uni = uc | uw
    if uni.any():
        flag_s = np.zeros(n_pool, bool); flag_l = np.zeros(n_pool, bool); nstrict = np.zeros(n_pool, bool)
        for j, i in enumerate(c.ids):
            if not uni[j]:
                continue
            p = plural(c.kc[i][8:16])
            ta = k8[j][0]
            flag_s[j] = (p is not None and p != ta)
            flag_l[j] = not (p is not None and p == ta)
            nstrict[j] = p is None
        wrong = uw.astype(float)
        o = {"label": lab, "n_unan": int(uni.sum()), "n_wrong": int(uw.sum()), "share_wrong": float(uw.sum() / uni.sum()), "no_plurality": int(nstrict.sum())}
        for nm, fl in (("strict", flag_s), ("loose", flag_l)):
            pr, prci, nf, _ = ratio(W, uni * fl * wrong, uni * fl)
            rc, rcci, nw, _ = ratio(W, uni * fl * wrong, uni * wrong)
            o[nm] = {"n_flag": int(nf), "precision": pr, "precision_ci": prci, "recall": rc, "recall_ci": rcci}
        FB.append(o)
    # ---------------- D / G pooled draws (amendment-7 cells only)
    sty_main = (STY[C.CA.FAM(m)].get(t) == s1) if not m.startswith("Qwen3") else False
    if sty_main and n_sel:
        keys16 = [c.kc[i] for i in c.ids]
        T_ = T
        ncor16 = np.array([sum(1 for k in kk if k is not None and k == t_) for kk, t_ in zip(keys16, T_)])
        reach16 = ncor16 > 0
        conv16 = np.array([EXP1._fate(kk, t_, 12) == "maj_correct" for kk, t_ in zip(keys16, T_)])
        k9 = [kk[8:16] for kk in keys16]
        ncor8 = np.array([sum(1 for k in kk if k is not None and k == t_) for kk, t_ in zip(k9, T_)])
        reach8 = ncor8 > 0
        conv8 = np.array([EXP1._fate(kk, t_, 6) == "maj_correct" for kk, t_ in zip(k9, T_)])
        d = {"n_sel": n_sel}
        for nm, rr, cc in (("16", reach16, conv16), ("8", reach8, conv8)):
            rs, rsci, _, rsd = ratio(W, sel * rr, sel)
            cv, cvci, nr, cvd = ratio(W, sel * cc, sel * rr)
            d["reach" + nm] = (rs, rsd); d["conv" + nm] = (cv, cvd); d["nreach" + nm] = int((sel * rr).sum()); d["nconv" + nm] = int((sel * cc).sum())
        d["rep"] = (fe["maj_correct"]["effect"], share_diff(W, sel, cot == MC, ctrl == MC)[3])
        # lock-in: 1-2 correct of 16 CoT samples
        lock = ((ncor16 >= 1) & (ncor16 <= 2)).astype(float)
        d["lock_num"] = wm(W, sel * lock); d["lock_den"] = wm(W, sel); d["reach_den"] = wm(W, sel * reach16)
        d["lock_pt"] = (float((sel * lock).sum()), float(sel.sum()), float((sel * reach16).sum()))
        DRAWS[("D", m, t, s1, grader)] = d
    # ---------------- I: length (all cells incl. Qwen3)
    if n_sel:
        tt, tc = ntok(c, "t")[c.sel].ravel(), ntok(c, "c")[c.sel].ravel()
        fc = fin(c, "c")[c.sel].ravel()
        cfg_c = C.runs()[(m, t, s2)][1]
        FI.append({"label": lab, "n_sel": n_sel, "terse_med": float(np.median(tt)), "terse_q": [float(x) for x in np.percentile(tt, [25, 75])],
                   "cot_med": float(np.median(tc)), "cot_q": [float(x) for x in np.percentile(tc, [25, 75])], "cap_share": float(fc.mean()), "cap_n": int(fc.sum()), "n_cot_samples": int(fc.size),
                   "cap": cfg_c.get("max_tokens_used"), "cot_style": s2})
    print(f"  {lab:48s} n_sel {n_sel:4d} pool {n_pool:5d} {round(time.time() - t0)}s", flush=True)


todo = [(m, t, s1, s2, g) for (m, t, s1, s2) in C.CELLS for g in C.graders(t)]
for args in todo:
    run_cell(*args)

# ================================================================== markdown fragments
lines = {}


def tbl(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def note(sec, label, val, anchor):
    NUMS.append({"sec": sec, "label": label, "value": val, "anchor": anchor})


# ---- A
rows = []
for o in FA:
    if o["label"].startswith("Qwen3"):
        continue
    rows.append([o["label"], f"{o['n_terse_items']} / {o['n_cot_items']} / {o['n_pool']}", o["n_uw"], o["n_uc"], f"{pc(o['lost_ctrl'])}%", f"{pc(o['lost_cot'])}%",
                 f"{fmt(o['lost_diff'])} {fmt_ci(o['lost_diff_ci'])}", f"{o['rep100']:+.1f} {C.fmt_ci(np.array(o['rep100_ci'])/100)}", f"{o['lost100']:+.1f} {C.fmt_ci(np.array(o['lost100_ci'])/100)}",
                 f"**{o['net100']:+.1f}** {C.fmt_ci(np.array(o['net100_ci'])/100)}"])
lines["A"] = tbl(["cell [grader]", "items: terse run / CoT run / both", "n unanimous-WRONG", "n unanimous-CORRECT", "lost, control", "lost, CoT", "CoT minus control, pp [95% CI]",
                  "repaired UW items per 100 pool items [CI]", "lost UC items per 100 pool items [CI]", "**net** per 100 pool items [CI]"], rows)
for o in FA:
    if o["label"] in ("Llama trivia (direct) [v2+judge]", "Llama gsm8k (direct)", "Qwen2 trivia (direct) [v2+judge]"):
        note("A", f"net per 100 items, {o['label']}", f"{o['net100']:+.1f}", o["label"])
# ---- B
rows = []
for o in FB:
    if o["label"].startswith("Qwen3"):
        continue
    s, l = o["strict"], o["loose"]
    rows.append([o["label"], o["n_unan"], f"{o['n_wrong']} ({pc(o['share_wrong'])}%)", o["no_plurality"],
                 f"{pc(s['precision'])}% {C.fmt_ci(np.array(s['precision_ci']))[0:0]}[{pc(s['precision_ci'][0])}, {pc(s['precision_ci'][1])}]", f"{pc(s['recall'])}% [{pc(s['recall_ci'][0])}, {pc(s['recall_ci'][1])}]", s["n_flag"],
                 f"{pc(l['precision'])}% [{pc(l['precision_ci'][0])}, {pc(l['precision_ci'][1])}]", f"{pc(l['recall'])}% [{pc(l['recall_ci'][0])}, {pc(l['recall_ci'][1])}]", l["n_flag"]])
lines["B"] = tbl(["cell [grader]", "n unanimous (8 valid, identical)", "n wrong (= selected)", "CoT 9-16 with no plurality", "strict flag: precision [CI]", "strict: recall [CI]", "n flagged (strict)",
                  "loose flag: precision [CI]", "loose: recall [CI]", "n flagged (loose)"], rows)
# ---- E
rows = []; moved = []
for o in FE:
    def mv(a, b):
        return [abs(100 * (a[1] - b[1])), abs(100 * (a[2] - b[2]))] if b else [None, None]
    mb, mr = mv(o["break"], o["frozen_break"]), mv(o["repair"], o["frozen_repair"])
    f = lambda v: "n/a" if v is None else f"{fmt(v[0])} {fmt_ci(v[1:])}"
    rows.append([o["label"], o["n"], f(o["frozen_break"]), f(o["break"]), "n/a" if mb[0] is None else f"{max(mb):.1f}", f(o["frozen_repair"]), f(o["repair"]), "n/a" if mr[0] is None else f"{max(mr):.1f}",
                 "yes" if o["same_as_exp1_regress_stats"] else "NO"])
    for nm, m_ in (("break", mb), ("repair", mr)):
        if m_[0] is not None and max(m_) > 1.0:
            moved.append((o["label"], nm, max(m_)))
lines["E"] = tbl(["cell [grader]", "n", "frozen break [CI] (500 draws)", "10,000 draws break [CI]", "max endpoint move, pp", "frozen repair [CI] (500)", "10,000 repair [CI]", "max endpoint move, pp", "= exp1.regress_stats at 10,000?"], rows)
lines["E_moved"] = moved
# ---- G, D, L need pooled draws
from itertools import product
FAMS = C.CA.FAMS
TASKS = C.CA.TASKS


def pooled_stat(grader_fact, stat):
    """{fam: {rung: (pt, draws)}} like conversion_analysis.rung_values for the stat in DRAWS (D dict), pooled = mean of the two models"""
    out = {}
    for f in FAMS:
        mname = "Llama-3.1-8B-Instruct" if f == "Llama" else "Qwen2.5-7B-Instruct"
        per = {}
        for t in TASKS:
            g = grader_fact if t in C.FACT else "strict"
            per[t] = DRAWS[("D", mname, t, STY[f][t], g)][stat]
        comp_pt = np.nanmean([per[t][0] for t in C.COMPUTING]); comp_d = np.nanmean(np.vstack([per[t][1] for t in C.COMPUTING]), axis=0)
        out[f] = {"computing": (float(comp_pt), comp_d), "trivia": per["trivia"], "popqa": per["popqa"]}
    out["pooled"] = {r: (float(np.mean([out[f][r][0] for f in FAMS])), np.mean([out[f][r][1] for f in FAMS], axis=0)) for r in ("computing", "trivia", "popqa")}
    return out


# frozen Table 2 (RESULTS_CONVERSION.json): pooled values printed in RESULTS_CONVERSION.md lines 14-18
FROZEN_T2 = {"computing": (91.7, 77.3, 69.6), "trivia": (61.4, 40.2, 26.8), "popqa": (25.7, 36.2, 7.1)}
rows = []
for grader in ("v2+judge", "v2"):
    for scope in ("16", "8"):
        R_reach, R_conv = pooled_stat(grader, "reach" + scope), pooled_stat(grader, "conv" + scope)
        for r in ("computing", "trivia", "popqa"):
            rp, rd = R_reach["pooled"][r]; cp, cd = R_conv["pooled"][r]
            fz = FROZEN_T2[r] if (grader == "v2+judge" and scope == "16") else None
            rows.append([grader, "all 16 CoT samples" if scope == "16" else "CoT samples 9-16 only", r, f"{100 * rp:.1f} {fmt_ci(np.array(pct(rd)))}".replace("+", ""), f"{100 * cp:.1f} {fmt_ci(np.array(pct(cd)))}".replace("+", ""),
                         f"{fz[0]} / {fz[1]}" if fz else "-"])
lines["D"] = tbl(["grader (facts)", "CoT samples used", "domain", "reach, pooled % [95% CI]", "conversion, pooled % [95% CI]", "frozen Table 2 (reach / conversion, 16 samples, 2000 draws)"], rows)
# per-cell D
rows = []
for grader in ("v2+judge", "v2"):
    for f in FAMS:
        mname = "Llama-3.1-8B-Instruct" if f == "Llama" else "Qwen2.5-7B-Instruct"
        for t in TASKS:
            g = grader if t in C.FACT else "strict"
            if grader == "v2" and t not in C.FACT:
                continue
            d = DRAWS[("D", mname, t, STY[f][t], g)]
            rows.append([g, f, t, STY[f][t], d["n_sel"], f"{d['nreach16']} / {d['nconv16']}", f"{100*d['reach16'][0]:.1f} / {100*d['conv16'][0]:.1f}", f"{d['nreach8']} / {d['nconv8']}", f"{100*d['reach8'][0]:.1f} / {100*d['conv8'][0]:.1f}"])
lines["D_cells"] = tbl(["grader", "model", "task", "style", "n selected", "reachable / converted (16)", "reach % / conversion % (16)", "reachable / converted (9-16)", "reach % / conversion % (9-16)"], rows)
# ---- G lock-in
rows = []; Glock = {}
for grader in ("v2+judge", "v2"):
    dom = {"computing": [], "trivia": [], "popqa": []}
    for f in FAMS:
        mname = "Llama-3.1-8B-Instruct" if f == "Llama" else "Qwen2.5-7B-Instruct"
        for t in TASKS:
            g = grader if t in C.FACT else "strict"
            d = DRAWS[("D", mname, t, STY[f][t], g)]
            dom["computing" if t in C.COMPUTING else t].append(d)
    stats = {}
    for r, ds in dom.items():
        num = np.sum([d["lock_num"] for d in ds], axis=0); den = np.sum([d["lock_den"] for d in ds], axis=0); rden = np.sum([d["reach_den"] for d in ds], axis=0)
        n_sel = int(sum(d["lock_pt"][1] for d in ds)); n_lock = int(sum(d["lock_pt"][0] for d in ds)); n_reach = int(sum(d["lock_pt"][2] for d in ds))
        with np.errstate(all="ignore"):
            s1_, s2_ = num / den, num / rden
        stats[r] = {"n_sel": n_sel, "n_lock": n_lock, "n_reach": n_reach, "sh_sel": n_lock / n_sel, "sh_sel_ci": pct(s1_), "sh_reach": n_lock / n_reach, "sh_reach_ci": pct(s2_), "d1": s1_, "d2": s2_}
    for den_name, k_, kd in (("selected items", "sh_sel", "d1"), ("reachable items (>= 1 correct of 16)", "sh_reach", "d2")):
        diff = stats["trivia"][k_] - stats["computing"][k_]
        dd = stats["trivia"][kd] - stats["computing"][kd]
        diff_p = stats["trivia"][k_] - stats["popqa"][k_]
        rows.append([grader, den_name, f"{stats['computing']['n_sel']} / {stats['computing']['n_lock']}", f"{stats['trivia']['n_sel']} / {stats['trivia']['n_lock']}", f"{stats['popqa']['n_sel']} / {stats['popqa']['n_lock']}",
                     f"{pc(stats['computing'][k_])}% {C.fmt_ci(np.array(stats['computing'][k_.replace('sh','sh')+'_ci']))[0:0]}[{pc(stats['computing'][k_+'_ci'][0])}, {pc(stats['computing'][k_+'_ci'][1])}]",
                     f"{pc(stats['trivia'][k_])}% [{pc(stats['trivia'][k_+'_ci'][0])}, {pc(stats['trivia'][k_+'_ci'][1])}]",
                     f"{pc(stats['popqa'][k_])}% [{pc(stats['popqa'][k_+'_ci'][0])}, {pc(stats['popqa'][k_+'_ci'][1])}]",
                     f"**{fmt(diff)}** {fmt_ci(pct(dd))}"])
        Glock[(grader, den_name)] = (diff, pct(dd))
lines["G_lock"] = tbl(["grader (facts)", "denominator", "computing: n selected / n with 1-2 of 16 correct", "TriviaQA: n / n", "PopQA: n / n", "computing share [CI]", "TriviaQA share [CI]", "PopQA share [CI]", "TriviaQA minus computing, pp [95% CI]"], rows)
note("G", "lock-in (1-2 of 16 correct) share of selected items, TriviaQA minus computing (v2+judge)", f"{fmt(Glock[('v2+judge','selected items')][0])} {fmt_ci(Glock[('v2+judge','selected items')][1])}", "selected items")
# ---- I
rows = []
for o in FI:
    rows.append([o["label"], o["n_sel"], o["cot_style"], f"{o['terse_med']:.0f} [{o['terse_q'][0]:.0f}, {o['terse_q'][1]:.0f}]", f"{o['cot_med']:.0f} [{o['cot_q'][0]:.0f}, {o['cot_q'][1]:.0f}]",
                 f"{o['cap_n']} / {o['n_cot_samples']} ({pc(o['cap_share'])}%)", o["cap"]])
lines["I"] = tbl(["cell [grader]", "n selected", "arm 2 style", "fresh terse 9-16: median [IQR] tokens", "arm 2 (CoT / thinking) 9-16: median [IQR] tokens", "arm-2 samples hitting the cap", "max_tokens_used of the arm-2 run"], rows)
# ---- K
rows = []
for o in FK:
    rows.append([o["label"], o["n"], f"{100 * o['total']:.1f} {fmt_ci(np.array(o['total_ci']))}".replace("+", ""), f"{fmt(o['a'])} {fmt_ci(o['a_ci'])}", f"{fmt(o['b'])} {fmt_ci(o['b_ci'])}",
                 f"{pc(o['ctrl_low'])}% -> {pc(o['cot_low'])}%", "ok" if o["check"] else "SUM MISMATCH"])
lines["K"] = tbl(["cell [grader]", "n selected", "CoT break gain (control still-UW minus CoT still-UW), pp [CI]", "(a) broken because < 6 of 8 valid (low-valid), pp [CI]", "(b) >= 6 valid, no longer one shared wrong answer, pp [CI]",
                  "low-valid share: control -> CoT", "a + b = total"], rows)
# ---- L
rows = []
for o in FL:
    if o["n"] == 0:
        rows.append([o["label"], 0, "-", "-", "-", "-"]); continue
    orig = RES[o["key"]]
    rows.append([o["label"], o["n"], f"{pc(o['ctrl_uw'])}% -> {pc(o['cot_uw'])}%", f"{fmt(o['break'])} {fmt_ci(o['break_ci'])}", f"{fmt(o['repair'])} {fmt_ci(o['repair_ci'])}",
                 f"{orig['n_sel']}: {fmt(orig['break'])} / {fmt(orig['repair'])}"])
lines["L"] = tbl(["cell [grader]", "n near-unanimous (7 of 8 same wrong, 8 valid)", "still-UW share: control -> CoT", "break (still-UW CoT minus control), pp [CI]", "repair (maj-correct CoT minus control), pp [CI]", "Result 1 selection: n: break / repair"], rows)
# ordering check per model on near-unanimous repair
ordrows = []
for grader in ("v2+judge", "v2"):
    for f in FAMS + ("pooled",):
        vals = {}
        for sel_name in ("near-unanimous", "Result 1 (unanimous)"):
            per = {}
            ok = True
            for fam in (FAMS if f == "pooled" else [f]):
                mname = "Llama-3.1-8B-Instruct" if fam == "Llama" else "Qwen2.5-7B-Instruct"
                for t in TASKS:
                    g = grader if t in C.FACT else "strict"
                    key = (mname, t, STY[fam][t], g)
                    if sel_name == "near-unanimous":
                        dd = DRAWS.get(("L", key))
                        if dd is None:
                            ok = False; continue
                        per.setdefault((fam, t), (dd["rep_pt"], dd["rep"]))
                    else:
                        per.setdefault((fam, t), (RES[key]["repair"], None))
            if not ok:
                vals[sel_name] = ("a cell has no near-unanimous items", None); continue
            def dom(r):
                if r == "computing":
                    return float(np.mean([per[(fam, t)][0] for fam in (FAMS if f == "pooled" else [f]) for t in C.COMPUTING]))
                return float(np.mean([per[(fam, r)][0] for fam in (FAMS if f == "pooled" else [f])]))
            pts = {r: dom(r) for r in ("computing", "trivia", "popqa")}
            holds = pts["computing"] > pts["trivia"] > pts["popqa"]
            frac = None
            if sel_name == "near-unanimous":
                dr = {}
                for r in ("computing", "trivia", "popqa"):
                    arrs = []
                    for fam in (FAMS if f == "pooled" else [f]):
                        ts = C.COMPUTING if r == "computing" else (r,)
                        arrs.append(np.nanmean(np.vstack([per[(fam, t)][1] for t in ts]), axis=0))
                    dr[r] = np.mean(arrs, axis=0)
                frac = float(np.mean((dr["computing"] > dr["trivia"]) & (dr["trivia"] > dr["popqa"])))
            vals[sel_name] = (pts, holds, frac)
        ordrows.append((grader, f, vals))
rows = []
for grader, f, vals in ordrows:
    for sel_name, v in vals.items():
        if v[1] is None:
            rows.append([grader, f, sel_name, v[0], "-", "-"]); continue
        pts, holds, frac = v
        rows.append([grader, f, sel_name, f"computing {100*pts['computing']:+.1f} / TriviaQA {100*pts['trivia']:+.1f} / PopQA {100*pts['popqa']:+.1f}", "**holds**" if holds else "**does not hold**",
                     "-" if frac is None else f"{pc(frac)}% of draws"])
lines["L_order"] = tbl(["grader (facts)", "scope", "selection", "repair, mean over the tasks of each domain (pp)", "computing > TriviaQA > PopQA", "share of 10,000 draws in which the order holds"], rows)
# ---- M
rows = []
for o in FM:
    rows.append([o["label"], o["n_sel"], f"{o['median_len']:.0f}", f"{o['n_hi']} / {o['n_lo']}", f"{fmt(o['rep_hi'])} {fmt_ci(o['rep_hi_ci'])}", f"{fmt(o['rep_lo'])} {fmt_ci(o['rep_lo_ci'])}", f"**{fmt(o['diff'])}** {fmt_ci(o['diff_ci'])}"])
lines["M"] = tbl(["cell [grader]", "n selected", "median CoT length of the item (mean tokens of CoT samples 9-16)", "n above / at or below median", "repair, above median [CI]", "repair, at or below median [CI]",
                  "above minus below, pp [95% CI]"], rows)
json.dump({"lines": lines, "nums": NUMS, "E_moved": moved, "FA": FA, "FB": FB, "FK": FK, "FL": [{k: v for k, v in o.items() if k != "key"} for o in FL], "FM": FM, "FI": FI, "FE": FE}, open(os.path.join(OUT, "cells.json"), "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
print("cells done", round(time.time() - t0), "s")
