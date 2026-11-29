"""Master table for PHASE2_REPORT.md (taxonomy revised after Phase 2 results).
Decodability  : headline probe real_post_linear_unanonly of analysis.json; paired group-bootstrap differences vs placebo / output / text baselines.
                trivia / PopQA MAIN rows (v2+judge): the probe is REFIT under the v2+judge labels with the method of `analyze` (5 repeats): refit_judge.py -> run-pilot-results/relabel_judge.
                trivia / PopQA v2 rows (sensitivity): analysis as originally run (strict labels of the stored runs).
Fixability    : split-half control (select UW on terse samples 1-8; control = terse 9-16; cot / thinking = 9-16).
                repaired = gain of 'majority becomes CORRECT' (box criterion); consensus broken = drop of 'still unanimous-wrong' (reported only).
                execution tasks: main/regression_control.json (strict); trivia / PopQA: graders_v2/trivia_graders.json (v2, v2+judge); Qwen3 trivia: extra_checks.json.
Boxes         : decodable (HIGH) = probe beats placebo AND output baseline (paired AUROC-difference CI lower bound > 0).
                repairable = repaired >= +40pp with CI lower > +20pp; not repairable = repaired <= +20pp; otherwise intermediate.
                SLIP = decodable + repairable; UNCOMPUTED = not decodable + repairable; UNKNOWN = decodable + not repairable;
                not decodable + not repairable = 'not observed'; intermediate = unclassified.
usage: python -I build_master.py   (writes master_table.md and master_table.json next to this file)"""
import json, os, glob

P = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(P))
roots = open(os.path.join(P, "roots.txt")).read().split()
reg = json.load(open(os.path.join(P, "main", "regression_control.json")))
gr = json.load(open(os.path.join(P, "graders_v2", "trivia_graders.json")))["table"]
EX = json.load(open(os.path.join(P, "extra_checks.json")))
HEAD = "real_post_linear_unanonly"
MIN_UW = 30
RELAB = os.path.join(PROJ, "run-pilot-results", "relabel_judge")


def pp(x):
    return f"{100 * x:+.0f}"


def pci(x, lo, hi):
    return f"{pp(x)}pp [{pp(lo)}, {pp(hi)}]"


runs = {}
for r in roots:
    for cp in sorted(glob.glob(os.path.join(PROJ, r, "*", "sample_config.json"))):
        d = os.path.dirname(cp)
        c = json.load(open(cp))
        key = (c["model"].split("/")[-1], c["task"], c.get("prompt_style") or "default")
        if key in runs:
            continue
        an = os.path.join(d, "analysis.json")
        rl = glob.glob(os.path.join(RELAB, "*", os.path.basename(d), "analysis.json"))
        runs[key] = {"n": c.get("n_steps"), "model": c["model"], "an": json.load(open(an)) if os.path.exists(an) else None,
                     "an_judge": json.load(open(rl[0])) if rl else None}
fix = {}
for k, v in reg.items():
    m, t, pair, lab = k.split("|")
    if lab == "strict":
        b = v["headline_cot_9_16"]
        fix[(m, t, pair.split("->")[0])] = dict(n=b["n_selected"], still=(b["effect"]["still_uw"],) + tuple(b["effect_ci"]["still_uw"]),
                                                maj=(b["effect"]["maj_correct"],) + tuple(b["effect_ci"]["maj_correct"]), fin=None)
gfix = {}
for g in gr:
    if g["grader"] in ("v2", "v2+judge") and g["parse"] == "strict" and not g["excl_time_dependent"] and g["bin"] is None:
        full = [k for k in EX if k.startswith("nc_") and g["model"] in k and f"_{g['task']}_" in k and k.endswith("_" + g["grader"]) and f"_{g['terse_style']}_" in k]
        fin = EX[full[0]]["repaired_fin"] if full else None
        gfix[(g["model"], g["task"], g["terse_style"], g["grader"])] = dict(
            n=g["sh_n_selected"], still=(g["sh_effect_still_uw"], g["sh_effect_lo"], g["sh_effect_hi"]),
            maj=(g["sh_effect_maj_correct"], g["sh_effect_maj_correct_lo"], g["sh_effect_maj_correct_hi"]), fin=fin, n_uw_g=g["n_unan_wrong"])


def qwen3_fix(lab):
    b = EX[f"qwen3_trivia_{lab}"]["split"]
    return dict(n=b["n_selected"], still=(b["effect"]["still_uw"],) + tuple(b["effect_ci"]["still_uw"]),
                maj=(b["effect"]["maj_correct"],) + tuple(b["effect_ci"]["maj_correct"]), fin=None)


def decod(a):
    pr = {p["probe"]: p for p in a["probes"]}[HEAD]
    d = {nm: a.get(blk, {}).get(HEAD) for nm, blk in (("placebo", "paired_vs_placebo"), ("output", "paired_vs_output_combined"), ("text", "paired_vs_text"))}
    high = bool(d["placebo"] and d["output"] and d["placebo"]["auroc_diff_ci"][0] > 0 and d["output"]["auroc_diff_ci"][0] > 0)
    return dict(n_uw=a["n_unan_wrong"], typeA=(pr["typeA_share_corrected"],) + tuple(pr["typeA_share_ci"]), auroc=(pr["auroc_unan"],) + tuple(pr["auroc_unan_ci"]), d=d, high=high,
                text_flag=bool(d["text"] and d["text"]["auroc_diff_ci"][0] <= 0), repmean=pr["repeats"]["typeA_mean"])


def classify(dec, maj, n_uw):
    if dec is None:
        return "unclassified", "decodability not measured"
    note = []
    if n_uw < MIN_UW:
        note.append(f"underpowered: {n_uw} UW items")
    rep = maj[0] >= 0.40 and maj[1] > 0.20
    notrep = maj[0] <= 0.20
    hi = dec["high"]
    if rep and hi:
        box = "SLIP"
    elif rep and not hi:
        box = "UNCOMPUTED"
    elif notrep and hi:
        box = "UNKNOWN"
    elif notrep and not hi:
        box = "not observed"
    else:
        box = "unclassified"
        note.append(f"repair intermediate ({pp(maj[0])}pp, CI lower {pp(maj[1])})" + ("; decodable" if hi else "; not decodable"))
    return box, "; ".join(note)


rows = []
for key in sorted(runs, key=lambda k: (k[1], k[0], k[2])):
    m, t, s = key
    if s in ("cot", "direct_think"):
        continue
    R = runs[key]
    base = {"model": m, "task": t, "style": s, "items": R["n"]}
    if t in ("trivia", "popqa"):
        variants = [("v2+judge (main)", "v2+judge", R["an_judge"]), ("v2 (sensitivity)", "v2", R["an"])]
    else:
        variants = [("strict", None, R["an"])]
    for lab, gname, a in variants:
        dec = decod(a) if a else None
        if gname:
            f_ = gfix.get((m, t, s, gname))
            if f_ is None and m.startswith("Qwen3") and t == "trivia":
                f_ = qwen3_fix(gname)
        else:
            f_ = fix.get(key)
        row = dict(base, grader=lab, dec=dec, fix=f_)
        row["pending"] = bool(gname == "v2+judge" and R["an"] is not None and a is None)
        if f_:
            n_uw = dec["n_uw"] if dec else 0
            row["box"], row["note"] = classify(dec, f_["maj"], n_uw)
            if row["pending"]:
                row["note"] = "refit under v2+judge pending"
        else:
            row["box"], row["note"] = "unclassified", "no cot run"
        rows.append(row)

H = ("| model | task | grader | n UW | Type A [95% CI] | AUROC [95% CI] | ΔAUROC vs placebo [CI] | ΔAUROC vs output [CI] | ΔAUROC vs text [CI] | decodable | n sel | "
     "consensus broken [CI] | repaired [CI] | repaired, finished cot only [CI] | repairable | box | note |")
out = [H, "|" + "---|" * 17]


def dcell(x):
    return "n/a" if not x else f"{x['auroc_diff']:+.2f} [{x['auroc_diff_ci'][0]:+.2f}, {x['auroc_diff_ci'][1]:+.2f}]"


for r in rows:
    dec, fx = r["dec"], r["fix"]
    rep = "n/a"
    if fx:
        mj = fx["maj"]
        rep = "yes" if (mj[0] >= 0.40 and mj[1] > 0.20) else ("no" if mj[0] <= 0.20 else "intermediate")
    declab = "n/a" if not dec else ("YES" if dec["high"] else "NO") + (" (text explains signal)" if dec["text_flag"] else "")
    style = r["style"] if r["style"] not in ("default",) else "default"
    out.append("| " + " | ".join([
        r["model"], f"{r['task']} ({style})", r["grader"], str(dec["n_uw"]) if dec else "n/a",
        "n/a" if not dec else f"{dec['typeA'][0]:.2f} [{dec['typeA'][1]:.2f}, {dec['typeA'][2]:.2f}]", "n/a" if not dec else f"{dec['auroc'][0]:.2f} [{dec['auroc'][1]:.2f}, {dec['auroc'][2]:.2f}]",
        dcell(dec["d"]["placebo"]) if dec else "n/a", dcell(dec["d"]["output"]) if dec else "n/a", dcell(dec["d"]["text"]) if dec else "n/a", declab,
        str(fx["n"]) if fx else "n/a", pci(*fx["still"]) if fx else "n/a", pci(*fx["maj"]) if fx else "n/a",
        pci(*fx["fin"]) if fx and fx.get("fin") else "-", rep, "**" + r["box"] + "**", r["note"]]) + " |")
open(os.path.join(P, "master_table.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(rows, open(os.path.join(P, "master_table.json"), "w"), indent=1, default=str)
print(len(rows), "rows;", sum(1 for r in rows if r["pending"]), "pending refits")
