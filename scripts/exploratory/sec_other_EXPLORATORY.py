"""EXPLORATORY (not preregistered). Review analyses C (default-style control), F (judge self-preference), G (tasks per model), J (recall / step-back prompts).
Same sampling, validity rules, graders and bootstrap convention as Result 1 (common_EXPLORATORY.py), 10,000 draws, seed 0. Writes frag_C.md, frag_F.md, frag_G.md, frag_J.md and other.json to argv[1]."""
import json, os, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common_EXPLORATORY as C
from common_EXPLORATORY import fmt, fmt_ci, pc, wm, share_diff, ratio, pct
EXP1 = C.exp1
OUT = sys.argv[1]
MC, UW, MW, LOW = C.MC, C.UW, C.MW, C.LOW
Q, LL = "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"
RUNS = C.runs()
t0 = time.time()
R = {}


def tbl(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def ef(W, sel, a, b):
    n, e, ci, _ = share_diff(W, sel, a, b)
    return n, e, ci


def f_ci(e, ci):
    return f"{fmt(e)} {fmt_ci(ci)}"


def med_iqr(a):
    a = np.asarray(a, dtype=float).ravel()
    return f"{np.median(a):.0f} [{np.percentile(a, 25):.0f}, {np.percentile(a, 75):.0f}]" if a.size else "-"


# ======================================================================= C: default-style prompt change with no reasoning
rows = []
for t in ("gsm8k", "trivia", "popqa", "code", "cruxeval", "strings", "lists"):
    have = {s: (Q, t, s) in RUNS for s in ("direct", "default", "cot")}
    if not (have["direct"] and have["default"]):
        rows.append([t, "-", "-", "-", "-", "-", "-", "-", f"not run: direct run {'present' if have['direct'] else 'MISSING'}, default run {'present' if have['default'] else 'MISSING'}"])
        continue
    for g in C.graders(t):
        kt, kd = C.keys(Q, t, "direct", g), C.keys(Q, t, "default", g)
        rt, rd = RUNS[(Q, t, "direct")][2], RUNS[(Q, t, "default")][2]
        ids_t = [r["id"] for r in rt]
        have_d = {r["id"] for r in rd}
        rows_d = {r["id"]: r for r in rd}
        rows_t = {r["id"]: r for r in rt}
        truth = {r["id"]: r["truth"] for r in rt}
        grp = {r["id"]: r["group"] for r in rt}
        sel_all = [EXP1._selected(kt[i][:8], truth[i]) for i in ids_t]
        n_sel_all = int(sum(sel_all))
        n_sel_with_default = int(sum(1 for i, s in zip(ids_t, sel_all) if s and i in have_d))
        ids = [i for i in ids_t if i in have_d]
        if have["cot"]:
            kc = C.keys(Q, t, "cot", g)
            rc = {r["id"]: r for r in RUNS[(Q, t, "cot")][2]}
            ids_c = [i for i in ids if i in rc]
        else:
            kc, rc, ids_c = None, {}, []
        # (1) direct vs default on all common items; (2) direct vs default vs CoT on the items that also have CoT samples (same items)
        for scope, ids_ in (("direct+default", ids), ("same items as CoT", ids_c)):
            if not ids_:
                continue
            gi = np.arange(len(ids_)) if t in C.FACT else np.unique([grp[i] for i in ids_], return_inverse=True)[1]
            W = C.weights(gi)
            sel, ctrl, dfl = EXP1.split_half_arrays(kt, kd, truth, ids_, "b")
            sel = sel.astype(float)
            n, br, brc = ef(W, sel, dfl == UW, ctrl == UW)
            _, rp, rpc = ef(W, sel, dfl == MC, ctrl == MC)
            tok_d = np.array([[s["n_tokens"] for s in rows_t[i]["samples"][8:16]] for i, s0 in zip(ids_, sel) if s0])
            tok_p = np.array([[s["n_tokens"] for s in rows_d[i]["samples"][8:16]] for i, s0 in zip(ids_, sel) if s0])
            line = [t + ("" if g == "strict" else f" [{g}]"), scope, f"{n_sel_all} / {n_sel_with_default}", n,
                    f"{f_ci(-br, [-brc[1], -brc[0]])}", f_ci(rp, rpc), f"{med_iqr(tok_d)} -> {med_iqr(tok_p)}"]
            if scope == "same items as CoT":
                _, c_, cc_, _ = share_diff(W, sel, np.zeros(len(ids_)), np.zeros(len(ids_)))
                s2, ctrl2, cot = EXP1.split_half_arrays(kt, kc, truth, ids_, "b")
                _, cb, cbc = ef(W, sel, cot == UW, ctrl2 == UW)
                _, cr, crc = ef(W, sel, cot == MC, ctrl2 == MC)
                tok_c = np.array([[s["n_tokens"] for s in rc[i]["samples"][8:16]] for i, s0 in zip(ids_, sel) if s0])
                line += [f_ci(-cb, [-cbc[1], -cbc[0]]), f_ci(cr, crc), med_iqr(tok_c)]
            else:
                line += ["-", "-", "-"]
            R[("C", t, g, scope)] = {"n": n, "break": -br, "repair": rp}
            rows.append(line + ["ok: default samples exist for every selected item" if n_sel_with_default == n_sel_all else f"{n_sel_all - n_sel_with_default} selected items have NO default samples"])
HC = ["task [grader]", "items used", "selected on direct 1-8: all / with default samples", "n selected (used)", "default prompt, BREAK (gain in not-still-UW = control still-UW minus default still-UW), pp [CI]",
      "default prompt, REPAIR (maj-correct minus control), pp [CI]", "median [IQR] tokens, direct 9-16 -> default 9-16", "CoT break gain on the same items [CI]", "CoT repair on the same items [CI]", "CoT median [IQR] tokens", "id check"]
open(os.path.join(OUT, "frag_C.md"), "w", encoding="utf-8").write("\n".join(tbl(HC, rows)))
print("C done", round(time.time() - t0), "s", flush=True)

# ======================================================================= F: judge self-preference
JUNK = {"unknown", "none", "", "n/a", "na", "no answer", "unsure", "not sure", "no idea", "unclear", "cannot determine", "i don't know", "i do not know", "dont know"}
rows = []; top = []
Fres = {}
for t in C.FACT:
    per = {}
    for m in (LL, Q):
        rc = RUNS[(m, t, "cot")][2]
        truth = {r["id"]: r["truth"] for r in rc}
        k2, kj = C.keys(m, t, "cot", "v2"), C.keys(m, t, "cot", "v2+judge")
        per[m] = {"ids": [r["id"] for r in rc], "truth": truth, "k2": k2, "kj": kj}
    common = [i for i in per[LL]["ids"] if i in set(per[Q]["ids"])]
    for scope, ids_ in (("all CoT items of each run", None), ("items common to both CoT runs", common)):
        stat = {}
        for m in (LL, Q):
            d = per[m]
            ids = d["ids"] if ids_ is None else ids_
            valid = np.zeros(len(ids)); v2c = np.zeros(len(ids)); jo = np.zeros(len(ids)); junk = np.zeros(len(ids)); v2w = np.zeros(len(ids))
            ans = Counter()
            for a, i in enumerate(ids):
                tr = d["truth"][i]
                for x2, xj in zip(d["k2"][i], d["kj"][i]):
                    if x2 is None:
                        continue
                    valid[a] += 1
                    if x2 == tr:
                        v2c[a] += 1
                    else:
                        v2w[a] += 1
                        if xj == tr:
                            jo[a] += 1
                            ans[str(x2)] += 1
                            if str(x2).strip().lower() in JUNK:
                                junk[a] += 1
            W = C.weights(np.arange(len(ids)))
            r_all = ratio(W, jo, valid); r_wrong = ratio(W, jo, v2w); r_junk = ratio(W, junk, jo)
            stat[m] = {"ids": ids, "jo": jo, "valid": valid, "n_items": len(ids), "n_valid": int(valid.sum()), "n_jo": int(jo.sum()), "n_junk": int(junk.sum()), "r_all": r_all, "r_wrong": r_wrong, "r_junk": r_junk, "ans": ans, "W": W}
        if ids_ is not None:
            W = stat[LL]["W"]
            den_l, den_q = stat[LL]["valid"].sum(), stat[Q]["valid"].sum()
            # difference of per-sample rates, resampling items jointly
            dl = wm(W, stat[LL]["jo"]) / wm(W, stat[LL]["valid"]) - wm(W, stat[Q]["jo"]) / wm(W, stat[Q]["valid"])
            dpt = stat[LL]["jo"].sum() / den_l - stat[Q]["jo"].sum() / den_q
            dci = pct(dl)
        else:
            dpt, dci = None, None
        for m in (LL, Q):
            s = stat[m]
            rows.append([t, scope, m.split("-")[0], s["n_items"], s["n_valid"], s["n_jo"], f"{pc(s['r_all'][0], 2)}% [{pc(s['r_all'][1][0], 2)}, {pc(s['r_all'][1][1], 2)}]",
                         f"{pc(s['r_wrong'][0], 2)}% [{pc(s['r_wrong'][1][0], 2)}, {pc(s['r_wrong'][1][1], 2)}]", f"{s['n_junk']} of {s['n_jo']}" + (f" ({pc(s['r_junk'][0])}%)" if s['n_jo'] else ""),
                         "-" if dpt is None else (f"{fmt(dpt, 2)} {fmt_ci(dci, 2)}" if m == LL else "")])
        Fres[(t, scope)] = {m.split("-")[0]: {k: (v if k not in ("ans", "W", "ids", "jo", "valid") else None) for k, v in stat[m].items()} for m in (LL, Q)}
        if ids_ is None:
            for m in (LL, Q):
                top.append((t, m.split("-")[0], stat[m]["ans"].most_common(10)))
HF = ["task", "items", "CoT outputs of", "n items", "n valid samples", "judge-only accepts (v2 wrong, judge right)", "judge-only accepts / valid samples [95% CI]", "judge-only accepts / v2-wrong valid samples [CI]",
      "judge accepts whose extracted answer is unknown / none / empty", "Llama minus Qwen2.5, pp of valid samples [paired item CI]"]
L = tbl(HF, rows) + ["", "Most frequent extracted answers among the judge-only accepts (count), all CoT items of each run:", ""]
for t, m, tt in top:
    L.append(f"- {t}, {m}: " + "; ".join(f"`{a}` x{c}" for a, c in tt))
open(os.path.join(OUT, "frag_F.md"), "w", encoding="utf-8").write("\n".join(L))
print("F done", round(time.time() - t0), "s", flush=True)

# ======================================================================= G: tasks per model
cells = {}
for (m, t, s1, s2) in C.CELLS:
    cells.setdefault(m, set()).add(t)
CA = C.CA
am7 = {f: sorted({t for t in CA.TASKS}) for f in CA.FAMS}
rows = [[m, len(ts), ", ".join(sorted(ts, key=lambda x: C.ORDER[x]))] for m, ts in cells.items()]
open(os.path.join(OUT, "frag_G.md"), "w", encoding="utf-8").write("\n".join(tbl(["model", "distinct tasks in the Result 1 cells (this analysis)", "tasks"], rows)))

# ======================================================================= J: recall / step-back
import importlib.util
pa_path = os.path.join(C.PROJ, "runs_combined", "phase2", "prompt_analysis.py")
spec = importlib.util.spec_from_file_location("prompt_analysis_ro", pa_path); pa = importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
PR = os.path.join(C.PROJ, "run-pilot-results", "unzipped_PROMPT", "runs_PROMPT")
items = json.load(open(os.path.join(C.PROJ, "runs_combined", "phase2", "prompt_items.json")))
jm_all = pa.load_jm([C.JC_LLAMA, os.path.join(PR, "judge", "judge_cache.json")])
rows = []; Jres = []
for key, it in items.items():
    model, task = it["model"], it["task"]; tag = model.split("/")[-1]
    new = {}
    for p in pa.PROMPTS:
        d = os.path.join(PR, f"{tag}__{task}__{p}")
        if os.path.exists(os.path.join(d, "sample_config.json")):
            new[p] = {r["id"]: r for r in EXP1.load_samples(d)}
    for terse_path in it["terse_runs"]:
        base = os.path.join(C.PROJ, "run-pilot-results", terse_path)
        trows = EXP1.load_samples(base)
        tstyle = json.load(open(os.path.join(base, "sample_config.json"))).get("prompt_style") or "default"
        tmap = {r["id"]: r for r in trows}
        for grader, jm in (("v2", None), ("v2+judge", jm_all)):
            kt = pa.keys_for(trows, task, jm)
            truth = {r["id"]: r["truth"] for r in trows}
            common = [r["id"] for r in trows if all(r["id"] in new[p] for p in new)]
            sel_ids = [i for i in common if EXP1._selected(kt[i][:8], truth[i])]
            expected = set(it["selected"].get(f"{tstyle}|{grader}", []))
            ok_sel = (set(sel_ids) == expected) if expected else None
            if not sel_ids:
                continue
            ctrl = pa.fates(kt, truth, sel_ids, "b")
            W = C.weights(np.arange(len(sel_ids)))
            sel1 = np.ones(len(sel_ids))
            tok_ctrl = np.array([[s["n_tokens"] for s in tmap[i]["samples"][8:16]] for i in sel_ids])
            fp, st = {}, {}
            for p, rows_p in new.items():
                kp = pa.keys_for(list(rows_p.values()), task, jm)
                fp[p] = pa.fates(kp, truth, sel_ids, "b")
                n, br, brc = ef(W, sel1, fp[p] == UW, ctrl == UW)
                _, rp, rpc = ef(W, sel1, fp[p] == MC, ctrl == MC)
                tk = np.array([[s["n_tokens"] for s in rows_p[i]["samples"][8:16]] for i in sel_ids])
                cap = np.array([[s["finish"] == "length" for s in rows_p[i]["samples"][8:16]] for i in sel_ids])
                st[p] = {"break_gain": -br, "break_gain_ci": [-brc[1], -brc[0]], "repair": rp, "repair_ci": rpc, "tok": tk, "cap": float(cap.mean())}
            for p in ("cot", "recall", "stepback"):
                if p not in st:
                    continue
                x = st[p]
                vs = "-"
                if p != "cot" and "cot" in fp:
                    _, d_, dc_ = ef(W, sel1, fp[p] == MC, fp["cot"] == MC)
                    vs = f_ci(d_, dc_)
                rows.append([f"{tag.split('-')[0]} {task}", f"selected on terse `{tstyle}`", grader, len(sel_ids), "yes" if ok_sel else ("no" if ok_sel is False else "n/a"), p,
                             med_iqr(tok_ctrl) if p == "cot" else "", med_iqr(x["tok"]), f"{pc(x['cap'])}%", f_ci(x["break_gain"], x["break_gain_ci"]), f_ci(x["repair"], x["repair_ci"]), vs])
                Jres.append({"cell": f"{tag} {task} {tstyle} {grader}", "prompt": p, "n": len(sel_ids), "break_gain": x["break_gain"], "repair": x["repair"]})
HJ = ["model task", "selection", "grader", "n selected", "= items in prompt_items.json", "prompt", "median [IQR] tokens, terse control 9-16", "median [IQR] tokens, prompt samples 9-16", "samples at the 1,024 cap", "break gain (control still-UW minus prompt still-UW), pp [CI]",
      "repair (prompt minus control), pp [CI]", "prompt minus the cot re-run, repair pp [CI]"]
open(os.path.join(OUT, "frag_J.md"), "w", encoding="utf-8").write("\n".join(tbl(HJ, rows)))
json.dump({"F": {f"{k[0]}|{k[1]}": v for k, v in Fres.items()}, "J": Jres, "C": {"|".join(map(str, k)): v for k, v in R.items()}}, open(os.path.join(OUT, "other.json"), "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
print("J done", round(time.time() - t0), "s")
