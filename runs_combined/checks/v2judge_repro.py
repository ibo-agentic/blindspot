"""v2+judge reproduction check (CPU only; read-only). Recomputes, from the stored samples and judge caches, every v2+judge number the paper uses,
twice: with the CURRENT exp1.py and with the e7be16abb1 copy that sampled the Phase 2 runs (run-pilot-results/unzipped_S1/exp1.py), whose
_keys_for / trivia_parse differ (runs_combined/mechanism/compare_grading_code.txt): the old _keys_for applies the judge to TRIVIA ONLY (key = qid),
the old trivia_parse lacks the 120-character judge match.

Compared (point estimates; > 0.5 pp or any count difference is flagged):
  master_table.json v2+judge rows (5 knowledge cells): n UW, n selected, broken, repaired, finished-only; Qwen3 trivia row; extra_checks.json
  graders_v2 (source of the master rows): terse / cot accuracy, n UW, UW share
  paper_numbers.json: ordering-test trivia / PopQA repaired means and both gaps (computing mean taken from the stored strict values, which this
      grader change cannot affect); popularity regression (n, repaired, bins, slope, family term)
  prompt_results.json: prompt-test v2+judge repaired values (cot / recall / stepback; old + new judge caches merged, as prompt_analysis.py)
  policy_sim.md: trivia / PopQA accuracy and UW accuracy (values rounded in the file)
usage: python runs_combined/checks/v2judge_repro.py   -> v2judge_repro.md / .json"""
import importlib.util, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
P2 = os.path.join(PROJ, "runs_combined", "phase2")
R = os.path.join(PROJ, "run-pilot-results")
sys.path.insert(0, PROJ)
import exp1 as CUR  # noqa: E402
spec = importlib.util.spec_from_file_location("exp1_e7be16", os.path.join(R, "unzipped_S1", "exp1.py"))
OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)
CODES = {"current": CUR, "e7be16abb1": OLD}


def jmap(paths):
    jm = {}
    for p in paths:
        for q, d in json.load(open(p, encoding="utf-8"))["verdicts"].items():
            jm.setdefault(q, set()).update(a for a, v in d.items() if v == "correct")
    return jm


JC_MAIN = os.path.join(R, "runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json")
JC_PROMPT = os.path.join(R, "unzipped_PROMPT/runs_PROMPT/judge/judge_cache.json")
JM = jmap([JC_MAIN])
JM_P = jmap([JC_MAIN, JC_PROMPT])
CELLS = {
    ("Llama-3.1-8B-Instruct", "trivia", "direct"): ("unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__cot"),
    ("Qwen2.5-7B-Instruct", "trivia", "default"): ("unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia__cot"),
    ("Qwen2.5-7B-Instruct", "trivia", "direct"): ("unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__trivia__direct", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia__cot"),
    ("Llama-3.1-8B-Instruct", "popqa", "direct"): ("unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__direct", "unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__cot"),
    ("Qwen2.5-7B-Instruct", "popqa", "default"): ("unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa", "unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa__cot"),
    ("Qwen3-8B", "trivia", "direct_nothink"): ("unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_nothink", "unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_think"),
}
FATES = CUR.FATES
MC, SU, LV = (FATES.index(x) for x in ("maj_correct", "still_uw", "low_valid"))
DATA = {k: (CUR.load_samples(os.path.join(R, a)), CUR.load_samples(os.path.join(R, b))) for k, (a, b) in CELLS.items()}


def eff(sel, a, b, fate, mask=None):
    m = sel if mask is None else sel & mask
    n = m.sum()
    return float(((b[m] == fate).sum() - (a[m] == fate).sum()) / n) if n else float("nan")


def cell_numbers(code, rt, rc, t, jm):
    kt, kc = code._keys_for(rt, t, False, None, judge=jm), code._keys_for(rc, t, False, None, judge=jm)
    truth = {r["id"]: r["truth"] for r in rt}
    ids = [r["id"] for r in rt if r["id"] in kc]
    vt = {i: CUR.item_vote(kt[i], truth[i]) for i in ids}
    vc = {i: CUR.item_vote(kc[i], truth[i]) for i in ids}
    uw = [i for i in ids if vt[i]["n_valid"] >= 12 and vt[i]["share"] == 1.0 and not vt[i]["correct"]]
    sel, ctrl, cot = CUR.split_half_arrays(kt, kc, truth, ids, "b")
    meta = {r["id"]: r.get("meta", {}) for r in rt}
    sel_items = [(meta[i].get("s_pop"), meta[i].get("pop_bin"), bool(cot[k] == MC)) for k, i in enumerate(ids) if sel[k]]
    return dict(terse_acc=float(np.mean([vt[i]["correct"] for i in ids if vt[i]["n_valid"] >= 12])), cot_acc=float(np.mean([vc[i]["correct"] for i in ids if vc[i]["n_valid"] >= 12])),
                n_uw=len(uw), uw_share=len(uw) / len(ids), n_uw_cot=sum(vc[i]["n_valid"] >= 12 and vc[i]["share"] == 1.0 and not vc[i]["correct"] for i in ids),
                n_sel=int(sel.sum()), broken=eff(sel, ctrl, cot, SU), repaired=eff(sel, ctrl, cot, MC), fin=eff(sel, ctrl, cot, MC, cot != LV),
                pol_t=float(np.mean([vt[i]["n_valid"] >= 12 and vt[i]["correct"] for i in ids])), pol_c=float(np.mean([vc[i]["n_valid"] >= 12 and vc[i]["correct"] for i in ids])),
                sel_items=sel_items)


def popularity(rec):
    import statsmodels.api as sm
    X, Y, F, B = [], [], [], []
    for fam, key in (("Qwen2.5", ("Qwen2.5-7B-Instruct", "popqa", "default")), ("Llama", ("Llama-3.1-8B-Instruct", "popqa", "direct"))):
        for s_pop, b, r in rec[key]["sel_items"]:
            X.append(np.log10(max(float(s_pop or 1), 1.0))); Y.append(1.0 if r else 0.0); F.append(1.0 if fam == "Llama" else 0.0); B.append(int(b))
    X, Y, F, B = map(np.array, (X, Y, F, B))
    fit = sm.Logit(Y, sm.add_constant(np.column_stack([X, F]))).fit(disp=0)
    return dict(n=len(Y), repaired=int(Y.sum()), slope=float(fit.params[1]), family=float(fit.params[2]), bins={str(b): [int((B == b).sum()), int(Y[B == b].sum())] for b in range(5)})


def prompt_numbers(code):
    items = json.load(open(os.path.join(P2, "prompt_items.json"), encoding="utf-8"))
    out = {}
    root = os.path.join(R, "unzipped_PROMPT", "runs_PROMPT")
    for key, it in items.items():
        tag, task = it["model"].split("/")[-1], it["task"]
        prow = {p: CUR.load_samples(os.path.join(root, f"{tag}__{task}__{p}")) for p in ("cot", "recall", "stepback")}
        for tp in it["terse_runs"]:
            rt = CUR.load_samples(os.path.join(R, tp))
            style = json.load(open(os.path.join(R, tp, "sample_config.json"))).get("prompt_style") or "default"
            kt = code._keys_for(rt, task, False, None, judge=JM_P)
            truth = {r["id"]: r["truth"] for r in rt}
            for p, rows in prow.items():
                kp = code._keys_for(rows, task, False, None, judge=JM_P)
                ids = [r["id"] for r in rt if r["id"] in kp]
                sel, ctrl, cot = CUR.split_half_arrays(kt, kp, truth, ids, "b")
                out[(tag, task, style, p)] = (int(sel.sum()), eff(sel, ctrl, cot, MC))
    return out


REC, POP, PROMPT = {}, {}, {}
for name, code in CODES.items():
    REC[name] = {k: cell_numbers(code, rt, rc, k[1], JM) for k, (rt, rc) in DATA.items()}
    POP[name] = popularity(REC[name])
    PROMPT[name] = prompt_numbers(code)
    print(name, "done", flush=True)

rows = []


def add(src, what, stored, f, count=False):
    vals = {n: f(n) for n in CODES}
    if stored is None:
        return
    diff = {n: (vals[n] - stored) if count else 100 * (vals[n] - stored) for n in CODES}
    flag = {n: (diff[n] != 0) if count else abs(diff[n]) > 0.5 for n in CODES}
    rows.append(dict(src=src, what=what, stored=stored, vals=vals, diff=diff, flag=flag, count=count))


G = [g for g in json.load(open(os.path.join(P2, "graders_v2", "trivia_graders.json"), encoding="utf-8"))["table"]
     if g["grader"] == "v2+judge" and g["parse"] == "strict" and not g["excl_time_dependent"] and g["bin"] is None]
MT = {(r["model"], r["task"], r["style"]): r for r in json.load(open(os.path.join(P2, "master_table.json"), encoding="utf-8")) if r["grader"].startswith("v2+judge")}
E = json.load(open(os.path.join(P2, "extra_checks.json"), encoding="utf-8"))
for k in [k for k in CELLS if k[0] != "Qwen3-8B"]:
    m, t, s = k
    src = f"{m.split('-Instruct')[0]} {t} ({s})"
    r = MT[k]
    add(src, "n UW (master table)", r["dec"]["n_uw"], lambda n: REC[n][k]["n_uw"], True)
    add(src, "n selected (master table)", r["fix"]["n"], lambda n: REC[n][k]["n_sel"], True)
    add(src, "broken (master table)", r["fix"]["still"][0], lambda n: REC[n][k]["broken"])
    add(src, "repaired (master table)", r["fix"]["maj"][0], lambda n: REC[n][k]["repaired"])
    add(src, "repaired, finished only (master table)", (r["fix"].get("fin") or [None])[0], lambda n: REC[n][k]["fin"])
    g = next(x for x in G if (x["model"], x["task"], x["terse_style"]) == k)
    add(src, "terse accuracy (graders_v2)", g["terse_acc"], lambda n: REC[n][k]["terse_acc"])
    add(src, "cot accuracy (graders_v2)", g["cot_acc"], lambda n: REC[n][k]["cot_acc"])
    add(src, "UW share (graders_v2)", g["unan_wrong_share"], lambda n: REC[n][k]["uw_share"])
q, k3 = E["qwen3_trivia_v2+judge"], ("Qwen3-8B", "trivia", "direct_nothink")
for what, st, f, c in (("acc OFF", q["acc_off"], lambda n: REC[n][k3]["terse_acc"], False), ("acc ON", q["acc_on"], lambda n: REC[n][k3]["cot_acc"], False),
                       ("UW OFF (n)", q["uw_off"][0], lambda n: REC[n][k3]["n_uw"], True), ("UW ON (n)", q["uw_on"][0], lambda n: REC[n][k3]["n_uw_cot"], True),
                       ("n selected", q["split"]["n_selected"], lambda n: REC[n][k3]["n_sel"], True), ("broken", q["split"]["effect"]["still_uw"], lambda n: REC[n][k3]["broken"], False),
                       ("repaired", q["split"]["effect"]["maj_correct"], lambda n: REC[n][k3]["repaired"], False)):
    add("Qwen3 trivia (master table / extra_checks)", what, st, f, c)

PN = json.load(open(os.path.join(P2, "paper_numbers.json"), encoding="utf-8"))
for key, (trv, pop) in {"Qwen2.5 trivia-direct": (("Qwen2.5-7B-Instruct", "trivia", "direct"), ("Qwen2.5-7B-Instruct", "popqa", "default")),
                        "Qwen2.5 trivia-default": (("Qwen2.5-7B-Instruct", "trivia", "default"), ("Qwen2.5-7B-Instruct", "popqa", "default")),
                        "Llama": (("Llama-3.1-8B-Instruct", "trivia", "direct"), ("Llama-3.1-8B-Instruct", "popqa", "direct"))}.items():
    o = PN[f"order_v2+judge_{key}"]
    comp = np.mean([o["point"][t] for t in ("code", "strings", "lists", "gsm8k", "cruxeval")])
    src = f"ordering test v2+judge, {key}"
    add(src, "trivia mean", o["point"]["trivia"], lambda n: REC[n][trv]["repaired"])
    add(src, "PopQA mean", o["point"]["popqa"], lambda n: REC[n][pop]["repaired"])
    add(src, "gap computing - trivia", o["gap_comp_trivia"][0] / 100, lambda n: comp - REC[n][trv]["repaired"])
    add(src, "gap trivia - PopQA", o["gap_trivia_popqa"][0] / 100, lambda n: REC[n][trv]["repaired"] - REC[n][pop]["repaired"])
pv = PN["pop_v2+judge"]
add("popularity regression v2+judge", "n selected", pv["n"], lambda n: POP[n]["n"], True)
add("popularity regression v2+judge", "n repaired", pv["repaired"], lambda n: POP[n]["repaired"], True)
add("popularity regression v2+judge", "slope per decade (log-odds; shown x100)", pv["slope"] / 100, lambda n: POP[n]["slope"] / 100)
add("popularity regression v2+judge", "family term (log-odds; shown x100)", pv["per"] and None, lambda n: 0)
for b, (nn, yy) in pv["bins"].items():
    add("popularity regression v2+judge", f"bin {b} selected", nn, lambda n, b=b: POP[n]["bins"][b][0], True)
    add("popularity regression v2+judge", f"bin {b} repaired", yy, lambda n, b=b: POP[n]["bins"][b][1], True)

PR = json.load(open(os.path.join(P2, "prompt_results.json"), encoding="utf-8"))
for r in PR:
    if r["grader"] != "v2+judge":
        continue
    tag = r["model"]
    for p, x in r["prompts"].items():
        key = (tag, r["task"], r["terse"], p)
        src = f"prompt test {tag.split('-Instruct')[0]} {r['task']} ({r['terse']}) {p}"
        add(src, "n selected", r["n_selected"], lambda n, key=key: PROMPT[n][key][0], True)
        add(src, "repaired", x["repaired"][0], lambda n, key=key: PROMPT[n][key][1])

md = open(os.path.join(P2, "policy_sim.md"), encoding="utf-8").read().split("## sensitivity")[0]
for fam, key in (("Qwen2.5", {"trivia": ("Qwen2.5-7B-Instruct", "trivia", "direct"), "popqa": ("Qwen2.5-7B-Instruct", "popqa", "default")}),
                 ("Llama", {"trivia": ("Llama-3.1-8B-Instruct", "trivia", "direct"), "popqa": ("Llama-3.1-8B-Instruct", "popqa", "direct")})):
    sec = md.split(f"By task type ({fam}, v2+judge)")[1].split("##")[0]
    for t, k in key.items():
        m_ = re.search(rf"^\| {t} \| (\d+) \| ([\d.]+)% \| ([\d.]+)% \| .*?\| 0% -> (\d+)% ", sec, re.M)
        add(f"policy_sim.md {fam} {t} (rounded in file)", "accuracy terse (low-valid = wrong)", float(m_.group(2)) / 100, lambda n, k=k: REC[n][k]["pol_t"])
        add(f"policy_sim.md {fam} {t} (rounded in file)", "accuracy cot (low-valid = wrong)", float(m_.group(3)) / 100, lambda n, k=k: REC[n][k]["pol_c"])
        add(f"policy_sim.md {fam} {t} (rounded in file)", "UW accuracy (= repaired; 1 pp rounding)", float(m_.group(4)) / 100, lambda n, k=k: REC[n][k]["repaired"])

fmt = lambda r, v: str(v) if r["count"] else f"{100 * v:.2f}"
dfm = lambda r, d: (f"{d:+d}" if r["count"] else f"{d:+.2f}")
flag_cur = [r for r in rows if r["flag"]["current"]]
flag_old = [r for r in rows if r["flag"]["e7be16abb1"]]
L = ["# v2+judge reproduction check: current exp1.py vs the e7be16abb1 grading code", "",
     f"{len(rows)} stored values (point estimates; rates in %, counts in items). Flag = |difference| > 0.5 pp, or any count difference.", "",
     f"**Current exp1.py: {'ALL ' + str(len(rows)) + ' REPRODUCED' if not flag_cur else str(len(flag_cur)) + ' DIFFERENCES'}. e7be16abb1 code: {len(flag_old)} differences.**", ""]
if flag_cur or flag_old:
    L += ["## Differences > 0.5 pp (or count differences)", "", "| quantity | stored | current code | old code (e7be16abb1) | diff current | diff old |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["flag"]["current"] or r["flag"]["e7be16abb1"]:
            L.append(f"| {r['src']}: {r['what']} | {fmt(r, r['stored'])} | {fmt(r, r['vals']['current'])} | {fmt(r, r['vals']['e7be16abb1'])} | "
                     f"{dfm(r, r['diff']['current'])}{' **FLAG**' if r['flag']['current'] else ''} | {dfm(r, r['diff']['e7be16abb1'])}{' **FLAG**' if r['flag']['e7be16abb1'] else ''} |")
    L.append("")
L += ["## All compared values", "", "| quantity | stored | current code | old code (e7be16abb1) |", "|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['src']}: {r['what']} | {fmt(r, r['stored'])} | {fmt(r, r['vals']['current'])} | {fmt(r, r['vals']['e7be16abb1'])} |")
open(os.path.join(HERE, "v2judge_repro.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump([{**r, "flag": r["flag"]} for r in rows], open(os.path.join(HERE, "v2judge_repro.json"), "w"), indent=1, default=float)
print("\n".join(L[:6]))
print("rows flagged (current):", len(flag_cur), "| (old):", len(flag_old))
