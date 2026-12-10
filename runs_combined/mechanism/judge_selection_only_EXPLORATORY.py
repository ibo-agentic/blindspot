"""EXPLORATORY bound: selection graded v2+judge, control (t9-t16) and CoT (c9-c16) graded v2 only. Writes ONLY argv[1] (md) and argv[2] (json)."""
import json, os, sys
import numpy as np
sys.dont_write_bytecode = True
PROJ = r"C:\projects\blindspot"
OUT_MD, OUT_JSON = sys.argv[1], sys.argv[2]
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "runs_combined", "mechanism"))
import exp1  # noqa
import mixed_analysis as MA  # noqa  (read-only: load_run, judge_map)

P2 = os.path.join(PROJ, "runs_combined", "phase2")
roots = [os.path.join(PROJ, r) for r in open(os.path.join(P2, "roots.txt")).read().split()]
loaded = exp1._discover_runs(roots)
runs = {}
for root, d, cfg, rows in loaded:                       # first-root-wins, as exp1.cmd_regress (exp1.py:2899-2902)
    key = (cfg["model"].split("/")[-1], cfg["task"], cfg.get("prompt_style") or "default")
    if key not in runs and cfg.get("k", 16) >= 16:
        runs[key] = (cfg, rows)

items = {it["qid"]: it for it in exp1._DATASET_LOADERS["trivia"]()}
pitems = {}
for it in exp1._DATASET_LOADERS["popqa"]():
    if it["possible_answers"]:
        pitems[f"popqa:{it['id']}"] = {"value": it["possible_answers"][0], "aliases": it["possible_answers"], "norm_aliases": ()}
maps = {"trivia": exp1._trivia_info_map("v2", items), "popqa": exp1._trivia_info_map("v2", pitems)}
jmap = MA.judge_map([os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")])
F = exp1.FATES


def stats(kt_sel, kt_out, kc_out, truth, ids, n_boot):
    kt = {i: list(kt_sel[i][:8]) + list(kt_out[i][8:16]) for i in ids}      # t1-t8 from the selection grader, t9-t16 from the outcome grader
    sel, ctrl, cot = exp1.split_half_arrays(kt, kc_out, truth, ids, "b")
    R = exp1.regress_stats(sel, ctrl, cot, np.arange(len(ids)), n_boot=n_boot, seed=0)
    pc = lambda x: 100 * x
    return {"n_sel": R["n_selected"],
            "broken": pc(R["effect"]["still_uw"]), "broken_ci": [pc(x) for x in R["effect_ci"]["still_uw"]],
            "repaired": pc(R["effect"]["maj_correct"]), "repaired_ci": [pc(x) for x in R["effect_ci"]["maj_correct"]]}


res = []
torder = {"trivia": 0, "popqa": 1}
pairs = [("default", "cot"), ("direct", "cot"), ("direct_nothink", "direct_think")]
for (m, t) in sorted({(k[0], k[1]) for k in runs if k[1] in torder}, key=lambda k: (torder[k[1]], k[0])):
    for s1, s2 in pairs:
        if (m, t, s1) not in runs or (m, t, s2) not in runs:
            continue
        (cfg_t, rows_t), (cfg_c, rows_c) = runs[(m, t, s1)], runs[(m, t, s2)]
        if m.startswith("Qwen3"):                        # as the master table / invalid-breaks script: each run's own stored-alias map
            amt, amc, rule = exp1._maybe_alias_map([("", "", cfg_t, rows_t)]), exp1._maybe_alias_map([("", "", cfg_c, rows_c)]), None
        else:
            amt = amc = maps[t]; rule = "v2"
        kj_t = exp1._keys_for(rows_t, t, False, amt, rule, judge=jmap)
        kj_c = exp1._keys_for(rows_c, t, False, amc, rule, judge=jmap)
        k2_t = exp1._keys_for(rows_t, t, False, amt, rule)
        k2_c = exp1._keys_for(rows_c, t, False, amc, rule)
        truth = {r["id"]: r["truth"] for r in rows_t}
        ids = [i for i in truth if i in kj_c]
        name = f"{m} {t} ({s1} -> {s2})"
        row = {"cell": name, "family": "Result 1", "boot": "item, 500 draws, seed 0 (exp1.py:4417-4422)",
               "frozen_v2judge": stats(kj_t, kj_t, kj_c, truth, ids, 500),
               "judge_sel_only": stats(kj_t, k2_t, k2_c, truth, ids, 500),
               "plain_v2": stats(k2_t, k2_t, k2_c, truth, ids, 500)}
        res.append(row)
        print(name, {k: (row[k]["n_sel"], round(row[k]["broken"], 1), round(row[k]["repaired"], 1)) for k in ("frozen_v2judge", "judge_sel_only", "plain_v2")}, flush=True)

# 2Wiki (amendment 5): runs_MIXED, judge cache runs_MIXED/judge/judge_cache.json, item bootstrap 2000 draws seed 0 (mixed_analysis.py:39, 152-154)
MROOT = os.path.join(PROJ, "run-pilot-results", "unzipped_MIXED", "runs_MIXED")
mjm = MA.judge_map([os.path.join(MROOT, "judge", "judge_cache.json")])
for tag in MA.MODELS:
    ct, rt = MA.load_run(os.path.join(MROOT, f"{tag}__mixed__direct"))
    cc, rc = MA.load_run(os.path.join(MROOT, f"{tag}__mixed__cot"))
    kj_t, kj_c = exp1._keys_for(rt, "mixed", False, None, judge=mjm), exp1._keys_for(rc, "mixed", False, None, judge=mjm)
    k2_t, k2_c = exp1._keys_for(rt, "mixed", False, None), exp1._keys_for(rc, "mixed", False, None)
    truth = {r["id"]: r["truth"] for r in rt}
    ids = [r["id"] for r in rt if r["id"] in kj_c]
    name = f"{tag} 2Wiki (direct -> cot)"
    row = {"cell": name, "family": "2Wiki (A5)", "boot": "item, 2000 draws, seed 0 (mixed_analysis.py:39)",
           "frozen_v2judge": stats(kj_t, kj_t, kj_c, truth, ids, 2000),
           "judge_sel_only": stats(kj_t, k2_t, k2_c, truth, ids, 2000),
           "plain_v2": stats(k2_t, k2_t, k2_c, truth, ids, 2000)}
    res.append(row)
    print(name, {k: (row[k]["n_sel"], round(row[k]["broken"], 1), round(row[k]["repaired"], 1)) for k in ("frozen_v2judge", "judge_sel_only", "plain_v2")}, flush=True)

json.dump(res, open(OUT_JSON, "w"), indent=1)
g = lambda s, k: f"{s[k]:+.1f} [{s[k + '_ci'][0]:+.1f}, {s[k + '_ci'][1]:+.1f}]"
L = ["# EXPLORATORY: judge at selection only (a bound on how much of the v2+judge effect comes from the judge's CoT / control accepts)", "",
     "Nothing here changes a frozen file, label or result. Zero GPU. Recomputed from the stored replies.", "",
     "**Variants** (all: select on terse t1-t8 unanimous-wrong; control = terse t9-t16; CoT = c9-c16; fates `exp1._fate`, exp1.py:2822-2832; `split_half_arrays`, exp1.py:2841-2848):",
     "* **frozen v2+judge**: selection, control and CoT all graded v2 + judge-accepted answers (as printed in the frozen tables).",
     "* **judge at selection only**: selection (t1-t8) graded v2+judge; control (t9-t16) and CoT (c9-c16) graded **v2 only**. "
     "The selected items are exactly those of the frozen v2+judge row; only their outcomes lose the judge's accepts, on both arms.",
     "* **plain v2**: everything graded v2 (no judge).", "",
     "**Break** = still-UW share under CoT minus under control (negative = consensus broke). **Repair** = majority-correct share under CoT minus under control. Both in pp of selected items.",
     "", "**Runs and graders:** TriviaQA / PopQA = the Result 1 cells of `runs_combined/phase2/master_table.md` (first-root-wins over `runs_combined/phase2/roots.txt`), "
     "judge = Llama-3.1-8B cache `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`; Qwen3 cells use each run's stored v2 aliases as the master table does. "
     "2Wiki = `run-pilot-results/unzipped_MIXED/runs_MIXED` (amendment 5), judge cache `runs_MIXED/judge/judge_cache.json`; its CoT run covers only the staged items "
     "(v2-strict unanimous-wrong on t1-t8 plus controls), which contain every v2+judge-selected item.", "",
     "**95% CIs:** percentile item bootstrap, selection re-applied in each draw (`exp1.regress_stats`, exp1.py:2852-2875). TriviaQA / PopQA: item, 500 draws, seed 0, as the frozen "
     "graders path (`_split_half_block`, exp1.py:4417-4422). 2Wiki: item, 2000 draws, seed 0, the amendment-5 unit and draws (`mixed_analysis.py:39`); the frozen 2Wiki report gives repaired "
     "per hypothesis, so these per-model break / repair CIs are new (EXPLORATORY).", "",
     "| cell | n sel (v2+judge / v2) | break: frozen v2+judge | break: judge at selection only | break: plain v2 | repair: frozen v2+judge | repair: judge at selection only | repair: plain v2 |",
     "|---|---|---|---|---|---|---|---|"]
for r in res:
    a, b, c = r["frozen_v2judge"], r["judge_sel_only"], r["plain_v2"]
    assert a["n_sel"] == b["n_sel"]
    L.append(f"| {r['cell']} | {a['n_sel']} / {c['n_sel']} | {g(a, 'broken')} | {g(b, 'broken')} | {g(c, 'broken')} | {g(a, 'repaired')} | {g(b, 'repaired')} | {g(c, 'repaired')} |")
L += ["", "**Reading:** frozen minus 'judge at selection only' = the part of the frozen v2+judge row that comes from the judge accepting control / CoT answers of the selected items; "
      "'judge at selection only' minus plain v2 = the part that comes from WHICH items are selected (plus their different n). The 'judge at selection only' row is what the v2+judge row would be "
      "if every judge-only accept on the outcome samples (t9-t16 and c9-c16 of selected items) were a false accept; it is not a CI bound."]
open(OUT_MD, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("wrote", OUT_MD)
