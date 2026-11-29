"""Analysis of the prompt test (runs_PROMPT from exp1_PROMPT.ipynb). Written BEFORE the run; the decision rule is in prompt_test.md.
For each model x task x terse prompt (the selection) x new prompt (cot re-run, recall, stepback), under v2 and v2+judge:
  broken   = split-half effect on 'still unanimous-wrong'  (prompt samples 9-16 minus the stored terse samples 9-16, on the items selected on terse samples 1-8)
  repaired = split-half effect on 'majority correct'; also on finished replies only (items whose prompt fate is not low-valid)
  paired differences recall - cot and stepback - cot on the same selected items (the control cancels): difference of 'majority correct' rates, item bootstrap
  overall accuracy on the 200 random control items (16-sample vote; < 12 valid samples counts as wrong), per prompt, plus the stored terse run
The v2+judge labels use the old judge cache plus the new one (runs_PROMPT/judge/judge_cache.json).
usage: python prompt_analysis.py --prompt_root <runs_PROMPT> --judge_cache <old llama cache> [--judge_cache_new <runs_PROMPT/judge/judge_cache.json>] [--boot 2000] [--out_md prompt_results.md]"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1
from exp1 import FATES
MC, SU, LV = FATES.index("maj_correct"), FATES.index("still_uw"), FATES.index("low_valid")
PROMPTS = ("cot", "recall", "stepback")


def load_jm(paths):
    jm = {}
    for p in paths:
        if p and os.path.exists(p):
            for q, d in json.load(open(p))["verdicts"].items():
                jm.setdefault(q, set()).update(a for a, v in d.items() if v == "correct")
    return jm


def keys_for(rows, task, jm):
    am = exp1._maybe_alias_map([("", "", {"task": task}, rows)])
    return exp1._keys_for(rows, task, False, am, judge=jm)


def fates(keys, truth, ids, which):
    return np.array([FATES.index(exp1._fate(keys[i][8:16] if which == "b" else keys[i][:8], truth[i])) for i in ids])


def boot_mean_diff(a, b, rng, n):
    """mean(a) - mean(b), paired by item, item bootstrap."""
    d = a - b
    idx = rng.integers(0, len(d), (n, len(d)))
    return float(d.mean()), np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist()


def analyse(prompt_root, items, judge_paths, boot=2000, seed=0):
    jm_all = load_jm(judge_paths)
    out = []
    rng = np.random.default_rng(seed)
    for key, it in items.items():
        model, task = it["model"], it["task"]
        tag = model.split("/")[-1]
        new = {}
        for p in PROMPTS:
            d = os.path.join(prompt_root, f"{tag}__{task}__{p}")
            if os.path.exists(os.path.join(d, "sample_config.json")):
                new[p] = {r["id"]: r for r in exp1.load_samples(d)}
        if not new:
            continue
        for terse_path in it["terse_runs"]:
            trows = exp1.load_samples(os.path.join(PROJ, "run-pilot-results", terse_path))
            tstyle = json.load(open(os.path.join(PROJ, "run-pilot-results", terse_path, "sample_config.json"))).get("prompt_style") or "default"
            for grader, jm in (("v2", None), ("v2+judge", jm_all)):
                kt = keys_for(trows, task, jm)
                truth = {r["id"]: r["truth"] for r in trows}
                common = [r["id"] for r in trows if all(r["id"] in new[p] for p in new)]
                sel_ids = [i for i in common if exp1._selected(kt[i][:8], truth[i])]
                expected = set(it["selected"].get(f"{tstyle}|{grader}", []))
                assert set(sel_ids) == expected or not expected, f"{key} {tstyle} {grader}: selection differs from prompt_items.json ({len(sel_ids)} vs {len(expected)})"
                ctrl = fates(kt, truth, sel_ids, "b")
                gi = np.arange(len(sel_ids))
                res = {"model": tag, "task": task, "terse": tstyle, "grader": grader, "n_selected": len(sel_ids), "prompts": {}}
                maj = {}
                for p, rows_p in new.items():
                    kp = keys_for(list(rows_p.values()), task, jm)
                    fp = fates(kp, truth, sel_ids, "b")
                    st = exp1.regress_stats(np.ones(len(sel_ids), bool), ctrl, fp, gi, n_boot=boot) if sel_ids else None
                    fin = fp != LV
                    if fin.sum():
                        dd = (fp[fin] == MC).astype(float) - (ctrl[fin] == MC).astype(float)
                        idx = rng.integers(0, len(dd), (boot, len(dd)))
                        fo = [float(dd.mean()), *np.percentile(dd[idx].mean(1), [2.5, 97.5]).tolist()]
                    else:
                        fo = [float("nan")] * 3
                    maj[p] = (fp == MC).astype(float)
                    # overall accuracy on the random control items
                    ctl = [i for i in it["control"] if i in rows_p]
                    acc = float(np.mean([1.0 if (lambda v: v["n_valid"] >= 12 and v["correct"])(exp1.item_vote(kp[i], truth[i])) else 0.0 for i in ctl])) if ctl else float("nan")
                    res["prompts"][p] = {"broken": [st["effect"]["still_uw"], *st["effect_ci"]["still_uw"]] if st else None,
                                         "repaired": [st["effect"]["maj_correct"], *st["effect_ci"]["maj_correct"]] if st else None,
                                         "repaired_finished": fo, "n_finished": int(fin.sum()), "low_valid": float((fp == LV).mean()) if len(fp) else float("nan"),
                                         "control_acc": acc, "n_control": len(ctl)}
                ctl = [i for i in it["control"] if i in truth]
                res["terse_control_acc"] = float(np.mean([1.0 if (lambda v: v["n_valid"] >= 12 and v["correct"])(exp1.item_vote(kt[i], truth[i])) else 0.0 for i in ctl])) if ctl else float("nan")
                for p in ("recall", "stepback"):
                    if p in maj and "cot" in maj and len(sel_ids):
                        m, ci = boot_mean_diff(maj[p], maj["cot"], rng, boot)
                        res["prompts"][p]["vs_cot"] = [m, *ci]
                out.append(res)
    return out


def decision(results):
    """Pre-registered rule (prompt_test.md): the claim changes iff some new prompt reaches repaired >= +40 pp, or its paired gain vs cot has a CI lower bound > +15 pp,
    in any model x task cell (main grader v2+judge; v2 reported alongside)."""
    hits = []
    for r in results:
        for p in ("recall", "stepback"):
            x = r["prompts"].get(p)
            if not x or not x["repaired"]:
                continue
            if x["repaired"][0] >= 0.40 or (x.get("vs_cot") and x["vs_cot"][1] > 0.15):
                hits.append((r["model"], r["task"], r["terse"], r["grader"], p, round(100 * x["repaired"][0]), round(100 * x["vs_cot"][1]) if x.get("vs_cot") else None))
    main = [h for h in hits if h[3] == "v2+judge"]
    verdict = ("CLAIM CHANGES: 'plain CoT does not repair knowledge errors; structured recall prompts partly do'" if main else
               "CLAIM STANDS: 'better prompts do not close the gap'")
    return verdict, hits


def to_md(results):
    f = lambda v: "n/a" if not v or v[0] != v[0] else f"{100 * v[0]:+.0f} [{100 * v[1]:+.0f}, {100 * v[2]:+.0f}]"
    L = ["| model | task | terse (selection) | grader | n sel | prompt | broken [CI] | repaired [CI] | repaired, finished only [CI] | low-valid | vs cot (pp) [CI] | accuracy on 200 controls (terse -> prompt) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for p, x in r["prompts"].items():
            L.append(f"| {r['model']} | {r['task']} | {r['terse']} | {r['grader']} | {r['n_selected']} | {p} | {f(x['broken'])} | {f(x['repaired'])} | {f(x['repaired_finished'])} | "
                     f"{100 * x['low_valid']:.0f}% | {f(x.get('vs_cot')) if p != 'cot' else '-'} | {100 * r['terse_control_acc']:.1f}% -> {100 * x['control_acc']:.1f}% |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt_root", required=True)
    ap.add_argument("--judge_cache", required=True)
    ap.add_argument("--judge_cache_new", default="")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out_md", default=os.path.join(HERE, "prompt_results.md"))
    a = ap.parse_args()
    items = json.load(open(os.path.join(HERE, "prompt_items.json")))
    res = analyse(a.prompt_root, items, [a.judge_cache, a.judge_cache_new or os.path.join(a.prompt_root, "judge", "judge_cache.json")], a.boot)
    verdict, hits = decision(res)
    md = ["# Prompt test: results", "", f"**Decision (pre-registered rule, prompt_test.md): {verdict}**", "", "Cells meeting the rule: " + (str(hits) if hits else "none"), "", to_md(res)]
    open(a.out_md, "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(res, open(a.out_md.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(md))
