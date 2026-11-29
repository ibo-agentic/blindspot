"""Item lists for the prompt test (exp1_PROMPT.ipynb). For every model x knowledge task: the items SELECTED as unanimous-wrong on terse samples 1-8 in the stored terse runs
(union over the terse prompts of that model x task and over the graders v2 and v2+judge, so both analyses can use their own selection), plus a random 200-item control
sample (seeded), so overall accuracy can be reported. Writes prompt_items.json next to this file. Checks that every id exists in the item list the notebook will rebuild
(build_steps(task, 2000, seed 0)), i.e. that `sample --ids_file` will find all of them.
usage: python prompt_items.py --judge_cache <llama judge_cache.json> [--no_check]"""
import argparse, json, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1

R = os.path.join(PROJ, "run-pilot-results")
TERSE = {("Qwen/Qwen2.5-7B-Instruct", "trivia"): [("unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia", "default"), ("unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__trivia__direct", "direct")],
         ("meta-llama/Llama-3.1-8B-Instruct", "trivia"): [("unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__direct", "direct")],
         ("Qwen/Qwen2.5-7B-Instruct", "popqa"): [("unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa", "default")],
         ("meta-llama/Llama-3.1-8B-Instruct", "popqa"): [("unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__direct", "direct")]}
N_CONTROL, CONTROL_SEED, N_POOL, SEED = 200, 20261128, 2000, 0


def selected(rows, task, judge):
    am = exp1._maybe_alias_map([("", "", {"task": task}, rows)])
    keys = exp1._keys_for(rows, task, False, am, judge=judge)
    return [r["id"] for r in rows if exp1._selected(keys[r["id"]][:8], r["truth"])]


def build(judge_cache):
    jc = json.load(open(judge_cache))
    jm = {q: {x for x, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
    out = {}
    for (model, task), runs in TERSE.items():
        sel, all_ids = {}, None
        for path, style in runs:
            rows = exp1.load_samples(os.path.join(R, path))
            ids = [r["id"] for r in rows]
            all_ids = ids if all_ids is None else all_ids
            assert set(ids) == set(all_ids), "terse runs of one model x task must share the item list"
            sel[f"{style}|v2"] = selected(rows, task, None)
            sel[f"{style}|v2+judge"] = selected(rows, task, jm)
        union = sorted(set().union(*sel.values()))
        rng = random.Random(f"{CONTROL_SEED}|{model}|{task}")
        control = sorted(rng.sample(sorted(all_ids), N_CONTROL))
        ids = sorted(set(union) | set(control))
        out[f"{model}|{task}"] = dict(model=model, task=task, n_pool=N_POOL, seed=SEED, terse_runs=[p for p, _ in runs], selected=sel, control=control, ids=ids,
                                      n_selected_union=len(union), n_control=len(control), n_overlap=len(set(union) & set(control)), n_ids=len(ids))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_cache", required=True)
    ap.add_argument("--no_check", action="store_true")
    a = ap.parse_args()
    out = build(a.judge_cache)
    for k, v in out.items():
        print(f"{k:45s} selected (union) {v['n_selected_union']:4d} | " + ", ".join(f"{s} {len(x)}" for s, x in v["selected"].items()) +
              f" | control {v['n_control']} (overlap {v['n_overlap']}) | items to sample {v['n_ids']}")
    if not a.no_check:
        for task in ("trivia", "popqa"):
            have = {s["id"] for s in exp1.build_steps(task, N_POOL, SEED)}
            for k, v in out.items():
                if v["task"] == task:
                    miss = [i for i in v["ids"] if i not in have]
                    assert not miss, f"{k}: {len(miss)} ids not in build_steps({task}, {N_POOL}, {SEED}): {miss[:3]}"
            print(f"check ok: every {task} id is in build_steps({task}, {N_POOL}, {SEED})")
    json.dump(out, open(os.path.join(HERE, "prompt_items.json"), "w"), indent=1)
    print("wrote", os.path.join(HERE, "prompt_items.json"))
