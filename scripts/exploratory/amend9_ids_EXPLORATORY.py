"""EXPLORATORY helper for amendment 9 (CPU only, reads stored runs, writes new files only).
1. Writes the Result 1 selected item ids per (model, task) to kaggle_upload/blindspot-amend9/ids/ (same selection as Result 1: unanimous-wrong on terse samples 1-8 under the v2 / strict grader, restricted to the items that
   also have stored CoT samples; for facts the v2+judge selection is a subset of the v2 one, both are scored later).
2. Prints counts, prompt lengths and throughput of the stored cot runs for the runtime estimate. argv[1] = output dir for ids, argv[2] = json out for the estimate inputs."""
import json, os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_EXPLORATORY as C
exp1 = C.exp1
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
MODELS = {"Qwen2.5-7B-Instruct": {"code": "direct", "gsm8k": "direct", "trivia": "direct", "popqa": "default"},
          "Llama-3.1-8B-Instruct": {"code": "direct", "gsm8k": "direct", "trivia": "direct", "popqa": "direct"}}
est = {}
for m, sty in MODELS.items():
    for t, s1 in sty.items():
        g = "v2" if t in C.FACT else "strict"
        c = C.cell(m, t, s1, "cot", g)
        ids = [i for i, s in zip(c.ids, c.sel) if s]
        assert len(ids) == int(c.sel.sum())
        jids = None
        if t in C.FACT:
            cj = C.cell(m, t, s1, "cot", "v2+judge"); jids = [i for i, s in zip(cj.ids, cj.sel) if s]
            assert set(jids) <= set(ids)
        d, cfg_t, rows_t = C.runs()[(m, t, s1)]
        dc, cfg_c, rows_c = C.runs()[(m, t, "cot")]
        tok = sum(x["n_tokens"] for r in rows_c for x in r["samples"]); nsamp = sum(len(r["samples"]) for r in rows_c)
        rt = {r["id"]: r for r in rows_t}
        plen = [len(rt[i]["user"]) for i in ids]
        info = {"style": s1, "n_selected": len(ids), "n_selected_v2judge": None if jids is None else len(jids), "terse_run": C.rel(d), "terse_n_items": cfg_t.get("n_steps"), "terse_n_steps_pool": cfg_t.get("n_steps_pool"),
                "cot_run": C.rel(dc), "cot_sampling_seconds": cfg_c.get("sampling_seconds"), "cot_n_items": len(rows_c), "cot_k": cfg_c.get("k"), "cot_tokens_per_sample": tok / nsamp,
                "cot_startup_s": cfg_c.get("startup_s"), "mean_user_chars": float(np.mean(plen)), "terse_task_args": {"n_steps": cfg_t.get("n_steps"), "seed": cfg_t.get("seed")}}
        est[f"{m}|{t}"] = info
        body = {"model": m, "task": t, "terse_style": s1, "grader_selection": g, "ids": ids, "ids_v2_judge_subset": jids,
                "note": "ids = items unanimous-wrong on terse samples 1-8 (exp1._selected) that also have stored CoT samples = the Result 1 cell; read from the stored runs " + C.rel(d)}
        p = os.path.join(OUT, f"{m}__{t}.json"); json.dump(body, open(p, "w"), indent=1)
        print(m, t, s1, len(ids), None if jids is None else len(jids), info["terse_n_items"], info["cot_n_items"], round(info["cot_tokens_per_sample"], 1), cfg_c.get("sampling_seconds"), cfg_c.get("startup_s"))
json.dump(est, open(sys.argv[2], "w"), indent=1, default=str)
