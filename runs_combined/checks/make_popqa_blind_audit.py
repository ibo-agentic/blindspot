"""Blind hand-audit sheet for the Llama judge on PopQA (CPU only, read-only on the run data).

Population (the pairs the paper's PopQA repair numbers depend on):
  items  = PopQA items selected as unanimous-wrong on TERSE samples 1-8 under the v2 grader (strict), i.e. the split-half selection
           (Qwen2.5-7B `default`, Llama-3.1-8B `direct`; runs_S3/p2d, 2000 items each);
  pairs  = distinct (item, normalized answer) pairs that v2 grades WRONG among (a) the terse unanimous answer of those items and
           (b) every cot sample (all 16) of those items;
  verdict = the Llama-3.1-8B judge (prompt v2) cache; only CORRECT / INCORRECT pairs are eligible (AMBIGUOUS and missing are left out).
  answer model = the model whose run produced the pair; a pair produced by both models is assigned to one of them at random (seeded).
Sample: 4 strata (judge correct / incorrect x Llama / Qwen answers), 25 pairs each, seed 20261129, rows shuffled. Sampling weights
(= stratum population / 25) go into the KEY file, so the scorer can undo the 50 / 50 design.
Outputs (runs_combined/checks/): popqa_blind_audit.csv (to label), popqa_blind_audit_KEY.csv (do not open before labelling),
popqa_blind_audit_strata.json (population counts).
usage: python runs_combined/checks/make_popqa_blind_audit.py"""
import csv, json, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1  # noqa: E402

SEED = 20261129
PER = 25
R = os.path.join(PROJ, "run-pilot-results", "unzipped_S3", "runs_S3", "p2d")
RUNS = {"Llama-3.1-8B-Instruct": ("Llama-3.1-8B-Instruct__popqa__direct", "Llama-3.1-8B-Instruct__popqa__cot"),
        "Qwen2.5-7B-Instruct": ("Qwen2.5-7B-Instruct__popqa", "Qwen2.5-7B-Instruct__popqa__cot")}
JC = os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")
jc = json.load(open(JC, encoding="utf-8"))
assert jc["judge_model"] == "meta-llama/Llama-3.1-8B-Instruct" and jc["prompt_version"] == "v2"
V = jc["verdicts"]

pairs = {}            # (jk, answer_norm) -> {"models": set, "src": set, "example": text, "row": step}
for model, (terse, cot) in RUNS.items():
    rt, rc = exp1.load_samples(os.path.join(R, terse)), exp1.load_samples(os.path.join(R, cot))
    kt, kc = exp1._keys_for(rt, "popqa", False, None), exp1._keys_for(rc, "popqa", False, None)
    cmap = {r["id"]: r for r in rc}
    for r in rt:
        if r["id"] not in cmap or not exp1._selected(kt[r["id"]][:8], r["truth"]):
            continue
        jk = exp1._knowledge_key("popqa", r.get("meta", {}))
        cands = [("terse_unanimous", kt[r["id"]][0], r["samples"][0]["text"])]
        cands += [("cot", k, x["text"]) for k, x in zip(kc[r["id"]], cmap[r["id"]]["samples"]) if k is not None]
        for src, k, text in cands:
            if k is None or k == r["truth"]:
                continue
            e = pairs.setdefault((jk, k), {"models": set(), "src": set(), "example": text, "row": r})
            e["models"].add(model)
            e["src"].add(src)

rng = random.Random(SEED)
strata = defaultdict(list)
n_shared = n_amb = n_missing = 0
for (jk, k), e in sorted(pairs.items()):
    v = V.get(jk, {}).get(k)
    if v is None:
        n_missing += 1
        continue
    if v not in ("correct", "incorrect"):
        n_amb += 1
        continue
    ms = sorted(e["models"])
    if len(ms) > 1:
        n_shared += 1
    model = ms[0] if len(ms) == 1 else rng.choice(ms)
    strata[(v, model)].append((jk, k, e))

counts = {f"{v}|{m}": len(x) for (v, m), x in sorted(strata.items())}
print("eligible pairs per stratum (judge verdict | answer model):", counts, "| shared by both models:", n_shared, "| ambiguous:", n_amb, "| no verdict:", n_missing)
picked = []
for key in sorted(strata):
    pool = strata[key]
    assert len(pool) >= PER, f"stratum {key} has only {len(pool)} pairs"
    for jk, k, e in rng.sample(pool, PER):
        picked.append((key, jk, k, e, len(pool)))
rng.shuffle(picked)

sheet, keyrows = [], []
for i, (key, jk, k, e, n_pop) in enumerate(picked, 1):
    row, meta = e["row"], e["row"]["meta"]
    rid = f"P{i:03d}"
    q = row["user"].split("\n")[0].replace("Question:", "").strip()
    sheet.append({"row_id": rid, "question": q, "gold": meta["value"],
                  "aliases": " | ".join(a for a in meta.get("aliases_norm", []) if a != exp1.normalize_answer(meta["value"]))[:300],
                  "model_answer": exp1.judge_answer_text(e["example"]), "hand_label": ""})
    keyrows.append({"row_id": rid, "item_id": row["id"], "judge_key": jk, "answer_normalized": k, "judge_verdict": key[0], "answer_model": key[1],
                    "produced_by": "+".join(sorted(e["models"])), "source": "+".join(sorted(e["src"])), "stratum_population": n_pop, "stratum_sample": PER,
                    "weight": n_pop / PER, "pop_bin": meta.get("pop_bin"), "s_pop": meta.get("s_pop")})

for name, rows in (("popqa_blind_audit.csv", sheet), ("popqa_blind_audit_KEY.csv", keyrows)):
    with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
json.dump({"seed": SEED, "per_stratum": PER, "population": counts, "shared_pairs_assigned_at_random": n_shared, "ambiguous_excluded": n_amb,
           "no_verdict_excluded": n_missing, "judge_cache": os.path.relpath(JC, PROJ)}, open(os.path.join(HERE, "popqa_blind_audit_strata.json"), "w"), indent=1)
print("wrote", len(sheet), "rows")
