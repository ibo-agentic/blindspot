"""Prepare (not label) the blind audit of Result 1 TriviaQA judge-only accepts. Writes ONLY the three files named on the command line.
usage: r1_audit_prepare.py BLIND_CSV KEY_CSV SUMMARY_JSON (all in a temp folder; copied to the repo afterwards)
Prints population sizes and counts only (never the key's contents)."""
import csv, hashlib, json, os, random, sys
sys.dont_write_bytecode = True
PROJ = r"C:\projects\blindspot"
sys.path.insert(0, PROJ)
import exp1  # noqa

BLIND, KEY, PROTO = sys.argv[1:4]
SEED = 20261210
R = os.path.join(PROJ, "run-pilot-results")
RUNS = {  # the runs the master table uses (first-root-wins in runs_combined/phase2/roots.txt)
    ("Llama", "direct"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Llama-3.1-8B-Instruct__trivia__direct"),
    ("Llama", "cot"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Llama-3.1-8B-Instruct__trivia__cot"),
    ("Qwen2.5", "default"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Qwen2.5-7B-Instruct__trivia"),
    ("Qwen2.5", "direct"): os.path.join(R, "unzipped_S1", "runs_S1", "p2a", "Qwen2.5-7B-Instruct__trivia__direct"),
    ("Qwen2.5", "cot"): os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull", "Qwen2.5-7B-Instruct__trivia__cot"),
}
EXPECT_SEL = {("Llama", "direct"): 59, ("Qwen2.5", "default"): 108, ("Qwen2.5", "direct"): 159}   # master_table.md lines 21, 23, 25
JUDGE = os.path.join(R, "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")

items = {it["qid"]: it for it in exp1._DATASET_LOADERS["trivia"]()}
v2map = exp1._trivia_info_map("v2", items)
jc = json.load(open(JUDGE, encoding="utf-8"))
jmap = {q: {a for a, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
rows = {k: exp1.load_samples(d) for k, d in RUNS.items()}
keys = {}
for k, rr in rows.items():
    keys[(k, "v2+judge")] = exp1._keys_for(rr, "trivia", False, v2map, "v2", judge=jmap)
    keys[(k, "v2")] = exp1._keys_for(rr, "trivia", False, v2map, "v2")

pop = {}            # (model, terse style) -> list of (item_id, sample index 0-based)
for (fam, style), exp_n in EXPECT_SEL.items():
    rt, rc = rows[(fam, style)], rows[(fam, "cot")]
    kt, kcj, kc2 = keys[((fam, style), "v2+judge")], keys[((fam, "cot"), "v2+judge")], keys[((fam, "cot"), "v2")]
    truth = {r["id"]: r["truth"] for r in rt}
    cids = {r["id"] for r in rc}
    sel = [i for i in truth if i in cids and exp1._selected(kt[i][:8], truth[i])]
    assert len(sel) == exp_n, (fam, style, len(sel), exp_n)
    pop[(fam, style)] = [(i, s) for i in sorted(sel) for s in range(8, 16) if kcj[i][s] == truth[i] and kc2[i][s] != truth[i]]
for k, v in pop.items():
    print("population", k, "judge-only accepts (samples c9-c16):", len(v), "| items:", len({i for i, _ in v}), "| selected:", EXPECT_SEL[k])

# strata: Llama = its one cell; Qwen2.5 = union of the default and direct cells (they share ONE CoT run, so a sample can be in both)
strata = {"Llama": sorted(set(pop[("Llama", "direct")])),
          "Qwen2.5": sorted(set(pop[("Qwen2.5", "default")]) | set(pop[("Qwen2.5", "direct")]))}
style_of = {"Llama": lambda x: "direct",
            "Qwen2.5": lambda x: "+".join(s for s in ("default", "direct") if x in set(pop[("Qwen2.5", s)]))}
print("stratum sizes:", {k: len(v) for k, v in strata.items()}, "| Qwen2.5 overlap (in both cells):", len(set(pop[("Qwen2.5", "default")]) & set(pop[("Qwen2.5", "direct")])))

qid_of = lambda item_id: item_id.split("trivia_", 1)[1]
chosen = [(fam, x) for fam in ("Llama", "Qwen2.5") for x in strata[fam]]          # CENSUS: every judge-only accept, shared Qwen2.5 samples once
print("census rows:", len(chosen), "| per model:", {f: sum(1 for c in chosen if c[0] == f) for f in ("Llama", "Qwen2.5")},
      "| distinct questions:", len({qid_of(x[0]) for _, x in chosen}), "| per model questions:", {f: len({qid_of(x[0]) for g, x in chosen if g == f}) for f in ("Llama", "Qwen2.5")})
random.Random(SEED).shuffle(chosen)                                                # row order hides model / style / question grouping
used_q = {qid_of(x[0]) for _, x in chosen}
cot_by = {fam: {r["id"]: r for r in rows[(fam, "cot")]} for fam in ("Llama", "Qwen2.5")}
blind, key = [], []
for n, (fam, (iid, s)) in enumerate(chosen, 1):
    rid = f"R{n:02d}"
    it = items[qid_of(iid)]
    golds = [it["value"]] + [a for a in it["aliases"] if a != it["value"]]
    text = cot_by[fam][iid]["samples"][s]["text"]
    blind.append({"row_id": rid, "question": it["question"].strip(), "gold_aliases": " | ".join(golds), "answer_text": exp1._answer_line(text) or ""})
    key.append({"row_id": rid, "model": fam, "terse_style": style_of[fam]((iid, s)), "item_id": iid, "question_id": qid_of(iid), "cot_sample_index_1based": s + 1,
                "rendering_note": "answer_text = exp1._answer_line of the stored CoT sample", "cot_run": os.path.relpath(RUNS[(fam, "cot")], PROJ)})
assert all(b["answer_text"] for b in blind)
for path, data in ((BLIND, blind), (KEY, key)):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
sha = hashlib.sha256(open(BLIND, "rb").read()).hexdigest()
keysha = hashlib.sha256(open(KEY, "rb").read()).hexdigest()
print("wrote", len(blind), "blind rows; strata", {f: sum(1 for c in chosen if c[0] == f) for f in ("Llama", "Qwen2.5")}, "; distinct questions", len(used_q))
print("BLIND sha256", sha)
json.dump({"pop": {f"{k[0]}|{k[1]}": len(v) for k, v in pop.items()}, "pop_items": {f"{k[0]}|{k[1]}": len({i for i, _ in v}) for k, v in pop.items()},
           "strata": {k: len(v) for k, v in strata.items()}, "qwen_overlap": len(set(pop[("Qwen2.5", "default")]) & set(pop[("Qwen2.5", "direct")])),
           "blind_sha256": sha, "key_sha256": keysha}, open(PROTO, "w"), indent=1)
