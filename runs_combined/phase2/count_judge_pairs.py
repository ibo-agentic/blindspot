import sys, os, json, collections, glob
sys.path.insert(0, r"c:\projects\blindspot")
import exp1
R = r"c:\projects\blindspot\run-pilot-results"
ROOTS = {"new": [R + r"\unzipped_S1\runs_S1\p2a", R + r"\unzipped_S1\runs_S1\p2b", R + r"\unzipped_S1\runs_S1\p2e", R + r"\unzipped_S3\runs_S3\p2d"],
         "old": [R + r"\unzipped_knowledgefull\runs_knowledgefull", R + r"\unzipped_knowledgepilot\runs_knowledge", R + r"\unzipped_tacl\runs_tacl", R + r"\unzipped_tacl_fix\runs_tacl_fix"]}
loaded = []
for grp, roots in ROOTS.items():
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "samples.jsonl"), recursive=True)):
            d = os.path.dirname(p)
            cfg = json.load(open(os.path.join(d, "sample_config.json")))
            if cfg["task"] in ("trivia", "popqa"):
                loaded.append((grp, d, cfg, exp1.load_samples(d)))
print(len(loaded), "trivia/popqa runs")
alias_map = exp1._maybe_alias_map([(None, d, c, r) for g, d, c, r in loaded])      # v2 aliases for the older trivia runs (judge_pairs as written does NOT do this)
fam = lambda m: "Llama" if "Llama" in m else "Qwen3" if "Qwen3" in m else "Qwen2.5"
pairs = {}                       # (task, qid, answer) -> info
per_run = []
for grp, d, cfg, rows in loaded:
    t = cfg["task"]
    keys_v2 = exp1._keys_for(rows, t, False, alias_map)
    keys_st = exp1._keys_for(rows, t, False, None)
    n_before = len(pairs)
    for r in rows:
        qid = r["meta"].get("qid")
        for x, k in zip(r["samples"], keys_v2[r["id"]]):
            if k is None or k == r["truth"]:
                continue
            e = pairs.setdefault((t, qid, k), {"fams": set(), "runs": set(), "grp": set(), "maj": False, "tok": 0})
            e["fams"].add(fam(cfg["model"])); e["runs"].add(os.path.basename(d)); e["grp"].add(grp); e["tok"] = len(x["text"])
        lab = exp1.label_step(keys_v2[r["id"]], r["truth"], 12)
        if lab["category"] != "low_valid" and not lab["majority_correct"]:
            pairs[(t, qid, lab["majority"])]["maj"] = True
    # as written (judge_pairs): stored aliases, trivia only
    per_run.append((os.path.basename(d), grp, t, len(rows)))
print()
def cnt(sel): return sum(1 for e in pairs.values() if sel(e))
tot = len(pairs)
print("TOTAL distinct (task,item,answer) pairs the v2 grader calls wrong:", tot)
for task in ("trivia", "popqa"):
    print(f"  {task}: {cnt(lambda e: False) + sum(1 for k in pairs if k[0]==task)}")
print("by answering model family (a pair produced by both counts in 'both'):")
fc = collections.Counter(tuple(sorted(e["fams"])) for e in pairs.values())
for k, v in sorted(fc.items(), key=lambda kv: -kv[1]): print("  ", "+".join(k), v)
llama_any = sum(1 for e in pairs.values() if "Llama" in e["fams"]); llama_only = sum(1 for e in pairs.values() if e["fams"] == {"Llama"})
print(f"  pairs containing Llama answers: {llama_any} ({100*llama_any/tot:.0f}%), Llama-only {llama_only}, Qwen-only (2.5 and/or 3) {sum(1 for e in pairs.values() if 'Llama' not in e['fams'])}")
print("by task x family:")
c2 = collections.Counter((k[0], "+".join(sorted(e["fams"]))) for k, e in pairs.items())
for k, v in sorted(c2.items()): print("  ", k, v)
print("by old/new:", {g: cnt(lambda e, g=g: g in e["grp"]) for g in ("new", "old")}, "| only new:", cnt(lambda e: e["grp"] == {"new"}), "| only old:", cnt(lambda e: e["grp"] == {"old"}))
print("majority-only (answers that are the wrong plurality of some usable step):", cnt(lambda e: e["maj"]), " of which Llama-involved:", sum(1 for e in pairs.values() if e["maj"] and "Llama" in e["fams"]))
print("mean answer chars:", sum(e["tok"] for e in pairs.values())/tot)
for name, grp, t, n in per_run: print("  run", name, grp, t, n)
