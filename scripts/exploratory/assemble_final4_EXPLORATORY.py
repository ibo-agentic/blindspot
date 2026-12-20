"""EXPLORATORY. Writes notes/FINAL_CHECKS_4.md (refuses to overwrite). argv[1] = scratch folder."""
import json, os, re, sys
import numpy as np
SP = sys.argv[1]; PROJ = r"C:\projects\blindspot"
OUT = os.path.join(PROJ, "notes", "FINAL_CHECKS_4.md")
if os.path.exists(OUT): raise SystemExit("exists, not overwriting")
P = json.load(open(os.path.join(SP, "prompts.json"))); cells = json.load(open(os.path.join(SP, "cells.json"), encoding="utf-8")); t1 = json.load(open(os.path.join(SP, "t1.json")))
F2 = json.load(open(os.path.join(PROJ, "figures_new", "fig2_result1_10k_sources_EXPLORATORY.json")))
L = []; add = L.append
add("# FINAL_CHECKS_4 (EXPLORATORY, read-only)\n")
add("""## 0. Correction of one verdict of mine (please read first)
In `notes/REVIEW_TABLES_AND_CHECKS_EXPLORATORY.md`, check S2, I marked your draft sentence "With Qwen2.5's default prompt, which asks for the answer without reasoning, 46% of selected GSM8K items and about 35% of TriviaQA items are broken, but only 5% and 6-7% are repaired" as NEEDS CHANGE, because "the default prompt says 'You may show brief work'". **That was wrong for GSM8K, TriviaQA and PopQA.** The sentence "You may show brief work." is the default only for code, strings, lists and CRUXEval. For GSM8K the default says "Give the final answer directly, without showing your work."; for TriviaQA and PopQA it says "Answer directly from your own knowledge." (`exp1.py` lines 754-755, 961; section 1 below). **Corrected verdict on the draft sentence: TRUE** (numbers 46.3%, 34.6-36.1%, 5.1%, 6.4-6.9% are as in the sentence). The same wrong description appears in the intro of table (b) in that file and in the S2 paragraph. Because you asked me not to overwrite existing files I did not patch them; say if you want me to.
""")
# ---------------- 1
add("## 1. Qwen2.5 default and direct prompt sentences\n")
add("Sentences are the instruction sentence(s) between the item text and the answer-format spec. \"Code\" = the text in `exp1.py` (line numbers); \"stored\" = the saved `user` prompt of the first item of the stored run named in the last column (id in brackets). All stored prompts were also checked mechanically: `exp1.apply_prompt_style(task, <stored default prompt>, 'direct')` equals the stored direct prompt for every item of the run (column \"code = stored direct\").\n")
CODE = {"code": ("exp1.py:300-305 (build_code template)", "What is the new value of `{target}`? Use exact Python semantics (// is floor division, % takes the sign of the divisor). You may show brief work."),
        "strings": ("exp1.py:357-363 (`PY_USER`)", "What is the new value of `{target}`? Use exact Python semantics. You may show brief work."),
        "lists": ("exp1.py:357-363 (`PY_USER`)", "What is the new value of `{target}`? Use exact Python semantics. You may show brief work."),
        "gsm8k": ("exp1.py:755 (`_GSM_MARK`), 760-761", "Give the final answer directly, without showing your work."),
        "cruxeval": ("exp1.py:826-828 (`CRUX_USER`)", "What does it return? Use exact Python semantics. You may show brief work."),
        "trivia": ("exp1.py:754, 757 (`_TRIVIA_MARK`)", "Answer directly from your own knowledge."),
        "popqa": ("exp1.py:961 (`_KNOW_MARK[\"popqa\"] = _TRIVIA_MARK`)", "Answer directly from your own knowledge.")}
add("| task | DEFAULT, from the code | DEFAULT, stored sample | DIRECT, from the code (`apply_prompt_style`, exp1.py 579-582, 1417-1420) | DIRECT, stored sample | code = stored direct | stored runs |\n|---|---|---|---|---|---|---|")
for t in ("code", "strings", "lists", "gsm8k", "cruxeval", "trivia", "popqa"):
    r = P[t]; d, dr = r["default"], r["direct"]
    if t in ("gsm8k", "trivia", "popqa"):
        dcode = "Do NOT explain and do NOT show any work. (replaces the default sentence; the format lead becomes \"Your entire response must be exactly ONE line in this format:\")"
    else:
        dcode = CODE[t][1].replace("You may show brief work.", "Do NOT explain and do NOT show any work.") + " (format lead becomes \"Your entire response must be exactly ONE line in this format:\")"
    chk = f"{r['code_check'][0]} of {r['code_check'][1]}" if r.get("code_check") else "no direct run for Qwen2.5"
    stored_d = d["stored_user_tail"].replace("`", "'") if d else "-"
    stored_x = dr["stored_user_tail"].replace("`", "'") if dr else "no direct run"
    runs = (f"default `{d['dir']}` [{d['id']}], {d['n_items']} items; " if d else "") + (f"direct `{dr['dir']}` [{dr['id']}]" if dr else "direct: none")
    add(f"| {t} | {CODE[t][0]}: \"{CODE[t][1].replace('`', chr(39))}\" | \"{stored_d}\" | {dcode.replace('`', chr(39))} | \"{stored_x}\" | {chk} | {runs} |")
add("\nCoT sentences for reference (exp1.py 579-580, 1417-1419): computing tasks: \"Think step by step: work through the computation carefully and show your reasoning, then give the final answer.\"; GSM8K: \"Think step by step: work through the problem carefully and show your reasoning, then give the final answer.\"; TriviaQA / PopQA: \"Think step by step: recall what you know about the question and reason it through, then give the final answer.\"\n")
add("### Reply length, Qwen2.5, all items and all 16 samples of the stored run (output tokens)\n")
add("| task | default: median [IQR] | default: 95th pct | default: share > 20 tokens | direct: median [IQR] | direct: 95th pct | direct: share > 20 tokens | default replies with more than one line (first 300 items) |\n|---|---|---|---|---|---|---|---|")
def shape(v):
    rows = []
    with open(os.path.join(PROJ, v["dir"], "samples.jsonl"), encoding="utf-8") as fh:
        for i, l in enumerate(fh):
            if i >= 300: break
            rows.append(json.loads(l))
    tot = ml = 0
    for r in rows:
        for s in r["samples"]:
            tot += 1; ml += s["text"].strip().count("\n") > 0
    return ml / tot
for t in ("code", "strings", "lists", "gsm8k", "cruxeval", "trivia", "popqa"):
    d, dr = P[t]["default"], P[t]["direct"]
    f = lambda v: f"{v['tok_median']:.0f} [{v['tok_q'][0]:.0f}, {v['tok_q'][1]:.0f}] | {v['tok_p95']:.0f} | {100*v['share_gt20']:.1f}%" if v else "none | - | -"
    add(f"| {t} | {f(d)} | {f(dr)} | {100*shape(d):.0f}% |")
add("""
**Method sentence: "On GSM8K, TriviaQA and PopQA it asks for the answer directly, and the replies are as short as in the direct style."**
* "It asks for the answer directly": **TRUE.** GSM8K "Give the final answer directly, without showing your work."; TriviaQA and PopQA "Answer directly from your own knowledge." (code and stored prompts agree).
* "the replies are as short as in the direct style": **NEEDS CHANGE.** Default replies are short but not equal: median 10 vs 7 tokens (GSM8K) and 9 vs 6 (TriviaQA); 95th percentile 14 vs 9 and 16 vs 9; share above 20 tokens 0.3% vs 0% (GSM8K), 1.7% vs 0.2% (TriviaQA). The difference is the shape, not reasoning: a default reply typically states the answer and then repeats it on the ANSWER line (e.g. "100" newline "ANSWER: 100"; 81-90% of default replies have two lines), while the direct prompt forces exactly one line. For **PopQA no comparison is possible**: there is no Qwen2.5 direct run (default median 9 [8, 12], 95th percentile 17, 1.5% above 20 tokens).
* Suggested wording: "On GSM8K, TriviaQA and PopQA it asks for the answer directly; the replies are almost as short as in the direct style (median 9-10 vs 6-7 tokens, 99% under 20 tokens; no direct run exists for PopQA)."

**Table E1, row "Default": "You may show brief work. | Give the final answer directly, without showing your work. | Answer directly from your own knowledge." - TRUE, with the cell-to-task assignment:**
* "You may show brief work." = code, strings, lists, CRUXEval (the four execution tasks; computing tasks except GSM8K). Replies are not short on these: median 37 (code), 19 (strings), 32 (lists), 77 [22, 156] (CRUXEval) tokens vs 7, 8, 18 for direct (CRUXEval: no Qwen2.5 direct run).
* "Give the final answer directly, without showing your work." = GSM8K only.
* "Answer directly from your own knowledge." = TriviaQA and PopQA (and 2Wiki, which reuses `_TRIVIA_MARK`: exp1.py line 1156).
* Direct row for the same table: "Do NOT explain and do NOT show any work." for every task (the sentence replaces the three default sentences); in addition the format lead changes to "Your entire response must be exactly ONE line in this format:". Note that this means the "default" prompt of GSM8K, TriviaQA, PopQA is already a no-reasoning prompt, and for the four execution tasks it is not.
""")
# ---------------- 2
add("## 2. Figure 2 at 10,000 draws, seed 0\n")
add("Files: `figures_new/fig2_result1_10k.png` (and `.pdf`), the data used in `figures_new/fig2_result1_10k_sources_EXPLORATORY.json`; code `scripts/exploratory/fig2_10k_EXPLORATORY.py`. It imports `runs_combined/paper/figures/make_figures.py` unchanged and calls its `fig2()` (same layout, colours, markers, order); only the data lookup (`t1_row`) returns the 10,000-draw values and the output folder is `figures_new/`. The old `fig2_result1.png` is untouched.\n")
add("**Not replaced (old intervals kept, not recomputed at 10,000 draws): LiveCodeBench (Qwen2.5) and 2Wiki (Llama, Qwen2.5)** - they are not in the master table that the 10,000-draw numbers come from. Their intervals in the new figure are the old ones; a figure caption that says all intervals use 10,000 draws would be wrong unless these are recomputed. Figure 2 has no CI for 2Wiki break (as in the old figure).\n")
add("| cell | break old | break new | repair old | repair new |\n|---|---|---|---|---|")
mx = 0
for m, task, style, grader, old, new in F2["replaced"]:
    add(f"| {m.split('-')[0]} {task} ({style}) {grader.split(' ')[0]} | {old[0]} | {new[0]} | {old[1]} | {new[1]} |")
add("\n(Old = the rounded values printed in `runs_combined/TABLE1_DATA.md`, new = unrounded.) The largest change of an interval end is under 1.1 pp (see `notes/BOOTSTRAP_10K_REPLACEMENTS.md`), so the figure looks the same by eye.\n")
# ---------------- 4
FA = cells["FA"]
comp = [o for o in FA if not re.search(r"trivia|popqa|Qwen3", o["label"])]
lc = [100 * o["lost_cot"] for o in comp]; lk = [100 * o["lost_ctrl"] for o in comp]; nt = [o["net100"] for o in comp]
lo = [o["net100_ci"][0] for o in comp]
llama_comp = [r for r in t1 if r["model"].startswith("Llama") and r["task"] in ("code", "strings", "lists", "gsm8k", "cruxeval")]
llama_fact_v2 = [r for r in t1 if r["model"].startswith("Llama") and r["task"] in ("trivia", "popqa") and "(sensitivity)" in r["grader"]]
llama_fact_j = [r for r in t1 if r["model"].startswith("Llama") and r["task"] in ("trivia", "popqa") and "(main)" in r["grader"]]
add("## 3. Scripts that will pick up the duplicate `stored_terse` folders\n\nSee the appended section in `notes/SCRIPT_FIXES_TODO.md`. Result: only `runs_combined/mechanism/qwen3_think_vs_cot_analysis.py` (its default `--roots`). The other scripts that read Qwen3 runs use pinned folders or other root lists (details there).\n")
add("## 4. Claims\n")
add(f"""**(a) "On computing cells, CoT loses 0% to 7.4% of unanimously correct items (control 0% to 2.1%), and the net effect is positive in every cell (+1.6 to +20.8)." - TRUE.**
From analysis A (`notes/REVIEW_ANALYSES_EXPLORATORY.md`, table A, {len(comp)} computing cell rows of Llama and Qwen2.5): lost under CoT {min(lc):.1f}% to {max(lc):.1f}%; lost under control {min(lk):.1f}% to {max(lk):.1f}%; net per 100 pool items {min(nt):+.1f} to {max(nt):+.1f}; the lower CI end of the net is above 0 in every row (smallest {min(lo):+.1f}, Qwen2.5 CRUXEval). Say "per 100 items of the pool (items present in both runs)" and, if you want to be exact, "net of the repaired unanimous-wrong items". The 0% end is for Qwen2.5 code (direct) only; Qwen3 cells are not included in these ranges.

**(b) "Llama repairs +5 to +17 pp on facts and +53 to +80 pp on computing" (v2 grader for facts, Result 1 table) - facts TRUE, computing FALSE.**
* Facts, v2: TriviaQA {100*llama_fact_v2[0]['new_repair'][0] if llama_fact_v2[0]['task']=='trivia' else 100*llama_fact_v2[1]['new_repair'][0]:+.1f}, PopQA {100*[r for r in llama_fact_v2 if r['task']=='popqa'][0]['new_repair'][0]:+.1f} -> "+5 to +17". (Under v2+judge: +5 to +27.)
* Computing (Result 1 / Table 1, point estimates): {", ".join(f"{r['task']} {100*r['old_repair'][0]:+.0f}" for r in llama_comp)}. The range is **+53 to +92** (the maximum is GSM8K, +92 [+85, +97]; code is +80, not the maximum).
* Corrected wording: "Llama repairs +5 to +17 pp on facts (v2; +5 to +27 with the judge) and +53 to +92 pp on computing."
""")
FB = [o for o in cells["FB"] if not o["label"].startswith("Qwen3")]
def rng(rows, key, which):
    v = [100 * o[which][key] for o in rows]
    return f"{min(v):.0f}-{max(v):.0f}%"
compB = [o for o in FB if not re.search(r"trivia|popqa", o["label"])]
factB = [o for o in FB if re.search(r"trivia|popqa", o["label"])]
add("""**(c) Detector ranges in section B (analysis B), and what "strict flag" means.**

*Definition.* Population: items whose terse samples 1-8 are all valid and identical (the unanimous items, right or wrong). Positives = the unanimous items whose terse answer is wrong (these are exactly the Result 1 selected items). A **flag** says "the terse answer is wrong" when the CoT plurality on samples 9-16 differs from the terse answer.
* **Strict flag**: flag only if CoT 9-16 has at least 6 valid samples and a strict plurality (no tie for first place) and that plurality differs from the terse answer. Items with a tie or fewer than 6 valid samples are NOT flagged.
* **Loose flag**: flag every unanimous item that is not "strict plurality equal to the terse answer", i.e. ties and low-valid items count as flags too.
* Precision = share of flagged items whose terse answer is wrong; recall = share of wrong items that are flagged. CIs: item bootstrap, 10,000 draws, seed 0.
""")
add("Ranges over the cells (Llama and Qwen2.5; per cell and grader; facts: v2 and v2+judge rows pooled in the range):\n")
add("| group | strict precision | strict recall | loose precision | loose recall | cells |\n|---|---|---|---|---|---|")
for nm, rows in (("computing (12 rows)", compB), ("facts (10 cell-grader rows)", factB), ("facts, v2 only", [o for o in factB if "[v2]" in o["label"]]), ("facts, v2+judge only", [o for o in factB if "v2+judge" in o["label"]])):
    add(f"| {nm} | {rng(rows,'precision','strict')} | {rng(rows,'recall','strict')} | {rng(rows,'precision','loose')} | {rng(rows,'recall','loose')} | {len(rows)} |")
add("""
Statements that follow (these are the sentences I would check the paper against):
* Computing: the strict flag has precision 86-100% and recall 59-94%; the loose flag raises recall to 66-98% at similar precision (79-100%).
* Facts: strict precision 64-88%, but recall only 17-42% (PopQA 17-30%, TriviaQA 25-42%); the loose flag raises recall to 42-68% and drops precision to 30-84% (Llama TriviaQA 30-40%).
* The base rate matters: wrong items are 6-20% of the unanimous TriviaQA items, 22-42% for PopQA, 8-56% for computing (column "n wrong" in table B), so precision is not comparable across cells without that.
* Several computing cells flag only 15-45 items (Llama code 15, Qwen2.5 CRUXEval 22), so their intervals are wide (e.g. Llama code strict precision 86.7% [68.8, 100.0]).
* "Detector" here is a post-hoc description of the CoT plurality, not a held-out classifier; no threshold was tuned.
""")
open(OUT, "w", encoding="utf-8").write("\n".join(L))
print("written", len(L))
