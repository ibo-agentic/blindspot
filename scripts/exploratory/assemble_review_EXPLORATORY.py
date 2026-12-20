"""EXPLORATORY. Assembles notes/REVIEW_ANALYSES_EXPLORATORY.md from the fragments written by sec_cells / sec_other / sec_H, then appends the headline table with file and line."""
import json, os, sys
SP = sys.argv[1]
OUT = r"C:\projects\blindspot\notes\REVIEW_ANALYSES_EXPLORATORY.md"
cells = json.load(open(os.path.join(SP, "cells.json"), encoding="utf-8"))["lines"]
rd = lambda n: open(os.path.join(SP, n), encoding="utf-8").read()
J = lambda k: "\n".join(cells[k])
P = []
add = P.append
add("""# Review analyses A-M (EXPLORATORY, not preregistered)

Everything in this file is exploratory. Nothing here was in a decision rule or amendment, except that the prompt test in section J was preregistered (see J). No existing file was changed; code is in `scripts/exploratory/` (`common_EXPLORATORY.py`, `warm_EXPLORATORY.py`, `gate_EXPLORATORY.py`, `sec_cells_EXPLORATORY.py`, `sec_other_EXPLORATORY.py`, `sec_H_EXPLORATORY.py`, `assemble_review_EXPLORATORY.py`).

**Method (same as Result 1).** Selection = terse samples 1-8 all valid, identical and wrong. Control = fresh terse samples 9-16. CoT = CoT samples 9-16. Fate = `exp1._fate` with >= 6 valid of 8 (`low_valid` otherwise). Graders: strict for computing tasks; for TriviaQA / PopQA both v2 and v2+judge (the judge is Llama-3.1-8B, cache `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`). Bootstrap: item groups for fact tasks, `group` for computing tasks, the selection re-applied inside every draw, percentile 2.5 / 97.5, seed 0, **10,000 draws** (the same random-number sequence as `exp1.regress_stats`). "Break" and "repair" follow Result 1: break = control still-unanimous-wrong minus CoT still-unanimous-wrong (positive = consensus broke; in the Result 1 table it is printed as the negative change in still-UW); repair = share with the correct answer as strict plurality, CoT minus control.

**Gate (`gate_EXPLORATORY.py`).** My loader reproduces the frozen `runs_combined/phase2/master_table.json` (n, point, CI at the original draw counts, 500 item draws for facts / 1,000 group draws for computing, seed 0) in 24 of 26 rows exactly. The two exceptions are Qwen3 trivia (v2 and v2+judge): n and both point estimates match, but the CI endpoints differ by up to 0.7 pp, and I could not reproduce the frozen Qwen3 CIs with 500 / 1,000 / 2,000 / 5,000 draws at seed 0 or 1 (draw count or seed used for that amendment is not known to me). Qwen3 is not part of the Result 1 main rows and does not enter any headline number except where labelled.
`warm_EXPLORATORY.py` grades every stored run once and caches the keys outside the repo (CRUXEval grading executes code and takes about 30 minutes).

**Which items have CoT samples.** In the table of section A: the terse run has 2,000 items for TriviaQA / PopQA, 2,000 for code / strings / lists terse runs and 1,319 for GSM8K, 800 for CRUXEval; the CoT run has only 400 items for code, strings and lists (the 2,000-item terse runs are cut to those 400), and all items for the other tasks. Everything below uses items present in both runs (column "both").

---
## A. Harm side: unanimous-CORRECT items under CoT
Unanimous-correct (UC) = terse samples 1-8 all valid, identical and correct. "Lost" = not (>= 6 of 8 valid and the correct answer is the strict plurality) on samples 9-16, for CoT and for fresh terse samples 9-16 (control). Net per 100 pool items = 100 x (repaired UW items, CoT minus control, minus lost UC items, CoT minus control) / number of items in the pool ("both"). The bootstrap resamples the pool and re-applies both selections inside each draw.
""")
add(J("A"))
add("""
Reading: for the computing tasks the net is positive in every cell (harm is small: the control loses 0-2% of UC items, CoT 0-7%, and CoT-induced losses are 0-2 per 100 items against 2-21 repaired per 100). For TriviaQA / PopQA the net is **at most +0.6 per 100 items in all 10 cell-grader rows** and its CI excludes 0 on the negative side in 5 of them (Llama trivia v2 and v2+judge, Qwen2.5 trivia direct v2, Llama popqa v2 and v2+judge); the other five are about zero. CoT loses 2.7-10.8% of the unanimous-correct fact items (control 0.1-1.2%) and repairs only 0.3-2.1 per 100 pool items.

---
## B. Detector: does a different CoT plurality flag the unanimous-wrong items?
Population: items whose terse samples 1-8 are all valid and identical (right or wrong). Flag = CoT 9-16 plurality differs from the terse answer. **Strict**: flag only if CoT 9-16 has >= 6 valid samples and a strict plurality (no tie) that differs from the terse answer. **Loose**: every item that is not "strict plurality equal to the terse answer" is flagged (ties and low-valid count as flags). Precision = P(terse answer wrong | flagged); recall = P(flagged | terse answer wrong). The selected (wrong) items are the positives. CI by the same item bootstrap.
""")
add(J("B") if False else "\n".join(cells["B"]))
add("""
Reading: on computing tasks the strict flag has precision 86-100% and recall 59-94%. On facts, precision is 64-88% but recall is low (strict: 17-42%), especially PopQA (17-30%); most missed wrong items are PopQA/TriviaQA items where the CoT plurality still equals the terse wrong answer or CoT gives no plurality. The loose flag raises recall (42-68% on facts) at much lower precision for Llama trivia (30-40%). The base rate of wrong among unanimous items is in column 3 ("n wrong").

---
## C. Prompt change with no reasoning (Qwen2.5, items selected under the DIRECT style)
Selection: direct terse samples 1-8. Compared: DEFAULT-style terse samples 9-16 against the direct fresh control (direct 9-16), both with no reasoning. The rows "same items as CoT" add CoT on exactly those items.
""")
add(rd("frag_C.md"))
add("""
Findings and limits: default samples exist for every selected item in GSM8K and TriviaQA (214 of 214, 233 of 233 under v2, 159 of 159 under v2+judge). For code the default run covers only the 400-item subset, so 95 of 432 selected items have default samples. **PopQA cannot be tested**: there is no Qwen2.5 PopQA run with the direct style anywhere in the repo (the main Qwen2.5 PopQA cell is the default style; only default and cot runs exist). CRUXEval also has no direct run (default only), and strings / lists have no default run. Reported separately as asked: code (n = 95) and CRUXEval (not run). For **code** the default prompt alone (median 40 vs 6 tokens, i.e. the default style produces a short worked answer) breaks 77% and repairs 82% of the items, almost the same as CoT (84 / 87); that is a prompt-format effect, not reasoning in the long-CoT sense.
Effect: merely changing the prompt from direct to default, without any reasoning, breaks 35-46% of the unanimous-wrong items in GSM8K / TriviaQA but repairs only 5-7% (CoT: break 58-79%, repair 18-88%). So most of the Result 1 "break" for these cells can be produced by a different terse prompt, while the **repair** is not.

---
## D. Budget: reach and conversion using CoT samples 9-16 only
Reach = share of selected items with >= 1 correct CoT sample. Conversion = among reachable items, share where the correct answer is the strict plurality, computed with `exp1._fate` using min_valid = 12 of 16 (16-sample rows; as in `conversion_analysis.py`) and min_valid = 6 of 8 (samples 9-16 rows). Pooled = mean of the two models; computing = macro-average of its 5 tasks. Cells are the amendment-7 main cells. Bootstrap 10,000 draws, seed 0 (the frozen Table 2 used 2,000 draws, seed 1; point estimates reproduce it exactly).
""")
add(J("D"))
add("\nPer cell:\n")
add(J("D_cells"))
add("""
Reading: with only samples 9-16, TriviaQA and PopQA reach drops by about 9 and 7 pp (v2+judge: 61.4 -> 52.9 and 25.7 -> 18.7) and computing by 4 pp (91.7 -> 87.8); conversion is similar (computing 77.3 -> 78.6) or higher (TriviaQA 40.2 -> 50.6), because the 8-sample plurality needs only 6 valid and has a different denominator. The ordering computing > TriviaQA > PopQA on reach holds in both versions.

---
## E. TriviaQA / PopQA break and repair at 10,000 draws
Frozen = `master_table.json` at 500 draws. Qwen3 rows are shown for completeness. "= exp1.regress_stats" says whether my W-based 10,000-draw numbers equal a direct call `exp1.regress_stats(..., n_boot=10000)` (they do).
""")
add(J("E"))
moved = json.load(open(os.path.join(SP, "cells.json"), encoding="utf-8")).get("E_moved", [])
add("\n**Intervals that move by more than 1 pp (largest endpoint move):** " + ("; ".join(f"{a} {b} {c:.2f} pp" for a, b, c in moved) if moved else "none") + ". Both are the lower endpoint of the break CI moving by 1.02 pp. Point estimates do not move (same data and seed).\n")
add("""
---
## F. Judge self-preference
Judge-only accept = a CoT sample whose v2 answer is wrong but which v2+judge counts as correct. The judge is Llama-3.1-8B, so Llama outputs may be favoured. Rates are per valid CoT sample (all 16 samples of the full 2,000-item CoT run; the two models answered the same 2,000 items, so "common" = all). The last column is the paired-item difference Llama minus Qwen2.5 in pp of valid samples. "Unknown / none / empty" counts judge-only accepts whose extracted (normalised) answer is one of: unknown, none, empty, n/a, na, no answer, unsure, not sure, no idea, unclear, cannot determine, i don't know, i do not know, dont know.
""")
add(rd("frag_F.md"))
add("""
Reading: Llama's CoT outputs are accepted by the judge more often (TriviaQA +1.3 pp [0.4, 2.2], PopQA +2.9 pp [2.1, 3.7] of valid samples), and the gap is larger relative to v2-wrong samples (TriviaQA 42% vs 21%). That is consistent with self-preference but also with Llama giving more aliases / partially-correct answers; this analysis cannot separate them. Accepts of "unknown/none/empty" answers: 4 (Llama) vs 18 (Qwen2.5) on TriviaQA; 98 vs 92 on PopQA (about 4% of the judge-only accepts for both models), so a judge that accepts non-answers does not explain the difference. Many PopQA accepts are `catholic` / `catholicism` (religion questions), a systematic alias issue, plus `unknown` x88 (Llama) and `none` x91 (Qwen2.5).

---
## G. Facts check
**Distinct tasks per model in Result 1:**
""")
add(rd("frag_G.md"))
add("""
(Llama and Qwen2.5: code, strings, lists, GSM8K, CRUXEval, TriviaQA, PopQA = 7 each; Qwen3-8B, amendment 8: code, GSM8K, TriviaQA = 3. Result 1 also has later amendment cells on other tasks (2Wiki, LiveCodeBench); those are not in this analysis.)

**Lock-in sentence.** I could not find the sentence in the repo text, so the definition is my assumption: *lock-in* = a selected item with only 1-2 of the 16 CoT samples correct (the correct answer is reachable but rare). n per domain = selected items pooled over both models (computing = 5 tasks x 2 models). Bootstrap resamples items within each cell; the pooled share is the ratio of weighted counts. "TriviaQA minus computing" is the difference of the shares.
""")
add(J("G_lock"))
add("""
Reading: among selected items, 12.0 pp more TriviaQA than computing items are locked in (v2+judge; 10.1 under v2); among reachable items the difference is 23.9 pp. PopQA is in between on the selected-item share (11.1%) but highest among reachable items (43.6%).

---
## H. Reproducibility
Read from the `__huggingface_repos__.json` and `sample_config.json` files in the repo (all copies; duplicates counted). "Not recorded" where the file has no such field. `versions` was only written by later runs.
""")
add(rd("frag_H.md"))
add("""
Notes: the sampler config does not record a GPU. "2 x T4" comes from notebook text (and `prompt_test.md` line 43), not from the runs, so it is *stated*, not *confirmed per run*; tp = 2 is recorded. The seed is 0 for every run (`seed_mode` engine = vLLM engine seed 0 with canary prompts, recorded in `sampler`); runs without `seed_mode` (27 Llama, 27 Qwen2.5 configs) predate that field. Qwen2.5 temperature 1.0 appears in 6 configs (not used in Result 1). The judge model is Llama-3.1-8B-Instruct (same checkpoint hash), run with HF transformers (`judge_backend: hf`).

---
## I. Length
For each Result 1 cell, samples 9-16 on the selected items. Arm 2 is the CoT run (Qwen3: thinking). Cap = 1,024 tokens (2,048 for Qwen3), from `max_tokens_used`; "hitting the cap" = `finish == "length"`.
""")
add(J("I"))
add("""
Reading: CoT is about 5-40x longer than fresh terse output on computing tasks (medians 154-291 tokens). **Qwen2.5 TriviaQA / PopQA CoT is short** (median 45-66 tokens, 0% at the cap) while Llama's is 135-173 tokens with 3-9% hitting the cap; so "CoT" is not the same amount of reasoning across the two models on facts.

---
## J. Recall and Step-Back prompts (Appendix E)
**What was run.** Preregistered: yes. The decision rule is in `runs_combined/phase2/prompt_test.md` (line 3: "written 2026-11-28, BEFORE the run"), row 1 of `notes/PREREG_TABLE_EXPLORATORY.md` (commit 637d39a2ae8c); `notes/PREREG_TABLE_EXPLORATORY.md` item 3 flags that this is the weakest-evidenced prereg (the earliest repository commit, 2026-11-29 07:23, is after the run; only the in-file statement and file times support the timing). Models and tasks: Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct on TriviaQA and PopQA only (no computing tasks, no Qwen3). Items: the union of items selected as unanimous-wrong on terse samples 1-8 under each terse style plus 200 random control items, from the original 2,000-item pool: Qwen2.5 trivia 469 items, Llama trivia 306, Qwen2.5 popqa 314, Llama popqa 331 (`prompt_items.json`). Each prompt run has K = 16, T = 0.7, seed 0, max 1,024 tokens, and replaces only the instruction sentence. `cot` was **re-run in the same session** on the same items; the table below uses that re-run as "CoT on the same items", not the Result 1 CoT run. Cells: Qwen2.5 trivia selected on default (n 150 / 108) and on direct (233 / 159), Llama trivia (118 / 59), Qwen2.5 popqa on default (125 / 98), Llama popqa (151 / 118), v2 and v2+judge. Judge cache = old Llama cache plus `runs_PROMPT/judge/judge_cache.json`. Rule: the claim changes only if a prompt reaches repair >= +40 pp, or its gain over the cot re-run has a 95% CI lower bound > +15 pp (v2+judge).

Recomputed here at 10,000 draws (the stored result used 2,000). "Break gain" and "repair" are prompt minus control (control = stored terse samples 9-16); the last column is the paired difference to the cot re-run on the same items.
""")
add(rd("frag_J.md"))
add("""
Decision under the preregistered rule, recomputed: **no cell meets it** (largest repair 31.5%, Qwen2.5 trivia recall v2+judge; largest lower CI bound of the gain over cot +1.3 pp, v2, Qwen2.5 trivia default; under v2+judge every lower bound is <= 0), consistent with `prompt_results.md` ("CLAIM STANDS"). Recall helps Qwen2.5 trivia on the default selection (+8 pp over cot, CI excludes 0 under v2 only); step-back is shorter (30 tokens) and repairs less. Llama's recall output is shorter than its CoT (97-102 vs 164-172 tokens).

---
## K. Invalid versus disagreement
CoT break gain (control still-UW minus CoT still-UW), split into (a) items that became low-valid (< 6 of 8 valid) under CoT and (b) items with >= 6 valid that are no longer one shared wrong answer (mixed-wrong or correct). (a) is the CoT low-valid share minus the control low-valid share; (b) = total - (a). Both in pp of the selected items.
""")
add(J("K"))
add("""
Reading: in every Qwen2.5 cell the break is almost entirely (b), real disagreement (0 to 2 pp from low-valid). The exceptions are **Llama TriviaQA (16-24 pp low-valid, i.e. 26-35% of its break) and Llama PopQA (21-25 pp, about half of the break)**: Llama's long CoT hits the 1,024 cap (section I) and leaves < 6 valid samples. Llama computing cells have 0-7 pp low-valid. Qwen3 gsm8k 1.7 pp.

---
## L. Near-unanimous items (exactly 7 of 8 samples give the same wrong answer, all 8 valid)
Break and repair as in Result 1, on this selection instead. "Still-UW" = all 8 valid, identical and wrong (so for these items a fresh terse draw drifts away less than for 8/8 items; the control column shows regression to the mean).
""")
add(J("L"))
add("\nDoes computing > TriviaQA > PopQA hold on repair? (mean of the tasks of each domain per model; pooled = mean of the two models)\n")
add(J("L_order"))
add("""
Reading: yes. The order computing > TriviaQA > PopQA holds at the point estimate for each model and pooled, under v2+judge and v2, for the near-unanimous items; the share of 10,000 bootstrap draws in which both inequalities hold is 90% / 95% / 98.5% (v2+judge: Qwen2.5 / Llama / pooled) and 73% (Llama, v2). For Llama under v2 the TriviaQA and PopQA repairs are close (+23.5 vs +18.8). Repair on near-unanimous items is larger for PopQA (pooled +14.1 vs +7.1 v2+judge) and similar for TriviaQA (+27.2 vs +26.8); the first column pair shows that the control (fresh terse samples) also leaves the 7/8 wrong answer more often than the 8/8 one.

---
## M. Within-domain length
Fixed split of each fact cell's selected items at the median over items of the mean n_tokens of the CoT samples 9-16. Repair = CoT maj-correct minus control, in each half; last column = above minus at-or-below (item bootstrap, 10,000 draws).
""")
add(J("M"))
add("""
Reading: for **Qwen2.5 TriviaQA, longer CoT is associated with more repair** (+15 to +22 pp, CIs exclude 0 in all four rows; PopQA +3 to +10, CI includes 0). For **Llama and Qwen3 it goes the other way or is flat** (Llama trivia -3 / -13, PopQA -1 / -3, Qwen3 trivia -5 / -10, all CIs include 0). Observational: length is not randomised.
""")
open(OUT, "w", encoding="utf-8").write("\n".join(P))
H = [
 ("A", "net per 100 pool items, Llama trivia v2+judge", "-3.6", "| Llama trivia (direct) [v2+judge] | 2000 / 2000", "sec_cells_EXPLORATORY.py run_cell (A)"),
 ("A", "lost UC share, CoT vs control, Llama trivia v2+judge", "9.3% vs 0.5%", "| Llama trivia (direct) [v2+judge] | 2000 / 2000", "sec_cells_EXPLORATORY.py run_cell (A)"),
 ("A", "net per 100, Qwen2.5 gsm8k direct", "+13.3", "| Qwen2.5 gsm8k (direct) | 1319", "sec_cells_EXPLORATORY.py run_cell (A)"),
 ("B", "strict flag recall, Llama popqa v2+judge", "16.9%", "| Llama popqa (direct) [v2+judge] | 549", "sec_cells_EXPLORATORY.py run_cell (B)"),
 ("C", "default prompt only, gsm8k break / repair", "+46.3 / +5.1", "| gsm8k | direct+default", "sec_other_EXPLORATORY.py (C)"),
 ("D", "reach computing, samples 9-16 only (pooled)", "87.8", "| v2+judge | CoT samples 9-16 only | computing", "sec_cells_EXPLORATORY.py (D), conversion_analysis.py"),
 ("D", "reach TriviaQA, all 16 (reproduces Table 2)", "61.4", "| v2+judge | all 16 CoT samples | trivia", "sec_cells_EXPLORATORY.py (D)"),
 ("E", "largest endpoint move vs frozen (Qwen2.5 trivia direct v2, break)", "1.02 pp", "| Qwen2.5 trivia (direct) [v2] | 233", "sec_cells_EXPLORATORY.py (E)"),
 ("F", "judge-only accepts / valid, PopQA Llama vs Qwen2.5", "9.65% vs 6.76%", "| popqa | all CoT items of each run | Llama", "sec_other_EXPLORATORY.py (F)"),
 ("G", "tasks per model", "7 / 7 / 3", "| Llama-3.1-8B-Instruct | 7", "sec_other_EXPLORATORY.py (G)"),
 ("G", "lock-in share, TriviaQA minus computing (v2+judge, selected items)", "+12.0 [+6.7, +17.6]", "| v2+judge | selected items |", "sec_cells_EXPLORATORY.py (G)"),
 ("H", "Llama-3.1-8B-Instruct commit", "0e9e39f249a1...", "| Llama-3.1-8B-Instruct | meta-llama", "sec_H_EXPLORATORY.py"),
 ("I", "Qwen2.5 trivia direct v2+judge CoT median tokens", "59", "| Qwen2.5 trivia (direct) [v2+judge] | 159 | cot", "sec_cells_EXPLORATORY.py (I)"),
 ("J", "largest repair of recall / step-back (Qwen2.5 trivia default recall v2+judge)", "+31.5", "| Qwen2.5 trivia | selected on terse `default` | v2+judge | 108 | yes | recall", "sec_other_EXPLORATORY.py (J), prompt_analysis.py"),
 ("K", "Llama popqa v2+judge low-valid part of break", "+24.6 of 46.6", "| Llama popqa (direct) [v2+judge] | 118 | 46.6", "sec_cells_EXPLORATORY.py (K)"),
 ("L", "order computing>TriviaQA>PopQA holds (pooled, v2+judge)", "holds, 98.5% of draws", "| v2+judge | pooled | near-unanimous", "sec_cells_EXPLORATORY.py (L)"),
 ("M", "Qwen2.5 trivia direct v2+judge, above minus below", "+20.5 [+7.0, +33.8]", "| Qwen2.5 trivia (direct) [v2+judge] | 159 | 63", "sec_cells_EXPLORATORY.py (M)"),
]
lines = open(OUT, encoding="utf-8").read().split("\n")
def find(a):
    for i, l in enumerate(lines, 1):
        if l.startswith(a) or a in l and l.startswith("|"):
            return i
    return None
T = ["", "---", "## Headline numbers with source", "", "| section | number | value | line in this file | code |", "|---|---|---|---|---|"]
for sec, lab, val, anchor, code in H:
    T.append(f"| {sec} | {lab} | {val} | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line {find(anchor)} | `scripts/exploratory/{code}` |")
open(OUT, "a", encoding="utf-8").write("\n".join(T) + "\n")
