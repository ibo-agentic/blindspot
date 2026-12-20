# Review analyses A-M (EXPLORATORY, not preregistered)

Everything in this file is exploratory. Nothing here was in a decision rule or amendment, except that the prompt test in section J was preregistered (see J). No existing file was changed; code is in `scripts/exploratory/` (`common_EXPLORATORY.py`, `warm_EXPLORATORY.py`, `gate_EXPLORATORY.py`, `sec_cells_EXPLORATORY.py`, `sec_other_EXPLORATORY.py`, `sec_H_EXPLORATORY.py`, `assemble_review_EXPLORATORY.py`).

**Method (same as Result 1).** Selection = terse samples 1-8 all valid, identical and wrong. Control = fresh terse samples 9-16. CoT = CoT samples 9-16. Fate = `exp1._fate` with >= 6 valid of 8 (`low_valid` otherwise). Graders: strict for computing tasks; for TriviaQA / PopQA both v2 and v2+judge (the judge is Llama-3.1-8B, cache `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`). Bootstrap: item groups for fact tasks, `group` for computing tasks, the selection re-applied inside every draw, percentile 2.5 / 97.5, seed 0, **10,000 draws** (the same random-number sequence as `exp1.regress_stats`). "Break" and "repair" follow Result 1: break = control still-unanimous-wrong minus CoT still-unanimous-wrong (positive = consensus broke; in the Result 1 table it is printed as the negative change in still-UW); repair = share with the correct answer as strict plurality, CoT minus control.

**Gate (`gate_EXPLORATORY.py`).** My loader reproduces the frozen `runs_combined/phase2/master_table.json` (n, point, CI at the original draw counts, 500 item draws for facts / 1,000 group draws for computing, seed 0) in 24 of 26 rows exactly. The two exceptions are Qwen3 trivia (v2 and v2+judge): n and both point estimates match, but the CI endpoints differ by up to 0.7 pp, and I could not reproduce the frozen Qwen3 CIs with 500 / 1,000 / 2,000 / 5,000 draws at seed 0 or 1 (draw count or seed used for that amendment is not known to me). Qwen3 is not part of the Result 1 main rows and does not enter any headline number except where labelled.
`warm_EXPLORATORY.py` grades every stored run once and caches the keys outside the repo (CRUXEval grading executes code and takes about 30 minutes).

**Which items have CoT samples.** In the table of section A: the terse run has 2,000 items for TriviaQA / PopQA, 2,000 for code / strings / lists terse runs and 1,319 for GSM8K, 800 for CRUXEval; the CoT run has only 400 items for code, strings and lists (the 2,000-item terse runs are cut to those 400), and all items for the other tasks. Everything below uses items present in both runs (column "both").

---
## A. Harm side: unanimous-CORRECT items under CoT
Unanimous-correct (UC) = terse samples 1-8 all valid, identical and correct. "Lost" = not (>= 6 of 8 valid and the correct answer is the strict plurality) on samples 9-16, for CoT and for fresh terse samples 9-16 (control). Net per 100 pool items = 100 x (repaired UW items, CoT minus control, minus lost UC items, CoT minus control) / number of items in the pool ("both"). The bootstrap resamples the pool and re-applies both selections inside each draw.

| cell [grader] | items: terse run / CoT run / both | n unanimous-WRONG | n unanimous-CORRECT | lost, control | lost, CoT | CoT minus control, pp [95% CI] | repaired UW items per 100 pool items [CI] | lost UC items per 100 pool items [CI] | **net** per 100 pool items [CI] |
|---|---|---|---|---|---|---|---|---|---|
| Llama code (direct) | 2000 / 400 / 400 | 15 | 45 | 0.0% | 4.4% | +4.4 [+0.0, +11.9] | +3.0 [+1.5, +4.8] | +0.5 [+0.0, +1.2] | **+2.5** [+1.0, +4.2] |
| Qwen2.5 code (default) | 400 / 400 / 400 | 27 | 323 | 0.3% | 1.2% | +0.9 [-0.3, +2.3] | +4.2 [+2.5, +6.2] | +0.8 [-0.2, +1.8] | **+3.5** [+1.2, +6.0] |
| Qwen2.5 code (direct) | 2000 / 400 / 400 | 95 | 86 | 0.0% | 0.0% | +0.0 [+0.0, +0.0] | +20.8 [+17.2, +24.2] | +0.0 [+0.0, +0.0] | **+20.8** [+17.2, +24.2] |
| Llama strings (direct) | 2000 / 400 / 400 | 31 | 91 | 0.0% | 5.5% | +5.5 [+1.2, +10.3] | +4.2 [+2.5, +6.2] | +1.2 [+0.2, +2.2] | **+3.0** [+1.0, +5.2] |
| Qwen2.5 strings (direct) | 2000 / 400 / 400 | 49 | 121 | 0.0% | 7.4% | +7.4 [+3.5, +11.6] | +8.0 [+5.0, +11.2] | +2.2 [+1.0, +3.5] | **+5.8** [+2.2, +9.5] |
| Llama lists (direct) | 2000 / 400 / 400 | 34 | 146 | 0.0% | 5.5% | +5.5 [+2.0, +9.8] | +5.5 [+3.2, +7.8] | +2.0 [+0.8, +3.5] | **+3.5** [+0.8, +6.2] |
| Qwen2.5 lists (direct) | 2000 / 400 / 400 | 63 | 173 | 0.0% | 1.7% | +1.7 [+0.0, +3.9] | +9.8 [+7.0, +12.5] | +0.8 [+0.0, +1.8] | **+9.0** [+6.0, +12.0] |
| Llama gsm8k (direct) | 1319 / 1319 / 1319 | 72 | 57 | 0.0% | 5.3% | +5.3 [+0.0, +11.8] | +5.0 [+3.9, +6.2] | +0.2 [+0.0, +0.5] | **+4.8** [+3.6, +6.0] |
| Qwen2.5 gsm8k (default) | 1319 / 1319 / 1319 | 146 | 113 | 0.0% | 4.4% | +4.4 [+0.9, +8.5] | +9.6 [+8.1, +11.2] | +0.4 [+0.1, +0.8] | **+9.2** [+7.7, +10.9] |
| Qwen2.5 gsm8k (direct) | 1319 / 1319 / 1319 | 214 | 210 | 0.0% | 6.2% | +6.2 [+3.2, +9.6] | +14.3 [+12.4, +16.1] | +1.0 [+0.5, +1.5] | **+13.3** [+11.3, +15.2] |
| Llama cruxeval (direct) | 800 / 800 / 800 | 59 | 140 | 2.1% | 2.9% | +0.7 [-3.0, +4.4] | +3.9 [+2.6, +5.2] | +0.1 [-0.5, +0.8] | **+3.8** [+2.2, +5.2] |
| Qwen2.5 cruxeval (default) | 800 / 800 / 800 | 32 | 141 | 0.7% | 2.8% | +2.1 [-0.7, +5.4] | +2.0 [+1.1, +3.0] | +0.4 [-0.1, +1.0] | **+1.6** [+0.5, +2.8] |
| Llama trivia (direct) [v2] | 2000 / 2000 / 2000 | 118 | 813 | 0.5% | 10.8% | +10.3 [+8.2, +12.5] | +1.0 [+0.6, +1.4] | +4.2 [+3.3, +5.2] | **-3.2** [-4.2, -2.2] |
| Llama trivia (direct) [v2+judge] | 2000 / 2000 / 2000 | 59 | 1000 | 0.5% | 9.3% | +8.8 [+7.0, +10.6] | +0.8 [+0.5, +1.2] | +4.4 [+3.5, +5.3] | **-3.6** [-4.6, -2.6] |
| Qwen2.5 trivia (default) [v2] | 2000 / 2000 / 2000 | 150 | 612 | 0.7% | 3.1% | +2.5 [+1.0, +4.1] | +1.2 [+0.8, +1.8] | +0.8 [+0.3, +1.2] | **+0.5** [-0.2, +1.2] |
| Qwen2.5 trivia (default) [v2+judge] | 2000 / 2000 / 2000 | 108 | 707 | 0.7% | 2.7% | +2.0 [+0.7, +3.4] | +1.3 [+0.9, +1.9] | +0.7 [+0.2, +1.2] | **+0.6** [-0.1, +1.3] |
| Qwen2.5 trivia (direct) [v2] | 2000 / 2000 / 2000 | 233 | 914 | 0.1% | 7.2% | +7.1 [+5.5, +8.8] | +2.1 [+1.6, +2.8] | +3.2 [+2.5, +4.0] | **-1.1** [-2.1, -0.1] |
| Qwen2.5 trivia (direct) [v2+judge] | 2000 / 2000 / 2000 | 159 | 1096 | 0.1% | 5.2% | +5.1 [+3.8, +6.5] | +2.1 [+1.5, +2.8] | +2.8 [+2.1, +3.5] | **-0.7** [-1.7, +0.3] |
| Llama popqa (direct) [v2] | 2000 / 2000 / 2000 | 151 | 317 | 0.6% | 8.2% | +7.6 [+4.4, +10.9] | +0.3 [+0.1, +0.7] | +1.2 [+0.7, +1.8] | **-0.8** [-1.4, -0.3] |
| Llama popqa (direct) [v2+judge] | 2000 / 2000 / 2000 | 118 | 431 | 0.5% | 7.0% | +6.5 [+4.0, +9.1] | +0.3 [+0.1, +0.6] | +1.4 [+0.9, +1.9] | **-1.1** [-1.7, -0.5] |
| Qwen2.5 popqa (default) [v2] | 2000 / 2000 / 2000 | 125 | 173 | 1.2% | 5.8% | +4.6 [+1.0, +8.7] | +0.4 [+0.1, +0.7] | +0.4 [+0.1, +0.8] | **+0.0** [-0.4, +0.4] |
| Qwen2.5 popqa (default) [v2+judge] | 2000 / 2000 / 2000 | 98 | 228 | 0.9% | 3.9% | +3.1 [+0.4, +6.1] | +0.5 [+0.2, +0.8] | +0.3 [+0.1, +0.7] | **+0.1** [-0.3, +0.5] |

Reading: for the computing tasks the net is positive in every cell (harm is small: the control loses 0-2% of UC items, CoT 0-7%, and CoT-induced losses are 0-2 per 100 items against 2-21 repaired per 100). For TriviaQA / PopQA the net is **at most +0.6 per 100 items in all 10 cell-grader rows** and its CI excludes 0 on the negative side in 5 of them (Llama trivia v2 and v2+judge, Qwen2.5 trivia direct v2, Llama popqa v2 and v2+judge); the other five are about zero. CoT loses 2.7-10.8% of the unanimous-correct fact items (control 0.1-1.2%) and repairs only 0.3-2.1 per 100 pool items.

---
## B. Detector: does a different CoT plurality flag the unanimous-wrong items?
Population: items whose terse samples 1-8 are all valid and identical (right or wrong). Flag = CoT 9-16 plurality differs from the terse answer. **Strict**: flag only if CoT 9-16 has >= 6 valid samples and a strict plurality (no tie) that differs from the terse answer. **Loose**: every item that is not "strict plurality equal to the terse answer" is flagged (ties and low-valid count as flags). Precision = P(terse answer wrong | flagged); recall = P(flagged | terse answer wrong). The selected (wrong) items are the positives. CI by the same item bootstrap.

| cell [grader] | n unanimous (8 valid, identical) | n wrong (= selected) | CoT 9-16 with no plurality | strict flag: precision [CI] | strict: recall [CI] | n flagged (strict) | loose flag: precision [CI] | loose: recall [CI] | n flagged (loose) |
|---|---|---|---|---|---|---|---|---|---|
| Llama code (direct) | 60 | 15 (25.0%) | 1 | 86.7% [68.8, 100.0] | 86.7% [66.7, 100.0] | 15 | 87.5% [70.0, 100.0] | 93.3% [77.8, 100.0] | 16 |
| Qwen2.5 code (default) | 350 | 27 (7.7%) | 5 | 89.5% [73.3, 100.0] | 63.0% [46.2, 80.0] | 19 | 83.3% [68.0, 96.0] | 74.1% [58.1, 88.9] | 24 |
| Qwen2.5 code (direct) | 181 | 95 (52.5%) | 3 | 100.0% [100.0, 100.0] | 93.7% [88.8, 97.9] | 89 | 100.0% [100.0, 100.0] | 96.8% [92.9, 100.0] | 92 |
| Llama strings (direct) | 122 | 31 (25.4%) | 7 | 88.9% [75.0, 100.0] | 77.4% [59.3, 92.9] | 27 | 85.3% [73.0, 96.4] | 93.5% [82.9, 100.0] | 34 |
| Qwen2.5 strings (direct) | 170 | 49 (28.8%) | 12 | 93.3% [84.6, 100.0] | 85.7% [73.2, 95.6] | 45 | 84.2% [73.5, 92.9] | 98.0% [93.0, 100.0] | 57 |
| Llama lists (direct) | 180 | 34 (18.9%) | 8 | 87.1% [73.9, 97.1] | 79.4% [65.5, 91.9] | 31 | 79.5% [65.2, 91.9] | 91.2% [79.4, 100.0] | 39 |
| Qwen2.5 lists (direct) | 236 | 63 (26.7%) | 11 | 95.9% [89.1, 100.0] | 74.6% [64.3, 84.4] | 49 | 95.0% [88.5, 100.0] | 90.5% [82.5, 96.9] | 60 |
| Llama gsm8k (direct) | 129 | 72 (55.8%) | 4 | 98.6% [95.1, 100.0] | 94.4% [88.6, 98.8] | 69 | 95.9% [90.7, 100.0] | 97.2% [92.7, 100.0] | 73 |
| Qwen2.5 gsm8k (default) | 259 | 146 (56.4%) | 6 | 97.8% [95.0, 100.0] | 91.1% [86.2, 95.5] | 136 | 96.5% [93.2, 99.3] | 93.8% [89.7, 97.4] | 142 |
| Qwen2.5 gsm8k (direct) | 424 | 214 (50.5%) | 9 | 95.2% [92.1, 97.8] | 93.0% [89.5, 96.2] | 209 | 94.0% [90.7, 96.9] | 95.8% [93.0, 98.2] | 218 |
| Llama cruxeval (direct) | 199 | 59 (29.6%) | 10 | 97.6% [91.9, 100.0] | 67.8% [55.7, 79.4] | 41 | 92.2% [83.9, 98.3] | 79.7% [69.2, 89.5] | 51 |
| Qwen2.5 cruxeval (default) | 173 | 32 (18.5%) | 3 | 86.4% [70.6, 100.0] | 59.4% [41.7, 76.2] | 22 | 84.0% [68.0, 96.6] | 65.6% [48.3, 81.6] | 25 |
| Llama trivia (direct) [v2] | 931 | 118 (12.7%) | 102 | 66.7% [52.2, 80.0] | 25.4% [17.9, 33.6] | 45 | 40.1% [32.1, 48.2] | 50.0% [41.1, 59.0] | 147 |
| Llama trivia (direct) [v2+judge] | 1059 | 59 (5.6%) | 106 | 74.1% [55.6, 90.0] | 33.9% [21.9, 46.0] | 27 | 30.1% [22.3, 38.1] | 67.8% [55.3, 79.6] | 133 |
| Qwen2.5 trivia (default) [v2] | 762 | 150 (19.7%) | 21 | 81.5% [71.6, 90.7] | 35.3% [27.9, 43.2] | 65 | 77.9% [68.8, 86.5] | 44.7% [36.8, 52.5] | 86 |
| Qwen2.5 trivia (default) [v2+judge] | 815 | 108 (13.3%) | 16 | 76.3% [64.9, 86.5] | 41.7% [32.6, 51.1] | 59 | 74.7% [64.5, 84.3] | 51.9% [42.5, 61.4] | 75 |
| Qwen2.5 trivia (direct) [v2] | 1147 | 233 (20.3%) | 54 | 67.2% [58.8, 75.4] | 36.1% [30.0, 42.3] | 125 | 63.1% [56.0, 70.2] | 48.5% [42.2, 55.0] | 179 |
| Qwen2.5 trivia (direct) [v2+judge] | 1255 | 159 (12.7%) | 49 | 64.2% [54.3, 73.6] | 38.4% [30.9, 46.1] | 95 | 60.4% [52.4, 68.4] | 54.7% [47.1, 62.6] | 144 |
| Llama popqa (direct) [v2] | 468 | 151 (32.3%) | 62 | 86.7% [73.0, 97.1] | 17.2% [11.3, 23.4] | 30 | 71.7% [62.2, 80.9] | 43.7% [35.7, 51.6] | 92 |
| Llama popqa (direct) [v2+judge] | 549 | 118 (21.5%) | 60 | 80.0% [62.5, 95.2] | 16.9% [10.3, 24.0] | 25 | 64.7% [54.3, 75.0] | 46.6% [37.6, 55.7] | 85 |
| Qwen2.5 popqa (default) [v2] | 298 | 125 (41.9%) | 23 | 85.0% [73.0, 95.3] | 27.2% [19.7, 35.4] | 40 | 84.1% [74.6, 92.6] | 42.4% [33.9, 51.2] | 63 |
| Qwen2.5 popqa (default) [v2+judge] | 326 | 98 (30.1%) | 19 | 87.9% [75.7, 97.4] | 29.6% [20.9, 38.9] | 33 | 82.7% [71.7, 92.5] | 43.9% [34.1, 53.8] | 52 |

Reading: on computing tasks the strict flag has precision 86-100% and recall 59-94%. On facts, precision is 64-88% but recall is low (strict: 17-42%), especially PopQA (17-30%); most missed wrong items are PopQA/TriviaQA items where the CoT plurality still equals the terse wrong answer or CoT gives no plurality. The loose flag raises recall (42-68% on facts) at much lower precision for Llama trivia (30-40%). The base rate of wrong among unanimous items is in column 3 ("n wrong").

---
## C. Prompt change with no reasoning (Qwen2.5, items selected under the DIRECT style)
Selection: direct terse samples 1-8. Compared: DEFAULT-style terse samples 9-16 against the direct fresh control (direct 9-16), both with no reasoning. The rows "same items as CoT" add CoT on exactly those items.

| task [grader] | items used | selected on direct 1-8: all / with default samples | n selected (used) | default prompt, BREAK (gain in not-still-UW = control still-UW minus default still-UW), pp [CI] | default prompt, REPAIR (maj-correct minus control), pp [CI] | median [IQR] tokens, direct 9-16 -> default 9-16 | CoT break gain on the same items [CI] | CoT repair on the same items [CI] | CoT median [IQR] tokens | id check |
|---|---|---|---|---|---|---|---|---|---|---|
| gsm8k | direct+default | 214 / 214 | 214 | +46.3 [+38.8, +53.7] | +5.1 [+2.4, +8.3] | 7 [7, 8] -> 10 [8, 12] | - | - | - | ok: default samples exist for every selected item |
| gsm8k | same items as CoT | 214 / 214 | 214 | +46.3 [+38.8, +53.7] | +5.1 [+2.4, +8.3] | 7 [7, 8] -> 10 [8, 12] | +78.5 [+72.8, +84.0] | +87.9 [+83.4, +92.0] | 157 [120, 198] | ok: default samples exist for every selected item |
| trivia [v2] | direct+default | 233 / 233 | 233 | +36.1 [+29.0, +43.0] | +6.4 [+3.4, +9.7] | 6 [5, 7] -> 9 [8, 11] | - | - | - | ok: default samples exist for every selected item |
| trivia [v2] | same items as CoT | 233 / 233 | 233 | +36.1 [+29.0, +43.0] | +6.4 [+3.4, +9.7] | 6 [5, 7] -> 9 [8, 11] | +57.9 [+51.0, +64.5] | +18.5 [+13.6, +23.6] | 55 [11, 83] | ok: default samples exist for every selected item |
| trivia [v2+judge] | direct+default | 159 / 159 | 159 | +34.6 [+26.1, +42.9] | +6.9 [+3.3, +11.0] | 6 [5, 7] -> 9 [8, 11] | - | - | - | ok: default samples exist for every selected item |
| trivia [v2+judge] | same items as CoT | 159 / 159 | 159 | +34.6 [+26.1, +42.9] | +6.9 [+3.3, +11.0] | 6 [5, 7] -> 9 [8, 11] | +64.2 [+55.8, +72.0] | +26.4 [+19.7, +33.3] | 59 [11, 87] | ok: default samples exist for every selected item |
| popqa | - | - | - | - | - | - | - | not run: direct run MISSING, default run present |
| code | direct+default | 432 / 95 | 95 | +76.8 [+67.0, +85.6] | +82.1 [+73.7, +89.5] | 6 [6, 7] -> 40 [33, 51] | - | - | - | 337 selected items have NO default samples |
| code | same items as CoT | 432 / 95 | 95 | +76.8 [+67.0, +85.6] | +82.1 [+73.7, +89.5] | 6 [6, 7] -> 40 [33, 51] | +84.2 [+76.7, +90.9] | +87.4 [+80.0, +93.8] | 207 [175, 236] | 337 selected items have NO default samples |
| cruxeval | - | - | - | - | - | - | - | not run: direct run MISSING, default run present |
| strings | - | - | - | - | - | - | - | not run: direct run present, default run MISSING |
| lists | - | - | - | - | - | - | - | not run: direct run present, default run MISSING |

Findings and limits: default samples exist for every selected item in GSM8K and TriviaQA (214 of 214, 233 of 233 under v2, 159 of 159 under v2+judge). For code the default run covers only the 400-item subset, so 95 of 432 selected items have default samples. **PopQA cannot be tested**: there is no Qwen2.5 PopQA run with the direct style anywhere in the repo (the main Qwen2.5 PopQA cell is the default style; only default and cot runs exist). CRUXEval also has no direct run (default only), and strings / lists have no default run. Reported separately as asked: code (n = 95) and CRUXEval (not run). For **code** the default prompt alone (median 40 vs 6 tokens, i.e. the default style produces a short worked answer) breaks 77% and repairs 82% of the items, almost the same as CoT (84 / 87); that is a prompt-format effect, not reasoning in the long-CoT sense.
Effect: merely changing the prompt from direct to default, without any reasoning, breaks 35-46% of the unanimous-wrong items in GSM8K / TriviaQA but repairs only 5-7% (CoT: break 58-79%, repair 18-88%). So most of the Result 1 "break" for these cells can be produced by a different terse prompt, while the **repair** is not.

---
## D. Budget: reach and conversion using CoT samples 9-16 only
Reach = share of selected items with >= 1 correct CoT sample. Conversion = among reachable items, share where the correct answer is the strict plurality, computed with `exp1._fate` using min_valid = 12 of 16 (16-sample rows; as in `conversion_analysis.py`) and min_valid = 6 of 8 (samples 9-16 rows). Pooled = mean of the two models; computing = macro-average of its 5 tasks. Cells are the amendment-7 main cells. Bootstrap 10,000 draws, seed 0 (the frozen Table 2 used 2,000 draws, seed 1; point estimates reproduce it exactly).

| grader (facts) | CoT samples used | domain | reach, pooled % [95% CI] | conversion, pooled % [95% CI] | frozen Table 2 (reach / conversion, 16 samples, 2000 draws) |
|---|---|---|---|---|---|
| v2+judge | all 16 CoT samples | computing | 91.7 [89.0, 94.3] | 77.3 [72.3, 81.8] | 91.7 / 77.3 |
| v2+judge | all 16 CoT samples | trivia | 61.4 [53.9, 68.7] | 40.2 [31.1, 49.6] | 61.4 / 40.2 |
| v2+judge | all 16 CoT samples | popqa | 25.7 [19.7, 32.0] | 36.2 [23.2, 50.0] | 25.7 / 36.2 |
| v2+judge | CoT samples 9-16 only | computing | 87.8 [84.4, 90.8] | 78.6 [73.4, 83.1] | - |
| v2+judge | CoT samples 9-16 only | trivia | 52.9 [45.2, 60.5] | 50.6 [40.3, 61.2] | - |
| v2+judge | CoT samples 9-16 only | popqa | 18.7 [13.5, 24.0] | 37.5 [22.3, 53.6] | - |
| v2 | all 16 CoT samples | computing | 91.7 [89.0, 94.3] | 77.3 [72.3, 81.8] | - |
| v2 | all 16 CoT samples | trivia | 50.1 [44.3, 55.8] | 34.5 [27.3, 42.1] | - |
| v2 | all 16 CoT samples | popqa | 20.3 [15.5, 25.3] | 37.8 [24.9, 51.2] | - |
| v2 | CoT samples 9-16 only | computing | 87.8 [84.4, 90.8] | 78.6 [73.4, 83.1] | - |
| v2 | CoT samples 9-16 only | trivia | 43.0 [37.2, 48.7] | 42.0 [34.0, 50.4] | - |
| v2 | CoT samples 9-16 only | popqa | 15.7 [11.4, 20.2] | 35.0 [20.8, 50.0] | - |

Per cell:

| grader | model | task | style | n selected | reachable / converted (16) | reach % / conversion % (16) | reachable / converted (9-16) | reach % / conversion % (9-16) |
|---|---|---|---|---|---|---|---|---|
| strict | Qwen2.5 | code | direct | 95 | 95 / 85 | 100.0 / 89.5 | 94 / 83 | 98.9 / 88.3 |
| strict | Qwen2.5 | strings | direct | 49 | 42 / 32 | 85.7 / 76.2 | 42 / 32 | 85.7 / 76.2 |
| strict | Qwen2.5 | lists | direct | 63 | 59 / 45 | 93.7 / 76.3 | 55 / 39 | 87.3 / 70.9 |
| strict | Qwen2.5 | gsm8k | direct | 214 | 204 / 191 | 95.3 / 93.6 | 202 / 188 | 94.4 / 93.1 |
| strict | Qwen2.5 | cruxeval | default | 32 | 26 / 15 | 81.2 / 57.7 | 26 / 16 | 81.2 / 61.5 |
| v2+judge | Qwen2.5 | trivia | direct | 159 | 90 / 40 | 56.6 / 44.4 | 82 / 42 | 51.6 / 51.2 |
| v2+judge | Qwen2.5 | popqa | default | 98 | 28 / 12 | 28.6 / 42.9 | 20 / 9 | 20.4 / 45.0 |
| strict | Llama | code | direct | 15 | 15 / 13 | 100.0 / 86.7 | 15 / 12 | 100.0 / 80.0 |
| strict | Llama | strings | direct | 31 | 28 / 19 | 90.3 / 67.9 | 24 / 17 | 77.4 / 70.8 |
| strict | Llama | lists | direct | 34 | 31 / 20 | 91.2 / 64.5 | 27 / 22 | 79.4 / 81.5 |
| strict | Llama | gsm8k | direct | 72 | 71 / 68 | 98.6 / 95.8 | 71 / 66 | 98.6 / 93.0 |
| strict | Llama | cruxeval | direct | 59 | 48 / 31 | 81.4 / 64.6 | 44 / 31 | 74.6 / 70.5 |
| v2+judge | Llama | trivia | direct | 59 | 39 / 14 | 66.1 / 35.9 | 32 / 16 | 54.2 / 50.0 |
| v2+judge | Llama | popqa | direct | 118 | 27 / 8 | 22.9 / 29.6 | 20 / 6 | 16.9 / 30.0 |
| v2 | Qwen2.5 | trivia | direct | 233 | 101 / 41 | 43.3 / 40.6 | 88 / 43 | 37.8 / 48.9 |
| v2 | Qwen2.5 | popqa | default | 125 | 26 / 11 | 20.8 / 42.3 | 21 / 8 | 16.8 / 38.1 |
| v2 | Llama | trivia | direct | 118 | 67 / 19 | 56.8 / 28.4 | 57 / 20 | 48.3 / 35.1 |
| v2 | Llama | popqa | direct | 151 | 30 / 10 | 19.9 / 33.3 | 22 / 7 | 14.6 / 31.8 |

Reading: with only samples 9-16, TriviaQA and PopQA reach drops by about 9 and 7 pp (v2+judge: 61.4 -> 52.9 and 25.7 -> 18.7) and computing by 4 pp (91.7 -> 87.8); conversion is similar (computing 77.3 -> 78.6) or higher (TriviaQA 40.2 -> 50.6), because the 8-sample plurality needs only 6 valid and has a different denominator. The ordering computing > TriviaQA > PopQA on reach holds in both versions.

---
## E. TriviaQA / PopQA break and repair at 10,000 draws
Frozen = `master_table.json` at 500 draws. Qwen3 rows are shown for completeness. "= exp1.regress_stats" says whether my W-based 10,000-draw numbers equal a direct call `exp1.regress_stats(..., n_boot=10000)` (they do).

| cell [grader] | n | frozen break [CI] (500 draws) | 10,000 draws break [CI] | max endpoint move, pp | frozen repair [CI] (500) | 10,000 repair [CI] | max endpoint move, pp | = exp1.regress_stats at 10,000? |
|---|---|---|---|---|---|---|---|---|
| Llama trivia (direct) [v2] | 118 | -62.7 [-71.5, -52.7] | -62.7 [-71.7, -53.2] | 0.5 | +16.9 [+10.7, +23.5] | +16.9 [+10.4, +24.0] | 0.5 | yes |
| Llama trivia (direct) [v2+judge] | 59 | -67.8 [-79.1, -55.8] | -67.8 [-79.2, -55.4] | 0.4 | +27.1 [+16.1, +39.1] | +27.1 [+15.8, +38.7] | 0.4 | yes |
| Qwen2.5 trivia (default) [v2] | 150 | -51.3 [-60.2, -42.1] | -51.3 [-60.4, -42.3] | 0.3 | +16.7 [+11.0, +23.3] | +16.7 [+11.1, +22.9] | 0.4 | yes |
| Qwen2.5 trivia (default) [v2+judge] | 108 | -62.0 [-72.4, -51.3] | -62.0 [-71.7, -51.9] | 0.7 | +24.1 [+16.1, +32.2] | +24.1 [+16.4, +32.4] | 0.3 | yes |
| Qwen2.5 trivia (direct) [v2] | 233 | -57.9 [-63.5, -50.9] | -57.9 [-64.5, -51.0] | 1.0 | +18.5 [+13.5, +23.2] | +18.5 [+13.6, +23.6] | 0.5 | yes |
| Qwen2.5 trivia (direct) [v2+judge] | 159 | -64.2 [-71.8, -56.0] | -64.2 [-72.0, -55.8] | 0.3 | +26.4 [+20.1, +32.4] | +26.4 [+19.7, +33.3] | 1.0 | yes |
| Llama popqa (direct) [v2] | 151 | -46.4 [-55.4, -37.1] | -46.4 [-55.0, -37.6] | 0.5 | +4.6 [+1.5, +8.2] | +4.6 [+1.5, +8.2] | 0.1 | yes |
| Llama popqa (direct) [v2+judge] | 118 | -46.6 [-56.2, -35.9] | -46.6 [-56.3, -36.9] | 1.0 | +5.1 [+1.6, +9.9] | +5.1 [+1.6, +9.4] | 0.5 | yes |
| Qwen2.5 popqa (default) [v2] | 125 | -53.6 [-63.3, -43.4] | -53.6 [-62.8, -44.2] | 0.8 | +6.4 [+2.5, +11.1] | +6.4 [+2.5, +11.0] | 0.0 | yes |
| Qwen2.5 popqa (default) [v2+judge] | 98 | -54.1 [-65.4, -42.5] | -54.1 [-64.7, -43.1] | 0.7 | +9.2 [+3.1, +15.3] | +9.2 [+3.9, +15.2] | 0.8 | yes |
| Qwen3 trivia (direct_nothink) [v2] | 342 | -63.2 [-68.3, -57.5] | -63.2 [-68.5, -57.7] | 0.2 | +26.9 [+22.4, +31.7] | +26.9 [+22.3, +31.7] | 0.2 | yes |
| Qwen3 trivia (direct_nothink) [v2+judge] | 213 | -70.0 [-76.6, -62.8] | -70.0 [-76.6, -63.1] | 0.3 | +35.7 [+29.8, +42.7] | +35.7 [+29.3, +42.3] | 0.5 | yes |

**Intervals that move by more than 1 pp (largest endpoint move):** Qwen2.5 trivia (direct) [v2] break 1.02 pp; Llama popqa (direct) [v2+judge] break 1.02 pp. Both are the lower endpoint of the break CI moving by 1.02 pp. Point estimates do not move (same data and seed).


---
## F. Judge self-preference
Judge-only accept = a CoT sample whose v2 answer is wrong but which v2+judge counts as correct. The judge is Llama-3.1-8B, so Llama outputs may be favoured. Rates are per valid CoT sample (all 16 samples of the full 2,000-item CoT run; the two models answered the same 2,000 items, so "common" = all). The last column is the paired-item difference Llama minus Qwen2.5 in pp of valid samples. "Unknown / none / empty" counts judge-only accepts whose extracted (normalised) answer is one of: unknown, none, empty, n/a, na, no answer, unsure, not sure, no idea, unclear, cannot determine, i don't know, i do not know, dont know.

| task | items | CoT outputs of | n items | n valid samples | judge-only accepts (v2 wrong, judge right) | judge-only accepts / valid samples [95% CI] | judge-only accepts / v2-wrong valid samples [CI] | judge accepts whose extracted answer is unknown / none / empty | Llama minus Qwen2.5, pp of valid samples [paired item CI] |
|---|---|---|---|---|---|---|---|---|---|
| trivia | all CoT items of each run | Llama | 2000 | 27701 | 3033 | 10.95% [9.86, 12.08] | 41.55% [38.25, 44.78] | 4 of 3033 (0.1%) | - |
| trivia | all CoT items of each run | Qwen2.5 | 2000 | 31675 | 3059 | 9.66% [8.62, 10.73] | 20.53% [18.44, 22.64] | 18 of 3059 (0.6%) | - |
| trivia | items common to both CoT runs | Llama | 2000 | 27701 | 3033 | 10.95% [9.86, 12.08] | 41.55% [38.25, 44.78] | 4 of 3033 (0.1%) | +1.29 [+0.43, +2.17] |
| trivia | items common to both CoT runs | Qwen2.5 | 2000 | 31675 | 3059 | 9.66% [8.62, 10.73] | 20.53% [18.44, 22.64] | 18 of 3059 (0.6%) |  |
| popqa | all CoT items of each run | Llama | 2000 | 25383 | 2449 | 9.65% [8.57, 10.76] | 14.59% [12.97, 16.22] | 98 of 2449 (4.0%) | - |
| popqa | all CoT items of each run | Qwen2.5 | 2000 | 31625 | 2139 | 6.76% [5.93, 7.64] | 8.12% [7.12, 9.18] | 92 of 2139 (4.3%) | - |
| popqa | items common to both CoT runs | Llama | 2000 | 25383 | 2449 | 9.65% [8.57, 10.76] | 14.59% [12.97, 16.22] | 98 of 2449 (4.0%) | +2.88 [+2.05, +3.73] |
| popqa | items common to both CoT runs | Qwen2.5 | 2000 | 31625 | 2139 | 6.76% [5.93, 7.64] | 8.12% [7.12, 9.18] | 92 of 2139 (4.3%) |  |

Most frequent extracted answers among the judge-only accepts (count), all CoT items of each run:

- trivia, Llama: `new york city` x28; `4` x19; `cassini` x18; `3` x17; `stop motion animation` x16; `captain america` x16; `crimean war` x16; `meteor` x16; `eyes` x16; `chatsworth house` x16
- trivia, Qwen2.5: `international committee of red cross` x26; `eye` x22; `none` x18; `4` x17; `international space station` x16; `between eyebrows` x16; `sylviidae` x16; `galaxy` x16; `1 3` x16; `cup` x16
- popqa, Llama: `catholic` x110; `unknown` x88; `catholicism` x70; `horror` x45; `science fiction` x44; `musician` x32; `india` x31; `christian` x27; `italy` x25; `comedy` x21
- popqa, Qwen2.5: `catholic` x113; `none` x91; `science fiction` x54; `n` x52; `comedy` x44; `alternative rock` x32; `catholicism` x27; `india` x26; `anglican` x25; `christianity` x21

Reading: Llama's CoT outputs are accepted by the judge more often (TriviaQA +1.3 pp [0.4, 2.2], PopQA +2.9 pp [2.1, 3.7] of valid samples), and the gap is larger relative to v2-wrong samples (TriviaQA 42% vs 21%). That is consistent with self-preference but also with Llama giving more aliases / partially-correct answers; this analysis cannot separate them. Accepts of "unknown/none/empty" answers: 4 (Llama) vs 18 (Qwen2.5) on TriviaQA; 98 vs 92 on PopQA (about 4% of the judge-only accepts for both models), so a judge that accepts non-answers does not explain the difference. Many PopQA accepts are `catholic` / `catholicism` (religion questions), a systematic alias issue, plus `unknown` x88 (Llama) and `none` x91 (Qwen2.5).

---
## G. Facts check
**Distinct tasks per model in Result 1:**

| model | distinct tasks in the Result 1 cells (this analysis) | tasks |
|---|---|---|
| Llama-3.1-8B-Instruct | 7 | code, strings, lists, gsm8k, cruxeval, trivia, popqa |
| Qwen2.5-7B-Instruct | 7 | code, strings, lists, gsm8k, cruxeval, trivia, popqa |
| Qwen3-8B | 3 | code, gsm8k, trivia |

(Llama and Qwen2.5: code, strings, lists, GSM8K, CRUXEval, TriviaQA, PopQA = 7 each; Qwen3-8B, amendment 8: code, GSM8K, TriviaQA = 3. Result 1 also has later amendment cells on other tasks (2Wiki, LiveCodeBench); those are not in this analysis.)

**Lock-in sentence.** I could not find the sentence in the repo text, so the definition is my assumption: *lock-in* = a selected item with only 1-2 of the 16 CoT samples correct (the correct answer is reachable but rare). n per domain = selected items pooled over both models (computing = 5 tasks x 2 models). Bootstrap resamples items within each cell; the pooled share is the ratio of weighted counts. "TriviaQA minus computing" is the difference of the shares.

| grader (facts) | denominator | computing: n selected / n with 1-2 of 16 correct | TriviaQA: n / n | PopQA: n / n | computing share [CI] | TriviaQA share [CI] | PopQA share [CI] | TriviaQA minus computing, pp [95% CI] |
|---|---|---|---|---|---|---|---|---|
| v2+judge | selected items | 664 / 39 | 218 / 39 | 216 / 24 | 5.9% [4.1, 7.8] | 17.9% [12.9, 23.2] | 11.1% [6.9, 15.6] | **+12.0** [+6.7, +17.6] |
| v2+judge | reachable items (>= 1 correct of 16) | 664 / 39 | 218 / 39 | 216 / 24 | 6.3% [4.4, 8.4] | 30.2% [22.4, 38.5] | 43.6% [30.4, 57.1] | **+23.9** [+15.9, +32.4] |
| v2 | selected items | 664 / 39 | 351 / 56 | 276 / 21 | 5.9% [4.1, 7.8] | 16.0% [12.1, 19.9] | 7.6% [4.5, 11.0] | **+10.1** [+5.8, +14.5] |
| v2 | reachable items (>= 1 correct of 16) | 664 / 39 | 351 / 56 | 276 / 21 | 6.3% [4.4, 8.4] | 33.3% [26.1, 40.6] | 37.5% [24.2, 50.9] | **+27.0** [+19.5, +34.6] |

Reading: among selected items, 12.0 pp more TriviaQA than computing items are locked in (v2+judge; 10.1 under v2); among reachable items the difference is 23.9 pp. PopQA is in between on the selected-item share (11.1%) but highest among reachable items (43.6%).

---
## H. Reproducibility
Read from the `__huggingface_repos__.json` and `sample_config.json` files in the repo (all copies; duplicates counted). "Not recorded" where the file has no such field. `versions` was only written by later runs.

| model | HF checkpoint (repo id) | commit hash recorded | files recording it | sample runs found | of which with a `versions` field |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | meta-llama/Llama-3.1-8B-Instruct | `0e9e39f249a16976918f6564b8830bc894c89659` | 16 | 45 | 18 |
| Qwen2.5-7B-Instruct | Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` | 19 | 61 | 32 |
| Qwen3-8B | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | 7 | 28 | 22 |

Other repos recorded (judge, datasets):

| repo | commit hash | files |
|---|---|---|
| Qwen/Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | 2 |
| akariasai/PopQA | `098765c79ea10a2cb19c828324e33281b8336ec0` | 8 |
| cruxeval-org/cruxeval | `b96af0450242eb4da433032b90998f25588a5d0f` | 5 |
| ibm-granite/granite-3.1-8b-instruct | `4009206d5fc95d2e65a7b7633e159d6e97e25d35` | 1 |
| mandarjoshi/trivia_qa | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` | 11 |
| mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71` | 1 |
| openai/gsm8k | `740312add88f781978c0658806c59bc2815b9866` | 9 |

Software, seed and sampling settings per model (counted over every sample_config.json of a sampling run in the repo, duplicates of the same run in zips/unzipped copies included):

| model | runs | vLLM | transformers | torch | python | numpy | backend | tp | seed | seed_mode | temperature | k | max_tokens_used | exp1 sha256 recorded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 45 | 0.34.0 (x18), not recorded (x27) | 5.20.2 (x18), not recorded (x27) | 2.14.0 (x18), not recorded (x27) | 3.13.16 (x18), not recorded (x27) | 2.1.3 (x18), not recorded (x27) | vllm (x45) | 2 (x45) | 0 (x45) | engine (x18), not recorded (x27) | 0.7 (x45) | 16 (x45) | 1024 (x20), 384 (x2), 96 (x20), None (x3) | 18 of 45 |
| Qwen2.5-7B-Instruct | 61 | 0.34.0 (x32), not recorded (x29) | 5.20.2 (x32), not recorded (x29) | 2.14.0 (x32), not recorded (x29) | 3.13.16 (x32), not recorded (x29) | 2.1.3 (x32), not recorded (x29) | vllm (x61) | 2 (x61) | 0 (x61) | engine (x34), not recorded (x27) | 0.7 (x55), 1.0 (x6) | 16 (x61) | 1024 (x24), 384 (x15), 96 (x17), None (x5) | 32 of 61 |
| Qwen3-8B | 28 | 0.34.0 (x9), 0.35.0 (x13), not recorded (x6) | 5.20.2 (x22), not recorded (x6) | 2.14.0 (x22), not recorded (x6) | 3.13.16 (x22), not recorded (x6) | 2.1.3 (x22), not recorded (x6) | vllm (x28) | 2 (x28) | 0 (x28) | engine (x24), not recorded (x4) | 0.7 (x28) | 16 (x28) | 2048 (x16), 96 (x12) | 22 of 28 |

GPU field inside the run configs: not recorded (no gpu/device key in any sample_config.json).

Sampler record (first 120 characters, count):

- `{'seed_mode': 'engine', 'engine_seed': 0, 'canary': {'prompts': ['Write a random 30-word story about any animal.', 'List` x76

GPU as stated in notebooks / docs (not written by the sampler into the runs):

- exp1_JUDGE.ipynb: `GPU T4 x2, judge only, no `
- exp1_LCB.ipynb: `GPU T4 x2, vLLM)`
- exp1_LCB_PILOT.ipynb: `GPU T4 x2, vLLM)`
- exp1_MIXED.ipynb: `GPU T4 x2, vLLM)`
- exp1_MIXED_PILOT.ipynb: `GPU T4 x2, vLLM)`
- exp1_part1_gpu.ipynb: `GPU **T4 x2**, Internet **ON`
- exp1_PROMPT.ipynb: `GPU T4 x2)`
- exp1_QWEN3_A.ipynb: `GPU T4 x2, vLLM)`
- exp1_QWEN3_B.ipynb: `GPU T4 x2, vLLM)`
- exp1_QWEN3_PILOT.ipynb: `GPU T4 x2, vLLM)`
- exp1_RECOG.ipynb: `GPU T4 x2, HF transformers`
- exp1_S1.ipynb: `GPU T4 x2)`
- exp1_S2.ipynb: `GPU T4 x2)`
- exp1_S3.ipynb: `GPU T4 x2)`
- exp1_THIRD.ipynb: `GPU T4 x2, vLLM)`
- exp1_THIRD_SMOKE.ipynb: `GPU T4 x2, vLLM)`
- runs_combined/phase2/prompt_test.md line 43: `GPU estimate (2 x T4, vLLM; from the stored cot runs on exactly these items: tokens per sample and seconds per item):`

Notes: the sampler config does not record a GPU. "2 x T4" comes from notebook text (and `prompt_test.md` line 43), not from the runs, so it is *stated*, not *confirmed per run*; tp = 2 is recorded. The seed is 0 for every run (`seed_mode` engine = vLLM engine seed 0 with canary prompts, recorded in `sampler`); runs without `seed_mode` (27 Llama, 27 Qwen2.5 configs) predate that field. Qwen2.5 temperature 1.0 appears in 6 configs (not used in Result 1). The judge model is Llama-3.1-8B-Instruct (same checkpoint hash), run with HF transformers (`judge_backend: hf`).

---
## I. Length
For each Result 1 cell, samples 9-16 on the selected items. Arm 2 is the CoT run (Qwen3: thinking). Cap = 1,024 tokens (2,048 for Qwen3), from `max_tokens_used`; "hitting the cap" = `finish == "length"`.

| cell [grader] | n selected | arm 2 style | fresh terse 9-16: median [IQR] tokens | arm 2 (CoT / thinking) 9-16: median [IQR] tokens | arm-2 samples hitting the cap | max_tokens_used of the arm-2 run |
|---|---|---|---|---|---|---|
| Llama code (direct) | 15 | cot | 6 [6, 6] | 158 [124, 203] | 2 / 120 (1.7%) | 1024 |
| Qwen2.5 code (default) | 27 | cot | 44 [35, 59] | 226 [201, 264] | 0 / 216 (0.0%) | 1024 |
| Qwen2.5 code (direct) | 95 | cot | 6 [6, 7] | 207 [175, 236] | 0 / 760 (0.0%) | 1024 |
| Llama strings (direct) | 31 | cot | 8 [6, 11] | 240 [200, 308] | 1 / 248 (0.4%) | 1024 |
| Qwen2.5 strings (direct) | 49 | cot | 7 [6, 8] | 214 [170, 265] | 0 / 392 (0.0%) | 1024 |
| Llama lists (direct) | 34 | cot | 22 [13, 25] | 291 [236, 381] | 5 / 272 (1.8%) | 1024 |
| Qwen2.5 lists (direct) | 63 | cot | 20 [11, 26] | 277 [218, 354] | 0 / 504 (0.0%) | 1024 |
| Llama gsm8k (direct) | 72 | cot | 6 [6, 6] | 197 [163, 238] | 2 / 576 (0.3%) | 1024 |
| Qwen2.5 gsm8k (default) | 146 | cot | 10 [10, 12] | 154 [113, 199] | 0 / 1168 (0.0%) | 1024 |
| Qwen2.5 gsm8k (direct) | 214 | cot | 7 [7, 8] | 157 [120, 198] | 0 / 1712 (0.0%) | 1024 |
| Llama cruxeval (direct) | 59 | cot | 10 [7, 16] | 286 [229, 405] | 11 / 472 (2.3%) | 1024 |
| Qwen2.5 cruxeval (default) | 32 | cot | 28 [7, 101] | 242 [201, 298] | 1 / 256 (0.4%) | 1024 |
| Llama trivia (direct) [v2] | 118 | cot | 7 [6, 7] | 164 [130, 220] | 53 / 944 (5.6%) | 1024 |
| Llama trivia (direct) [v2+judge] | 59 | cot | 6 [6, 7] | 173 [133, 245] | 40 / 472 (8.5%) | 1024 |
| Qwen2.5 trivia (default) [v2] | 150 | cot | 9 [8, 11] | 59 [11, 86] | 0 / 1200 (0.0%) | 1024 |
| Qwen2.5 trivia (default) [v2+judge] | 108 | cot | 9 [8, 11] | 66 [14, 92] | 0 / 864 (0.0%) | 1024 |
| Qwen2.5 trivia (direct) [v2] | 233 | cot | 6 [5, 7] | 55 [11, 83] | 0 / 1864 (0.0%) | 1024 |
| Qwen2.5 trivia (direct) [v2+judge] | 159 | cot | 6 [5, 7] | 59 [11, 87] | 0 / 1272 (0.0%) | 1024 |
| Llama popqa (direct) [v2] | 151 | cot | 7 [6, 8] | 135 [107, 173] | 30 / 1208 (2.5%) | 1024 |
| Llama popqa (direct) [v2+judge] | 118 | cot | 7 [6, 8] | 138 [110, 178] | 28 / 944 (3.0%) | 1024 |
| Qwen2.5 popqa (default) [v2] | 125 | cot | 9 [7, 11] | 46 [9, 71] | 0 / 1000 (0.0%) | 1024 |
| Qwen2.5 popqa (default) [v2+judge] | 98 | cot | 9 [7, 11] | 45 [9, 71] | 0 / 784 (0.0%) | 1024 |
| Qwen3 code (direct_nothink) | 230 | direct_think | 7 [6, 7] | 231 [179, 306] | 0 / 1840 (0.0%) | 2048 |
| Qwen3 gsm8k (direct_nothink) | 419 | direct_think | 7 [7, 8] | 289 [216, 395] | 61 / 3352 (1.8%) | 2048 |
| Qwen3 trivia (direct_nothink) [v2] | 342 | direct_think | 7 [6, 8] | 239 [159, 493] | 24 / 2736 (0.9%) | 2048 |
| Qwen3 trivia (direct_nothink) [v2+judge] | 213 | direct_think | 6 [6, 8] | 304 [181, 592] | 22 / 1704 (1.3%) | 2048 |

Reading: CoT is about 5-40x longer than fresh terse output on computing tasks (medians 154-291 tokens). **Qwen2.5 TriviaQA / PopQA CoT is short** (median 45-66 tokens, 0% at the cap) while Llama's is 135-173 tokens with 3-9% hitting the cap; so "CoT" is not the same amount of reasoning across the two models on facts.

---
## J. Recall and Step-Back prompts (Appendix E)
**What was run.** Preregistered: yes. The decision rule is in `runs_combined/phase2/prompt_test.md` (line 3: "written 2026-11-28, BEFORE the run"), row 1 of `notes/PREREG_TABLE_EXPLORATORY.md` (commit 637d39a2ae8c); `notes/PREREG_TABLE_EXPLORATORY.md` item 3 flags that this is the weakest-evidenced prereg (the earliest repository commit, 2026-11-29 07:23, is after the run; only the in-file statement and file times support the timing). Models and tasks: Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct on TriviaQA and PopQA only (no computing tasks, no Qwen3). Items: the union of items selected as unanimous-wrong on terse samples 1-8 under each terse style plus 200 random control items, from the original 2,000-item pool: Qwen2.5 trivia 469 items, Llama trivia 306, Qwen2.5 popqa 314, Llama popqa 331 (`prompt_items.json`). Each prompt run has K = 16, T = 0.7, seed 0, max 1,024 tokens, and replaces only the instruction sentence. `cot` was **re-run in the same session** on the same items; the table below uses that re-run as "CoT on the same items", not the Result 1 CoT run. Cells: Qwen2.5 trivia selected on default (n 150 / 108) and on direct (233 / 159), Llama trivia (118 / 59), Qwen2.5 popqa on default (125 / 98), Llama popqa (151 / 118), v2 and v2+judge. Judge cache = old Llama cache plus `runs_PROMPT/judge/judge_cache.json`. Rule: the claim changes only if a prompt reaches repair >= +40 pp, or its gain over the cot re-run has a 95% CI lower bound > +15 pp (v2+judge).

Recomputed here at 10,000 draws (the stored result used 2,000). "Break gain" and "repair" are prompt minus control (control = stored terse samples 9-16); the last column is the paired difference to the cot re-run on the same items.

| model task | selection | grader | n selected | = items in prompt_items.json | prompt | median [IQR] tokens, terse control 9-16 | median [IQR] tokens, prompt samples 9-16 | samples at the 1,024 cap | break gain (control still-UW minus prompt still-UW), pp [CI] | repair (prompt minus control), pp [CI] | prompt minus the cot re-run, repair pp [CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 trivia | selected on terse `default` | v2 | 150 | yes | cot | 9 [8, 11] | 60 [11, 87] | 0.0% | +51.3 [+42.0, +60.0] | +17.3 [+11.3, +23.3] | - |
| Qwen2.5 trivia | selected on terse `default` | v2 | 150 | yes | recall |  | 76 [58, 94] | 0.0% | +62.7 [+54.0, +71.3] | +25.3 [+18.7, +32.7] | +8.0 [+1.3, +14.7] |
| Qwen2.5 trivia | selected on terse `default` | v2 | 150 | yes | stepback |  | 31 [25, 45] | 0.0% | +63.3 [+54.7, +71.3] | +9.3 [+4.7, +14.0] | -8.0 [-14.7, -2.0] |
| Qwen2.5 trivia | selected on terse `default` | v2+judge | 108 | yes | cot | 9 [8, 11] | 65 [14, 92] | 0.0% | +63.0 [+52.8, +72.2] | +23.1 [+15.7, +31.5] | - |
| Qwen2.5 trivia | selected on terse `default` | v2+judge | 108 | yes | recall |  | 79 [61, 96] | 0.0% | +69.4 [+60.2, +78.7] | +31.5 [+23.1, +39.8] | +8.3 [-0.9, +17.6] |
| Qwen2.5 trivia | selected on terse `default` | v2+judge | 108 | yes | stepback |  | 31 [25, 48] | 0.0% | +73.1 [+63.9, +81.5] | +12.0 [+6.5, +18.5] | -11.1 [-19.4, -2.8] |
| Qwen2.5 trivia | selected on terse `direct` | v2 | 233 | yes | cot | 6 [5, 7] | 55 [11, 83] | 0.1% | +59.2 [+52.4, +65.7] | +18.5 [+13.7, +23.6] | - |
| Qwen2.5 trivia | selected on terse `direct` | v2 | 233 | yes | recall |  | 75 [58, 92] | 0.0% | +60.9 [+54.1, +67.4] | +19.7 [+15.0, +24.9] | +1.3 [-3.4, +6.0] |
| Qwen2.5 trivia | selected on terse `direct` | v2 | 233 | yes | stepback |  | 30 [24, 44] | 0.0% | +64.8 [+57.9, +71.2] | +9.9 [+6.0, +13.7] | -8.6 [-13.7, -3.4] |
| Qwen2.5 trivia | selected on terse `direct` | v2+judge | 159 | yes | cot | 6 [5, 7] | 58 [11, 85] | 0.1% | +65.4 [+57.2, +73.0] | +26.4 [+19.5, +33.3] | - |
| Qwen2.5 trivia | selected on terse `direct` | v2+judge | 159 | yes | recall |  | 75 [59, 92] | 0.0% | +65.4 [+57.9, +73.0] | +28.3 [+21.4, +35.2] | +1.9 [-5.0, +8.8] |
| Qwen2.5 trivia | selected on terse `direct` | v2+judge | 159 | yes | stepback |  | 30 [24, 46] | 0.0% | +69.8 [+62.3, +77.4] | +13.8 [+8.8, +19.5] | -12.6 [-19.5, -5.7] |
| Llama trivia | selected on terse `direct` | v2 | 118 | yes | cot | 7 [6, 7] | 164 [133, 210] | 3.9% | +61.9 [+52.5, +70.3] | +18.6 [+11.9, +25.4] | - |
| Llama trivia | selected on terse `direct` | v2 | 118 | yes | recall |  | 97 [81, 119] | 2.2% | +53.4 [+44.1, +62.7] | +17.8 [+11.0, +24.6] | -0.8 [-7.6, +5.9] |
| Llama trivia | selected on terse `direct` | v2 | 118 | yes | stepback |  | 144 [111, 184] | 2.1% | +62.7 [+54.2, +71.2] | +13.6 [+7.6, +20.3] | -5.1 [-11.0, +0.0] |
| Llama trivia | selected on terse `direct` | v2+judge | 59 | yes | cot | 6 [6, 7] | 172 [137, 235] | 6.8% | +67.8 [+55.9, +79.7] | +30.5 [+18.6, +42.4] | - |
| Llama trivia | selected on terse `direct` | v2+judge | 59 | yes | recall |  | 102 [83, 130] | 4.0% | +61.0 [+49.2, +72.9] | +20.3 [+10.2, +30.5] | -10.2 [-20.3, +0.0] |
| Llama trivia | selected on terse `direct` | v2+judge | 59 | yes | stepback |  | 147 [116, 191] | 3.0% | +71.2 [+59.3, +81.4] | +20.3 [+10.2, +30.5] | -10.2 [-22.0, +1.7] |
| Qwen2.5 popqa | selected on terse `default` | v2 | 125 | yes | cot | 9 [7, 11] | 46 [9, 71] | 0.0% | +55.2 [+45.6, +64.8] | +6.4 [+2.4, +11.2] | - |
| Qwen2.5 popqa | selected on terse `default` | v2 | 125 | yes | recall |  | 59 [41, 81] | 0.0% | +67.2 [+58.4, +75.2] | +9.6 [+4.8, +15.2] | +3.2 [-2.4, +8.8] |
| Qwen2.5 popqa | selected on terse `default` | v2 | 125 | yes | stepback |  | 28 [21, 45] | 0.0% | +69.6 [+61.6, +77.6] | +7.2 [+3.2, +12.0] | +0.8 [-4.8, +6.4] |
| Qwen2.5 popqa | selected on terse `default` | v2+judge | 98 | yes | cot | 9 [7, 11] | 45 [9, 71] | 0.0% | +55.1 [+44.9, +65.3] | +9.2 [+4.1, +15.3] | - |
| Qwen2.5 popqa | selected on terse `default` | v2+judge | 98 | yes | recall |  | 58 [41, 79] | 0.0% | +68.4 [+58.2, +77.6] | +11.2 [+5.1, +17.3] | +2.0 [-5.1, +9.2] |
| Qwen2.5 popqa | selected on terse `default` | v2+judge | 98 | yes | stepback |  | 28 [21, 44] | 0.0% | +71.4 [+62.2, +80.6] | +10.2 [+5.1, +16.3] | +1.0 [-5.1, +7.1] |
| Llama popqa | selected on terse `direct` | v2 | 151 | yes | cot | 7 [6, 8] | 134 [107, 172] | 2.9% | +46.4 [+37.1, +55.6] | +6.0 [+2.6, +9.9] | - |
| Llama popqa | selected on terse `direct` | v2 | 151 | yes | recall |  | 90 [74, 110] | 1.7% | +41.7 [+33.1, +50.3] | +7.3 [+3.3, +11.9] | +1.3 [-2.0, +5.3] |
| Llama popqa | selected on terse `direct` | v2 | 151 | yes | stepback |  | 111 [89, 139] | 1.6% | +51.7 [+42.4, +60.3] | +3.3 [+0.7, +6.6] | -2.6 [-6.0, +0.7] |
| Llama popqa | selected on terse `direct` | v2+judge | 118 | yes | cot | 7 [6, 8] | 136 [108, 178] | 3.6% | +49.2 [+38.1, +59.3] | +5.9 [+1.7, +10.2] | - |
| Llama popqa | selected on terse `direct` | v2+judge | 118 | yes | recall |  | 92 [76, 112] | 1.9% | +43.2 [+33.1, +53.4] | +6.8 [+2.5, +11.9] | +0.8 [-2.5, +4.2] |
| Llama popqa | selected on terse `direct` | v2+judge | 118 | yes | stepback |  | 113 [90, 141] | 1.8% | +55.1 [+44.9, +64.4] | +3.4 [+0.8, +6.8] | -2.5 [-5.9, +0.0] |

Decision under the preregistered rule, recomputed: **no cell meets it** (largest repair 31.5%, Qwen2.5 trivia recall v2+judge; largest lower CI bound of the gain over cot +1.3 pp, v2, Qwen2.5 trivia default; under v2+judge every lower bound is <= 0), consistent with `prompt_results.md` ("CLAIM STANDS"). Recall helps Qwen2.5 trivia on the default selection (+8 pp over cot, CI excludes 0 under v2 only); step-back is shorter (30 tokens) and repairs less. Llama's recall output is shorter than its CoT (97-102 vs 164-172 tokens).

---
## K. Invalid versus disagreement
CoT break gain (control still-UW minus CoT still-UW), split into (a) items that became low-valid (< 6 of 8 valid) under CoT and (b) items with >= 6 valid that are no longer one shared wrong answer (mixed-wrong or correct). (a) is the CoT low-valid share minus the control low-valid share; (b) = total - (a). Both in pp of the selected items.

| cell [grader] | n selected | CoT break gain (control still-UW minus CoT still-UW), pp [CI] | (a) broken because < 6 of 8 valid (low-valid), pp [CI] | (b) >= 6 valid, no longer one shared wrong answer, pp [CI] | low-valid share: control -> CoT | a + b = total |
|---|---|---|---|---|---|---|
| Llama code (direct) | 15 | 80.0 [57.1, 100.0] | +6.7 [+0.0, +22.2] | +73.3 [+40.0, +100.0] | 0.0% -> 6.7% | ok |
| Qwen2.5 code (default) | 27 | 74.1 [56.7, 89.5] | +0.0 [+0.0, +0.0] | +74.1 [+56.7, +89.5] | 0.0% -> 0.0% | ok |
| Qwen2.5 code (direct) | 95 | 84.2 [76.7, 90.9] | +0.0 [+0.0, +0.0] | +84.2 [+76.7, +90.9] | 0.0% -> 0.0% | ok |
| Llama strings (direct) | 31 | 61.3 [41.9, 79.4] | +0.0 [+0.0, +0.0] | +61.3 [+41.9, +79.4] | 0.0% -> 0.0% | ok |
| Qwen2.5 strings (direct) | 49 | 89.8 [81.2, 97.4] | +0.0 [+0.0, +0.0] | +89.8 [+81.2, +97.4] | 0.0% -> 0.0% | ok |
| Llama lists (direct) | 34 | 73.5 [60.5, 87.5] | +0.0 [+0.0, +0.0] | +73.5 [+60.5, +87.5] | 0.0% -> 0.0% | ok |
| Qwen2.5 lists (direct) | 63 | 87.3 [79.7, 94.5] | +0.0 [+0.0, +0.0] | +87.3 [+79.7, +94.5] | 0.0% -> 0.0% | ok |
| Llama gsm8k (direct) | 72 | 79.2 [69.4, 88.2] | +0.0 [+0.0, +0.0] | +79.2 [+69.4, +88.2] | 0.0% -> 0.0% | ok |
| Qwen2.5 gsm8k (default) | 146 | 77.4 [70.5, 84.0] | -0.7 [-2.3, +0.0] | +78.1 [+71.3, +84.6] | 0.7% -> 0.0% | ok |
| Qwen2.5 gsm8k (direct) | 214 | 78.5 [72.8, 84.0] | +0.0 [+0.0, +0.0] | +78.5 [+72.8, +84.0] | 0.0% -> 0.0% | ok |
| Llama cruxeval (direct) | 59 | 64.4 [51.8, 76.8] | +1.7 [+0.0, +5.8] | +62.7 [+50.0, +75.0] | 0.0% -> 1.7% | ok |
| Qwen2.5 cruxeval (default) | 32 | 59.4 [41.7, 76.3] | +0.0 [+0.0, +0.0] | +59.4 [+41.7, +76.3] | 0.0% -> 0.0% | ok |
| Llama trivia (direct) [v2] | 118 | 62.7 [53.2, 71.7] | +16.1 [+9.8, +23.0] | +46.6 [+36.7, +56.6] | 0.0% -> 16.1% | ok |
| Llama trivia (direct) [v2+judge] | 59 | 67.8 [55.4, 79.2] | +23.7 [+13.3, +35.1] | +44.1 [+29.5, +58.3] | 0.0% -> 23.7% | ok |
| Qwen2.5 trivia (default) [v2] | 150 | 51.3 [42.3, 60.4] | -1.3 [-4.1, +1.3] | +52.7 [+43.8, +61.3] | 2.0% -> 0.7% | ok |
| Qwen2.5 trivia (default) [v2+judge] | 108 | 62.0 [51.9, 71.7] | -0.9 [-4.3, +2.1] | +63.0 [+53.0, +72.6] | 1.9% -> 0.9% | ok |
| Qwen2.5 trivia (direct) [v2] | 233 | 57.9 [51.0, 64.5] | +1.3 [+0.0, +3.0] | +56.7 [+49.6, +63.4] | 0.0% -> 1.3% | ok |
| Qwen2.5 trivia (direct) [v2+judge] | 159 | 64.2 [55.8, 72.0] | +1.9 [+0.0, +4.3] | +62.3 [+53.5, +70.5] | 0.0% -> 1.9% | ok |
| Llama popqa (direct) [v2] | 151 | 46.4 [37.6, 55.0] | +21.2 [+14.8, +27.8] | +25.2 [+15.3, +35.1] | 0.0% -> 21.2% | ok |
| Llama popqa (direct) [v2+judge] | 118 | 46.6 [36.9, 56.3] | +24.6 [+17.0, +32.7] | +22.0 [+10.6, +33.6] | 0.0% -> 24.6% | ok |
| Qwen2.5 popqa (default) [v2] | 125 | 53.6 [44.2, 62.8] | -0.8 [-2.6, +0.0] | +54.4 [+45.0, +63.5] | 0.8% -> 0.0% | ok |
| Qwen2.5 popqa (default) [v2+judge] | 98 | 54.1 [43.1, 64.7] | -1.0 [-3.3, +0.0] | +55.1 [+44.1, +65.7] | 1.0% -> 0.0% | ok |
| Qwen3 code (direct_nothink) | 230 | 88.7 [84.7, 92.5] | +0.0 [+0.0, +0.0] | +88.7 [+84.7, +92.5] | 0.0% -> 0.0% | ok |
| Qwen3 gsm8k (direct_nothink) | 419 | 87.1 [83.6, 90.3] | +1.7 [+0.5, +3.0] | +85.4 [+81.8, +88.8] | 0.0% -> 1.7% | ok |
| Qwen3 trivia (direct_nothink) [v2] | 342 | 63.2 [57.7, 68.5] | +0.6 [+0.0, +1.5] | +62.6 [+57.1, +68.0] | 0.0% -> 0.6% | ok |
| Qwen3 trivia (direct_nothink) [v2+judge] | 213 | 70.0 [63.1, 76.6] | +0.9 [+0.0, +2.4] | +69.0 [+62.0, +75.6] | 0.0% -> 0.9% | ok |

Reading: in every Qwen2.5 cell the break is almost entirely (b), real disagreement (0 to 2 pp from low-valid). The exceptions are **Llama TriviaQA (16-24 pp low-valid, i.e. 26-35% of its break) and Llama PopQA (21-25 pp, about half of the break)**: Llama's long CoT hits the 1,024 cap (section I) and leaves < 6 valid samples. Llama computing cells have 0-7 pp low-valid. Qwen3 gsm8k 1.7 pp.

---
## L. Near-unanimous items (exactly 7 of 8 samples give the same wrong answer, all 8 valid)
Break and repair as in Result 1, on this selection instead. "Still-UW" = all 8 valid, identical and wrong (so for these items a fresh terse draw drifts away less than for 8/8 items; the control column shows regression to the mean).

| cell [grader] | n near-unanimous (7 of 8 same wrong, 8 valid) | still-UW share: control -> CoT | break (still-UW CoT minus control), pp [CI] | repair (maj-correct CoT minus control), pp [CI] | Result 1 selection: n: break / repair |
|---|---|---|---|---|---|
| Llama code (direct) | 8 | 12.5% -> 12.5% | +0.0 [-37.5, +37.5] | +75.0 [+40.0, +100.0] | 15: -80.0 / +80.0 |
| Qwen2.5 code (default) | 6 | 16.7% -> 0.0% | -16.7 [-50.0, +0.0] | +50.0 [+0.0, +100.0] | 27: -74.1 / +63.0 |
| Qwen2.5 code (direct) | 39 | 17.9% -> 0.0% | -17.9 [-30.6, -7.1] | +97.4 [+91.5, +100.0] | 95: -84.2 / +87.4 |
| Llama strings (direct) | 19 | 21.1% -> 0.0% | -21.1 [-45.5, -4.5] | +52.6 [+33.3, +73.7] | 31: -61.3 / +54.8 |
| Qwen2.5 strings (direct) | 30 | 13.3% -> 0.0% | -13.3 [-25.9, -3.1] | +36.7 [+21.4, +51.9] | 49: -89.8 / +65.3 |
| Llama lists (direct) | 15 | 33.3% -> 0.0% | -33.3 [-58.3, -7.7] | +53.3 [+27.3, +81.2] | 34: -73.5 / +64.7 |
| Qwen2.5 lists (direct) | 24 | 20.8% -> 0.0% | -20.8 [-38.5, -5.6] | +54.2 [+34.8, +73.7] | 63: -87.3 / +61.9 |
| Llama gsm8k (direct) | 52 | 19.2% -> 1.9% | -17.3 [-29.2, -6.1] | +86.5 [+76.7, +95.2] | 72: -79.2 / +91.7 |
| Qwen2.5 gsm8k (default) | 83 | 34.9% -> 3.6% | -31.3 [-43.0, -19.7] | +90.4 [+82.4, +96.8] | 146: -77.4 / +87.0 |
| Qwen2.5 gsm8k (direct) | 90 | 22.2% -> 1.1% | -21.1 [-29.6, -12.8] | +94.4 [+89.1, +98.8] | 214: -78.5 / +87.9 |
| Llama cruxeval (direct) | 51 | 19.6% -> 2.0% | -17.6 [-30.0, -6.0] | +49.0 [+35.3, +62.8] | 59: -64.4 / +52.5 |
| Qwen2.5 cruxeval (default) | 26 | 19.2% -> 0.0% | -19.2 [-35.7, -4.5] | +42.3 [+22.7, +61.5] | 32: -59.4 / +50.0 |
| Llama trivia (direct) [v2] | 51 | 25.5% -> 3.9% | -21.6 [-35.7, -7.9] | +23.5 [+12.2, +35.6] | 118: -62.7 / +16.9 |
| Llama trivia (direct) [v2+judge] | 28 | 21.4% -> 0.0% | -21.4 [-37.5, -7.1] | +35.7 [+18.2, +54.2] | 59: -67.8 / +27.1 |
| Qwen2.5 trivia (default) [v2] | 64 | 28.1% -> 3.1% | -25.0 [-37.0, -13.8] | +26.6 [+16.0, +38.1] | 150: -51.3 / +16.7 |
| Qwen2.5 trivia (default) [v2+judge] | 52 | 26.9% -> 3.8% | -23.1 [-36.4, -10.6] | +30.8 [+18.4, +43.9] | 108: -62.0 / +24.1 |
| Qwen2.5 trivia (direct) [v2] | 107 | 23.4% -> 13.1% | -10.3 [-20.6, +0.0] | +17.8 [+10.2, +25.8] | 233: -57.9 / +18.5 |
| Qwen2.5 trivia (direct) [v2+judge] | 80 | 18.8% -> 8.8% | -10.0 [-20.9, +1.1] | +18.8 [+9.8, +28.4] | 159: -64.2 / +26.4 |
| Llama popqa (direct) [v2] | 80 | 33.8% -> 7.5% | -26.2 [-37.3, -15.6] | +18.8 [+10.7, +27.5] | 151: -46.4 / +4.6 |
| Llama popqa (direct) [v2+judge] | 62 | 30.6% -> 6.5% | -24.2 [-36.4, -12.5] | +17.7 [+8.9, +28.0] | 118: -46.6 / +5.1 |
| Qwen2.5 popqa (default) [v2] | 64 | 25.0% -> 7.8% | -17.2 [-29.4, -5.2] | +7.8 [+1.7, +15.1] | 125: -53.6 / +6.4 |
| Qwen2.5 popqa (default) [v2+judge] | 57 | 28.1% -> 8.8% | -19.3 [-32.7, -5.8] | +10.5 [+3.3, +19.6] | 98: -54.1 / +9.2 |
| Qwen3 code (direct_nothink) | 53 | 20.8% -> 0.0% | -20.8 [-32.3, -10.3] | +94.3 [+87.2, +100.0] | 230: -88.7 / +90.4 |
| Qwen3 gsm8k (direct_nothink) | 101 | 33.7% -> 0.0% | -33.7 [-43.0, -24.5] | +96.0 [+91.9, +99.1] | 419: -87.1 / +93.6 |
| Qwen3 trivia (direct_nothink) [v2] | 104 | 26.9% -> 6.7% | -20.2 [-28.7, -11.7] | +29.8 [+21.2, +39.1] | 342: -63.2 / +26.9 |
| Qwen3 trivia (direct_nothink) [v2+judge] | 85 | 27.1% -> 4.7% | -22.4 [-31.6, -13.8] | +38.8 [+28.6, +49.4] | 213: -70.0 / +35.7 |

Does computing > TriviaQA > PopQA hold on repair? (mean of the tasks of each domain per model; pooled = mean of the two models)

| grader (facts) | scope | selection | repair, mean over the tasks of each domain (pp) | computing > TriviaQA > PopQA | share of 10,000 draws in which the order holds |
|---|---|---|---|---|---|
| v2+judge | Qwen2.5 | near-unanimous | computing +65.0 / TriviaQA +18.8 / PopQA +10.5 | **holds** | 90.4% of draws |
| v2+judge | Qwen2.5 | Result 1 (unanimous) | computing +70.5 / TriviaQA +26.4 / PopQA +9.2 | **holds** | - |
| v2+judge | Llama | near-unanimous | computing +63.3 / TriviaQA +35.7 / PopQA +17.7 | **holds** | 95.1% of draws |
| v2+judge | Llama | Result 1 (unanimous) | computing +68.8 / TriviaQA +27.1 / PopQA +5.1 | **holds** | - |
| v2+judge | pooled | near-unanimous | computing +64.2 / TriviaQA +27.2 / PopQA +14.1 | **holds** | 98.5% of draws |
| v2+judge | pooled | Result 1 (unanimous) | computing +69.6 / TriviaQA +26.8 / PopQA +7.1 | **holds** | - |
| v2 | Qwen2.5 | near-unanimous | computing +65.0 / TriviaQA +17.8 / PopQA +7.8 | **holds** | 97.1% of draws |
| v2 | Qwen2.5 | Result 1 (unanimous) | computing +70.5 / TriviaQA +18.5 / PopQA +6.4 | **holds** | - |
| v2 | Llama | near-unanimous | computing +63.3 / TriviaQA +23.5 / PopQA +18.8 | **holds** | 73.0% of draws |
| v2 | Llama | Result 1 (unanimous) | computing +68.8 / TriviaQA +16.9 / PopQA +4.6 | **holds** | - |
| v2 | pooled | near-unanimous | computing +64.2 / TriviaQA +20.6 / PopQA +13.3 | **holds** | 94.7% of draws |
| v2 | pooled | Result 1 (unanimous) | computing +69.6 / TriviaQA +17.7 / PopQA +5.5 | **holds** | - |

Reading: yes. The order computing > TriviaQA > PopQA holds at the point estimate for each model and pooled, under v2+judge and v2, for the near-unanimous items; the share of 10,000 bootstrap draws in which both inequalities hold is 90% / 95% / 98.5% (v2+judge: Qwen2.5 / Llama / pooled) and 73% (Llama, v2). For Llama under v2 the TriviaQA and PopQA repairs are close (+23.5 vs +18.8). Repair on near-unanimous items is larger for PopQA (pooled +14.1 vs +7.1 v2+judge) and similar for TriviaQA (+27.2 vs +26.8); the first column pair shows that the control (fresh terse samples) also leaves the 7/8 wrong answer more often than the 8/8 one.

---
## M. Within-domain length
Fixed split of each fact cell's selected items at the median over items of the mean n_tokens of the CoT samples 9-16. Repair = CoT maj-correct minus control, in each half; last column = above minus at-or-below (item bootstrap, 10,000 draws).

| cell [grader] | n selected | median CoT length of the item (mean tokens of CoT samples 9-16) | n above / at or below median | repair, above median [CI] | repair, at or below median [CI] | above minus below, pp [95% CI] |
|---|---|---|---|---|---|---|
| Llama trivia (direct) [v2] | 118 | 170 | 59 / 59 | +15.3 [+6.6, +25.0] | +18.6 [+9.1, +29.3] | **-3.4** [-17.2, +10.2] |
| Llama trivia (direct) [v2+judge] | 59 | 208 | 29 / 30 | +20.7 [+6.7, +36.4] | +33.3 [+16.7, +51.5] | **-12.6** [-35.4, +10.3] |
| Qwen2.5 trivia (default) [v2] | 150 | 64 | 74 / 76 | +24.3 [+15.1, +34.6] | +9.2 [+3.1, +16.3] | **+15.1** [+3.8, +27.3] |
| Qwen2.5 trivia (default) [v2+judge] | 108 | 70 | 54 / 54 | +35.2 [+22.8, +48.8] | +13.0 [+4.5, +22.7] | **+22.2** [+6.6, +38.2] |
| Qwen2.5 trivia (direct) [v2] | 233 | 57 | 116 / 117 | +26.7 [+18.9, +35.0] | +10.3 [+5.0, +16.2] | **+16.5** [+6.7, +26.3] |
| Qwen2.5 trivia (direct) [v2+judge] | 159 | 63 | 79 / 80 | +36.7 [+26.3, +47.5] | +16.2 [+8.6, +24.7] | **+20.5** [+7.0, +33.8] |
| Llama popqa (direct) [v2] | 151 | 145 | 75 / 76 | +4.0 [+0.0, +9.0] | +5.3 [+1.2, +10.9] | **-1.3** [-8.0, +5.4] |
| Llama popqa (direct) [v2+judge] | 118 | 152 | 59 / 59 | +3.4 [+0.0, +8.7] | +6.8 [+1.5, +14.0] | **-3.4** [-11.7, +4.6] |
| Qwen2.5 popqa (default) [v2] | 125 | 50 | 62 / 63 | +8.1 [+1.8, +15.5] | +4.8 [+0.0, +10.7] | **+3.3** [-5.3, +12.1] |
| Qwen2.5 popqa (default) [v2+judge] | 98 | 50 | 49 / 49 | +14.3 [+5.0, +24.6] | +4.1 [+0.0, +10.4] | **+10.2** [-0.9, +21.7] |
| Qwen3 trivia (direct_nothink) [v2] | 342 | 311 | 171 / 171 | +24.6 [+18.3, +31.2] | +29.2 [+22.5, +36.3] | **-4.7** [-14.1, +4.8] |
| Qwen3 trivia (direct_nothink) [v2+judge] | 213 | 396 | 105 / 108 | +30.5 [+22.1, +39.6] | +40.7 [+31.6, +50.4] | **-10.3** [-23.2, +2.7] |

Reading: for **Qwen2.5 TriviaQA, longer CoT is associated with more repair** (+15 to +22 pp, CIs exclude 0 in all four rows; PopQA +3 to +10, CI includes 0). For **Llama and Qwen3 it goes the other way or is flat** (Llama trivia -3 / -13, PopQA -1 / -3, Qwen3 trivia -5 / -10, all CIs include 0). Observational: length is not randomised.

---
## Headline numbers with source

| section | number | value | line in this file | code |
|---|---|---|---|---|
| A | net per 100 pool items, Llama trivia v2+judge | -3.6 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 31 | `scripts/exploratory/sec_cells_EXPLORATORY.py run_cell (A)` |
| A | lost UC share, CoT vs control, Llama trivia v2+judge | 9.3% vs 0.5% | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 31 | `scripts/exploratory/sec_cells_EXPLORATORY.py run_cell (A)` |
| A | net per 100, Qwen2.5 gsm8k direct | +13.3 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 27 | `scripts/exploratory/sec_cells_EXPLORATORY.py run_cell (A)` |
| B | strict flag recall, Llama popqa v2+judge | 16.9% | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 68 | `scripts/exploratory/sec_cells_EXPLORATORY.py run_cell (B)` |
| C | default prompt only, gsm8k break / repair | +46.3 / +5.1 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 80 | `scripts/exploratory/sec_other_EXPLORATORY.py (C)` |
| D | reach computing, samples 9-16 only (pooled) | 87.8 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 105 | `scripts/exploratory/sec_cells_EXPLORATORY.py (D), conversion_analysis.py` |
| D | reach TriviaQA, all 16 (reproduces Table 2) | 61.4 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 103 | `scripts/exploratory/sec_cells_EXPLORATORY.py (D)` |
| E | largest endpoint move vs frozen (Qwen2.5 trivia direct v2, break) | 1.02 pp | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 150 | `scripts/exploratory/sec_cells_EXPLORATORY.py (E)` |
| F | judge-only accepts / valid, PopQA Llama vs Qwen2.5 | 9.65% vs 6.76% | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 172 | `scripts/exploratory/sec_other_EXPLORATORY.py (F)` |
| G | tasks per model | 7 / 7 / 3 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 192 | `scripts/exploratory/sec_other_EXPLORATORY.py (G)` |
| G | lock-in share, TriviaQA minus computing (v2+judge, selected items) | +12.0 [+6.7, +17.6] | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 202 | `scripts/exploratory/sec_cells_EXPLORATORY.py (G)` |
| H | Llama-3.1-8B-Instruct commit | 0e9e39f249a1... | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 215 | `scripts/exploratory/sec_H_EXPLORATORY.py` |
| I | Qwen2.5 trivia direct v2+judge CoT median tokens | 59 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 290 | `scripts/exploratory/sec_cells_EXPLORATORY.py (I)` |
| J | largest repair of recall / step-back (Qwen2.5 trivia default recall v2+judge) | +31.5 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 314 | `scripts/exploratory/sec_other_EXPLORATORY.py (J), prompt_analysis.py` |
| K | Llama popqa v2+judge low-valid part of break | +24.6 of 46.6 | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 368 | `scripts/exploratory/sec_cells_EXPLORATORY.py (K)` |
| L | order computing>TriviaQA>PopQA holds (pooled, v2+judge) | holds, 98.5% of draws | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 419 | `scripts/exploratory/sec_cells_EXPLORATORY.py (L)` |
| M | Qwen2.5 trivia direct v2+judge, above minus below | +20.5 [+7.0, +33.8] | `notes/REVIEW_ANALYSES_EXPLORATORY.md` line 441 | `scripts/exploratory/sec_cells_EXPLORATORY.py (M)` |
