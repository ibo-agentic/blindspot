# FINAL_CHECKS_4 (EXPLORATORY, read-only)

## 0. Correction of one verdict of mine (please read first)
In `notes/REVIEW_TABLES_AND_CHECKS_EXPLORATORY.md`, check S2, I marked your draft sentence "With Qwen2.5's default prompt, which asks for the answer without reasoning, 46% of selected GSM8K items and about 35% of TriviaQA items are broken, but only 5% and 6-7% are repaired" as NEEDS CHANGE, because "the default prompt says 'You may show brief work'". **That was wrong for GSM8K, TriviaQA and PopQA.** The sentence "You may show brief work." is the default only for code, strings, lists and CRUXEval. For GSM8K the default says "Give the final answer directly, without showing your work."; for TriviaQA and PopQA it says "Answer directly from your own knowledge." (`exp1.py` lines 754-755, 961; section 1 below). **Corrected verdict on the draft sentence: TRUE** (numbers 46.3%, 34.6-36.1%, 5.1%, 6.4-6.9% are as in the sentence). The same wrong description appears in the intro of table (b) in that file and in the S2 paragraph. Because you asked me not to overwrite existing files I did not patch them; say if you want me to.

## 1. Qwen2.5 default and direct prompt sentences

Sentences are the instruction sentence(s) between the item text and the answer-format spec. "Code" = the text in `exp1.py` (line numbers); "stored" = the saved `user` prompt of the first item of the stored run named in the last column (id in brackets). All stored prompts were also checked mechanically: `exp1.apply_prompt_style(task, <stored default prompt>, 'direct')` equals the stored direct prompt for every item of the run (column "code = stored direct").

| task | DEFAULT, from the code | DEFAULT, stored sample | DIRECT, from the code (`apply_prompt_style`, exp1.py 579-582, 1417-1420) | DIRECT, stored sample | code = stored direct | stored runs |
|---|---|---|---|---|---|---|
| code | exp1.py:300-305 (build_code template): "What is the new value of '{target}'? Use exact Python semantics (// is floor division, % takes the sign of the divisor). You may show brief work." | "What is the new value of 'b'? Use exact Python semantics (// is floor division, % takes the sign of the divisor). You may show brief work." | What is the new value of '{target}'? Use exact Python semantics (// is floor division, % takes the sign of the divisor). Do NOT explain and do NOT show any work. (format lead becomes "Your entire response must be exactly ONE line in this format:") | "What is the new value of 'b'? Use exact Python semantics (// is floor division, % takes the sign of the divisor). Do NOT explain and do NOT show any work." | 2000 of 2000 | default `results\runs\Qwen2.5-7B-Instruct__code` [code_p61_l2], 2000 items; direct `run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__code__direct` [code_p61_l2] |
| strings | exp1.py:357-363 (`PY_USER`): "What is the new value of '{target}'? Use exact Python semantics. You may show brief work." | "What is the new value of 't'? Use exact Python semantics. You may show brief work." | What is the new value of '{target}'? Use exact Python semantics. Do NOT explain and do NOT show any work. (format lead becomes "Your entire response must be exactly ONE line in this format:") | "What is the new value of 't'? Use exact Python semantics. Do NOT explain and do NOT show any work." | 2000 of 2000 | default `run-pilot-results\unzipped_fullrun\runs_full\Qwen2.5-7B-Instruct__strings` [strings_p101_l5], 2000 items; direct `run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__strings__direct` [strings_p101_l5] |
| lists | exp1.py:357-363 (`PY_USER`): "What is the new value of '{target}'? Use exact Python semantics. You may show brief work." | "What is the new value of 'ys'? Use exact Python semantics. You may show brief work." | What is the new value of '{target}'? Use exact Python semantics. Do NOT explain and do NOT show any work. (format lead becomes "Your entire response must be exactly ONE line in this format:") | "What is the new value of 'ys'? Use exact Python semantics. Do NOT explain and do NOT show any work." | 2000 of 2000 | default `run-pilot-results\unzipped_fullrun\runs_full\Qwen2.5-7B-Instruct__lists` [lists_p94_l4], 2000 items; direct `run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__lists__direct` [lists_p94_l4] |
| gsm8k | exp1.py:755 (`_GSM_MARK`), 760-761: "Give the final answer directly, without showing your work." | "Give the final answer directly, without showing your work." | Do NOT explain and do NOT show any work. (replaces the default sentence; the format lead becomes "Your entire response must be exactly ONE line in this format:") | "Do NOT explain and do NOT show any work." | 1319 of 1319 | default `run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Qwen2.5-7B-Instruct__gsm8k` [gsm8k_test788], 1319 items; direct `run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__gsm8k__direct` [gsm8k_test788] |
| cruxeval | exp1.py:826-828 (`CRUX_USER`): "What does it return? Use exact Python semantics. You may show brief work." | "What does it return? Use exact Python semantics. You may show brief work." | What does it return? Use exact Python semantics. Do NOT explain and do NOT show any work. (format lead becomes "Your entire response must be exactly ONE line in this format:") | "no direct run" | no direct run for Qwen2.5 | default `run-pilot-results\unzipped_S2\runs_S2\p2c\Qwen2.5-7B-Instruct__cruxeval` [cruxeval_sample_394], 800 items; direct: none |
| trivia | exp1.py:754, 757 (`_TRIVIA_MARK`): "Answer directly from your own knowledge." | "Answer directly from your own knowledge." | Do NOT explain and do NOT show any work. (replaces the default sentence; the format lead becomes "Your entire response must be exactly ONE line in this format:") | "Do NOT explain and do NOT show any work." | 2000 of 2000 | default `run-pilot-results\relabel_judge\runs_knowledgefull\Qwen2.5-7B-Instruct__trivia` [trivia_sfq_13585], 2000 items; direct `run-pilot-results\relabel_judge\p2a\Qwen2.5-7B-Instruct__trivia__direct` [trivia_sfq_13585] |
| popqa | exp1.py:961 (`_KNOW_MARK["popqa"] = _TRIVIA_MARK`): "Answer directly from your own knowledge." | "Answer directly from your own knowledge." | Do NOT explain and do NOT show any work. (replaces the default sentence; the format lead becomes "Your entire response must be exactly ONE line in this format:") | "no direct run" | no direct run for Qwen2.5 | default `run-pilot-results\relabel_judge\p2d\Qwen2.5-7B-Instruct__popqa` [popqa_2695696], 2000 items; direct: none |

CoT sentences for reference (exp1.py 579-580, 1417-1419): computing tasks: "Think step by step: work through the computation carefully and show your reasoning, then give the final answer."; GSM8K: "Think step by step: work through the problem carefully and show your reasoning, then give the final answer."; TriviaQA / PopQA: "Think step by step: recall what you know about the question and reason it through, then give the final answer."

### Reply length, Qwen2.5, all items and all 16 samples of the stored run (output tokens)

| task | default: median [IQR] | default: 95th pct | default: share > 20 tokens | direct: median [IQR] | direct: 95th pct | direct: share > 20 tokens | default replies with more than one line (first 300 items) |
|---|---|---|---|---|---|---|---|
| code | 37 [29, 50] | 65 | 93.8% | 7 [6, 7] | 8 | 0.0% | 100% |
| strings | 19 [15, 24] | 58 | 41.4% | 8 [6, 12] | 17 | 1.5% | 100% |
| lists | 32 [20, 40] | 69 | 73.9% | 18 [7, 25] | 32 | 43.4% | 99% |
| gsm8k | 10 [8, 12] | 14 | 0.3% | 7 [7, 8] | 9 | 0.0% | 82% |
| cruxeval | 77 [22, 156] | 316 | 76.4% | none | - | - | 71% |
| trivia | 9 [8, 11] | 16 | 1.7% | 6 [6, 7] | 9 | 0.2% | 90% |
| popqa | 9 [8, 12] | 17 | 1.5% | none | - | - | 81% |

**Method sentence: "On GSM8K, TriviaQA and PopQA it asks for the answer directly, and the replies are as short as in the direct style."**
* "It asks for the answer directly": **TRUE.** GSM8K "Give the final answer directly, without showing your work."; TriviaQA and PopQA "Answer directly from your own knowledge." (code and stored prompts agree).
* "the replies are as short as in the direct style": **NEEDS CHANGE.** Default replies are short but not equal: median 10 vs 7 tokens (GSM8K) and 9 vs 6 (TriviaQA); 95th percentile 14 vs 9 and 16 vs 9; share above 20 tokens 0.3% vs 0% (GSM8K), 1.7% vs 0.2% (TriviaQA). The difference is the shape, not reasoning: a default reply typically states the answer and then repeats it on the ANSWER line (e.g. "100" newline "ANSWER: 100"; 81-90% of default replies have two lines), while the direct prompt forces exactly one line. For **PopQA no comparison is possible**: there is no Qwen2.5 direct run (default median 9 [8, 12], 95th percentile 17, 1.5% above 20 tokens).
* Suggested wording: "On GSM8K, TriviaQA and PopQA it asks for the answer directly; the replies are almost as short as in the direct style (median 9-10 vs 6-7 tokens, 99% under 20 tokens; no direct run exists for PopQA)."

**Table E1, row "Default": "You may show brief work. | Give the final answer directly, without showing your work. | Answer directly from your own knowledge." - TRUE, with the cell-to-task assignment:**
* "You may show brief work." = code, strings, lists, CRUXEval (the four execution tasks; computing tasks except GSM8K). Replies are not short on these: median 37 (code), 19 (strings), 32 (lists), 77 [22, 156] (CRUXEval) tokens vs 7, 8, 18 for direct (CRUXEval: no Qwen2.5 direct run).
* "Give the final answer directly, without showing your work." = GSM8K only.
* "Answer directly from your own knowledge." = TriviaQA and PopQA (and 2Wiki, which reuses `_TRIVIA_MARK`: exp1.py line 1156).
* Direct row for the same table: "Do NOT explain and do NOT show any work." for every task (the sentence replaces the three default sentences); in addition the format lead changes to "Your entire response must be exactly ONE line in this format:". Note that this means the "default" prompt of GSM8K, TriviaQA, PopQA is already a no-reasoning prompt, and for the four execution tasks it is not.

## 2. Figure 2 at 10,000 draws, seed 0

Files: `figures_new/fig2_result1_10k.png` (and `.pdf`), the data used in `figures_new/fig2_result1_10k_sources_EXPLORATORY.json`; code `scripts/exploratory/fig2_10k_EXPLORATORY.py`. It imports `runs_combined/paper/figures/make_figures.py` unchanged and calls its `fig2()` (same layout, colours, markers, order); only the data lookup (`t1_row`) returns the 10,000-draw values and the output folder is `figures_new/`. The old `fig2_result1.png` is untouched.

**Not replaced (old intervals kept, not recomputed at 10,000 draws): LiveCodeBench (Qwen2.5) and 2Wiki (Llama, Qwen2.5)** - they are not in the master table that the 10,000-draw numbers come from. Their intervals in the new figure are the old ones; a figure caption that says all intervals use 10,000 draws would be wrong unless these are recomputed. Figure 2 has no CI for 2Wiki break (as in the old figure).

| cell | break old | break new | repair old | repair new |
|---|---|---|---|---|
| Llama code (direct) strict | -80pp [-100, -58] | -80.0 [-100.0, -57.1] | +80pp [+58, +100] | +80.0 [+57.1, +100.0] |
| Qwen2.5 code (direct) strict | -84pp [-91, -77] | -84.2 [-90.9, -76.7] | +87pp [+79, +94] | +87.4 [+80.0, +93.8] |
| Llama strings (direct) strict | -61pp [-79, -41] | -61.3 [-79.4, -41.9] | +55pp [+37, +73] | +54.8 [+36.8, +73.1] |
| Qwen2.5 strings (direct) strict | -90pp [-97, -81] | -89.8 [-97.4, -81.2] | +65pp [+51, +79] | +65.3 [+51.4, +77.8] |
| Llama lists (direct) strict | -74pp [-88, -62] | -73.5 [-87.5, -60.5] | +65pp [+48, +79] | +64.7 [+47.4, +80.6] |
| Qwen2.5 lists (direct) strict | -87pp [-95, -80] | -87.3 [-94.5, -79.7] | +62pp [+51, +72] | +61.9 [+50.0, +72.9] |
| Llama GSM8K (direct) strict | -79pp [-88, -70] | -79.2 [-88.2, -69.4] | +92pp [+85, +97] | +91.7 [+84.7, +97.4] |
| Qwen2.5 GSM8K (direct) strict | -79pp [-84, -73] | -78.5 [-84.0, -72.8] | +88pp [+83, +92] | +87.9 [+83.4, +92.0] |
| Llama CRUXEval (direct) strict | -64pp [-77, -52] | -64.4 [-76.8, -51.8] | +53pp [+40, +64] | +52.5 [+39.4, +65.5] |
| Qwen2.5 CRUXEval (default) strict | -59pp [-76, -42] | -59.4 [-76.3, -41.7] | +50pp [+33, +67] | +50.0 [+32.3, +67.5] |
| Llama TriviaQA (direct) v2+judge | -68pp [-79, -56] | -67.8 [-79.2, -55.4] | +27pp [+16, +39] | +27.1 [+15.8, +38.7] |
| Llama TriviaQA (direct) v2 | -63pp [-72, -53] | -62.7 [-71.7, -53.2] | +17pp [+11, +24] | +16.9 [+10.4, +24.0] |
| Qwen2.5 TriviaQA (direct) v2+judge | -64pp [-72, -56] | -64.2 [-72.0, -55.8] | +26pp [+20, +32] | +26.4 [+19.7, +33.3] |
| Qwen2.5 TriviaQA (direct) v2 | -58pp [-63, -51] | -57.9 [-64.5, -51.0] | +18pp [+13, +23] | +18.5 [+13.6, +23.6] |
| Llama PopQA (direct) v2+judge | -47pp [-56, -36] | -46.6 [-56.3, -36.9] | +5pp [+2, +10] | +5.1 [+1.6, +9.4] |
| Llama PopQA (direct) v2 | -46pp [-55, -37] | -46.4 [-55.0, -37.6] | +5pp [+1, +8] | +4.6 [+1.5, +8.2] |
| Qwen2.5 PopQA (default) v2+judge | -54pp [-65, -42] | -54.1 [-64.7, -43.1] | +9pp [+3, +15] | +9.2 [+3.9, +15.2] |
| Qwen2.5 PopQA (default) v2 | -54pp [-63, -43] | -53.6 [-62.8, -44.2] | +6pp [+2, +11] | +6.4 [+2.5, +11.0] |

(Old = the rounded values printed in `runs_combined/TABLE1_DATA.md`, new = unrounded.) The largest change of an interval end is under 1.1 pp (see `notes/BOOTSTRAP_10K_REPLACEMENTS.md`), so the figure looks the same by eye.

## 3. Scripts that will pick up the duplicate `stored_terse` folders

See the appended section in `notes/SCRIPT_FIXES_TODO.md`. Result: only `runs_combined/mechanism/qwen3_think_vs_cot_analysis.py` (its default `--roots`). The other scripts that read Qwen3 runs use pinned folders or other root lists (details there).

## 4. Claims

**(a) "On computing cells, CoT loses 0% to 7.4% of unanimously correct items (control 0% to 2.1%), and the net effect is positive in every cell (+1.6 to +20.8)." - TRUE.**
From analysis A (`notes/REVIEW_ANALYSES_EXPLORATORY.md`, table A, 12 computing cell rows of Llama and Qwen2.5): lost under CoT 0.0% to 7.4%; lost under control 0.0% to 2.1%; net per 100 pool items +1.6 to +20.8; the lower CI end of the net is above 0 in every row (smallest +0.5, Qwen2.5 CRUXEval). Say "per 100 items of the pool (items present in both runs)" and, if you want to be exact, "net of the repaired unanimous-wrong items". The 0% end is for Qwen2.5 code (direct) only; Qwen3 cells are not included in these ranges.

**(b) "Llama repairs +5 to +17 pp on facts and +53 to +80 pp on computing" (v2 grader for facts, Result 1 table) - facts TRUE, computing FALSE.**
* Facts, v2: TriviaQA +16.9, PopQA +4.6 -> "+5 to +17". (Under v2+judge: +5 to +27.)
* Computing (Result 1 / Table 1, point estimates): code +80, cruxeval +53, gsm8k +92, lists +65, strings +55. The range is **+53 to +92** (the maximum is GSM8K, +92 [+85, +97]; code is +80, not the maximum).
* Corrected wording: "Llama repairs +5 to +17 pp on facts (v2; +5 to +27 with the judge) and +53 to +92 pp on computing."

**(c) Detector ranges in section B (analysis B), and what "strict flag" means.**

*Definition.* Population: items whose terse samples 1-8 are all valid and identical (the unanimous items, right or wrong). Positives = the unanimous items whose terse answer is wrong (these are exactly the Result 1 selected items). A **flag** says "the terse answer is wrong" when the CoT plurality on samples 9-16 differs from the terse answer.
* **Strict flag**: flag only if CoT 9-16 has at least 6 valid samples and a strict plurality (no tie for first place) and that plurality differs from the terse answer. Items with a tie or fewer than 6 valid samples are NOT flagged.
* **Loose flag**: flag every unanimous item that is not "strict plurality equal to the terse answer", i.e. ties and low-valid items count as flags too.
* Precision = share of flagged items whose terse answer is wrong; recall = share of wrong items that are flagged. CIs: item bootstrap, 10,000 draws, seed 0.

Ranges over the cells (Llama and Qwen2.5; per cell and grader; facts: v2 and v2+judge rows pooled in the range):

| group | strict precision | strict recall | loose precision | loose recall | cells |
|---|---|---|---|---|---|
| computing (12 rows) | 86-100% | 59-94% | 79-100% | 66-98% | 12 |
| facts (10 cell-grader rows) | 64-88% | 17-42% | 30-84% | 42-68% | 10 |
| facts, v2 only | 67-87% | 17-36% | 40-84% | 42-50% | 5 |
| facts, v2+judge only | 64-88% | 17-42% | 30-83% | 44-68% | 5 |

Statements that follow (these are the sentences I would check the paper against):
* Computing: the strict flag has precision 86-100% and recall 59-94%; the loose flag raises recall to 66-98% at similar precision (79-100%).
* Facts: strict precision 64-88%, but recall only 17-42% (PopQA 17-30%, TriviaQA 25-42%); the loose flag raises recall to 42-68% and drops precision to 30-84% (Llama TriviaQA 30-40%).
* The base rate matters: wrong items are 6-20% of the unanimous TriviaQA items, 22-42% for PopQA, 8-56% for computing (column "n wrong" in table B), so precision is not comparable across cells without that.
* Several computing cells flag only 15-45 items (Llama code 15, Qwen2.5 CRUXEval 22), so their intervals are wide (e.g. Llama code strict precision 86.7% [68.8, 100.0]).
* "Detector" here is a post-hoc description of the CoT plurality, not a held-out classifier; no threshold was tuned.
