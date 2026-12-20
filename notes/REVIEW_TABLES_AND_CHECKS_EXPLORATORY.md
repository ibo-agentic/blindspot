# Lock-in trace, tables for the paper, and checks of draft sentences (EXPLORATORY)

Everything here is exploratory and read-only: the numbers come from `notes/REVIEW_ANALYSES_EXPLORATORY.md` (10,000 draws, seed 0) and `scripts/exploratory/lockin_EXPLORATORY.py`. Nothing in the paper, the results files or the frozen scripts was changed.

## 1. The lock-in number

### Where the numbers come from
Search of every .md / .py / .tex / .txt / .json file in the repo and of the git history for the numbers and the word "lock". All five numbers come from **one place**: `runs_combined/mechanism/RESULTS_CONVERSION_BINS_EXPLORATORY.md`, produced by `runs_combined/mechanism/conversion_bins_exploratory.py` (added in commit `452dbad`, 2026-12-09, "Amendment 7 result and exploratory bin analysis"; labelled EXPLORATORY, not part of amendment 7).

| number | file and line | what it is |
|---|---|---|
| 10.6 [5.0, 23.8] | `RESULTS_CONVERSION_BINS_EXPLORATORY.md` line 56 (and 115) | computing, lock-in, bin "1-2 correct samples" |
| 50.0 [25.0, 62.5] | same file, line 58 | TriviaQA, same bin |
| -39.4 [-51.3, -8.7] | same file, line 67 (and 144) | "lock-in gap (negative = the wrong answer persists LESS on computing)", bin 1-2 = **computing minus TriviaQA** |
| the same, in prose | `runs_combined/DATA_CHECK_2026-12-10.md` line 58; `runs_combined/FACTS_FOR_HANDOFF_v3.md` line 716 (commit `ee2030a`) | copies of the lines above |

(The "39.4" at lines 117 and 144 of that file in other cells is an unrelated CI end, 13.8 [3.8, 39.4], Qwen2.5 computing.)

**Definition used there** (script docstring, lines 4-5; function `add_counts`): per selected item (unanimous-wrong on terse samples 1-8), lock-in = (number of the 16 stored CoT samples equal to the ORIGINAL wrong answer = terse sample 1) / 16; an unparseable sample is not a match. The item is in bin "1-2" if 1 or 2 of its 16 CoT samples are correct. The reported lock-in of a cell is the **median over the items in the bin**, pooled like amendment 7 (each model once; computing = macro-average of the cell medians of its five tasks; mean of the two models), bootstrap 2,000 draws, seed 1, resampling by group within each cell. Grader: v2+judge for TriviaQA, strict for computing. The pooled TriviaQA value therefore is the mean of Qwen2.5's median (56.2) and Llama's median (43.8); the computing value is a mean of ten cell medians, each over 1-10 items (items per cell in bin 1-2: Qwen2.5 code 1, strings 3, lists 8, GSM8K 5, CRUXEval 1; Llama code 1, strings 6, lists 3, GSM8K 1, CRUXEval 10).

### Recomputation (`scripts/exploratory/lockin_EXPLORATORY.py`)
Among SELECTED items that are reachable with exactly 1 or 2 correct of the 16 CoT samples: share of the 16 CoT samples equal to the originally selected wrong answer. n items = 39 (computing, 10 cells), 39 (TriviaQA), 24 (PopQA) under v2+judge; 39 / 56 / 21 under v2. Difference = **TriviaQA minus computing**.

| bootstrap | grader | pooling | statistic over items | computing % | TriviaQA % | PopQA % | TriviaQA minus computing, pp [95% CI] |
|---|---|---|---|---|---|---|---|
| 2,000 draws, seed 1 (paper settings) | v2+judge | cell macro | median | 10.6 | 50.0 | 25.0 | **+39.4** [+8.7, +51.3] |
| 2,000 draws, seed 1 (paper settings) | v2+judge | cell macro | mean | 16.4 | 45.0 | 29.9 | **+28.5** [+12.8, +42.3] |
| 2,000 draws, seed 1 (paper settings) | v2+judge | item pooled | median | 6.2 | 50.0 | 18.8 | **+43.8** [+18.8, +56.2] |
| 2,000 draws, seed 1 (paper settings) | v2+judge | item pooled | mean | 20.0 | 48.2 | 29.9 | **+28.2** [+14.5, +41.0] |
| 10,000 draws, seed 0 | v2+judge | cell macro | median | 10.6 | 50.0 | 25.0 | **+39.4** [+9.1, +52.0] |
| 10,000 draws, seed 0 | v2+judge | cell macro | mean | 16.4 | 45.0 | 29.9 | **+28.5** [+13.5, +42.6] |
| 10,000 draws, seed 0 | v2+judge | item pooled | median | 6.2 | 50.0 | 18.8 | **+43.8** [+18.8, +56.2] |
| 10,000 draws, seed 0 | v2+judge | item pooled | mean | 20.0 | 48.2 | 29.9 | **+28.2** [+14.8, +41.3] |
| 2,000 draws, seed 1 (paper settings) | v2 | cell macro | median | 10.6 | 56.2 | 35.9 | **+45.6** [+20.6, +67.6] |
| 2,000 draws, seed 1 (paper settings) | v2 | cell macro | mean | 16.4 | 52.7 | 37.4 | **+36.2** [+22.3, +48.3] |
| 2,000 draws, seed 1 (paper settings) | v2 | item pooled | median | 6.2 | 62.5 | 31.2 | **+56.2** [+28.1, +75.0] |
| 2,000 draws, seed 1 (paper settings) | v2 | item pooled | mean | 20.0 | 55.0 | 37.2 | **+35.0** [+22.2, +47.0] |
| 10,000 draws, seed 0 | v2 | cell macro | median | 10.6 | 56.2 | 35.9 | **+45.6** [+21.6, +67.2] |
| 10,000 draws, seed 0 | v2 | cell macro | mean | 16.4 | 52.7 | 37.4 | **+36.2** [+22.9, +48.0] |
| 10,000 draws, seed 0 | v2 | item pooled | median | 6.2 | 62.5 | 31.2 | **+56.2** [+31.2, +75.0] |
| 10,000 draws, seed 0 | v2 | item pooled | mean | 20.0 | 55.0 | 37.2 | **+35.0** [+22.6, +47.0] |

Pooling: *cell macro* = the paper's method (statistic per cell, computing = macro-average of its 5 tasks, mean of the two models). *item pooled* = every selected 1-2-correct item counted once within its domain, no cell averaging.

**Which version matches the paper: the row "2,000 draws, seed 1 / v2+judge / cell macro / median".** It reproduces 10.6, 50.0 and the gap of 39.4 exactly, and the CI [8.7, 51.3] exactly (the paper prints it as [-51.3, -8.7] because it subtracts the other way round). No other version matches: the mean over items gives 16.4 vs 45.0 (gap 28.5); item pooling gives a median gap of 43.8 and a mean gap of 28.2; v2 gives 56.2 and a gap of 45.6.

Points to fix in the sentence:
* **Sign.** The sentence says "TriviaQA ... compared with computing ... a difference of -39.4". The file defines -39.4 as computing minus TriviaQA. TriviaQA minus computing is **+39.4 pp [+8.7, +51.3]** (10,000 draws, seed 0: [+9.1, +52.0]; frozen script at 10,000 draws, seed 1: [+9.4, +51.8]).
* **It is a median of per-item medians**, not a share of samples for the average item. The mean over items is 45.0% (TriviaQA) vs 16.4% (computing), gap +28.5 [+13.5, +42.6] at 10,000 draws.
* **n.** The computing value rests on 39 items spread over 10 cells with 1-10 items each, TriviaQA on 39 items (Qwen2.5 28, Llama 11), so the CI is wide and the point depends on the pooling (median vs mean differ by 11 pp for the gap).

## 3. Tables

### (a) Harm side (analysis A): unanimous-correct items lost under CoT vs fresh control
Lost = not (>= 6 valid and the correct answer is the strict plurality) on samples 9-16. Difference = CoT minus control, pp, with the 95% CI (10,000 draws, seed 0). Net per 100 pool items = repaired unanimous-wrong items minus lost unanimous-correct items, CoT minus control, per 100 items in the pool. Facts: v2 and v2+judge.

| cell | grader | n unanimous-correct | lost, CoT % | lost, control % | CoT minus control, pp [CI] | net per 100 items [CI] |
|---|---|---|---|---|---|---|
| Llama code (direct) | strict | 45 | 4.4 | 0.0 | +4.4 [+0.0, +11.9] | +2.5 [+1.0, +4.2] |
| Qwen2.5 code (default) | strict | 323 | 1.2 | 0.3 | +0.9 [-0.3, +2.3] | +3.5 [+1.2, +6.0] |
| Qwen2.5 code (direct) | strict | 86 | 0.0 | 0.0 | +0.0 [+0.0, +0.0] | +20.8 [+17.2, +24.2] |
| Llama strings (direct) | strict | 91 | 5.5 | 0.0 | +5.5 [+1.2, +10.3] | +3.0 [+1.0, +5.2] |
| Qwen2.5 strings (direct) | strict | 121 | 7.4 | 0.0 | +7.4 [+3.5, +11.6] | +5.8 [+2.2, +9.5] |
| Llama lists (direct) | strict | 146 | 5.5 | 0.0 | +5.5 [+2.0, +9.8] | +3.5 [+0.8, +6.2] |
| Qwen2.5 lists (direct) | strict | 173 | 1.7 | 0.0 | +1.7 [+0.0, +3.9] | +9.0 [+6.0, +12.0] |
| Llama gsm8k (direct) | strict | 57 | 5.3 | 0.0 | +5.3 [+0.0, +11.8] | +4.8 [+3.6, +6.0] |
| Qwen2.5 gsm8k (default) | strict | 113 | 4.4 | 0.0 | +4.4 [+0.9, +8.5] | +9.2 [+7.7, +10.9] |
| Qwen2.5 gsm8k (direct) | strict | 210 | 6.2 | 0.0 | +6.2 [+3.2, +9.6] | +13.3 [+11.3, +15.2] |
| Llama cruxeval (direct) | strict | 140 | 2.9 | 2.1 | +0.7 [-3.0, +4.4] | +3.8 [+2.2, +5.2] |
| Qwen2.5 cruxeval (default) | strict | 141 | 2.8 | 0.7 | +2.1 [-0.7, +5.4] | +1.6 [+0.5, +2.8] |
| Llama trivia (direct) | v2 | 813 | 10.8 | 0.5 | +10.3 [+8.2, +12.5] | -3.2 [-4.2, -2.2] |
| Llama trivia (direct) | v2+judge | 1000 | 9.3 | 0.5 | +8.8 [+7.0, +10.6] | -3.6 [-4.6, -2.6] |
| Qwen2.5 trivia (default) | v2 | 612 | 3.1 | 0.7 | +2.5 [+1.0, +4.1] | +0.5 [-0.2, +1.2] |
| Qwen2.5 trivia (default) | v2+judge | 707 | 2.7 | 0.7 | +2.0 [+0.7, +3.4] | +0.6 [-0.1, +1.3] |
| Qwen2.5 trivia (direct) | v2 | 914 | 7.2 | 0.1 | +7.1 [+5.5, +8.8] | -1.1 [-2.1, -0.1] |
| Qwen2.5 trivia (direct) | v2+judge | 1096 | 5.2 | 0.1 | +5.1 [+3.8, +6.5] | -0.7 [-1.7, +0.3] |
| Llama popqa (direct) | v2 | 317 | 8.2 | 0.6 | +7.6 [+4.4, +10.9] | -0.8 [-1.4, -0.3] |
| Llama popqa (direct) | v2+judge | 431 | 7.0 | 0.5 | +6.5 [+4.0, +9.1] | -1.1 [-1.7, -0.5] |
| Qwen2.5 popqa (default) | v2 | 173 | 5.8 | 1.2 | +4.6 [+1.0, +8.7] | +0.0 [-0.4, +0.4] |
| Qwen2.5 popqa (default) | v2+judge | 228 | 3.9 | 0.9 | +3.1 [+0.4, +6.1] | +0.1 [-0.3, +0.5] |

### (b) Analysis C: default prompt (no reasoning) vs fresh direct control, with CoT on the same items
> **CORRECTION (2026-12-20; no number below is changed).** The wording that the default prompt is "the unchanged template that says 'You may show brief work'" is wrong for GSM8K, TriviaQA and PopQA. On those three tasks the default prompt asks for the answer directly (GSM8K: "Give the final answer directly, without showing your work.", `exp1.py` `_GSM_MARK`; TriviaQA / PopQA: "Answer directly from your own knowledge.", `_TRIVIA_MARK`). "You may show brief work." (`_BRIEF`) applies only to code, strings, lists and CRUXEval. Read every statement about the default prompt in this table and in S2 with this correction.

Qwen2.5, items selected under the DIRECT style. "Style minus control" is the change of the share (default-style samples 9-16 minus direct control samples 9-16): **still-unanimous-wrong** (negative = broken) and **majority-correct** (positive = repaired). The default prompt is the unchanged template, which says "You may show brief work."; the direct prompt says "Do NOT explain and do NOT show any work." (`exp1.py` lines 576-583).

| task [grader] | items | n selected (all / with default samples) | default minus control: still-UW, pp [CI] | default minus control: maj-correct, pp [CI] | median [IQR] tokens direct -> default | CoT minus control: still-UW, pp [CI] | CoT minus control: maj-correct, pp [CI] | CoT median [IQR] tokens |
|---|---|---|---|---|---|---|---|---|
| gsm8k | same items as CoT | 214 / 214 | -46.3 [-53.7, -38.8] | +5.1 [+2.4, +8.3] | 7 [7, 8] -> 10 [8, 12] | -78.5 [-84.0, -72.8] | +87.9 [+83.4, +92.0] | 157 [120, 198] |
| trivia [v2] | same items as CoT | 233 / 233 | -36.1 [-43.0, -29.0] | +6.4 [+3.4, +9.7] | 6 [5, 7] -> 9 [8, 11] | -57.9 [-64.5, -51.0] | +18.5 [+13.6, +23.6] | 55 [11, 83] |
| trivia [v2+judge] | same items as CoT | 159 / 159 | -34.6 [-42.9, -26.1] | +6.9 [+3.3, +11.0] | 6 [5, 7] -> 9 [8, 11] | -64.2 [-72.0, -55.8] | +26.4 [+19.7, +33.3] | 59 [11, 87] |
| popqa | - | - | - | - | - | - | - | not run: direct run MISSING, default run present |
| code | same items as CoT | 432 / 95 | -76.8 [-85.6, -67.0] | +82.1 [+73.7, +89.5] | 6 [6, 7] -> 40 [33, 51] | -84.2 [-90.9, -76.7] | +87.4 [+80.0, +93.8] | 207 [175, 236] |
| cruxeval | - | - | - | - | - | - | - | not run: direct run MISSING, default run present |
| strings | - | - | - | - | - | - | - | not run: direct run present, default run MISSING |
| lists | - | - | - | - | - | - | - | not run: direct run present, default run MISSING |

Not run: Qwen2.5 PopQA (no direct-style run exists; the main PopQA cell is default), CRUXEval (no direct run), strings and lists (no default run). Code: the default run covers the 400-item subset, so only 95 of 432 selected items have default samples. For code the default prompt alone repairs 82%.

### (c) Analysis K: split of the CoT break gain for every Llama and Qwen2.5 fact cell, pp
Break gain = control still-UW minus CoT still-UW. (a) = part that is low-valid (< 6 of 8 valid samples); (b) = part with >= 6 valid samples that are no longer one shared wrong answer. a + b = total. [95% CI]. "Low-valid share" is the share of selected items that are low-valid, control -> CoT.

| cell | grader | n | total | (a) low-valid | (b) real disagreement | (a) as share of total | low-valid share control -> CoT |
|---|---|---|---|---|---|---|---|
| Llama trivia (direct) | v2 | 118 | 62.7 [53.2, 71.7] | +16.1 [+9.8, +23.0] | +46.6 [+36.7, +56.6] | 26% | 0.0% -> 16.1% |
| Llama trivia (direct) | v2+judge | 59 | 67.8 [55.4, 79.2] | +23.7 [+13.3, +35.1] | +44.1 [+29.5, +58.3] | 35% | 0.0% -> 23.7% |
| Qwen2.5 trivia (default) | v2 | 150 | 51.3 [42.3, 60.4] | -1.3 [-4.1, +1.3] | +52.7 [+43.8, +61.3] | -3% | 2.0% -> 0.7% |
| Qwen2.5 trivia (default) | v2+judge | 108 | 62.0 [51.9, 71.7] | -0.9 [-4.3, +2.1] | +63.0 [+53.0, +72.6] | -1% | 1.9% -> 0.9% |
| Qwen2.5 trivia (direct) | v2 | 233 | 57.9 [51.0, 64.5] | +1.3 [+0.0, +3.0] | +56.7 [+49.6, +63.4] | 2% | 0.0% -> 1.3% |
| Qwen2.5 trivia (direct) | v2+judge | 159 | 64.2 [55.8, 72.0] | +1.9 [+0.0, +4.3] | +62.3 [+53.5, +70.5] | 3% | 0.0% -> 1.9% |
| Llama popqa (direct) | v2 | 151 | 46.4 [37.6, 55.0] | +21.2 [+14.8, +27.8] | +25.2 [+15.3, +35.1] | 46% | 0.0% -> 21.2% |
| Llama popqa (direct) | v2+judge | 118 | 46.6 [36.9, 56.3] | +24.6 [+17.0, +32.7] | +22.0 [+10.6, +33.6] | 53% | 0.0% -> 24.6% |
| Qwen2.5 popqa (default) | v2 | 125 | 53.6 [44.2, 62.8] | -0.8 [-2.6, +0.0] | +54.4 [+45.0, +63.5] | -1% | 0.8% -> 0.0% |
| Qwen2.5 popqa (default) | v2+judge | 98 | 54.1 [43.1, 64.7] | -1.0 [-3.3, +0.0] | +55.1 [+44.1, +65.7] | -2% | 1.0% -> 0.0% |

### (d) Analysis I: output length for every Result 1 cell, computing cells included
Selected items, samples 9-16. Median [IQR] output tokens; cap = 1,024 (2,048 for Qwen3 thinking); "at the cap" = finish reason length.

| cell | grader | n selected | fresh terse: median [IQR] | CoT / thinking: median [IQR] | CoT samples at the cap |
|---|---|---|---|---|---|
| Llama code (direct) | strict | 15 | 6 [6, 6] | 158 [124, 203] | 2 / 120 (1.7%) |
| Qwen2.5 code (default) | strict | 27 | 44 [35, 59] | 226 [201, 264] | 0 / 216 (0.0%) |
| Qwen2.5 code (direct) | strict | 95 | 6 [6, 7] | 207 [175, 236] | 0 / 760 (0.0%) |
| Llama strings (direct) | strict | 31 | 8 [6, 11] | 240 [200, 308] | 1 / 248 (0.4%) |
| Qwen2.5 strings (direct) | strict | 49 | 7 [6, 8] | 214 [170, 265] | 0 / 392 (0.0%) |
| Llama lists (direct) | strict | 34 | 22 [13, 25] | 291 [236, 381] | 5 / 272 (1.8%) |
| Qwen2.5 lists (direct) | strict | 63 | 20 [11, 26] | 277 [218, 354] | 0 / 504 (0.0%) |
| Llama gsm8k (direct) | strict | 72 | 6 [6, 6] | 197 [163, 238] | 2 / 576 (0.3%) |
| Qwen2.5 gsm8k (default) | strict | 146 | 10 [10, 12] | 154 [113, 199] | 0 / 1168 (0.0%) |
| Qwen2.5 gsm8k (direct) | strict | 214 | 7 [7, 8] | 157 [120, 198] | 0 / 1712 (0.0%) |
| Llama cruxeval (direct) | strict | 59 | 10 [7, 16] | 286 [229, 405] | 11 / 472 (2.3%) |
| Qwen2.5 cruxeval (default) | strict | 32 | 28 [7, 101] | 242 [201, 298] | 1 / 256 (0.4%) |
| Llama trivia (direct) | v2 | 118 | 7 [6, 7] | 164 [130, 220] | 53 / 944 (5.6%) |
| Llama trivia (direct) | v2+judge | 59 | 6 [6, 7] | 173 [133, 245] | 40 / 472 (8.5%) |
| Qwen2.5 trivia (default) | v2 | 150 | 9 [8, 11] | 59 [11, 86] | 0 / 1200 (0.0%) |
| Qwen2.5 trivia (default) | v2+judge | 108 | 9 [8, 11] | 66 [14, 92] | 0 / 864 (0.0%) |
| Qwen2.5 trivia (direct) | v2 | 233 | 6 [5, 7] | 55 [11, 83] | 0 / 1864 (0.0%) |
| Qwen2.5 trivia (direct) | v2+judge | 159 | 6 [5, 7] | 59 [11, 87] | 0 / 1272 (0.0%) |
| Llama popqa (direct) | v2 | 151 | 7 [6, 8] | 135 [107, 173] | 30 / 1208 (2.5%) |
| Llama popqa (direct) | v2+judge | 118 | 7 [6, 8] | 138 [110, 178] | 28 / 944 (3.0%) |
| Qwen2.5 popqa (default) | v2 | 125 | 9 [7, 11] | 46 [9, 71] | 0 / 1000 (0.0%) |
| Qwen2.5 popqa (default) | v2+judge | 98 | 9 [7, 11] | 45 [9, 71] | 0 / 784 (0.0%) |
| Qwen3 code (direct_nothink) | strict | 230 | 7 [6, 7] | 231 [179, 306] | 0 / 1840 (0.0%) |
| Qwen3 gsm8k (direct_nothink) | strict | 419 | 7 [7, 8] | 289 [216, 395] | 61 / 3352 (1.8%) |
| Qwen3 trivia (direct_nothink) | v2 | 342 | 7 [6, 8] | 239 [159, 493] | 24 / 2736 (0.9%) |
| Qwen3 trivia (direct_nothink) | v2+judge | 213 | 6 [6, 8] | 304 [181, 592] | 22 / 1704 (1.3%) |

## 4. Checks of the draft sentences

Numbers are from `notes/REVIEW_ANALYSES_EXPLORATORY.md` (sections A, C, F, I, K) and the tables above.

**S1. "On fact tasks, CoT turns 3% to 11% of unanimously correct items into errors, compared with 0.1% to 1.2% for the fresh control; its net effect is at most +0.6 items per 100 and significantly negative in five of the ten fact cells." - NEEDS CHANGE.**
* Numbers: CoT lost 2.7-10.8% (range of the ten cell-grader rows, rounds to 3-11%); control 0.1-1.2% (true); net at most +0.6 per 100 pool items (true, Qwen2.5 default-style trivia v2+judge); five rows with a CI entirely below 0 (Llama TriviaQA v2 and v2+judge, Qwen2.5 TriviaQA direct v2, Llama PopQA v2 and v2+judge). The Qwen2.5 TriviaQA direct v2 upper bound is -0.1, only just below 0, and its v2+judge CI is [-1.7, +0.3].
* Wrong words: "errors" - "lost" means the correct answer is no longer the strict plurality with >= 6 valid samples, which includes ties and low-valid items, not only a new wrong consensus. "ten fact cells" are five cells under two graders (ten cell-grader rows). "items per 100" are items in the pool (all items present in both runs), not per 100 unanimous-correct items.
* Suggested wording: "On fact tasks, CoT loses the correct consensus on 3% to 11% of unanimously correct items (fresh control: 0.1% to 1.2%). Net of the items it repairs, its effect is at most +0.6 per 100 pool items, and the 95% CI lies below zero in five of the ten cell-grader combinations (five cells, two graders)."

**S2. "With Qwen2.5's default prompt, which asks for the answer without reasoning, 46% of selected GSM8K items and about 35% of TriviaQA items are broken, but only 5% and 6-7% are repaired." - NEEDS CHANGE (numbers true, description of the prompt false).**

> **CORRECTION (2026-12-20; no number changed).** The verdict line above and the bullet that says the default prompt "does not ask for an answer without reasoning" are wrong for GSM8K, TriviaQA and PopQA: on these tasks the default prompt asks for the answer directly (GSM8K "Give the final answer directly, without showing your work."; TriviaQA / PopQA "Answer directly from your own knowledge."). "You may show brief work." applies only to code, strings, lists and CRUXEval. The draft sentence is therefore TRUE as written for GSM8K, TriviaQA and PopQA (see `notes/FINAL_CHECKS_4.md`, section 1).
* Numbers: GSM8K 46.3% broken, 5.1% repaired (n = 214); TriviaQA 36.1% / 34.6% broken (v2 / v2+judge), 6.4% / 6.9% repaired (n = 233 / 159). All as in the sentence.
* The default prompt does not ask for an answer without reasoning. It is the unchanged template that says "You may show brief work." (`exp1.py` line 576); the **direct** prompt is the one that says "Do NOT explain and do NOT show any work." The default prompt in practice gives short outputs (median 9-10 tokens vs 6-7 for direct), which is why it is a useful "no reasoning" control, but it permits reasoning.
* The sentence also generalises beyond what was tested: PopQA, CRUXEval, strings and lists could not be tested (no matching run), and for code the same prompt change breaks 77% **and repairs 82%** (n = 95; median 40 vs 6 tokens), nearly the same as CoT.
* Suggested wording: "Merely switching Qwen2.5 from the direct prompt to the default prompt, which allows brief work but in practice yields a 9-10-token answer, breaks 46% of the selected GSM8K items and 35-36% of the TriviaQA items but repairs only 5% and 6-7%. (The same switch on code repairs 82%.)"

**S3. "For Llama on fact tasks, about half of the break gain comes from items with fewer than six valid samples, mostly because long CoT outputs hit the token cap; for Qwen2.5, nearly all of it is real disagreement." - FALSE as written (two errors), second clause TRUE.**
* "About half": the low-valid share of the break gain is 26% (TriviaQA v2) and 35% (v2+judge), 46% (PopQA v2) and 53% (v2+judge). Half is correct for PopQA only; for TriviaQA it is a quarter to a third.
* "Mostly because long CoT outputs hit the token cap": **not supported.** Among the invalid CoT samples (no parsable answer) of the selected Llama items, only 40 of 105 (TriviaQA) and 28 of 172 (PopQA) have finish reason "length"; inside the low-valid items themselves, 30 of 71 (TriviaQA) and 17 of 110 (PopQA) invalid samples hit the cap. Most invalid samples ended without hitting the cap, i.e. without a parsable "ANSWER:" line (cause not examined here: format failure, refusal or ramble). The cap share of Llama CoT samples is 5.6-8.5% (TriviaQA) and 2.5-3.0% (PopQA).
* Qwen2.5: the low-valid part is -1.3 to +1.9 pp of a break gain of 51-64 pp (TriviaQA, PopQA, both graders): nearly all is real disagreement. TRUE.
* Suggested wording: "For Llama, 26-35% (TriviaQA) and 46-53% (PopQA) of the break gain comes from items that end with fewer than six valid CoT samples; fewer than half of the invalid samples hit the token cap. For Qwen2.5, nearly all of the break gain (the low-valid part is within -1.3 to +1.9 pp) is real disagreement."

**S4. "Qwen2.5's CoT on TriviaQA and PopQA is short (median 45 to 66 tokens) and never reaches the cap." - TRUE.**
* Medians (selected items, samples 9-16): TriviaQA 55-66 (four rows), PopQA 45-46 (two rows); samples at the cap: 0 of 784-1,864 in every Qwen2.5 fact row. Qualifications you may want: the lower quartile is 9-14 tokens (many "CoT" outputs contain almost no reasoning), and Llama's CoT on the same tasks has a median of 135-173 tokens with 2.5-8.5% at the cap, so the two models' "CoT" differ in length by a factor of 2-3.

**S5. "The Llama judge accepts more of Llama's CoT outputs than Qwen2.5's (+2.9 pp on PopQA, +1.3 pp on TriviaQA)." - TRUE for the numbers, NEEDS CHANGE for the wording.**
* Numbers: judge-only accepts (v2 wrong, v2+judge right) per valid CoT sample: PopQA 9.65% (Llama) vs 6.76% (Qwen2.5), difference +2.88 [+2.05, +3.73] pp; TriviaQA 10.95% vs 9.66%, +1.29 [+0.43, +2.17] pp (same 2,000 items, paired bootstrap, 10,000 draws). Relative to v2-wrong valid samples the gap is larger: TriviaQA 41.6% vs 20.5%, PopQA 14.6% vs 8.1%.
* Say what is measured: "judge-only accepts as a share of valid CoT samples". It does not show self-preference: Llama may also produce more near-correct or alias answers. Accepts of "unknown / none / empty" answers are rare (Llama vs Qwen2.5: TriviaQA 4 vs 18 of about 3,000 judge-only accepts each; PopQA 98 vs 92 of 2,449 and 2,139) and do not explain the gap.
* Suggested wording: "Judge-only accepts make up 2.9 pp more of Llama's valid CoT samples than of Qwen2.5's on PopQA (9.7% vs 6.8%) and 1.3 pp more on TriviaQA (11.0% vs 9.7%); this is consistent with, but does not demonstrate, a judge preference for its own outputs."

## 5. Other files written in this task
* `notes/BOOTSTRAP_10K_REPLACEMENTS.md` (item 2). * `notes/APPENDIX_DE_FACTS.md` D2 corrected (item 5): 86 of the 150 audit rows carry "[Claude]" in the `notes` column. A check that would have printed those notes was blocked by the permission system, so I corrected the sentence from the count I had already established and did not look at the note text again; who set each `hand_label` is still not recorded.
* Scripts: `scripts/exploratory/lockin_EXPLORATORY.py`, `table1_10k_EXPLORATORY.py`, `run_frozen_10k_EXPLORATORY.py`, `assemble_10k_EXPLORATORY.py`, `assemble_checks_EXPLORATORY.py`.
