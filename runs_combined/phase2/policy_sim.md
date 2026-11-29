# Practical policy simulation (never think / always think / think only on computing tasks)

CPU-only simulation on the saved samples (no new sampling). Pool = code, strings, lists, gsm8k, CRUXEval, trivia, PopQA, per model family; items with both a terse and a cot run (code / strings / lists: 400 items, gsm8k: 1319, CRUXEval: 800, trivia / PopQA: 2000). Terse style = the hidden-state prompt (`direct`; CRUXEval and Qwen PopQA: `default`). Trivia / PopQA are graded with **v2+judge** (main); a v2 table is the sensitivity.

Definitions. *Accuracy* = the 16-sample item vote is correct (an item with < 12 valid samples, e.g. an unfinished cot answer, or a tie counts as **wrong**: end-to-end accuracy). *Pooled* weights every item equally (dominated by trivia / PopQA, 4000 of ~5500 items); *task-balanced* gives every task the same weight (the comparison that does not depend on how many items each task happens to have). *UW accuracy* = accuracy on the items selected as unanimous-wrong on terse samples 1-8, scored on fresh samples 9-16 (never think = terse 9-16, always think = cot 9-16), i.e. the split-half 'repaired' rate (the terse value is ~0 by construction). *GPU s / item* = (sampling_seconds - startup_s) / n_steps of the stored runs (16 samples per item, vLLM, 2 x T4; one measurement per run, no sampling variance, runs may differ in session load). 95% CIs: bootstrap over items resampled by group inside each task (paired across policies); the GPU-second CIs only reflect the pool composition.

## main: trivia / PopQA v2+judge

### Qwen2.5

| policy | accuracy, task-balanced [95% CI] | accuracy, pooled [95% CI] | UW accuracy (repaired), task-balanced | UW accuracy, pooled | GPU s / item, task-balanced | GPU s / item, pooled |
|---|---|---|---|---|---|---|
| never think (terse) | 36.5% [35.2, 38.0] | 37.0% [36.0, 38.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.6 [0.6, 0.6] | 0.5 [0.5, 0.5] |
| always think (cot) | 68.7% [67.6, 69.8] | 61.4% [60.5, 62.3] | 55.4% [51.2, 59.1] | 57.6% [54.0, 61.0] | 2.8 [2.8, 2.8] | 2.0 [2.0, 2.0] |
| think only on computing | 67.2% [66.1, 68.3] | 58.6% [57.6, 59.5] | 50.3% [46.5, 53.9] | 50.4% [46.9, 54.0] | 2.7 [2.7, 2.7] | 1.7 [1.7, 1.7] |

**Policy 3 vs always-think (Qwen2.5, v2+judge)**

| weighting | accuracy gap always-think minus policy 3 (pp) | share of the always-think gain over never-think that policy 3 keeps | GPU time saved by policy 3 vs always-think |
|---|---|---|---|
| task-balanced | 1.5 [1.2, 1.8] | 95% [95, 96] | 5% [5, 5] |
| pooled | 2.8 [2.2, 3.4] | 89% [86, 91] | 13% [13, 13] |

By task type (Qwen2.5, v2+judge); GPU cost of thinking = cot s/item / terse s/item:

| task | n items | acc terse | acc cot | gain (pp) [CI] | UW acc terse -> cot (repaired) | cot low-valid | s/item terse | s/item cot | cost x | extra GPU s per +1 pp of accuracy | policy 3 thinks? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code | 400 | 27.0% | 93.8% | +66.8 [+62.0, +71.5] | 0% -> 87% [80, 94] | 0% | 0.19 | 2.78 | 15.0x | 0.04 | yes |
| strings | 400 | 37.5% | 64.8% | +27.2 [+21.7, +33.0] | 0% -> 65% [52, 78] | 0% | 0.39 | 3.29 | 8.5x | 0.11 | yes |
| lists | 400 | 47.2% | 75.5% | +28.3 [+23.0, +33.5] | 0% -> 62% [51, 72] | 0% | 0.50 | 4.38 | 8.8x | 0.14 | yes |
| gsm8k | 1319 | 22.9% | 90.2% | +67.3 [+64.6, +70.0] | 0% -> 88% [83, 92] | 0% | 0.38 | 2.39 | 6.2x | 0.03 | yes |
| cruxeval | 800 | 38.6% | 64.0% | +25.4 [+22.1, +28.8] | 0% -> 50% [32, 67] | 3% | 1.85 | 5.16 | 2.8x | 0.13 | yes |
| trivia | 2000 | 63.3% | 66.0% | +2.7 [+1.2, +4.3] | 0% -> 26% [19, 33] | 1% | 0.32 | 0.72 | 2.2x | 0.14 | no |
| popqa | 2000 | 19.1% | 26.7% | +7.5 [+6.0, +8.9] | 0% -> 9% [4, 15] | 1% | 0.31 | 0.87 | 2.8x | 0.08 | no |

### Llama

| policy | accuracy, task-balanced [95% CI] | accuracy, pooled [95% CI] | UW accuracy (repaired), task-balanced | UW accuracy, pooled | GPU s / item, task-balanced | GPU s / item, pooled |
|---|---|---|---|---|---|---|
| never think (terse) | 34.5% [33.3, 35.9] | 38.4% [37.5, 39.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.4 [0.4, 0.4] | 0.4 [0.4, 0.4] |
| always think (cot) | 67.1% [65.8, 68.3] | 64.6% [63.7, 65.6] | 53.7% [48.0, 58.7] | 43.8% [39.1, 48.6] | 5.6 [5.6, 5.6] | 4.9 [4.9, 4.9] |
| think only on computing | 65.6% [64.3, 66.9] | 61.8% [60.8, 62.8] | 49.1% [43.7, 53.8] | 38.1% [33.6, 42.5] | 4.6 [4.6, 4.6] | 3.1 [3.1, 3.1] |

**Policy 3 vs always-think (Llama, v2+judge)**

| weighting | accuracy gap always-think minus policy 3 (pp) | share of the always-think gain over never-think that policy 3 keeps | GPU time saved by policy 3 vs always-think |
|---|---|---|---|
| task-balanced | 1.5 [1.1, 1.8] | 95% [94, 97] | 17% [17, 17] |
| pooled | 2.8 [2.1, 3.5] | 89% [87, 92] | 38% [38, 38] |

By task type (Llama, v2+judge); GPU cost of thinking = cot s/item / terse s/item:

| task | n items | acc terse | acc cot | gain (pp) [CI] | UW acc terse -> cot (repaired) | cot low-valid | s/item terse | s/item cot | cost x | extra GPU s per +1 pp of accuracy | policy 3 thinks? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code | 400 | 20.8% | 85.2% | +64.5 [+59.0, +69.8] | 0% -> 80% [56, 100] | 0% | 0.20 | 3.65 | 18.5x | 0.05 | yes |
| strings | 400 | 34.8% | 59.8% | +25.0 [+21.0, +29.0] | 0% -> 55% [36, 74] | 0% | 0.37 | 5.62 | 15.2x | 0.21 | yes |
| lists | 400 | 40.8% | 63.0% | +22.3 [+18.0, +26.2] | 0% -> 65% [47, 80] | 2% | 0.41 | 7.72 | 18.7x | 0.33 | yes |
| gsm8k | 1319 | 11.2% | 91.6% | +80.4 [+78.2, +82.4] | 0% -> 92% [85, 97] | 1% | 0.24 | 4.86 | 20.0x | 0.06 | yes |
| cruxeval | 800 | 34.0% | 59.6% | +25.6 [+22.1, +29.2] | 0% -> 53% [40, 65] | 4% | 0.82 | 9.56 | 11.7x | 0.34 | yes |
| trivia | 2000 | 66.8% | 74.0% | +7.3 [+5.1, +9.3] | 0% -> 27% [16, 39] | 18% | 0.30 | 4.06 | 13.5x | 0.52 | no |
| popqa | 2000 | 33.5% | 36.6% | +3.1 [+1.3, +5.0] | 0% -> 5% [2, 10] | 33% | 0.48 | 3.45 | 7.2x | 0.96 | no |

## sensitivity: trivia / PopQA v2

### Qwen2.5

| policy | accuracy, task-balanced [95% CI] | accuracy, pooled [95% CI] | UW accuracy (repaired), task-balanced | UW accuracy, pooled | GPU s / item, task-balanced | GPU s / item, pooled |
|---|---|---|---|---|---|---|
| never think (terse) | 34.4% [33.1, 35.9] | 32.9% [31.9, 33.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.6 [0.6, 0.6] | 0.5 [0.5, 0.5] |
| always think (cot) | 66.1% [64.9, 67.2] | 56.4% [55.4, 57.3] | 53.9% [49.9, 57.5] | 50.4% [46.8, 53.9] | 2.8 [2.8, 2.8] | 2.0 [2.0, 2.0] |
| think only on computing | 65.1% [64.0, 66.2] | 54.5% [53.6, 55.3] | 50.3% [46.5, 53.9] | 44.1% [40.8, 47.3] | 2.7 [2.7, 2.7] | 1.7 [1.7, 1.7] |

**Policy 3 vs always-think (Qwen2.5, v2)**

| weighting | accuracy gap always-think minus policy 3 (pp) | share of the always-think gain over never-think that policy 3 keeps | GPU time saved by policy 3 vs always-think |
|---|---|---|---|
| task-balanced | 1.0 [0.7, 1.3] | 97% [96, 98] | 5% [5, 5] |
| pooled | 1.9 [1.3, 2.4] | 92% [90, 94] | 13% [13, 13] |

By task type (Qwen2.5, v2); GPU cost of thinking = cot s/item / terse s/item:

| task | n items | acc terse | acc cot | gain (pp) [CI] | UW acc terse -> cot (repaired) | cot low-valid | s/item terse | s/item cot | cost x | extra GPU s per +1 pp of accuracy | policy 3 thinks? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code | 400 | 27.0% | 93.8% | +66.8 [+62.0, +71.5] | 0% -> 87% [80, 94] | 0% | 0.19 | 2.78 | 15.0x | 0.04 | yes |
| strings | 400 | 37.5% | 64.8% | +27.2 [+21.7, +33.0] | 0% -> 65% [52, 78] | 0% | 0.39 | 3.29 | 8.5x | 0.11 | yes |
| lists | 400 | 47.2% | 75.5% | +28.3 [+23.0, +33.5] | 0% -> 62% [51, 72] | 0% | 0.50 | 4.38 | 8.8x | 0.14 | yes |
| gsm8k | 1319 | 22.9% | 90.2% | +67.3 [+64.6, +70.0] | 0% -> 88% [83, 92] | 0% | 0.38 | 2.39 | 6.2x | 0.03 | yes |
| cruxeval | 800 | 38.6% | 64.0% | +25.4 [+22.1, +28.8] | 0% -> 50% [32, 67] | 3% | 1.85 | 5.16 | 2.8x | 0.13 | yes |
| trivia | 2000 | 54.0% | 56.0% | +2.0 [+0.4, +3.5] | 0% -> 18% [14, 23] | 1% | 0.32 | 0.72 | 2.2x | 0.20 | no |
| popqa | 2000 | 13.5% | 18.4% | +4.8 [+3.5, +6.0] | 0% -> 6% [2, 11] | 1% | 0.31 | 0.87 | 2.8x | 0.12 | no |

### Llama

| policy | accuracy, task-balanced [95% CI] | accuracy, pooled [95% CI] | UW accuracy (repaired), task-balanced | UW accuracy, pooled | GPU s / item, task-balanced | GPU s / item, pooled |
|---|---|---|---|---|---|---|
| never think (terse) | 31.9% [30.8, 33.3] | 33.4% [32.5, 34.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.4 [0.4, 0.4] | 0.4 [0.4, 0.4] |
| always think (cot) | 64.8% [63.5, 66.0] | 60.1% [59.2, 61.1] | 52.2% [46.8, 56.9] | 36.5% [32.3, 40.5] | 5.6 [5.6, 5.6] | 4.9 [4.9, 4.9] |
| think only on computing | 63.0% [61.8, 64.3] | 56.8% [55.9, 57.8] | 49.1% [43.7, 53.8] | 30.8% [27.0, 34.8] | 4.6 [4.6, 4.6] | 3.1 [3.1, 3.1] |

**Policy 3 vs always-think (Llama, v2)**

| weighting | accuracy gap always-think minus policy 3 (pp) | share of the always-think gain over never-think that policy 3 keeps | GPU time saved by policy 3 vs always-think |
|---|---|---|---|
| task-balanced | 1.7 [1.4, 2.1] | 95% [94, 96] | 17% [17, 17] |
| pooled | 3.3 [2.7, 4.0] | 88% [85, 90] | 38% [38, 38] |

By task type (Llama, v2); GPU cost of thinking = cot s/item / terse s/item:

| task | n items | acc terse | acc cot | gain (pp) [CI] | UW acc terse -> cot (repaired) | cot low-valid | s/item terse | s/item cot | cost x | extra GPU s per +1 pp of accuracy | policy 3 thinks? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code | 400 | 20.8% | 85.2% | +64.5 [+59.0, +69.8] | 0% -> 80% [56, 100] | 0% | 0.20 | 3.65 | 18.5x | 0.05 | yes |
| strings | 400 | 34.8% | 59.8% | +25.0 [+21.0, +29.0] | 0% -> 55% [36, 74] | 0% | 0.37 | 5.62 | 15.2x | 0.21 | yes |
| lists | 400 | 40.8% | 63.0% | +22.3 [+18.0, +26.2] | 0% -> 65% [47, 80] | 2% | 0.41 | 7.72 | 18.7x | 0.33 | yes |
| gsm8k | 1319 | 11.2% | 91.6% | +80.4 [+78.2, +82.4] | 0% -> 92% [85, 97] | 1% | 0.24 | 4.86 | 20.0x | 0.06 | yes |
| cruxeval | 800 | 34.0% | 59.6% | +25.6 [+22.1, +29.2] | 0% -> 53% [40, 65] | 4% | 0.82 | 9.56 | 11.7x | 0.34 | yes |
| trivia | 2000 | 57.8% | 65.2% | +7.5 [+5.3, +9.6] | 0% -> 17% [11, 24] | 18% | 0.30 | 4.06 | 13.5x | 0.50 | no |
| popqa | 2000 | 24.3% | 29.0% | +4.7 [+3.2, +6.4] | 0% -> 5% [1, 9] | 33% | 0.48 | 3.45 | 7.2x | 0.63 | no |


## Summary (main grading; v2 gives the same picture: policy 3 keeps 92-97% / 88-95% of the always-think gain, see the sensitivity tables)

| family | weighting | accuracy never / always / policy 3 | gap always - policy 3 [95% CI] | share of the always-think gain kept by policy 3 | GPU time saved vs always-think |
|---|---|---|---|---|---|
| Qwen2.5 | task-balanced | 36.5% / 68.7% / 67.2% | 1.5 pp [1.2, 1.8] | 95% [95, 96] | 5% |
| Qwen2.5 | pooled | 37.0% / 61.4% / 58.6% | 2.8 pp [2.2, 3.4] | 89% [86, 91] | 13% |
| Llama | task-balanced | 34.5% / 67.1% / 65.6% | 1.5 pp [1.1, 1.8] | 95% [94, 97] | 17% |
| Llama | pooled | 38.4% / 64.6% / 61.8% | 2.8 pp [2.1, 3.5] | 89% [87, 92] | 38% |

* Skipping the thinking on trivia / PopQA costs 1.5 pp (task-balanced) to 2.8 pp (pooled) of accuracy relative to always-think and keeps 89-95% of its gain; the loss comes entirely from trivia (+2.7 pp Qwen, +7.3 pp Llama from thinking) and PopQA (+7.5 / +3.1 pp), which are the only tasks where policy 3 and always-think differ.
* The GPU saving depends on how expensive thinking is on the knowledge tasks: 5% (task-balanced) / 13% (pooled) for Qwen2.5, whose knowledge cot is only 2.2-2.8x a terse answer, and 17% / 38% for Llama, whose knowledge cot costs 7-13x a terse answer (long, often unfinished replies). Thinking on computing tasks costs 6-20x the terse answer but buys +25 to +80 pp, i.e. 0.03-0.34 extra GPU s per accuracy point; on trivia / PopQA it costs 0.08-0.96 s per point (Llama PopQA 0.96).
* On the unanimous-wrong items (repaired rate): always-think 55% / 54% (task-balanced, Qwen / Llama), policy 3 49-50%; thinking on knowledge tasks repairs only 9-27% of these items.

Caveats. (1) Accuracy counts an item with < 12 valid samples as wrong; Llama cot leaves 18% of trivia and 33% of PopQA items unfinished, which lowers the always-think accuracy there (a valid-only accuracy was not computed). (2) GPU seconds are one measurement per run (sampling_seconds minus start-up, 16 samples per item on 2 x T4 with vLLM); the CIs of the time columns only reflect the pool composition, not run-to-run speed. (3) The pool mixes tasks with different item counts (400 to 2000), hence the two weightings; the choice of pool composition changes the saving (5% to 38%) more than any sampling noise. (4) Qwen3 thinking is not included (only code, gsm8k, trivia exist). (5) "Think on computing" assumes the task type is known; no router is simulated here.
