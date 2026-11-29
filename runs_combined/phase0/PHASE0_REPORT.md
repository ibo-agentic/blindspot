# Phase 0 report (CPU, existing data)

All numbers come from the saved runs (no new sampling). Files next to this report: `abstention.*`, `k_sensitivity.*`, `error_taxonomy.csv`,
`trivia_audit.csv`, `equal_power.*`, `trivia_proxy.*`; `../headline.csv` has the standard probe metrics; `../behaviour_full/` has the compare / regress /
concentration / killer outputs.

Taxonomy used below: **execution = slip**, **gsm8k = uncomputed**, **trivia = unknown** (axes: decodability by a probe x fixability by cot).

## 1. Is gsm8k's low Type A a power artefact? (`equal_power.*`)
Full-data Type A (headline probe, lower bound, 95% CI): gsm8k Qwen 0.09 [0.00, 0.26] (141 unanimous-wrong / 116 unanimous-correct), Llama 0.04 [0.00, 0.22]
(58 / 51); execution 0.35-0.75; trivia Qwen 0.23 [0.13, 0.32], Llama 0.16 [0.05, 0.26]. The gsm8k intervals are wide, so they were re-estimated at equal power:
per model, every task is down-sampled to the SAME numbers of unanimous-wrong and unanimous-correct items (the minimum over the model's tasks: Qwen 102 / 116,
Llama 54 / 51), and the probe is RE-FITTED on 20 balanced subsamples (same layer as the full analysis, grouped 5-fold CV; interval over draws x bootstrap).

| model | task | balanced probe AUROC [95%] | balanced placebo AUROC [95%] | task - gsm8k, AUROC [95%] |
|---|---|---|---|---|
| Qwen2.5-7B | code | 0.865 [0.798, 0.923] | 0.629 | **+0.229 [+0.108, +0.348]** |
| Qwen2.5-7B | strings | 0.887 [0.805, 0.948] | 0.837 | **+0.251 [+0.121, +0.381]** |
| Qwen2.5-7B | lists | 0.884 [0.814, 0.946] | 0.803 | **+0.248 [+0.123, +0.369]** |
| Qwen2.5-7B | **gsm8k** | **0.636 [0.525, 0.738]** | 0.508 [0.397, 0.612] | (reference) |
| Qwen2.5-7B | trivia | 0.706 [0.590, 0.790] | 0.539 | +0.070 [-0.075, +0.202] (not distinguishable) |
| Llama-8B | code | 0.801 [0.648, 0.919] | 0.482 | +0.163 [-0.027, +0.340] (not distinguishable) |
| Llama-8B | strings | 0.856 [0.735, 0.940] | 0.721 | **+0.217 [+0.057, +0.361]** |
| Llama-8B | lists | 0.921 [0.813, 0.983] | 0.759 | **+0.283 [+0.119, +0.420]** |
| Llama-8B | **gsm8k** | **0.638 [0.516, 0.751]** | 0.437 [0.311, 0.561] | (reference) |
| Llama-8B | trivia | 0.668 [0.492, 0.805] | 0.513 | +0.030 [-0.176, +0.205] (not distinguishable) |

**Answer: yes, gsm8k is still clearly less decodable than execution** (5 of 6 execution comparisons have CIs excluding 0; the exception is Llama code, whose
54-error sample is itself the binding minimum). Its balanced probe AUROC (0.64) is above the placebo (0.51 / 0.44) but only weakly. **gsm8k and trivia are not
distinguishable from each other at equal power**; what separates the two groups is execution (slip) vs gsm8k / trivia. Limits: the layer was chosen on the full run and
reused; at 54 / 51 items the intervals are wide (Llama); the placebo is not an item-matched control.

## 2. Within-trivia variation with how well-known the answer is (`trivia_proxy.*`)
No popularity score exists for TriviaQA, so four proxies were used (tertiles of 2000 items): accepted-alias count, answer frequency (how many of the dataset's questions
share the normalized gold answer), question length, gold-answer length. **Accepted-alias count is a valid knownness proxy**: terse accuracy rises from 37.8% to 66.0% (Qwen)
and 58.9% to 74.7% (Llama) from the lowest to the highest tertile (Spearman +0.25 and +0.16, p < 0.001).

* **Decodability** (AUROC unanimous-wrong vs unanimous-correct, per tertile). Qwen: 0.583 [0.487, 0.667] -> 0.696 -> 0.718 [0.636, 0.792] across alias tertiles,
  high minus low **+0.134 [+0.022, +0.250]**; also +0.132 [+0.009, +0.251] with question length. Llama: 0.637 -> 0.630 -> 0.701, high minus low +0.064 [-0.071, +0.201] (not
  significant). So for Qwen, errors on the least-known answers are close to undecodable (AUROC 0.58, interval touches 0.5), consistent with "unknown = Type B"; for Llama
  the trend has the same sign but is not established.
* **Cot-fixability** (share of terse-unanimous-wrong items cot turns into a majority-correct answer): Llama 10.5% -> 23.8% -> 26.9% over alias tertiles (Spearman +0.24, p = 0.03);
  Qwen 14.1% -> 22.5% -> 17.9% (no trend, p = 0.30). Answer frequency points in opposite directions in the two models (Qwen -0.14, Llama +0.14, both p > 0.07). No proxy gives a
  consistent fixability trend; intervals are wide (24-64 unanimous-wrong items per tertile).
* Preview verdict for PopQA: decodability may depend on knownness (Qwen); fixability by cot does not show a reliable dependence on these proxies. PopQA's real popularity
  score is the proper test.

## 3. Other Phase 0 results
1. **Trivia grader audit** (`trivia_audit.csv`, 150 items to hand-label: 50 terse-unanimous-wrong, 50 cot-persisting, 50 random-wrong, split across both models).
   The sample already shows probable alias-matching false negatives ("Vertical integration" vs gold "Vertical", "Violet Kray" vs "Violet", "Bowie knife" vs "Knife",
   "New York City" vs "New York"); the true rate comes from your labels. `grader_sensitivity` turns it into corrected numbers; without labels it shows the effect of an assumed
   false-negative rate on the terse unanimous-wrong share and the cot fix rate (e.g. 30% false negatives would raise Qwen trivia's fix rate from 17% to about 25%).
   `judge_trivia` (local-model judge) is written but was not run.
2. **Abstention** (`abstention.*`): terse unanimity hides its errors by construction (0% of terse-unanimous-wrong items caught at 20% abstention). Cot disagreement catches 91%
   of them on Qwen code but only 11-16% on Qwen trivia (below the 20% chance level), 23% on gsm8k (chance). Cot confidence still improves selective accuracy on terse
   answers a little (trivia AUCC 0.771 vs 0.743).
3. **K sensitivity** (`k_sensitivity.*`): the cot effect is stable across K = 4 / 8 / 16 (Qwen trivia: +11.4 / +17.6 / +16.7 pp majority-correct gain in the split-half control; Qwen gsm8k
   +80 / +87 / +87 pp); only the terse unanimous-wrong share depends on K (Qwen gsm8k 20.6% / 14.2% / 10.7%).
4. **Error taxonomy** (`error_taxonomy.csv`): 269 terse-unanimous-wrong examples with their cot outcome, up to 30 per (model, task), balanced between fixed and not fixed, with empty
   `error_type` / `notes` columns for coding.
5. **Standard probe metrics** are columns of `../headline.csv`: AUROC and TPR at 5 / 10 / 20% FPR with CIs, next to the Type A share (e.g. Qwen trivia AUROC 0.67, TPR@10% 0.30;
   Qwen gsm8k 0.63, 0.18; Qwen code 0.86, 0.63).

## Caveats that apply to everything above
* Probe coverage is strict-only: replies without a parsable `ANSWER:` line are dropped before probing (16-19% of Qwen's terse trivia / gsm8k steps, 16% of Llama's trivia steps).
* The killer test is null (probe AUROC for "cot will not fix this" 0.45-0.50 with CIs including 0.5, placebo / text controls alike): decodability does not predict fixability.
* gsm8k concentration is accuracy-driven (difficulty-matched check A is null); the mixed-set and flip metrics are our approximation of a quantity the source abstract does not define.
* Cross-family comparisons also compare prompt styles (Qwen `default`, Llama `direct`).
