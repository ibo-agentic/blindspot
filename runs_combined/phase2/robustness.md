# Robustness checks (Phase 2)

CPU only, from saved results; no existing number was changed. Cells = model x task x prompt with hidden states (the cells of the master table); trivia / PopQA under v2+judge unless stated.

## 1. Threshold sensitivity of the boxes

16 cells. Baseline = fixable >= +40 pp with CI lower bound > +20 pp, not fixable <= +20 pp. For another fixable cutoff c the CI rule moves with it (lower bound > c - 20 pp). Decodability (the paired-baseline criterion) does not depend on these cutoffs. The ordering test (repaired(computing) > repaired(trivia) > repaired(PopQA), `paper_numbers.txt`) compares repair rates directly and uses **no cutoff**, so it is unaffected by construction. The last three columns give the ladder at the box level: how many cells of each class are *repairable* / *intermediate* / *not repairable* under that cutoff pair.

| fixable >= | not fixable <= | cells changing box | which (baseline -> new) | computing R/I/N (of 11) | trivia R/I/N (of 3) | PopQA R/I/N (of 2) | box-level ladder computing > trivia > PopQA |
|---|---|---|---|---|---|---|---|
| +30 | +15 | 0 | - | 11/0/0 | 0/3/0 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +30 | +20 | 0 | - | 11/0/0 | 0/3/0 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +30 | +25 | 1 | Qwen2 trivia (default) unclassified -> UNKNOWN | 11/0/0 | 0/2/1 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +40 | +15 | 0 | - | 11/0/0 | 0/3/0 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +40 | +20 | 0 | - | 11/0/0 | 0/3/0 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +40 | +25 | 1 | Qwen2 trivia (default) unclassified -> UNKNOWN | 11/0/0 | 0/2/1 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +50 | +15 | 0 | - | 11/0/0 | 0/3/0 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +50 | +20 | 0 | - | 11/0/0 | 0/3/0 | 0/0/2 | yes (trivia = PopQA repairable share) |
| +50 | +25 | 1 | Qwen2 trivia (default) unclassified -> UNKNOWN | 11/0/0 | 0/2/1 | 0/0/2 | yes (trivia = PopQA repairable share) |

## 2. Llama-3.1-8B cot non-completion (trivia, PopQA)

A cot sample is *invalid* when no answer was parsed (key = None). Causes: (a) generation hit the token cap (finish = length, 1024 tokens), (b) the model stopped on its own (finish = stop) without a usable `ANSWER:` line, (c) of (b), the reply contains an explicit give-up phrase ("unable to", "I don't know"/"I do not know", "cannot determine", "not sure").

| task | cot samples | invalid | (a) cap hit | (b) stopped, no ANSWER | (c) of (b) with give-up phrase | items with >= 1 invalid sample | selected UW items (v2+judge) | selected items with cot fate = low-valid | of those, mostly cap hits |
|---|---|---|---|---|---|---|---|---|---|
| trivia | 32000 | 4299 (13.4%) | 1568 (36% of invalid) | 2731 (64%) | 177 (6% of (b); 4.1% of invalid) | 1059 of 2000 (53%) | 59 | 14 (24%) | 5 of 14 |
| popqa | 32000 | 6617 (20.7%) | 884 (13% of invalid) | 5733 (87%) | 730 (13% of (b); 11.0% of invalid) | 1460 of 2000 (73%) | 118 | 29 (25%) | 2 of 29 |

**Repaired, all selected vs finished-only, with bounds (Llama; split-half, cot samples 9-16).** Lower bound = unfinished items counted as not repaired (the table value); finished-only = unfinished items dropped; upper bound = every unfinished selected item would have been repaired.

| task | grader | n selected | unfinished | repaired (lower bound) | repaired, finished only | repaired (upper bound) |
|---|---|---|---|---|---|---|
| trivia | v2+judge | 59 | 14 (24%) | +27 pp | +36 pp [+21, +51] | +51 pp |
| trivia | v2 | 118 | 19 (16%) | +17 pp | +20 pp [+13, +29] | +33 pp |
| popqa | v2+judge | 118 | 29 (25%) | +5 pp | +7 pp [+2, +12] | +30 pp |
| popqa | v2 | 151 | 32 (21%) | +5 pp | +6 pp [+2, +10] | +26 pp |

**GPU estimate for re-running only the cap-hit samples with max_tokens = 2048 (not run).** Throughput is taken from each stored run (generated tokens / (sampling_seconds - start-up), 16 samples per item, vLLM on 2 x T4). A cap-hit sample cannot be resumed: it is regenerated from the prompt, so its cost is its full new length, assumed 1536 tokens on average (range 1100-2048). Throughput at 2048 tokens is probably lower than at 1024 (KV cache), so the upper figure is the safer budget. Option A = regenerate only those samples; option B = regenerate every sample of the items that had >= 1 cap hit (the current sampler works item by item, so B needs no new code, A needs a small change).

| task | run tokens/s | cap-hit samples | option A: GPU time (1100 / 1536 / 2048 tokens each) | items with >= 1 cap hit | option B: GPU time (same assumption) |
|---|---|---|---|---|---|
| trivia | 840 | 1568 | 34 / 48 / 64 min | 587 of 2000 | 67 / 81 / 97 min |
| popqa | 807 | 884 | 20 / 28 / 37 min | 532 of 2000 | 47 / 55 / 64 min |

Plus about 7 min start-up per notebook session (model load); both tasks together fit in one session in either option (option A about 1.3 h in total at 1536 tokens, option B about 2.3 h). Note what this would and would not fix: only 36% (trivia) and 13% (PopQA) of the invalid samples hit the cap; the rest stopped on their own without an `ANSWER:` line, so a larger cap leaves most unfinished samples unfinished (and of the selected UW items with an unfinished cot fate, only 5 of 14 (trivia) and 2 of 29 (PopQA) are mostly cap hits). A cheaper alternative that needs no new sampling is the finished-only bound above.

## 3. Confound check: does task type matter after the terse error rate?

16 cells (trivia / PopQA v2+judge); outcome = repaired (pp, split-half majority-correct gain); predictor = terse error rate = 1 - vote accuracy of the terse run on the same labels (in pp); OLS, 95% CIs by bootstrap over cells.

| model | terse error rate (per +1 pp) | knowledge term (pp) | Llama term (pp) | R^2 |
|---|---|---|---|---|
| repaired ~ error rate | +0.94 [+0.31, +1.42] | - | - | 0.35 |
| + knowledge indicator | +0.23 [-0.16, +1.28] | -47.84 [-66.31, +2.32] | - | 0.78 |
| + knowledge + family | +0.22 [-0.23, +1.27] | -48.23 [-67.28, +1.75] | -3.84 [-18.81, +10.02] | 0.78 |

Raw association: Spearman(terse error rate, repaired) = +0.56 over all cells; within computing cells (n=11) +0.77; within knowledge cells (n=5) -0.80.

Reading: the error-rate slope shrinks from +0.94 to +0.23 per pp once task type is in the model and the knowledge term stays large (about -48 pp, CI [-66, +2]: its upper end only just reaches 0, because only 5 cells are knowledge cells). Within computing cells repair rises with error rate (hard tasks such as gsm8k are repaired most); within the 5 knowledge cells it falls (-0.80, n = 5, descriptive only). The clearest contrast needs no model: PopQA (Qwen 74%, Llama 61% terse error rate) and code / gsm8k / strings (Qwen code 72%, Llama code 74%, Qwen gsm8k 75-81%, Llama strings 58%) have the same error rate but repair rates of +5 to +9 pp versus +55 to +92 pp, so the error rate alone does not explain the gap; task type does.

Cell values (terse error rate, repaired): Llama code (direct): 74%, +80; Qwen2 code (direct): 72%, +87; Llama cruxeval (direct): 60%, +53; Qwen2 cruxeval (default): 55%, +50; Llama gsm8k (direct): 85%, +92; Qwen2 gsm8k (default): 81%, +87; Qwen2 gsm8k (direct): 75%, +88; Llama lists (direct): 54%, +65; Qwen2 lists (direct): 51%, +62; Llama popqa (direct): 61%, +5; Qwen2 popqa (default): 74%, +9; Llama strings (direct): 58%, +55; Qwen2 strings (direct): 60%, +65; Llama trivia (direct): 18%, +27; Qwen2 trivia (default): 34%, +24; Qwen2 trivia (direct): 35%, +26.

**PopQA popularity (cleanest within-task evidence: same task, same prompt and answer format, only the item's popularity varies).** Pooled over both models, v2+judge: repaired rises with log10(s_pop), slope +0.92 log-odds per decade, 95% CI [+0.32, +1.52] (bootstrap [+0.34, +1.60]), odds ratio 2.51 per decade; repaired / selected by bin (rare -> famous): 1/52 (2%), 4/65 (6%), 2/44 (5%), 6/36 (17%), 2/19 (11%); 216 selected items, 15 repaired. Under v2 the slope is +0.52 [+0.01, +1.03] (bootstrap [-0.03, +1.07]). Caveat: within PopQA the terse error rate also falls with popularity (Qwen terse accuracy 0.14 -> 0.39, Llama 0.14 -> 0.57 from rare to famous), so this shows that repair tracks how much the model plausibly knows, but it cannot separate popularity from error rate; it does hold the task and format fixed, which the cross-task regression above cannot.

## 4. Decodability vs repair: how weak is the evidence?

* **main** (trivia / PopQA v2+judge): 16 cells = 14 distinct model x task combinations (Qwen gsm8k and trivia appear with two prompts). rho = -0.10. Leave-one-cell-out: range -0.17 (without Qwen2 code (direct)) to +0.09 (without Llama gsm8k (direct)); sign changes in 3 of 16. Duplicate prompts collapsed (14 cells): rho = -0.00. Leave-one-task-out: code -0.20, cruxeval -0.20, gsm8k +0.62, lists -0.19, popqa -0.22, strings -0.19, trivia -0.25.
* **v2** (trivia / PopQA v2): 16 cells = 14 distinct model x task combinations (Qwen gsm8k and trivia appear with two prompts). rho = -0.01. Leave-one-cell-out: range -0.09 (without Llama trivia (direct)) to +0.21 (without Llama gsm8k (direct)); sign changes in 3 of 16. Duplicate prompts collapsed (14 cells): rho = +0.12. Leave-one-task-out: code -0.09, cruxeval -0.13, gsm8k +0.74, lists -0.06, popqa -0.10, strings -0.06, trivia -0.23.

With 16 cells (14 distinct model x task combinations, two model families, 5 task classes) and bootstrap CIs of about [-0.6, +0.6] (`paper_numbers.txt`), the data cannot show any monotone relation between Type A and repair, in either direction: the honest statement is "no detectable association (rho = -0.1 [-0.62, +0.55]); decodability and repair look independent, but 16 cells cannot rule out a moderate correlation". The two dissociations are the evidence for independence, not the correlation: gsm8k (repaired 87-94%, not decodable) and PopQA (decodable, repaired 5-9%).

