# Trivia grader: audit results, grader versions, LLM judge, corrected estimates

Sources: the hand-labelled audit CSV (`trivia_audit.csv` in the project root, copied to `runs_combined/phase0/trivia_audit_labeled.csv`; 150 rows: 50 correct / 79 incorrect / 21 ambiguous),
the knowledgefull runs, `grader_sensitivity_labeled.txt` and `grader_sensitivity.json` (all numbers below), `trivia_graders.*`.
Grader versions: **v1** original exact match, **v2** main grader (parenthetical qualifiers, vessel / honorific prefixes, dataset aliases), **v3** proposal (v2 + whole-word containment of the gold in the answer
+ a year inside a gold year range). The audit CSV was made with v2 and strict parsing, so v1 and v2 fix 0 of its rows by construction.

## 1. False-negative rate by stratum and model (hand labels)
Rows whose displayed answer is not graded wrong are excluded (1 row: the vote-tie artefact, row 117); n = 149. FN = labelled "correct" although the grader said wrong; Wilson 95% intervals;
"incl. ambiguous" counts ambiguous rows as correct too.

| stratum | model | n | FN rate [95% CI] | incl. ambiguous |
|---|---|---|---|---|
| terse-unanimous-wrong | both | 50 | 38.0% [25.9, 51.8] (19) | 52.0% |
| terse-unanimous-wrong | Llama-3.1-8B | 25 | **48.0% [30.0, 66.5]** (12) | 64.0% |
| terse-unanimous-wrong | Qwen2.5-7B | 25 | **28.0% [14.3, 47.6]** (7) | 40.0% |
| cot-persisting | both | 50 | 34.0% [22.4, 47.8] (17) | 54.0% |
| cot-persisting | Llama | 25 | 52.0% [33.5, 70.0] (13) | 72.0% |
| cot-persisting | Qwen | 25 | 16.0% [6.4, 34.7] (4) | 36.0% |
| random-wrong | both | 49 | 26.5% [16.2, 40.3] (13) | 34.7% |
| random-wrong | Llama | 24 | 45.8% [27.9, 64.9] (11) | 54.2% |
| random-wrong | Qwen | 25 | 8.0% [2.2, 25.0] (2) | 16.0% |
| **all** | both | 149 | **32.9% [25.9, 40.8]** (49) | |
| **all** | Llama | 74 | **48.6% [37.6, 59.8]** (36) | |
| **all** | Qwen | 75 | **17.3% [10.4, 27.4]** (13) | |

The grader is biased between models: Llama's false-negative rate is about 2.8x Qwen's overall (48.6% vs 17.3%, intervals do not overlap) and higher in every stratum (the per-stratum intervals overlap
in the terse-unanimous stratum). The misses listed in section 2 suggest the cause: Llama more often gives a differently worded or more specific name than the gold, Qwen's terse answers sit closer to it.

**Split of the 150 rows:** 147 matching issues, 2 echoed-placeholder rows (82 and 84, both labelled ambiguous, so none of the false negatives is a parser problem), 1 vote-tie artefact (row 117,
labelled correct, excluded). All 49 false negatives are therefore real matching misses. 6 time-dependent questions are among the rows; none is labelled correct.

## 2. Grader v3 on the labelled rows
| version | fixes of the 49 false negatives | wrongly accepts of the 79 "incorrect" | ambiguous accepted (of 21) |
|---|---|---|---|
| v1 | 0 | 0 | 0 |
| v2 | 0 (by construction) | 0 | 0 |
| **v3** | **27 / 49** (Llama 20/36, Qwen 7/13) | **0 / 79** | 2 / 21 |

v3 fixes 55% of the false negatives and wrongly accepts none of the 79 answers you labelled incorrect (rule of three: the true false-accept rate is below about 4% with 95% confidence).
The 22 it still misses are meaning matches and format variants: Supercontinents / Continents, Solitaire / Patience, Trapezoid / Trapezium, Brooklyn / New York City, Minister / Clergyman,
Director-General of MI5 / Head of MI5, Right triangle / Right angled, The Wild Bunch / The Hole in the Wall Gang, husbands / husband, 4 / four, Colombian / Colombia, Helen / Helen of Troy,
"The Greedy Bastards" / "The Greedies (originally ...)".
Cheap word rules (information only, not graders): singular/plural catches 2 of the 22, number words vs digits 1, "answer contained in the gold" (Helen in Helen of Troy) 5; together **7 of 22**, with
0 wrong accepts on the 79 incorrect rows. That would bring a v4 to about 34 / 49 and leave about 15 meaning matches that need a judge.

## 3. LLM judge (item 2): pipeline ready, validation needs a GPU run
**Status (after the taclpilot_fix session):** the judged audit CSV (`trivia_audit_labeled_judged.csv`) was NOT in the downloaded output (the `taclpilot_fix` zip holds only the 4 sample runs, `status.json`, `timing.json`, `style_comparison.csv`; no judge cell was run), and no such file exists anywhere under the project. So `judge_eval` has not been run and there are still no agreement / kappa / false-accept / false-reject numbers. Section 4 below was re-run with `grader_sensitivity --labels runs_combined/phase0/trivia_audit_labeled.csv` on `unzipped_knowledgefull/runs_knowledgefull` and reproduces the numbers unchanged.

`judge_trivia` is now a real grader pipeline (all local, nothing leaves the machine):
* **Prompt** (version v2): the constant instruction first (so vLLM's prefix cache shares it), then question, reference, other accepted forms, the model answer (cleaned: the ANSWER line, the text before an
  echoed placeholder); counts synonyms, spelling / plural variants, longer or shorter names and TRUE more-specific answers (a place inside the reference place, a date inside the reference decade) as
  correct, vague or different answers as incorrect; one-word reply CORRECT / INCORRECT / AMBIGUOUS.
* **Audit mode** (`--labels audit.csv`): fills `llm_judge` -> `*_judged.csv`; `judge_eval` then reports agreement, Cohen's kappa (3-class and correct-vs-rest), the false-accept rate (judge correct | hand
  incorrect) and false-reject rate (judge not correct | hand correct) with Wilson intervals, overall and per model (so a self-preference bias shows up as a model difference).
* **Pairs mode** (`--roots <trivia runs>`): judges every DISTINCT (item, answer) pair the main grader calls wrong, over all trivia runs, writes `judge_cache.json`; `graders --judge_cache` then reports
  the main numbers under **v2 + judge** (a sample whose normalized answer the judge accepted counts as the gold). Only answers v2 rejects are judged; v2-accepted answers are never overridden.
* Tested with a mocked judge model (`test_judge.py`: known confusion matrix, audit and pairs mode, the `v2 + judge` numbers).

**Why I could not validate it here:** no judge weights are on this machine (the cached model folders are tokenizer stubs), the local PyTorch is the CPU-only build and 2.4 GB of RAM are free; a 7-8B judge needs
the GPU. So there are NO agreement / kappa numbers yet. A Kaggle cell (Part 1, section 8) runs the validation: add the labelled audit CSV as a dataset, set `AUDIT_CSV` and `JUDGE_MODELS`.

**Which model:** the command uses whatever `--model` says (the CLI default, Qwen2.5-0.5B, is far too small for this). Recommendation: validate **Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct** (both are
already downloaded in the sessions, no extra download) and pick the better kappa / false-accept rate; neither is a neutral judge for its own answers, which `judge_eval`'s per-model rows will expose.
A third-family judge (e.g. Gemma-3-4B-it, gated) is the option if a family bias shows.

**GPU time on Kaggle (T4 x2, vLLM, greedy, 4 new tokens; prompt throughput is an assumption, not a measurement):**
| job | prompts | tokens | estimate |
|---|---|---|---|
| validation on the 150 hand labels, per judge model | 150 | ~40k | **~4-8 min** (start-up ~2 min, plus ~4 min the first time for the 16 GB download) |
| judge all distinct wrong (item, answer) pairs of the 4 trivia runs (2 models x terse + cot, 2000 items each) | **13,582** (1,567 distinct items) | ~3.6M (262 tokens per prompt; ~1.5M new tokens with the prefix cache) | **~10-25 min, central 15** at 2-4k prompt tokens/s |
| only the majority answers the grader calls wrong | ~2,400 | ~0.6M | **~3-5 min** |
| **total with two validated judges + the full pairs run** | | | **~35-45 min** |

## 4. Hand-label-corrected estimate (no GPU)
Method: the terse-unanimous-wrong (UW) items split into those cot fixed (share f, observed) and those it did not; a share s_f of the fixed group and s_nf of the not-fixed group are really correct
(false negatives, estimated from the labelled rows of the same model: s_nf from the 50 cot-persisting rows plus the not-fixed rows of the terse-UW stratum, s_f from the fixed rows of the terse-UW stratum).
Corrected cot-fix share = f(1-s_f) / [f(1-s_f) + (1-f)(1-s_nf)]; corrected UW rate = observed rate x that denominator. Intervals: Monte Carlo over Beta posteriors of f, s_f, s_nf and the observed rate
(20,000 draws), median and 2.5-97.5%.

| model | quantity | observed (v2) | corrected, ambiguous = wrong [95%] | corrected, ambiguous = correct [95%] |
|---|---|---|---|---|
| Llama-3.1-8B | terse unanimous-wrong rate | 5.2% | **2.7% [1.9, 3.6]** | 1.7% [1.1, 2.6] |
| Llama-3.1-8B | share of terse-UW items cot fixes | 15.4% | **21.0% [8.5, 35.7]** | 22.4% [6.0, 43.0] |
| Qwen2.5-7B | terse unanimous-wrong rate | 8.1% | **6.3% [5.0, 7.6]** | 5.1% [3.9, 6.4] |
| Qwen2.5-7B | share of terse-UW items cot fixes | 17.4% | **20.6% [12.9, 29.1]** | 25.3% [15.7, 35.9] |

Reading: the false negatives halve Llama's unanimous-wrong rate (5.2% -> 2.7%) and trim Qwen's by about a quarter (8.1% -> 6.3%), so the two models' rates move closer (2.7% vs 6.3%) but Qwen still has
more unanimous errors; the cot-fix share rises for both, to about 21%, because most false negatives sit in the not-fixed group. The cot-fix intervals are wide (the fixed group has only 4 and 5 labelled
rows, s_f = 1/4 and 0/5). Limits: only false negatives INSIDE the unanimous-wrong set are corrected (false negatives in mixed items would also lift vote accuracy and are not covered); 25 labelled rows
per model and stratum; a cruder correction that puts all false negatives into the not-fixed group (Llama 29.6%, Qwen 24.2% cot-fix) is in `grader_sensitivity_labeled.txt`. The v3 and judge graders,
once the judge is run, replace this correction by an actual re-grade.

## 5. Earlier follow-up items (kept)
* **Row 117** ("tony blair" vs gold "Tony Blair"): not a matching error but a vote TIE (5 "tony blair", 5 "aung san suu kyi", 5 others); the item counted as not correct while the displayed example is the
  gold. The export no longer lists such items and adds `terse_vote_distribution`, `answer_graded_wrong`, `time_dependent`; `grader_sensitivity` excludes such rows automatically.
* **Rows 82 / 84** (Qwen "Ankle ANSWER: <short answer>"): echoed template. Strict now = invalid, lenient = the text before the placeholder. Echo counts: Qwen trivia default 501 / 32,000 samples (1.57%, 128 of 2000
  steps), popqa default 20 / 2,400 (0.83%), trivia cot 21 / 32,000 (0.07%); Llama and Qwen3 about 0. Effect on Qwen trivia strict labels: low-valid 329 -> 367, unanimous-correct 670 -> 690, mixed 840 -> 782,
  unanimous-wrong unchanged (161).
* **Time-dependent questions:** 28 strong + 19 weak = 47 of 2000 (2.4%); excluding them changes the numbers by 0.1-0.9 points.

Main trivia numbers side by side (terse = Qwen `default` / Llama `direct`, 2000 items, strict parsing unless stated; Type A re-fitted per grader at the layer the full analysis chose):

| model | grader | terse acc | cot acc | cot gain | unan-wrong (n) | cot fixes terse-UW [95% CI] | Type A [95% CI] |
|---|---|---|---|---|---|---|---|
| Qwen | v1 | 0.539 | 0.555 | +0.016 | 8.3% (166) | 16.9% [11.9, 23.3] | 0.22 [0.14, 0.32] |
| Qwen | **v2** | 0.545 | 0.563 | +0.018 | 8.1% (161) | 17.4% [12.3, 24.0] | 0.22 [0.12, 0.31] |
| Qwen | v3 | 0.577 | 0.592 | +0.015 | 7.2% (145) | 18.6% [13.1, 25.7] | 0.22 [0.13, 0.34] |
| Qwen | v2 lenient | 0.511 | 0.562 | +0.051 | 9.2% (185) | 17.8% [13.0, 24.0] | n/a |
| Qwen | v2, excl. time-dependent (1953) | 0.548 | 0.566 | +0.018 | 8.0% (157) | 17.8% [12.6, 24.6] | n/a |
| Llama | v1 | 0.681 | 0.790 | +0.109 | 5.5% (110) | 14.5% [9.2, 22.3] | 0.14 [0.05, 0.27] |
| Llama | **v2** | 0.690 | 0.799 | +0.109 | 5.2% (104) | 15.4% [9.7, 23.5] | 0.12 [0.03, 0.24] |
| Llama | v3 | 0.730 | 0.835 | +0.105 | 4.2% (84) | 16.7% [10.2, 26.1] | 0.14 [0.03, 0.29] |
| Llama | v2 lenient | 0.694 | 0.798 | +0.104 | 5.7% (114) | 14.0% [8.8, 21.6] | n/a |
| Llama | v2, excl. time-dependent (1953) | 0.692 | 0.801 | +0.109 | 5.0% (98) | 16.3% [10.3, 24.9] | n/a |

v3 raises terse accuracy by 3-4 points and lowers the unanimous-wrong share by about 1 point; the cot gain, the cot-fix share and Type A hardly move. The hand-label correction in section 4 is larger than
v3's re-grade (Llama 5.2% -> 2.7% vs 4.2%) because v3 fixes only 55% of the false negatives and the correction also covers the meaning matches v3 cannot see.
