# Judge audit for amendment 8, trivia only (protocol, written before the sample is drawn)

Status: written after the amendment 8 result (RESULTS_QWEN3_THINK_VS_COT.md) and BEFORE the audit sample was drawn or any row was labelled.
It changes nothing in amendment 8, its analysis script or its results. The frozen H8 label is reported unchanged. This audit is reported next to it.

Why: in amendment 8, H8 depends on trivia (d_trivia = +10.3 pp under v2 + judge, +3.8 pp under v2 alone). This audit checks whether the trivia advantage of
native thinking over CoT prompting depends on answers that only the Llama judge accepted, and whether the judge accepts more wrong answers in one arm than the other.

## 1. Population

- Task: trivia (Qwen/Qwen3-8B). Data: the runs used by the amendment 8 analysis:
  - stored: `run-pilot-results/unzipped_S1/runs_S1/p2b`, `run-pilot-results/unzipped_S2/runs_S2/p2b`;
  - new: `runs_combined/qwen3_full/A/runs_QWEN3_FULL_A`, `runs_combined/qwen3_full/B/runs_QWEN3_FULL_B`;
  - judge caches: `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`, `runs_combined/qwen3_full/A/runs_QWEN3_FULL_A/judge/judge_cache.json`.
- Arms: `direct_think` (think) and `cot_nothink` (CoT).
- Items: the 213 trivia items selected under the main grader (v2 + judge) of amendment 8. Selection is unanimous-wrong on terse samples 1-8, exactly as in `qwen3_think_vs_cot_analysis.py`.
- Samples: the samples the repair rule uses, i.e. samples 9-16 of the arm.
- A sample is in the population if and only if:
  - the v2 alias grader (no judge) gives a valid key that is NOT the truth, AND
  - the main grader (v2 + judge) gives the truth.
  These are the **judge-only accepts**. Truncated or unparsed samples are never in the population.
- The population is built per arm. One unit = one sample (an item can contribute several samples, and the same normalised answer can recur).

## 2. Sample

- 40 rows per arm, drawn uniformly without replacement from that arm's population with `random.Random(20261210)`:
  - think first, then CoT;
  - the 80 rows are then shuffled together with the same generator.
- If an arm has fewer than 40 population samples, the build stops and nothing is written.
- Blind file `qwen3_trivia_blind_audit.csv` has columns `row, question, gold_value, gold_aliases, model_answer, hand_label`. It uses the same format and encoding (UTF-8 with BOM) as `mixed_blind_audit.csv`; `hand_label` is empty. The arm and the judge verdict are hidden.
- Content of the columns:
  - `question`: the first line of the prompt, without "Question:".
  - `gold_value`: the stored gold value.
  - `gold_aliases`: the first 8 v2 aliases, sorted, joined with " | ".
  - `model_answer`: the answer the grader and the judge read. For think samples it is the text after the last `</think>`. For both arms that text then goes through `exp1.judge_answer_text` (the content of the ANSWER line), as in `mixed_blind_audit.csv`. Both arms therefore look the same, so the arm stays hidden.
- Separate key `qwen3_trivia_blind_audit_KEY.csv` (not to be opened before labelling) has columns `row, arm, judge_verdict, item_id, qid, sample_index, answer_norm`.

## 3. Measure

- Hand labels: exactly one of `correct` / `incorrect` / `ambiguous`, with the same instructions as the mixed audit. `incorrect` or `ambiguous` counts as NOT correct.
- Per arm a:
  - precision p_a = (# correct) / 40;
  - false-accept rate FA_a = 1 - p_a, with a Wilson 95% CI.
- Difference between arms: FA_think - FA_CoT, with a Newcombe hybrid-score 95% CI (built from the two Wilson intervals).

## 4. Correction

- Corrected d_trivia = repaired(think) - repaired(CoT) on the same 213 selected items, recomputed after re-weighting the judge-only accepts of each arm by that arm's hand-verified precision.
- One judge verdict covers one (item, normalised answer) pair, so the re-weighting acts per pair:
  - in each arm, each distinct judge-only pair is kept as correct with probability p_a;
  - otherwise all samples of that pair in that arm get back their v2 key (wrong).
  - The arm's fate on samples 9-16 is then recomputed with `exp1._fate` (min_valid 6), and repaired = (share maj_correct under the arm) - (share maj_correct under the terse control). This is the frozen rule, unchanged.
- What is NOT changed:
  - the terse arm, the selection and the control fate stay on the main grader. The control is identical in both arms and cancels in d.
  - code, gsm8k and popqa are unchanged.
- Point estimate: the mean over 2000 Monte Carlo draws of the pair flips, with p_a at its point value and every item weighted 1.
- 95% CI: 2000 draws, numpy `default_rng(1)`. In each draw:
  1. resample trivia items by `group` (as in the frozen script, the same weights for both arms);
  2. resample each arm's 40 hand labels with replacement to get p_a*;
  3. flip the pairs with p_a*;
  4. compute d.
  The CI is the 2.5 and 97.5 percentiles.
- Corrected H8:
  - Facts = mean(corrected d_trivia, d_popqa); Computing = mean(d_code, d_gsm8k); H8 = Facts - Computing.
  - d_popqa, d_code and d_gsm8k are computed exactly as in the frozen script.
  - In each draw every task's items are resampled by group, as in the frozen script. The trivia draw is the one from the correction.
  - Same 2000 draws; percentile CI.
- One sensitivity, which plays no part in the decision: the corrected d_trivia with `ambiguous` counted as correct.

## 5. Decision (stated before the sample is drawn)

- If the 95% CI lower bound of the corrected d_trivia is above 0: report **"trivia advantage survives the audit"**.
- Otherwise: report **"trivia advantage depends on judge accepts"**, and say so in the paper.
- Either way, the frozen H8 label of amendment 8 ("native thinking repairs facts beyond CoT prompting") is reported unchanged, with this audit next to it.

## 6. Order

1. This protocol and its sha256 (`AUDIT_QWEN3_TRIVIA_PROTOCOL.sha256.txt`).
2. Build the sample (`qwen3_trivia_audit.py make`). It refuses to run if this file does not match its recorded sha256.
3. Hand labelling, without the key.
4. Scoring (`qwen3_trivia_audit.py score`). It refuses to run until every `hand_label` is filled and if this file does not match its sha256. No repair or d number is computed or printed before that.
