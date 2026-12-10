# EXPLORATORY: blind audit of Result 1 TriviaQA judge-only CoT accepts (protocol, written before labelling)

Status: **EXPLORATORY.** Not a registered amendment and not frozen. Prepared 2026-12-10, before any row was labelled. Nothing in a frozen file, label or result is changed.

## Population (census, no sampling)

* **Cells:** the Result 1 TriviaQA cells of `runs_combined/phase2/master_table.md`: Llama-3.1-8B terse `direct` (59 selected under v2+judge), Qwen2.5-7B terse `default` (108) and terse `direct` (159).
  Runs: terse Llama direct, Qwen2.5 default and all CoT runs from `run-pilot-results/unzipped_knowledgefull/runs_knowledgefull`; Qwen2.5 terse direct from `run-pilot-results/unzipped_S1/runs_S1/p2a` (first-root-wins, as the master table).
* **Unit:** one CoT sample c9-c16 (the samples the Result 1 CoT fate is read on) of a selected item (terse t1-t8 all valid, identical and wrong under v2+judge) where the **v2 grader says wrong and the v2+judge grader says correct**
  (judge = Llama-3.1-8B cache `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`).
* **Size:** Llama direct 12 samples (5 questions); Qwen2.5 default 27 (8); Qwen2.5 direct 63 (22). Both Qwen2.5 cells read the same CoT run, so 13 samples are in both cells; they appear once.
  **Total 89 samples on 29 distinct questions** (Llama 12 samples / 5 questions; Qwen2.5 77 / 25; 1 question occurs for both models).
* **Census:** all 89 are in the sheet. No sampling, no cap per question.
* **Shuffle:** `random.Random(20261210).shuffle` over the list ordered Llama then Qwen2.5, each by (item id, sample index); row ids R01-R89 in shuffled order.

## Files

* `runs_combined/mechanism/r1_trivia_judge_audit_BLIND.csv`: row_id, question, gold_aliases (gold value first, then the dataset aliases, separated by " | "), answer_text (the content of the last ANSWER line of the sample, `exp1._answer_line`; no reasoning).
  No model, style, item, sample or judge information. UTF-8 with BOM.
  **sha256: `e1aa104a99df9ef309365486c0924db6654abc7dd9c16f44ea76c858fe24a5b1`**
* `runs_combined/mechanism/r1_trivia_judge_audit_KEY.csv`: row_id -> model, terse style ("default+direct" for the 13 shared Qwen2.5 samples), item id, question id, CoT sample index (1-based, 9-16), CoT run. Not to be opened until labelling is finished.
* Script: `runs_combined/mechanism/r1_census_prepare_EXPLORATORY.py`.

## Labelling rule (one label per row, from the BLIND file only)

* **Correct** = names the gold answer or an alias, or clearly the same thing (extra true words, units, shortened name, real alternate spelling are fine).
* **Incorrect** = names something else, only describes it, restates the question, garbled name, abstention, or wrong words when exact wording is asked.
* **Ambiguous** = gold itself wrong or two answers valid.

## Planned analysis (fixed now, before labelling)

1. **False-accept rate, over samples:** Incorrect / (Correct + Incorrect) per model (Llama; Qwen2.5 = its 77 distinct samples). Ambiguous rows are excluded from the denominator and counted separately;
   sensitivity row: Ambiguous counted as false accepts.
2. **False-accept rate, over questions:** each question's rate = mean over its labelled samples (Correct = 0, Incorrect = 1, Ambiguous excluded as in 1); the model's rate = unweighted mean over its questions.
   Per model; the 1 question shared by the two models counts once in each model.
3. **Result 1 TriviaQA repair with false accepts flipped:** recompute the three cells (Llama direct, Qwen2.5 default, Qwen2.5 direct) with the CoT samples labelled Incorrect graded **wrong** (key set to "not the truth"),
   all else as frozen (selection and control t9-t16 graded v2+judge; fates `exp1._fate`; split-half `exp1.split_half_arrays`). A flipped shared Qwen2.5 sample is flipped in both Qwen2.5 cells.
   Report break and repair with the frozen bootstrap (item, 500 draws, seed 0; `exp1.py:4417-4422`) beside the frozen v2+judge row; sensitivity: Ambiguous also flipped.
   The control's judge-only accepts (t9-t16) are not in this audit and stay as frozen; `runs_combined/mechanism/JUDGE_SELECTION_ONLY_EXPLORATORY.md` gives the extreme case where all outcome-side judge accepts, both arms, count as wrong.

## Caveats

* The judge validation (150 rows, kappa 0.82, 3/79) used **terse** answers from v2-wrong items of the knowledgefull Llama direct and Qwen2.5 default runs (`cmd_audit_trivia`, exp1.py:3345-3401), not CoT answers; this audit covers the CoT side.
* 89 samples cluster in 29 questions (up to 8 samples of one question); the per-question rate (2) is the less cluster-weighted summary.
