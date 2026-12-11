# EXPLORATORY: Result 1 TriviaQA judge-only CoT accepts, blind census audit: results

Status: **EXPLORATORY.** Scored as fixed in `R1_TRIVIA_AUDIT_PROTOCOL_EXPLORATORY.md` (commit 18e29fb, 2026-12-10 22:03 +0530, before labelling; the protocol and BLIND file are unchanged since). Labels: `r1_trivia_judge_audit_LABELLED.csv` (one labeller; file time 2026-12-11 08:57 +0530). Script: `runs_combined/mechanism/score_r1_trivia_audit_EXPLORATORY.py`. No frozen file, label or result is changed.

Validation passed: 89 row_ids identical to the BLIND file (no missing, extra or duplicate), question and answer_text identical row by row, every label in correct / incorrect / ambiguous.

## Labels

| model | samples | correct | incorrect | ambiguous | questions |
|---|---:|---:|---:|---:|---:|
| Llama | 12 | 6 | 6 | 0 | 5 |
| Qwen2.5 | 77 | 47 | 30 | 0 | 25 |
| all | 89 | 53 | 36 | 0 | 29 |

## False-accept rate (judge says correct, v2 says wrong; share the labeller calls incorrect)

Over samples = incorrect / (correct + incorrect). Over questions = unweighted mean of per-question rates (each = mean over its samples). Wilson 95% CIs (for questions applied to the mean with n = questions: an approximation). 'all' over questions = one value per distinct question (29), pooling both models' samples of the one shared question (this pooling is not specified in the protocol).

| model | ambiguous | over samples: k / n | rate [95% CI] | over questions: n | rate [95% CI] | questions with >= 1 false accept | questions all false |
|---|---|---|---|---|---|---|---|
| Llama | excluded (main) | 6 / 12 | 50.0% [25.4, 74.6] | 5 | 40.0% [11.8, 76.9] | 2 | 2 |
| Qwen2.5 | excluded (main) | 30 / 77 | 39.0% [28.8, 50.1] | 25 | 57.7% [38.6, 74.7] | 15 | 14 |
| all | excluded (main) | 36 / 89 | 40.4% [30.9, 50.8] | 29 | 53.2% [35.8, 69.9] | 16 | 15 |
| Llama | counted as false accept (sensitivity) | 6 / 12 | 50.0% [25.4, 74.6] | 5 | 40.0% [11.8, 76.9] | 2 | 2 |
| Qwen2.5 | counted as false accept (sensitivity) | 30 / 77 | 39.0% [28.8, 50.1] | 25 | 57.7% [38.6, 74.7] | 15 | 14 |
| all | counted as false accept (sensitivity) | 36 / 89 | 40.4% [30.9, 50.8] | 29 | 53.2% [35.8, 69.9] | 16 | 15 |

Per cell (descriptive; the 13 shared Qwen2.5 samples are in both Qwen2.5 cells):

| cell | over samples: k / n, rate (main) | sensitivity (ambiguous = false) |
|---|---|---|
| Llama trivia direct | 6 / 12, 50.0% [25.4, 74.6] | 6 / 12, 50.0% [25.4, 74.6] |
| Qwen2.5 trivia default | 7 / 27, 25.9% [13.2, 44.7] | 7 / 27, 25.9% [13.2, 44.7] |
| Qwen2.5 trivia direct | 25 / 63, 39.7% [28.5, 52.0] | 25 / 63, 39.7% [28.5, 52.0] |

## Result 1 TriviaQA repair with the false accepts flipped to wrong

Repair = majority-correct share under CoT (c9-c16) minus under the control (t9-t16), pp of selected items; selection and control graded v2+judge as frozen unless the column says otherwise. 'flipped' = CoT samples labelled incorrect graded wrong; 'flipped + ambiguous' also flips ambiguous. 'judge at selection only' = selection v2+judge, control and CoT v2 only (the case where every outcome-side judge accept, both arms, is false; `JUDGE_SELECTION_ONLY_EXPLORATORY.md`). Item bootstrap 500 draws, seed 0. The control's judge-only accepts were not audited and stay as frozen.

| cell | n sel (v2+judge / v2) | frozen v2+judge | flipped (main) | flipped + ambiguous | judge at selection only | plain v2 |
|---|---|---|---|---|---|---|
| Llama trivia direct | 59 / 118 | +27.1 [+16.1, +39.1] | +25.4 [+15.0, +37.9] | +25.4 [+15.0, +37.9] | +23.7 [+13.3, +35.7] | +16.9 [+10.7, +23.5] |
| Qwen2.5 trivia default | 108 / 150 | +24.1 [+16.1, +32.2] | +23.1 [+15.1, +31.2] | +23.1 [+15.1, +31.2] | +20.4 [+13.6, +28.4] | +16.7 [+11.0, +23.3] |
| Qwen2.5 trivia direct | 159 / 233 | +26.4 [+20.1, +32.4] | +25.2 [+18.8, +31.4] | +25.2 [+18.8, +31.4] | +22.0 [+15.5, +28.1] | +18.5 [+13.5, +23.2] |

Break (still-UW share under CoT minus control), same columns:

| cell | frozen v2+judge | flipped (main) | flipped + ambiguous | judge at selection only | plain v2 |
|---|---|---|---|---|---|
| Llama trivia direct | -67.8 [-79.1, -55.8] | -67.8 [-79.1, -55.8] | -67.8 [-79.1, -55.8] | -67.8 [-79.1, -55.8] | -62.7 [-71.5, -52.7] |
| Qwen2.5 trivia default | -62.0 [-72.4, -51.3] | -62.0 [-72.4, -51.3] | -62.0 [-72.4, -51.3] | -62.0 [-72.4, -51.3] | -51.3 [-60.2, -42.1] |
| Qwen2.5 trivia direct | -64.2 [-71.8, -56.0] | -64.2 [-71.8, -56.0] | -64.2 [-71.8, -56.0] | -62.9 [-70.4, -55.0] | -57.9 [-63.5, -50.9] |

## Caveats

* One labeller, not blind to the study's hypotheses (blind to model, style, item and judge verdict).
* 89 samples cluster in 29 questions; the per-question rate is the less cluster-weighted summary.
* Only CoT-side judge accepts were audited. Judge accepts in the selection half (t1-t8) and the control (t9-t16) are as frozen; the judge's effect through selection is not tested by this audit.
