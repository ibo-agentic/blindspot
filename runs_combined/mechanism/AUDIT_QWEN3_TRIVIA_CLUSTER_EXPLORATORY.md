# EXPLORATORY: trivia judge audit with question-level resampling (not part of the protocol)

Protocol sha256 f8948f229bd280126cf510a0f2f8004b0502b3537d3af3da826a2d6555093fad (unchanged). Labels runs_combined\mechanism\qwen3_trivia_blind_audit_LABELLED.csv; 2000 draws, seed 1. The frozen audit label (**trivia advantage survives the audit**) and the frozen H8 label (**native thinking repairs facts beyond CoT prompting**) are unchanged; this file only describes.

Check: the 'row' mode reproduces AUDIT_QWEN3_TRIVIA_RESULTS.json exactly (point and CIs).

Audited questions: think 25, CoT 21.

| variant | precision think | precision CoT | corrected d_trivia [95% CI] | lower > 0 | corrected H8 [95% CI] | lower > 0 |
|---|---:|---:|---|---|---|---|
| scorer (rows resampled; frozen audit) | 27.5% | 30.0% | +7.7 [+2.3, +13.4] | yes | +8.3 [+4.7, +12.2] | yes |
| 1. cluster bootstrap, row-level precision | 27.5% | 30.0% | +7.7 [+1.9, +13.4] | yes | +8.3 [+4.3, +12.3] | yes |
| 2. question-level precision, cluster bootstrap | 24.0% | 38.1% | +7.2 [+1.6, +12.8] | yes | +8.1 [+4.1, +12.1] | yes |

Unchanged in every variant: Computing = mean(d_code, d_gsm8k) = -4.7; d_popqa, d_code, d_gsm8k; the item bootstrap of all tasks.
Moves: the label resampling (row vs question) changes only the CIs; the question-level precision also changes the point estimates.
