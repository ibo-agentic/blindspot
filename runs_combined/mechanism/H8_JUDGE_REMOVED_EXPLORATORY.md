# EXPLORATORY: amendment 8 H8 with judge accepts removed from the think / CoT samples (frozen selection)

Description only; the frozen H8 label is unchanged. Terse arm (selection and control) on the frozen main grader; only think / CoT samples re-graded. Selected items unchanged: trivia 213, popqa 242, code 230, gsm8k 419. Bootstrap 2000 draws, seed 1. Frozen row reproduces RESULTS_QWEN3_THINK_VS_COT.json: **True**. Abstention / non-answer pairs from GRADER_CHECKS_EXPLORATORY.json: 446.

| variant | d_trivia [95% CI] | d_popqa [95% CI] | Facts [95% CI] | Computing [95% CI] | H8 [95% CI] |
|---|---|---|---|---|---|
| frozen (v2+judge) | +10.3 [+5.4, +15.2] | -0.4 [-4.0, +3.1] | +5.0 [+2.0, +7.9] | -4.7 [-7.0, -2.6] | +9.7 [+6.0, +13.5] |
| judge-only accepts removed (v2 on think / CoT) | +6.6 [+1.8, +11.7] | -0.4 [-3.4, +2.7] | +3.1 [+0.2, +6.1] | -4.7 [-7.0, -2.6] | +7.8 [+4.2, +11.6] |
| abstention / non-answer accepts removed | +9.9 [+5.0, +14.6] | -0.4 [-3.7, +2.9] | +4.7 [+1.8, +7.5] | -4.7 [-7.0, -2.6] | +9.4 [+5.9, +13.0] |
