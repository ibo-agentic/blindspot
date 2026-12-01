# Recognition test: exploratory numbers (not part of any decision rule)

Computed by `recog_extra.py` with the frozen `recognition_analysis.py` functions (unmodified); 95% CIs: item bootstrap within set x model blocks, 10,000 draws, seed 0.

## Gold-vs-foil win rate: trivia-unrepaired and PopQA-repaired

| set | task | model | n | win rate [95% CI] |
|---|---|---|---|---|
| selected_unrepaired | trivia | Qwen2.5-7B-Instruct | 152 | 88.8% [83.6, 93.4] |
| selected_unrepaired | trivia | Llama-3.1-8B-Instruct | 43 | 90.7% [81.4, 97.7] |
| selected_unrepaired | trivia | **both models** | 195 | 89.2% [84.6, 93.3] |
| selected_repaired | popqa | Qwen2.5-7B-Instruct | 9 | 88.9% [66.7, 100.0] |
| selected_repaired | popqa | Llama-3.1-8B-Instruct | 6 | 83.3% [50.0, 100.0] |
| selected_repaired | popqa | **both models** | 15 | 86.7% [66.7, 100.0] |

## Implied share of PopQA-unrepaired items that are recognised (two-group mixture; exploratory)

**Assumption: unrecognised items win the gold-vs-foil comparison 50% of the time (chance), and recognised items win as often as the always-correct items.** The number is only as good as this assumption; it is not part of the frozen rules.

share = (w - 0.5) / (a - 0.5) with w = PopQA-unrepaired win rate 65.7% (n 201), a = PopQA always-correct win rate 96.2% (n 400)

**implied recognised share: 33.9% [19.9, 48.1]** (pooled over both models)

* Qwen2.5-7B-Instruct: w 59.6%, a 95.0% -> implied share 21.2% [-1.3, 43.7]
* Llama-3.1-8B-Instruct: w 70.5%, a 97.5% -> implied share 43.2% [24.4, 60.8]
