# Recognition test: results (frozen rules)

Scores: `run-pilot-results/unzipped_RECOG/runs_RECOG` (1,285 items expected; scored 1285). Analysis: `recognition_analysis.py` sha256 `e10f17e01063530e52a98f530500b5d9a41b67bfa8775223682ef990def4d218` (= the current entry of `ANALYSIS_SCRIPTS.sha256.txt`), run unmodified. Rules: `DECISION_RULES.md` section 1 + amendments 1-3 (hashes checked, see the run checks in the chat report). This file adds CIs to two reported-only tables with the frozen script's own bootstrap (`results_recog_report.py`); it adds no rule and no interpretation.

## Verbatim from the frozen analysis

* sanity: always-correct gold-vs-foil win rate 97.5% (n 800; needs >= 90%)

**Decision (DECISION_RULES.md section 1): INCONCLUSIVE (reported as is)**

**AMENDMENT 3: no foil-difficulty confound (foil difficulty trivia - PopQA (always-correct) +2.5 pp [+0.3, +4.7]; needs > 10 pp with CI above 0); the section-1 decision stands as the main result (within-PopQA contrast unrepaired - always-correct -30.6 pp [-37.3, -23.9], reported)**

Other lines of the frozen output:

* PopQA-unrepaired win rate 65.7% (n 201); trivia-repaired 93.2% (n 74)
* gap trivia-repaired - PopQA-unrepaired +27.6 pp [+18.6, +36.1]

## Reported-only checks (not part of the decision)

### Foil difficulty: gold-vs-foil win rate on the always-correct (sanity) set

| task | win rate [95% CI] |
|---|---|
| trivia | 98.8% [97.5, 99.8] (n 400) |
| PopQA | 96.2% [94.2, 98.0] (n 400) |
| trivia - PopQA | +2.5 pp [+0.3, +4.7] |

### Within-PopQA contrast (identical foil construction)

| group | gold-vs-foil win rate [95% CI] |
|---|---|
| PopQA unrepaired | 65.7% [58.7, 72.1] (n 201) |
| PopQA always-correct | 96.2% [94.2, 98.0] (n 400) |
| unrepaired - always-correct | -30.6 pp [-37.3, -23.9] |

### Gold vs the model's own (terse unanimous) wrong answer: share of items where the gold scores higher (selected items only)

| set | task | model | n | gold > own wrong answer [95% CI] | gold > foil [95% CI] |
|---|---|---|---|---|---|
| selected_repaired | popqa | Qwen2.5-7B-Instruct | 9 | 33.3% [0.0, 66.7] | 88.9% [66.7, 100.0] |
| selected_repaired | popqa | Llama-3.1-8B-Instruct | 6 | 0.0% [0.0, 0.0] | 83.3% [50.0, 100.0] |
| selected_repaired | trivia | Qwen2.5-7B-Instruct | 58 | 10.3% [3.4, 19.0] | 91.4% [82.8, 98.3] |
| selected_repaired | trivia | Llama-3.1-8B-Instruct | 16 | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] |
| selected_unrepaired | popqa | Qwen2.5-7B-Instruct | 89 | 4.5% [1.1, 9.0] | 59.6% [49.4, 69.7] |
| selected_unrepaired | popqa | Llama-3.1-8B-Instruct | 112 | 0.0% [0.0, 0.0] | 70.5% [61.6, 78.6] |
| selected_unrepaired | trivia | Qwen2.5-7B-Instruct | 152 | 2.6% [0.7, 5.3] | 88.8% [83.6, 93.4] |
| selected_unrepaired | trivia | Llama-3.1-8B-Instruct | 43 | 0.0% [0.0, 0.0] | 90.7% [81.4, 97.7] |
| selected_repaired | trivia | **both models** | 74 | 8.1% [2.7, 14.9] | |
| selected_repaired | popqa | **both models** | 15 | 20.0% [6.7, 40.0] | |
| selected_unrepaired | trivia | **both models** | 195 | 2.1% [0.5, 4.1] | |
| selected_unrepaired | popqa | **both models** | 201 | 2.0% [0.5, 4.0] | |

### Gold-vs-foil win rate by answer type (amendment 2)

| task | answer type | always-correct: win rate [95% CI] (n) | selected items: win rate [95% CI] (n) |
|---|---|---|---|
| popqa | GPE/LOC | 95.1% [91.1, 98.4] (123) | 82.4% [67.6, 94.1] (34) |
| popqa | NORP | 100.0% [100.0, 100.0] (10) | – |
| popqa | ORG | 84.8% [72.7, 97.0] (33) | 72.7% [45.5, 100.0] (11) |
| popqa | PERSON | 99.0% [97.1, 100.0] (105) | 67.0% [58.0, 75.9] (112) |
| popqa | WORK_OF_ART | 100.0% [100.0, 100.0] (1) | 100.0% [100.0, 100.0] (1) |
| popqa | other | 97.7% [94.5, 100.0] (128) | 56.9% [43.1, 69.0] (58) |
| trivia | CARDINAL/QUANTITY | 100.0% [100.0, 100.0] (11) | 89.5% [73.7, 100.0] (19) |
| trivia | DATE | 100.0% [100.0, 100.0] (15) | 87.5% [68.8, 100.0] (16) |
| trivia | EVENT | 100.0% [100.0, 100.0] (1) | – |
| trivia | GPE/LOC | 95.8% [90.3, 100.0] (72) | 86.3% [76.5, 94.1] (51) |
| trivia | NORP | 100.0% [100.0, 100.0] (5) | 100.0% [100.0, 100.0] (1) |
| trivia | ORG | 100.0% [100.0, 100.0] (37) | 92.6% [81.5, 100.0] (27) |
| trivia | PERSON | 100.0% [100.0, 100.0] (92) | 93.1% [86.1, 98.6] (72) |
| trivia | WORK_OF_ART | 100.0% [100.0, 100.0] (1) | – |
| trivia | other | 98.8% [97.0, 100.0] (166) | 90.4% [83.1, 96.4] (83) |

### Frozen script output (complete, unmodified)

```
# Recognition test: results

**Decision (DECISION_RULES.md section 1): INCONCLUSIVE (reported as is)**

**AMENDMENT 3: no foil-difficulty confound (foil difficulty trivia - PopQA (always-correct) +2.5 pp [+0.3, +4.7]; needs > 10 pp with CI above 0); the section-1 decision stands as the main result (within-PopQA contrast unrepaired - always-correct -30.6 pp [-37.3, -23.9], reported)**

* sanity: always-correct gold-vs-foil win rate 97.5% (n 800; needs >= 90%)
* PopQA-unrepaired win rate 65.7% (n 201); trivia-repaired 93.2% (n 74)
* gap trivia-repaired - PopQA-unrepaired +27.6 pp [+18.6, +36.1]

## Reported-only checks (DECISION_RULES_AMENDMENT_1.md; not part of the decision)

* foil difficulty, gold-vs-foil win rate on the always-correct (sanity) set: trivia 98.8% [97.5, 99.8] (n 400), PopQA 96.2% [94.2, 98.0] (n 400); trivia - PopQA +2.5 pp [+0.3, +4.7] (a large positive gap means the trivia foils are easier than the PopQA foils)
* within PopQA: unrepaired 65.7% [58.7, 72.1] (n 201) vs always-correct 96.2% [94.2, 98.0] (n 400); unrepaired - always-correct -30.6 pp [-37.3, -23.9]

## Win rates by set, task and model (95% item-bootstrap CI)

| set | task | model | n | gold > foil (decision) | gold > own wrong answer (reported only) |
|---|---|---|---|---|---|
| always_correct | popqa | Qwen2.5-7B-Instruct | 200 | 95.0% [91.5, 97.5] | – |
| always_correct | popqa | Llama-3.1-8B-Instruct | 200 | 97.5% [95.0, 99.5] | – |
| always_correct | trivia | Qwen2.5-7B-Instruct | 200 | 99.0% [97.5, 100.0] | – |
| always_correct | trivia | Llama-3.1-8B-Instruct | 200 | 98.5% [96.5, 100.0] | – |
| selected_repaired | popqa | Qwen2.5-7B-Instruct | 9 | 88.9% [66.7, 100.0] | 33.3% |
| selected_repaired | popqa | Llama-3.1-8B-Instruct | 6 | 83.3% [50.0, 100.0] | 0.0% |
| selected_repaired | trivia | Qwen2.5-7B-Instruct | 58 | 91.4% [84.5, 98.3] | 10.3% |
| selected_repaired | trivia | Llama-3.1-8B-Instruct | 16 | 100.0% [100.0, 100.0] | 0.0% |
| selected_unrepaired | popqa | Qwen2.5-7B-Instruct | 89 | 59.6% [49.4, 69.7] | 4.5% |
| selected_unrepaired | popqa | Llama-3.1-8B-Instruct | 112 | 70.5% [61.6, 78.6] | 0.0% |
| selected_unrepaired | trivia | Qwen2.5-7B-Instruct | 152 | 88.8% [84.2, 93.4] | 2.6% |
| selected_unrepaired | trivia | Llama-3.1-8B-Instruct | 43 | 90.7% [81.4, 97.7] | 0.0% |

## PopQA-unrepaired by popularity bin (gold > foil, both models)

| bin | n | win rate |
|---|---|---|
| 0 | 51 | 56.9% |
| 1 | 61 | 67.2% |
| 2 | 42 | 71.4% |
| 3 | 30 | 60.0% |
| 4 | 17 | 82.4% |

## Gold-vs-foil win rate by answer type (AMENDMENT 2; reported only, not part of the decision)

| task | answer type | always-correct (sanity): win rate (n) | selected items: win rate (n) |
|---|---|---|---|
| popqa | GPE/LOC | 95.1% (123) | 82.4% (34) |
| popqa | NORP | 100.0% (10) | – |
| popqa | ORG | 84.8% (33) | 72.7% (11) |
| popqa | PERSON | 99.0% (105) | 67.0% (112) |
| popqa | WORK_OF_ART | 100.0% (1) | 100.0% (1) |
| popqa | other | 97.7% (128) | 56.9% (58) |
| trivia | CARDINAL/QUANTITY | 100.0% (11) | 89.5% (19) |
| trivia | DATE | 100.0% (15) | 87.5% (16) |
| trivia | EVENT | 100.0% (1) | – |
| trivia | GPE/LOC | 95.8% (72) | 86.3% (51) |
| trivia | NORP | 100.0% (5) | 100.0% (1) |
| trivia | ORG | 100.0% (37) | 92.6% (27) |
| trivia | PERSON | 100.0% (92) | 93.1% (72) |
| trivia | WORK_OF_ART | 100.0% (1) | – |
| trivia | other | 98.8% (166) | 90.4% (83) |

Scored items: 1285 of 1285.
```
