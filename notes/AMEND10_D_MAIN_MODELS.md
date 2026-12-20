# D = broken - repaired of the two main models, Result 1 definition (EXPLORATORY recomputation for Amendment 10)

`conversion_analysis.build_cell` + `.repaired` + `.broken` (+ `.finished_mask`), stored runs of `runs_combined/phase2/roots.txt`, grader v2 (no judge), point estimates, pp.
broken = share still_uw in the fresh terse control (samples 9-16) - share still_uw in CoT (samples 9-16); repaired = share maj_correct in CoT (samples 9-16) - in the control; both among the items unanimous-wrong on terse samples 1-8 (`exp1.split_half_arrays`).

| model | task | style | n selected | broken | repaired | n finished (>= 6 valid CoT of 8) | broken (finished) | repaired (finished) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5 | gsm8k | direct | 214 | 78.50 | 87.85 | 214 | 78.50 | 87.85 |
| Qwen2.5 | trivia | direct | 233 | 57.94 | 18.45 | 230 | 58.26 | 18.70 |
| Qwen2.5 | popqa | default | 125 | 53.60 | 6.40 | 125 | 53.60 | 6.40 |
| Llama | gsm8k | direct | 72 | 79.17 | 91.67 | 72 | 79.17 | 91.67 |
| Llama | trivia | direct | 118 | 62.71 | 16.95 | 99 | 57.58 | 20.20 |
| Llama | popqa | direct | 151 | 46.36 | 4.64 | 119 | 41.18 | 5.88 |

| model | D (all selected) = mean over TriviaQA and PopQA of broken - repaired | D (items with >= 6 valid CoT samples of 8) |
|---|---|---|
| Qwen2.5 | +43.34 | +43.38 |
| Llama | +43.74 | +36.33 |
