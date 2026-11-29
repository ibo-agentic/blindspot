# v2+judge reproduction check: current exp1.py vs the e7be16abb1 grading code

114 stored values (point estimates; rates in %, counts in items). Flag = |difference| > 0.5 pp, or any count difference.

**Current exp1.py: ALL 114 REPRODUCED. e7be16abb1 code: 43 differences.**

## Differences > 0.5 pp (or count differences)

| quantity | stored | current code | old code (e7be16abb1) | diff current | diff old |
|---|---|---|---|---|---|
| Llama-3.1-8B popqa (direct): n UW (master table) | 99 | 99 | 124 | +0 | +25 **FLAG** |
| Llama-3.1-8B popqa (direct): n selected (master table) | 118 | 118 | 151 | +0 | +33 **FLAG** |
| Llama-3.1-8B popqa (direct): repaired, finished only (master table) | 6.74 | 6.74 | 5.88 | +0.00 | -0.86 **FLAG** |
| Llama-3.1-8B popqa (direct): terse accuracy (graders_v2) | 35.62 | 35.62 | 25.84 | +0.00 | -9.78 **FLAG** |
| Llama-3.1-8B popqa (direct): cot accuracy (graders_v2) | 54.95 | 54.95 | 43.62 | +0.00 | -11.34 **FLAG** |
| Llama-3.1-8B popqa (direct): UW share (graders_v2) | 4.95 | 4.95 | 6.20 | +0.00 | +1.25 **FLAG** |
| Qwen2.5-7B popqa (default): n UW (master table) | 109 | 109 | 141 | +0 | +32 **FLAG** |
| Qwen2.5-7B popqa (default): n selected (master table) | 98 | 98 | 125 | +0 | +27 **FLAG** |
| Qwen2.5-7B popqa (default): repaired (master table) | 9.18 | 9.18 | 6.40 | +0.00 | -2.78 **FLAG** |
| Qwen2.5-7B popqa (default): repaired, finished only (master table) | 9.18 | 9.18 | 6.40 | +0.00 | -2.78 **FLAG** |
| Qwen2.5-7B popqa (default): terse accuracy (graders_v2) | 22.84 | 22.84 | 16.10 | +0.00 | -6.74 **FLAG** |
| Qwen2.5-7B popqa (default): cot accuracy (graders_v2) | 26.86 | 26.86 | 18.50 | +0.00 | -8.37 **FLAG** |
| Qwen2.5-7B popqa (default): UW share (graders_v2) | 5.45 | 5.45 | 7.05 | +0.00 | +1.60 **FLAG** |
| ordering test v2+judge, Qwen2.5 trivia-direct: PopQA mean | 9.18 | 9.18 | 6.40 | +0.00 | -2.78 **FLAG** |
| ordering test v2+judge, Qwen2.5 trivia-direct: gap trivia - PopQA | 17.23 | 17.23 | 20.02 | -0.00 | +2.78 **FLAG** |
| ordering test v2+judge, Qwen2.5 trivia-default: PopQA mean | 9.18 | 9.18 | 6.40 | +0.00 | -2.78 **FLAG** |
| ordering test v2+judge, Qwen2.5 trivia-default: gap trivia - PopQA | 14.89 | 14.89 | 17.67 | +0.00 | +2.78 **FLAG** |
| popularity regression v2+judge: n selected | 216 | 216 | 276 | +0 | +60 **FLAG** |
| popularity regression v2+judge: bin 0 selected | 52 | 52 | 61 | +0 | +9 **FLAG** |
| popularity regression v2+judge: bin 0 repaired | 1 | 1 | 2 | +0 | +1 **FLAG** |
| popularity regression v2+judge: bin 1 selected | 65 | 65 | 70 | +0 | +5 **FLAG** |
| popularity regression v2+judge: bin 1 repaired | 4 | 4 | 2 | +0 | -2 **FLAG** |
| popularity regression v2+judge: bin 2 selected | 44 | 44 | 52 | +0 | +8 **FLAG** |
| popularity regression v2+judge: bin 2 repaired | 2 | 2 | 3 | +0 | +1 **FLAG** |
| popularity regression v2+judge: bin 3 selected | 36 | 36 | 49 | +0 | +13 **FLAG** |
| popularity regression v2+judge: bin 3 repaired | 6 | 6 | 4 | +0 | -2 **FLAG** |
| popularity regression v2+judge: bin 4 selected | 19 | 19 | 44 | +0 | +25 **FLAG** |
| popularity regression v2+judge: bin 4 repaired | 2 | 2 | 4 | +0 | +2 **FLAG** |
| prompt test Qwen2.5-7B popqa (default) cot: n selected | 98 | 98 | 125 | +0 | +27 **FLAG** |
| prompt test Qwen2.5-7B popqa (default) cot: repaired | 9.18 | 9.18 | 6.40 | +0.00 | -2.78 **FLAG** |
| prompt test Qwen2.5-7B popqa (default) recall: n selected | 98 | 98 | 125 | +0 | +27 **FLAG** |
| prompt test Qwen2.5-7B popqa (default) recall: repaired | 11.22 | 11.22 | 9.60 | +0.00 | -1.62 **FLAG** |
| prompt test Qwen2.5-7B popqa (default) stepback: n selected | 98 | 98 | 125 | +0 | +27 **FLAG** |
| prompt test Qwen2.5-7B popqa (default) stepback: repaired | 10.20 | 10.20 | 7.20 | +0.00 | -3.00 **FLAG** |
| prompt test Llama-3.1-8B popqa (direct) cot: n selected | 118 | 118 | 151 | +0 | +33 **FLAG** |
| prompt test Llama-3.1-8B popqa (direct) recall: n selected | 118 | 118 | 151 | +0 | +33 **FLAG** |
| prompt test Llama-3.1-8B popqa (direct) recall: repaired | 6.78 | 6.78 | 7.28 | +0.00 | +0.51 **FLAG** |
| prompt test Llama-3.1-8B popqa (direct) stepback: n selected | 118 | 118 | 151 | +0 | +33 **FLAG** |
| policy_sim.md Qwen2.5 popqa (rounded in file): accuracy terse (low-valid = wrong) | 19.10 | 19.15 | 13.50 | +0.05 | -5.60 **FLAG** |
| policy_sim.md Qwen2.5 popqa (rounded in file): accuracy cot (low-valid = wrong) | 26.70 | 26.65 | 18.35 | -0.05 | -8.35 **FLAG** |
| policy_sim.md Qwen2.5 popqa (rounded in file): UW accuracy (= repaired; 1 pp rounding) | 9.00 | 9.18 | 6.40 | +0.18 | -2.60 **FLAG** |
| policy_sim.md Llama popqa (rounded in file): accuracy terse (low-valid = wrong) | 33.50 | 33.50 | 24.30 | +0.00 | -9.20 **FLAG** |
| policy_sim.md Llama popqa (rounded in file): accuracy cot (low-valid = wrong) | 36.60 | 36.60 | 29.05 | +0.00 | -7.55 **FLAG** |

## All compared values

| quantity | stored | current code | old code (e7be16abb1) |
|---|---|---|---|
| Llama-3.1-8B trivia (direct): n UW (master table) | 52 | 52 | 52 |
| Llama-3.1-8B trivia (direct): n selected (master table) | 59 | 59 | 59 |
| Llama-3.1-8B trivia (direct): broken (master table) | -67.80 | -67.80 | -67.80 |
| Llama-3.1-8B trivia (direct): repaired (master table) | 27.12 | 27.12 | 27.12 |
| Llama-3.1-8B trivia (direct): repaired, finished only (master table) | 35.56 | 35.56 | 35.56 |
| Llama-3.1-8B trivia (direct): terse accuracy (graders_v2) | 79.70 | 79.70 | 79.70 |
| Llama-3.1-8B trivia (direct): cot accuracy (graders_v2) | 90.63 | 90.63 | 90.63 |
| Llama-3.1-8B trivia (direct): UW share (graders_v2) | 2.60 | 2.60 | 2.60 |
| Qwen2.5-7B trivia (default): n UW (master table) | 117 | 117 | 117 |
| Qwen2.5-7B trivia (default): n selected (master table) | 108 | 108 | 108 |
| Qwen2.5-7B trivia (default): broken (master table) | -62.04 | -62.04 | -62.04 |
| Qwen2.5-7B trivia (default): repaired (master table) | 24.07 | 24.07 | 24.07 |
| Qwen2.5-7B trivia (default): repaired, finished only (master table) | 24.30 | 24.30 | 24.30 |
| Qwen2.5-7B trivia (default): terse accuracy (graders_v2) | 63.63 | 63.63 | 63.63 |
| Qwen2.5-7B trivia (default): cot accuracy (graders_v2) | 66.42 | 66.42 | 66.42 |
| Qwen2.5-7B trivia (default): UW share (graders_v2) | 5.85 | 5.85 | 5.85 |
| Qwen2.5-7B trivia (direct): n UW (master table) | 128 | 128 | 128 |
| Qwen2.5-7B trivia (direct): n selected (master table) | 159 | 159 | 159 |
| Qwen2.5-7B trivia (direct): broken (master table) | -64.15 | -64.15 | -64.15 |
| Qwen2.5-7B trivia (direct): repaired (master table) | 26.42 | 26.42 | 26.42 |
| Qwen2.5-7B trivia (direct): repaired, finished only (master table) | 26.92 | 26.92 | 26.92 |
| Qwen2.5-7B trivia (direct): terse accuracy (graders_v2) | 63.33 | 63.33 | 63.33 |
| Qwen2.5-7B trivia (direct): cot accuracy (graders_v2) | 66.42 | 66.42 | 66.42 |
| Qwen2.5-7B trivia (direct): UW share (graders_v2) | 6.40 | 6.40 | 6.40 |
| Llama-3.1-8B popqa (direct): n UW (master table) | 99 | 99 | 124 |
| Llama-3.1-8B popqa (direct): n selected (master table) | 118 | 118 | 151 |
| Llama-3.1-8B popqa (direct): broken (master table) | -46.61 | -46.61 | -46.36 |
| Llama-3.1-8B popqa (direct): repaired (master table) | 5.08 | 5.08 | 4.64 |
| Llama-3.1-8B popqa (direct): repaired, finished only (master table) | 6.74 | 6.74 | 5.88 |
| Llama-3.1-8B popqa (direct): terse accuracy (graders_v2) | 35.62 | 35.62 | 25.84 |
| Llama-3.1-8B popqa (direct): cot accuracy (graders_v2) | 54.95 | 54.95 | 43.62 |
| Llama-3.1-8B popqa (direct): UW share (graders_v2) | 4.95 | 4.95 | 6.20 |
| Qwen2.5-7B popqa (default): n UW (master table) | 109 | 109 | 141 |
| Qwen2.5-7B popqa (default): n selected (master table) | 98 | 98 | 125 |
| Qwen2.5-7B popqa (default): broken (master table) | -54.08 | -54.08 | -53.60 |
| Qwen2.5-7B popqa (default): repaired (master table) | 9.18 | 9.18 | 6.40 |
| Qwen2.5-7B popqa (default): repaired, finished only (master table) | 9.18 | 9.18 | 6.40 |
| Qwen2.5-7B popqa (default): terse accuracy (graders_v2) | 22.84 | 22.84 | 16.10 |
| Qwen2.5-7B popqa (default): cot accuracy (graders_v2) | 26.86 | 26.86 | 18.50 |
| Qwen2.5-7B popqa (default): UW share (graders_v2) | 5.45 | 5.45 | 7.05 |
| Qwen3 trivia (master table / extra_checks): acc OFF | 63.90 | 63.90 | 63.90 |
| Qwen3 trivia (master table / extra_checks): acc ON | 72.85 | 72.85 | 72.85 |
| Qwen3 trivia (master table / extra_checks): UW OFF (n) | 175 | 175 | 175 |
| Qwen3 trivia (master table / extra_checks): UW ON (n) | 25 | 25 | 25 |
| Qwen3 trivia (master table / extra_checks): n selected | 213 | 213 | 213 |
| Qwen3 trivia (master table / extra_checks): broken | -69.95 | -69.95 | -69.95 |
| Qwen3 trivia (master table / extra_checks): repaired | 35.68 | 35.68 | 35.68 |
| ordering test v2+judge, Qwen2.5 trivia-direct: trivia mean | 26.42 | 26.42 | 26.42 |
| ordering test v2+judge, Qwen2.5 trivia-direct: PopQA mean | 9.18 | 9.18 | 6.40 |
| ordering test v2+judge, Qwen2.5 trivia-direct: gap computing - trivia | 44.07 | 44.07 | 44.07 |
| ordering test v2+judge, Qwen2.5 trivia-direct: gap trivia - PopQA | 17.23 | 17.23 | 20.02 |
| ordering test v2+judge, Qwen2.5 trivia-default: trivia mean | 24.07 | 24.07 | 24.07 |
| ordering test v2+judge, Qwen2.5 trivia-default: PopQA mean | 9.18 | 9.18 | 6.40 |
| ordering test v2+judge, Qwen2.5 trivia-default: gap computing - trivia | 46.41 | 46.41 | 46.41 |
| ordering test v2+judge, Qwen2.5 trivia-default: gap trivia - PopQA | 14.89 | 14.89 | 17.67 |
| ordering test v2+judge, Llama: trivia mean | 27.12 | 27.12 | 27.12 |
| ordering test v2+judge, Llama: PopQA mean | 5.08 | 5.08 | 4.64 |
| ordering test v2+judge, Llama: gap computing - trivia | 41.63 | 41.63 | 41.63 |
| ordering test v2+judge, Llama: gap trivia - PopQA | 22.03 | 22.03 | 22.48 |
| popularity regression v2+judge: n selected | 216 | 216 | 276 |
| popularity regression v2+judge: n repaired | 15 | 15 | 15 |
| popularity regression v2+judge: slope per decade (log-odds; shown x100) | 0.92 | 0.92 | 0.52 |
| popularity regression v2+judge: bin 0 selected | 52 | 52 | 61 |
| popularity regression v2+judge: bin 0 repaired | 1 | 1 | 2 |
| popularity regression v2+judge: bin 1 selected | 65 | 65 | 70 |
| popularity regression v2+judge: bin 1 repaired | 4 | 4 | 2 |
| popularity regression v2+judge: bin 2 selected | 44 | 44 | 52 |
| popularity regression v2+judge: bin 2 repaired | 2 | 2 | 3 |
| popularity regression v2+judge: bin 3 selected | 36 | 36 | 49 |
| popularity regression v2+judge: bin 3 repaired | 6 | 6 | 4 |
| popularity regression v2+judge: bin 4 selected | 19 | 19 | 44 |
| popularity regression v2+judge: bin 4 repaired | 2 | 2 | 4 |
| prompt test Qwen2.5-7B trivia (default) cot: n selected | 108 | 108 | 108 |
| prompt test Qwen2.5-7B trivia (default) cot: repaired | 23.15 | 23.15 | 23.15 |
| prompt test Qwen2.5-7B trivia (default) recall: n selected | 108 | 108 | 108 |
| prompt test Qwen2.5-7B trivia (default) recall: repaired | 31.48 | 31.48 | 31.48 |
| prompt test Qwen2.5-7B trivia (default) stepback: n selected | 108 | 108 | 108 |
| prompt test Qwen2.5-7B trivia (default) stepback: repaired | 12.04 | 12.04 | 12.04 |
| prompt test Qwen2.5-7B trivia (direct) cot: n selected | 159 | 159 | 159 |
| prompt test Qwen2.5-7B trivia (direct) cot: repaired | 26.42 | 26.42 | 26.42 |
| prompt test Qwen2.5-7B trivia (direct) recall: n selected | 159 | 159 | 159 |
| prompt test Qwen2.5-7B trivia (direct) recall: repaired | 28.30 | 28.30 | 28.30 |
| prompt test Qwen2.5-7B trivia (direct) stepback: n selected | 159 | 159 | 159 |
| prompt test Qwen2.5-7B trivia (direct) stepback: repaired | 13.84 | 13.84 | 13.84 |
| prompt test Llama-3.1-8B trivia (direct) cot: n selected | 59 | 59 | 59 |
| prompt test Llama-3.1-8B trivia (direct) cot: repaired | 30.51 | 30.51 | 30.51 |
| prompt test Llama-3.1-8B trivia (direct) recall: n selected | 59 | 59 | 59 |
| prompt test Llama-3.1-8B trivia (direct) recall: repaired | 20.34 | 20.34 | 20.34 |
| prompt test Llama-3.1-8B trivia (direct) stepback: n selected | 59 | 59 | 59 |
| prompt test Llama-3.1-8B trivia (direct) stepback: repaired | 20.34 | 20.34 | 20.34 |
| prompt test Qwen2.5-7B popqa (default) cot: n selected | 98 | 98 | 125 |
| prompt test Qwen2.5-7B popqa (default) cot: repaired | 9.18 | 9.18 | 6.40 |
| prompt test Qwen2.5-7B popqa (default) recall: n selected | 98 | 98 | 125 |
| prompt test Qwen2.5-7B popqa (default) recall: repaired | 11.22 | 11.22 | 9.60 |
| prompt test Qwen2.5-7B popqa (default) stepback: n selected | 98 | 98 | 125 |
| prompt test Qwen2.5-7B popqa (default) stepback: repaired | 10.20 | 10.20 | 7.20 |
| prompt test Llama-3.1-8B popqa (direct) cot: n selected | 118 | 118 | 151 |
| prompt test Llama-3.1-8B popqa (direct) cot: repaired | 5.93 | 5.93 | 5.96 |
| prompt test Llama-3.1-8B popqa (direct) recall: n selected | 118 | 118 | 151 |
| prompt test Llama-3.1-8B popqa (direct) recall: repaired | 6.78 | 6.78 | 7.28 |
| prompt test Llama-3.1-8B popqa (direct) stepback: n selected | 118 | 118 | 151 |
| prompt test Llama-3.1-8B popqa (direct) stepback: repaired | 3.39 | 3.39 | 3.31 |
| policy_sim.md Qwen2.5 trivia (rounded in file): accuracy terse (low-valid = wrong) | 63.30 | 63.30 | 63.30 |
| policy_sim.md Qwen2.5 trivia (rounded in file): accuracy cot (low-valid = wrong) | 66.00 | 66.05 | 66.05 |
| policy_sim.md Qwen2.5 trivia (rounded in file): UW accuracy (= repaired; 1 pp rounding) | 26.00 | 26.42 | 26.42 |
| policy_sim.md Qwen2.5 popqa (rounded in file): accuracy terse (low-valid = wrong) | 19.10 | 19.15 | 13.50 |
| policy_sim.md Qwen2.5 popqa (rounded in file): accuracy cot (low-valid = wrong) | 26.70 | 26.65 | 18.35 |
| policy_sim.md Qwen2.5 popqa (rounded in file): UW accuracy (= repaired; 1 pp rounding) | 9.00 | 9.18 | 6.40 |
| policy_sim.md Llama trivia (rounded in file): accuracy terse (low-valid = wrong) | 66.80 | 66.75 | 66.75 |
| policy_sim.md Llama trivia (rounded in file): accuracy cot (low-valid = wrong) | 74.00 | 74.00 | 74.00 |
| policy_sim.md Llama trivia (rounded in file): UW accuracy (= repaired; 1 pp rounding) | 27.00 | 27.12 | 27.12 |
| policy_sim.md Llama popqa (rounded in file): accuracy terse (low-valid = wrong) | 33.50 | 33.50 | 24.30 |
| policy_sim.md Llama popqa (rounded in file): accuracy cot (low-valid = wrong) | 36.60 | 36.60 | 29.05 |
| policy_sim.md Llama popqa (rounded in file): UW accuracy (= repaired; 1 pp rounding) | 5.00 | 5.08 | 4.64 |
