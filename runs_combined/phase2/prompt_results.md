# Prompt test: results

**Decision (pre-registered rule, prompt_test.md): CLAIM STANDS: 'better prompts do not close the gap'**

Cells meeting the rule: none

| model | task | terse (selection) | grader | n sel | prompt | broken [CI] | repaired [CI] | repaired, finished only [CI] | low-valid | vs cot (pp) [CI] | accuracy on 200 controls (terse -> prompt) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | trivia | default | v2 | 150 | cot | -51 [-60, -42] | +17 [+11, +23] | +17 [+11, +23] | 0% | - | 44.5% -> 53.5% |
| Qwen2.5-7B-Instruct | trivia | default | v2 | 150 | recall | -63 [-71, -54] | +25 [+18, +33] | +25 [+19, +33] | 0% | +8 [+1, +14] | 44.5% -> 57.5% |
| Qwen2.5-7B-Instruct | trivia | default | v2 | 150 | stepback | -63 [-71, -55] | +9 [+5, +15] | +9 [+5, +14] | 0% | -8 [-15, -1] | 44.5% -> 55.5% |
| Qwen2.5-7B-Instruct | trivia | default | v2+judge | 108 | cot | -63 [-72, -53] | +23 [+16, +31] | +23 [+15, +31] | 0% | - | 49.5% -> 64.0% |
| Qwen2.5-7B-Instruct | trivia | default | v2+judge | 108 | recall | -69 [-79, -60] | +31 [+23, +40] | +31 [+23, +41] | 0% | +8 [-1, +18] | 49.5% -> 68.0% |
| Qwen2.5-7B-Instruct | trivia | default | v2+judge | 108 | stepback | -73 [-81, -64] | +12 [+6, +19] | +12 [+6, +19] | 0% | -11 [-19, -4] | 49.5% -> 65.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2 | 233 | cot | -59 [-66, -52] | +18 [+14, +24] | +19 [+13, +24] | 1% | - | 50.5% -> 53.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2 | 233 | recall | -61 [-67, -54] | +20 [+15, +25] | +20 [+15, +25] | 0% | +1 [-3, +6] | 50.5% -> 57.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2 | 233 | stepback | -65 [-71, -58] | +10 [+6, +14] | +10 [+6, +14] | 0% | -9 [-14, -3] | 50.5% -> 55.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2+judge | 159 | cot | -65 [-72, -58] | +26 [+19, +33] | +27 [+20, +34] | 1% | - | 58.5% -> 64.0% |
| Qwen2.5-7B-Instruct | trivia | direct | v2+judge | 159 | recall | -65 [-73, -58] | +28 [+21, +35] | +28 [+21, +36] | 0% | +2 [-4, +9] | 58.5% -> 68.0% |
| Qwen2.5-7B-Instruct | trivia | direct | v2+judge | 159 | stepback | -70 [-77, -62] | +14 [+9, +19] | +14 [+9, +19] | 0% | -13 [-20, -6] | 58.5% -> 65.5% |
| Llama-3.1-8B-Instruct | trivia | direct | v2 | 118 | cot | -62 [-70, -53] | +19 [+13, +25] | +24 [+15, +32] | 21% | - | 61.0% -> 68.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2 | 118 | recall | -53 [-62, -44] | +18 [+12, +25] | +20 [+12, +27] | 9% | -1 [-8, +6] | 61.0% -> 73.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2 | 118 | stepback | -63 [-71, -54] | +14 [+8, +20] | +18 [+10, +27] | 24% | -5 [-11, +0] | 61.0% -> 64.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2+judge | 59 | cot | -68 [-80, -56] | +31 [+19, +42] | +44 [+29, +59] | 31% | - | 74.5% -> 78.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2+judge | 59 | recall | -61 [-73, -49] | +20 [+10, +31] | +24 [+12, +36] | 15% | -10 [-20, +0] | 74.5% -> 84.5% |
| Llama-3.1-8B-Instruct | trivia | direct | v2+judge | 59 | stepback | -71 [-81, -59] | +20 [+10, +31] | +28 [+14, +42] | 27% | -10 [-24, +2] | 74.5% -> 73.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2 | 125 | cot | -55 [-65, -46] | +6 [+2, +11] | +6 [+2, +10] | 0% | - | 10.5% -> 19.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2 | 125 | recall | -67 [-75, -58] | +10 [+5, +15] | +10 [+5, +15] | 0% | +3 [-2, +9] | 10.5% -> 19.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2 | 125 | stepback | -70 [-78, -62] | +7 [+3, +12] | +7 [+3, +12] | 0% | +1 [-5, +6] | 10.5% -> 15.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2+judge | 98 | cot | -55 [-65, -45] | +9 [+4, +15] | +9 [+4, +15] | 0% | - | 17.0% -> 27.5% |
| Qwen2.5-7B-Instruct | popqa | default | v2+judge | 98 | recall | -68 [-78, -59] | +11 [+5, +17] | +11 [+5, +17] | 0% | +2 [-5, +9] | 17.0% -> 29.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2+judge | 98 | stepback | -71 [-81, -63] | +10 [+5, +16] | +10 [+4, +16] | 0% | +1 [-5, +8] | 17.0% -> 26.5% |
| Llama-3.1-8B-Instruct | popqa | direct | v2 | 151 | cot | -46 [-56, -37] | +6 [+3, +10] | +7 [+3, +12] | 17% | - | 30.5% -> 32.5% |
| Llama-3.1-8B-Instruct | popqa | direct | v2 | 151 | recall | -42 [-50, -33] | +7 [+3, +12] | +9 [+4, +14] | 21% | +1 [-2, +5] | 30.5% -> 35.0% |
| Llama-3.1-8B-Instruct | popqa | direct | v2 | 151 | stepback | -52 [-60, -42] | +3 [+1, +6] | +5 [+1, +10] | 33% | -3 [-6, +0] | 30.5% -> 31.0% |
| Llama-3.1-8B-Instruct | popqa | direct | v2+judge | 118 | cot | -49 [-59, -38] | +6 [+3, +10] | +8 [+3, +13] | 21% | - | 37.5% -> 39.0% |
| Llama-3.1-8B-Instruct | popqa | direct | v2+judge | 118 | recall | -43 [-53, -33] | +7 [+3, +12] | +9 [+3, +16] | 25% | +1 [-3, +4] | 37.5% -> 41.5% |
| Llama-3.1-8B-Instruct | popqa | direct | v2+judge | 118 | stepback | -55 [-64, -45] | +3 [+1, +7] | +5 [+1, +11] | 37% | -3 [-6, +0] | 37.5% -> 35.5% |
