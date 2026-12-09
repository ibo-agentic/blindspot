# Reachability, abstention and settings audit (amendment 7)

All values in pp unless a count. Conversion = converted / reachable; reach = reachable / selected. Bootstrap: 2000 draws, seed 1, items resampled by group within each cell. Descriptive, not causal.

## B. Decision (pooled conversion; each model once, each task once)

| gap | pooled [95% CI] | Qwen2.5 point [CI] | Llama point [CI] | label |
|---|---|---|---|---|
| G_conv (computing - TriviaQA) | +37.1 [+26.7, +46.8] | +34.2 [+22.8, +45.5] | +40.0 [+22.9, +56.2] | **domain effect beyond reachability** |
| G_tp (TriviaQA - PopQA) | +3.9 [-11.7, +20.4] | +1.6 [-19.3, +23.1] | +6.3 [-16.3, +30.6] | **reachability ladder (no extra domain effect shown)** |

## A. Pooled values

| rung | reach, pooled [CI] | conversion, pooled [CI] | repaired, pooled [CI] |
|---|---|---|---|
| computing | 91.7 [+89.2, +94.1] | 77.3 [+72.8, +81.4] | 69.6 [+65.0, +73.9] |
| trivia | 61.4 [+54.2, +68.4] | 40.2 [+31.2, +49.4] | 26.8 [+20.6, +33.7] |
| popqa | 25.7 [+20.1, +31.7] | 36.2 [+23.8, +49.0] | 7.1 [+3.9, +10.7] |

## A. Per model and task

| model | task | selected | reachable | converted | share reachable [CI] | conversion rate [CI] | repaired |
|---|---|---:|---:|---:|---|---|---:|
| Qwen2.5 | code | 95 | 95 | 85 | 100.0 [+100.0, +100.0] | 89.5 [+83.1, +94.8] | +87.4 |
| Qwen2.5 | strings | 49 | 42 | 32 | 85.7 [+75.9, +94.2] | 76.2 [+62.9, +87.5] | +65.3 |
| Qwen2.5 | lists | 63 | 59 | 45 | 93.7 [+87.7, +98.5] | 76.3 [+66.0, +85.5] | +61.9 |
| Qwen2.5 | gsm8k | 214 | 204 | 191 | 95.3 [+92.3, +97.9] | 93.6 [+90.1, +96.7] | +87.9 |
| Qwen2.5 | cruxeval | 32 | 26 | 15 | 81.2 [+66.7, +93.9] | 57.7 [+38.1, +76.7] | +50.0 |
| Qwen2.5 | trivia | 159 | 90 | 40 | 56.6 [+48.9, +64.3] | 44.4 [+34.1, +54.7] | +26.4 |
| Qwen2.5 | popqa | 98 | 28 | 12 | 28.6 [+20.0, +38.0] | 42.9 [+24.1, +62.1] | +9.2 |
| Llama | code | 15 | 15 | 13 | 100.0 [+100.0, +100.0] | 86.7 [+66.7, +100.0] | +80.0 |
| Llama | strings | 31 | 28 | 19 | 90.3 [+79.2, +100.0] | 67.9 [+50.0, +85.7] | +54.8 |
| Llama | lists | 34 | 31 | 20 | 91.2 [+82.4, +100.0] | 64.5 [+47.1, +79.4] | +64.7 |
| Llama | gsm8k | 72 | 71 | 68 | 98.6 [+95.3, +100.0] | 95.8 [+90.4, +100.0] | +91.7 |
| Llama | cruxeval | 59 | 48 | 31 | 81.4 [+70.8, +91.2] | 64.6 [+51.1, +77.8] | +52.5 |
| Llama | trivia | 59 | 39 | 14 | 66.1 [+53.4, +77.4] | 35.9 [+21.2, +51.3] | +27.1 |
| Llama | popqa | 118 | 27 | 8 | 22.9 [+15.6, +30.8] | 29.6 [+12.5, +47.8] | +5.1 |

## A. Stored CoT samples per selected item

| model | task | selected items | min | median | max | total samples |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5 | code | 95 | 16 | 16 | 16 | 1520 |
| Qwen2.5 | strings | 49 | 16 | 16 | 16 | 784 |
| Qwen2.5 | lists | 63 | 16 | 16 | 16 | 1008 |
| Qwen2.5 | gsm8k | 214 | 16 | 16 | 16 | 3424 |
| Qwen2.5 | cruxeval | 32 | 16 | 16 | 16 | 512 |
| Qwen2.5 | trivia | 159 | 16 | 16 | 16 | 2544 |
| Qwen2.5 | popqa | 98 | 16 | 16 | 16 | 1568 |
| Llama | code | 15 | 16 | 16 | 16 | 240 |
| Llama | strings | 31 | 16 | 16 | 16 | 496 |
| Llama | lists | 34 | 16 | 16 | 16 | 544 |
| Llama | gsm8k | 72 | 16 | 16 | 16 | 1152 |
| Llama | cruxeval | 59 | 16 | 16 | 16 | 944 |
| Llama | trivia | 59 | 16 | 16 | 16 | 944 |
| Llama | popqa | 118 | 16 | 16 | 16 | 1888 |

## Sensitivity: finished-only (labels shown are NOT used by rule B)

| rung | conversion, pooled [CI] |
|---|---|
| computing | 77.2 [+72.7, +81.5] |
| trivia | 44.7 [+34.4, +54.6] |
| popqa | 40.5 [+26.9, +54.0] |
* G_conv (computing - TriviaQA): +32.5 [+21.6, +43.3] -> domain effect beyond reachability
* G_tp (TriviaQA - PopQA): +4.2 [-13.0, +21.7] -> reachability ladder (no extra domain effect shown)

## Sensitivity: Qwen2.5 TriviaQA from the `default` cell (labels NOT used by rule B)

| rung | conversion, pooled [CI] |
|---|---|
| computing | 77.3 [+72.9, +81.4] |
| trivia | 43.9 [+33.9, +54.1] |
| popqa | 36.2 [+23.6, +49.6] |
* G_conv (computing - TriviaQA): +33.4 [+22.3, +44.0] -> domain effect beyond reachability
* G_tp (TriviaQA - PopQA): +7.7 [-8.6, +23.3] -> reachability ladder (no extra domain effect shown)

## C. Abstention audit: samples 9-16 of the CoT arm among selected items

Unparseable = the existing parser returns None. A refusal or 'unknown' after an ANSWER line parses as an ordinary wrong answer and is not counted.

| model | task | broken items | of which low_valid | unparseable share [%] | truncated share [%] | not-broken items | unparseable share [%] | truncated share [%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | code | 95 | 0 | 0.0 | 0.0 | 0 | nan | nan |
| Qwen2.5 | strings | 49 | 0 | 0.0 | 0.0 | 0 | nan | nan |
| Qwen2.5 | lists | 63 | 0 | 0.8 | 0.0 | 0 | nan | nan |
| Qwen2.5 | gsm8k | 204 | 0 | 0.1 | 0.0 | 10 | 0.0 | 0.0 |
| Qwen2.5 | cruxeval | 31 | 0 | 0.4 | 0.4 | 1 | 0.0 | 0.0 |
| Qwen2.5 | trivia | 133 | 3 | 1.9 | 0.0 | 26 | 1.0 | 0.0 |
| Qwen2.5 | popqa | 71 | 0 | 0.4 | 0.0 | 27 | 0.9 | 0.0 |
| Llama | code | 15 | 1 | 4.2 | 1.7 | 0 | nan | nan |
| Llama | strings | 30 | 0 | 1.2 | 0.4 | 1 | 0.0 | 0.0 |
| Llama | lists | 34 | 0 | 2.9 | 1.8 | 0 | nan | nan |
| Llama | gsm8k | 71 | 0 | 0.5 | 0.4 | 1 | 0.0 | 0.0 |
| Llama | cruxeval | 57 | 1 | 3.3 | 2.2 | 2 | 6.2 | 6.2 |
| Llama | trivia | 51 | 14 | 25.2 | 9.8 | 8 | 3.1 | 0.0 |
| Llama | popqa | 85 | 29 | 22.9 | 3.7 | 33 | 6.1 | 1.1 |

## C. Repaired and broken with the unparseable samples excluded (point values, pp)

| model | subset | measure | computing (macro) | TriviaQA | PopQA | ladder order |
|---|---|---|---:|---:|---:|---|
| Qwen2.5 | all selected | repaired | +70.5 | +26.4 | +9.2 | computing > trivia > popqa |
| Qwen2.5 | all selected | broken | +79.8 | +64.2 | +54.1 | computing > trivia > popqa |
| Qwen2.5 | finished-only | repaired | +70.5 | +26.9 | +9.2 | computing > trivia > popqa |
| Qwen2.5 | finished-only | broken | +79.8 | +64.7 | +54.1 | computing > trivia > popqa |
| Qwen2.5 | fully parsed | repaired | +70.7 | +27.9 | +10.7 | computing > trivia > popqa |
| Qwen2.5 | fully parsed | broken | +81.2 | +65.3 | +54.8 | computing > trivia > popqa |
| Llama | all selected | repaired | +68.8 | +27.1 | +5.1 | computing > trivia > popqa |
| Llama | all selected | broken | +71.7 | +67.8 | +46.6 | computing > trivia > popqa |
| Llama | finished-only | repaired | +70.1 | +35.6 | +6.7 | computing > trivia > popqa |
| Llama | finished-only | broken | +72.7 | +62.2 | +41.6 | computing > trivia > popqa |
| Llama | fully parsed | repaired | +71.1 | +40.0 | +9.1 | computing > trivia > popqa |
| Llama | fully parsed | broken | +74.6 | +55.0 | +31.8 | computing > trivia > popqa |

**Flags:** cell order changes: Qwen2.5, broken, fully parsed: strings > lists > code > gsm8k > trivia > cruxeval > popqa -> lists > strings > code > gsm8k > trivia > cruxeval > popqa; cell order changes: Llama, repaired, fully parsed: gsm8k > code > lists > strings > cruxeval > trivia > popqa -> gsm8k > code > lists > cruxeval > strings > trivia > popqa; cell order changes: Llama, broken, finished-only: code > gsm8k > lists > trivia > cruxeval > strings > popqa -> code > gsm8k > lists > cruxeval > trivia > strings > popqa; cell order changes: Llama, broken, fully parsed: code > gsm8k > lists > trivia > cruxeval > strings > popqa -> code > gsm8k > lists > cruxeval > strings > trivia > popqa

## D. Settings audit (every stored run)

| run | model | task | arm | prompt style | T | top-p | max new tokens (expected) | K | seed / mode | backend | exp1.py hash | template id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__code__direct | Qwen2.5-7B-Instruct | code | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | code/direct@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__gsm8k__direct | Qwen2.5-7B-Instruct | gsm8k | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | gsm8k/direct@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__lists__direct | Qwen2.5-7B-Instruct | lists | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | lists/direct@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__strings__direct | Qwen2.5-7B-Instruct | strings | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | strings/direct@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2a\Qwen2.5-7B-Instruct__trivia__direct | Qwen2.5-7B-Instruct | trivia | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | trivia/direct@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2b\Qwen3-8B__code__direct_nothink | Qwen3-8B | code | terse, thinking off | direct_nothink | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | code/direct_nothink@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2b\Qwen3-8B__code__direct_think | Qwen3-8B | code | terse, thinking on | direct_think | 0.7 | not stored | 2048 (2048) | 16 | 0 / engine | vllm | e7be16abb16f | code/direct_think@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2b\Qwen3-8B__trivia__direct_nothink | Qwen3-8B | trivia | terse, thinking off | direct_nothink | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | trivia/direct_nothink@e7be16ab |
| run-pilot-results\unzipped_S1\runs_S1\p2b\Qwen3-8B__trivia__direct_think | Qwen3-8B | trivia | terse, thinking on | direct_think | 0.7 | not stored | 2048 (2048) | 16 | 0 / engine | vllm | e7be16abb16f | trivia/direct_think@e7be16ab |
| run-pilot-results\unzipped_S2\runs_S2\p2b\Qwen3-8B__gsm8k__direct_nothink | Qwen3-8B | gsm8k | terse, thinking off | direct_nothink | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | gsm8k/direct_nothink@e7be16ab |
| run-pilot-results\unzipped_S2\runs_S2\p2b\Qwen3-8B__gsm8k__direct_think | Qwen3-8B | gsm8k | terse, thinking on | direct_think | 0.7 | not stored | 2048 (2048) | 16 | 0 / engine | vllm | e7be16abb16f | gsm8k/direct_think@e7be16ab |
| run-pilot-results\unzipped_S2\runs_S2\p2c\Llama-3.1-8B-Instruct__cruxeval__cot | Llama-3.1-8B-Instruct | cruxeval | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / engine | vllm | e7be16abb16f | cruxeval/cot@e7be16ab |
| run-pilot-results\unzipped_S2\runs_S2\p2c\Llama-3.1-8B-Instruct__cruxeval__direct | Llama-3.1-8B-Instruct | cruxeval | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | cruxeval/direct@e7be16ab |
| run-pilot-results\unzipped_S2\runs_S2\p2c\Qwen2.5-7B-Instruct__cruxeval | Qwen2.5-7B-Instruct | cruxeval | terse | default | 0.7 | not stored | 384 (384) | 16 | 0 / engine | vllm | e7be16abb16f | cruxeval/default@e7be16ab |
| run-pilot-results\unzipped_S2\runs_S2\p2c\Qwen2.5-7B-Instruct__cruxeval__cot | Qwen2.5-7B-Instruct | cruxeval | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / engine | vllm | e7be16abb16f | cruxeval/cot@e7be16ab |
| run-pilot-results\unzipped_S3\runs_S3\p2d\Llama-3.1-8B-Instruct__popqa__cot | Llama-3.1-8B-Instruct | popqa | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / engine | vllm | e7be16abb16f | popqa/cot@e7be16ab |
| run-pilot-results\unzipped_S3\runs_S3\p2d\Llama-3.1-8B-Instruct__popqa__direct | Llama-3.1-8B-Instruct | popqa | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | e7be16abb16f | popqa/direct@e7be16ab |
| run-pilot-results\unzipped_S3\runs_S3\p2d\Qwen2.5-7B-Instruct__popqa | Qwen2.5-7B-Instruct | popqa | terse | default | 0.7 | not stored | 384 (384) | 16 | 0 / engine | vllm | e7be16abb16f | popqa/default@e7be16ab |
| run-pilot-results\unzipped_S3\runs_S3\p2d\Qwen2.5-7B-Instruct__popqa__cot | Qwen2.5-7B-Instruct | popqa | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / engine | vllm | e7be16abb16f | popqa/cot@e7be16ab |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Llama-3.1-8B-Instruct__code__cot | Llama-3.1-8B-Instruct | code | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | code/cot |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Llama-3.1-8B-Instruct__gsm8k__cot | Llama-3.1-8B-Instruct | gsm8k | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | gsm8k/cot |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Llama-3.1-8B-Instruct__gsm8k__direct | Llama-3.1-8B-Instruct | gsm8k | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | gsm8k/direct |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Llama-3.1-8B-Instruct__lists__cot | Llama-3.1-8B-Instruct | lists | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | lists/cot |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Llama-3.1-8B-Instruct__strings__cot | Llama-3.1-8B-Instruct | strings | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | strings/cot |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Llama-3.1-8B-Instruct__trivia__cot | Llama-3.1-8B-Instruct | trivia | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | trivia/cot |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Llama-3.1-8B-Instruct__trivia__direct | Llama-3.1-8B-Instruct | trivia | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | trivia/direct |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Qwen2.5-7B-Instruct__gsm8k | Qwen2.5-7B-Instruct | gsm8k | terse | default | 0.7 | not stored | 384 (384) | 16 | 0 / not stored | vllm | not stored | gsm8k/default |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Qwen2.5-7B-Instruct__gsm8k__cot | Qwen2.5-7B-Instruct | gsm8k | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | gsm8k/cot |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Qwen2.5-7B-Instruct__trivia | Qwen2.5-7B-Instruct | trivia | terse | default | 0.7 | not stored | 384 (384) | 16 | 0 / not stored | vllm | not stored | trivia/default |
| run-pilot-results\unzipped_knowledgefull\runs_knowledgefull\Qwen2.5-7B-Instruct__trivia__cot | Qwen2.5-7B-Instruct | trivia | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | trivia/cot |
| run-pilot-results\unzipped_journalrun\runs_journal\Llama-3.1-8B-Instruct__code__direct | Llama-3.1-8B-Instruct | code | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | code/direct |
| run-pilot-results\unzipped_journalrun\runs_journal\Llama-3.1-8B-Instruct__lists__direct | Llama-3.1-8B-Instruct | lists | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | lists/direct |
| run-pilot-results\unzipped_journalrun\runs_journal\Llama-3.1-8B-Instruct__strings__direct | Llama-3.1-8B-Instruct | strings | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | strings/direct |
| run-pilot-results\unzipped_reasoningpilot\runs_reasoning\Llama-3.1-8B-Instruct__code__direct | Llama-3.1-8B-Instruct | code | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | code/direct |
| run-pilot-results\unzipped_reasoningpilot\runs_reasoning\Llama-3.1-8B-Instruct__lists__direct | Llama-3.1-8B-Instruct | lists | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | lists/direct |
| run-pilot-results\unzipped_reasoningpilot\runs_reasoning\Llama-3.1-8B-Instruct__strings__direct | Llama-3.1-8B-Instruct | strings | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | strings/direct |
| run-pilot-results\unzipped_reasoningpilot\runs_reasoning\Qwen2.5-7B-Instruct__code | Qwen2.5-7B-Instruct | code | terse | default | 0.7 | not stored | 384 (384) | 16 | 0 / not stored | vllm | not stored | code/default |
| run-pilot-results\unzipped_reasoningpilot\runs_reasoning\Qwen2.5-7B-Instruct__code__cot | Qwen2.5-7B-Instruct | code | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | code/cot |
| run-pilot-results\unzipped_reasoningpilot\runs_reasoning\Qwen2.5-7B-Instruct__lists__cot | Qwen2.5-7B-Instruct | lists | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | lists/cot |
| run-pilot-results\unzipped_reasoningpilot\runs_reasoning\Qwen2.5-7B-Instruct__strings__cot | Qwen2.5-7B-Instruct | strings | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | strings/cot |
| run-pilot-results\unzipped_tacl\runs_tacl\Llama-3.1-8B-Instruct__cruxeval__cot | Llama-3.1-8B-Instruct | cruxeval | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | cruxeval/cot |
| run-pilot-results\unzipped_tacl\runs_tacl\Llama-3.1-8B-Instruct__cruxeval__direct | Llama-3.1-8B-Instruct | cruxeval | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | cruxeval/direct |
| run-pilot-results\unzipped_tacl\runs_tacl\Llama-3.1-8B-Instruct__popqa__cot | Llama-3.1-8B-Instruct | popqa | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | popqa/cot |
| run-pilot-results\unzipped_tacl\runs_tacl\Llama-3.1-8B-Instruct__popqa__direct | Llama-3.1-8B-Instruct | popqa | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | popqa/direct |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen2.5-7B-Instruct__cruxeval | Qwen2.5-7B-Instruct | cruxeval | terse | default | 0.7 | not stored | 384 (384) | 16 | 0 / not stored | vllm | not stored | cruxeval/default |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen2.5-7B-Instruct__cruxeval__cot | Qwen2.5-7B-Instruct | cruxeval | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | cruxeval/cot |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen2.5-7B-Instruct__gsm8k__direct | Qwen2.5-7B-Instruct | gsm8k | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | gsm8k/direct |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen2.5-7B-Instruct__popqa | Qwen2.5-7B-Instruct | popqa | terse | default | 0.7 | not stored | 384 (384) | 16 | 0 / not stored | vllm | not stored | popqa/default |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen2.5-7B-Instruct__popqa__cot | Qwen2.5-7B-Instruct | popqa | CoT | cot | 0.7 | not stored | 1024 (1024) | 16 | 0 / not stored | vllm | not stored | popqa/cot |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen3-8B__code__direct_think | Qwen3-8B | code | terse, thinking on | direct_think | 0.7 | not stored | 2048 (2048) | 16 | 0 / not stored | vllm | not stored | code/direct_think |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen3-8B__gsm8k__direct_think | Qwen3-8B | gsm8k | terse, thinking on | direct_think | 0.7 | not stored | 2048 (2048) | 16 | 0 / not stored | vllm | not stored | gsm8k/direct_think |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen3-8B__trivia__direct_nothink | Qwen3-8B | trivia | terse, thinking off | direct_nothink | 0.7 | not stored | 96 (96) | 16 | 0 / not stored | vllm | not stored | trivia/direct_nothink |
| run-pilot-results\unzipped_tacl\runs_tacl\Qwen3-8B__trivia__direct_think | Qwen3-8B | trivia | terse, thinking on | direct_think | 0.7 | not stored | 2048 (2048) | 16 | 0 / not stored | vllm | not stored | trivia/direct_think |
| run-pilot-results\unzipped_tacl_fix\runs_tacl_fix\Qwen2.5-7B-Instruct__code__direct | Qwen2.5-7B-Instruct | code | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | not stored | code/direct |
| run-pilot-results\unzipped_tacl_fix\runs_tacl_fix\Qwen2.5-7B-Instruct__trivia__direct | Qwen2.5-7B-Instruct | trivia | terse | direct | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | not stored | trivia/direct |
| run-pilot-results\unzipped_tacl_fix\runs_tacl_fix\Qwen3-8B__code__direct_nothink | Qwen3-8B | code | terse, thinking off | direct_nothink | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | not stored | code/direct_nothink |
| run-pilot-results\unzipped_tacl_fix\runs_tacl_fix\Qwen3-8B__gsm8k__direct_nothink | Qwen3-8B | gsm8k | terse, thinking off | direct_nothink | 0.7 | not stored | 96 (96) | 16 | 0 / engine | vllm | not stored | gsm8k/direct_nothink |

top-p is not stored in the configs; `exp1.py` fixes top_p=0.95 in the sampler. **Flags:** GROUP Llama-3.1-8B-Instruct / cruxeval / cot: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Llama-3.1-8B-Instruct / cruxeval / direct: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Llama-3.1-8B-Instruct / popqa / cot: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Llama-3.1-8B-Instruct / popqa / direct: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen2.5-7B-Instruct / cruxeval / default: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen2.5-7B-Instruct / cruxeval / cot: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen2.5-7B-Instruct / gsm8k / direct: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen2.5-7B-Instruct / popqa / default: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen2.5-7B-Instruct / popqa / cot: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen3-8B / code / direct_think: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen3-8B / gsm8k / direct_think: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen3-8B / trivia / direct_nothink: stored in 2 roots with different seed_mode (['engine', 'not stored']); GROUP Qwen3-8B / trivia / direct_think: stored in 2 roots with different seed_mode (['engine', 'not stored'])
