# EXPLORATORY: correct samples, lock-in of the original wrong answer, conservative computing, broken without parsing failures

**Exploratory only. Not a frozen rule; not part of amendment 7.** Reachable items = selected items with at least one correct CoT sample (amendment 7). Bins: correct samples out of 16. Conversion = amendment 7's `converted` / items in the bin. **Lock-in** = share of the 16 stored CoT samples equal to the ORIGINAL unanimous wrong answer (count / 16; an unparseable sample is not a match). Shares, conversion and broken in %; pooled = mean of the two models, computing = macro-average of its five tasks (a cell without items in a bin is skipped in the macro-average); bootstrap 2000 draws, seed 1, items resampled by group within each cell. † = fewer than 10 reachable items in this bin (for a pooled value: in either model).

## 1. Per model and task: correct CoT samples and conversion by bin

| model | task | reachable | correct samples: Q1 / median / Q3 | share 1-2 | 3-5 | 6-9 | 10-16 | conversion 1-2 | 3-5 | 6-9 | 10-16 | items 1-2 / 3-5 / 6-9 / 10-16 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5 | code | 95 | 14 / 16 / 16 | 1.1 | 5.3 | 6.3 | 87.4 | 0.0† | 0.0† | 33.3† | 100.0 | 1 / 5 / 6 / 83 |
| Qwen2.5 | strings | 42 | 7.75 / 14 / 16 | 7.1 | 9.5 | 9.5 | 73.8 | 0.0† | 0.0† | 25.0† | 100.0 | 3 / 4 / 4 / 31 |
| Qwen2.5 | lists | 59 | 6 / 9 / 15 | 13.6 | 8.5 | 30.5 | 47.5 | 0.0† | 40.0† | 83.3 | 100.0 | 8 / 5 / 18 / 28 |
| Qwen2.5 | gsm8k | 204 | 15 / 16 / 16 | 2.5 | 2.5 | 3.4 | 91.7 | 0.0† | 0.0† | 57.1† | 100.0 | 5 / 5 / 7 / 187 |
| Qwen2.5 | cruxeval | 26 | 5.25 / 10.5 / 14 | 3.8 | 23.1 | 19.2 | 53.8 | 0.0† | 0.0† | 20.0† | 100.0 | 1 / 6 / 5 / 14 |
| Qwen2.5 | trivia | 90 | 2 / 5 / 12 | 31.1 | 22.2 | 12.2 | 34.4 | 0.0 | 10.0 | 63.6 | 100.0 | 28 / 20 / 11 / 31 |
| Qwen2.5 | popqa | 28 | 1 / 3 / 7 | 42.9 | 21.4 | 17.9 | 17.9 | 0.0 | 50.0† | 80.0† | 100.0† | 12 / 6 / 5 / 5 |
| Llama | code | 15 | 11 / 14 / 15 | 6.7 | 6.7 | 6.7 | 80.0 | 0.0† | 0.0† | 100.0† | 100.0 | 1 / 1 / 1 / 12 |
| Llama | strings | 28 | 3.75 / 11 / 13 | 21.4 | 14.3 | 7.1 | 57.1 | 0.0† | 50.0† | 50.0† | 100.0 | 6 / 4 / 2 / 16 |
| Llama | lists | 31 | 6 / 8 / 10 | 9.7 | 12.9 | 41.9 | 35.5 | 0.0† | 0.0† | 69.2 | 100.0 | 3 / 4 / 13 / 11 |
| Llama | gsm8k | 71 | 15 / 16 / 16 | 1.4 | 1.4 | 4.2 | 93.0 | 0.0† | 0.0† | 66.7† | 100.0 | 1 / 1 / 3 / 66 |
| Llama | cruxeval | 48 | 4.5 / 10 / 13 | 20.8 | 12.5 | 14.6 | 52.1 | 0.0 | 33.3† | 57.1† | 100.0 | 10 / 6 / 7 / 25 |
| Llama | trivia | 39 | 2 / 5 / 9 | 28.2 | 28.2 | 20.5 | 23.1 | 0.0 | 0.0 | 62.5† | 100.0† | 11 / 11 / 8 / 9 |
| Llama | popqa | 27 | 1 / 3 / 9 | 44.4 | 22.2 | 14.8 | 18.5 | 0.0 | 0.0† | 75.0† | 100.0† | 12 / 6 / 4 / 5 |

## 2. Per model and task: lock-in, median share of the 16 CoT samples still giving the original wrong answer (%), by bin of correct samples

| model | task | bin 1-2 | 3-5 | 6-9 | 10-16 |
|---|---|---:|---:|---:|---:|
| Qwen2.5 | code | 0.0† | 0.0† | 0.0† | 0.0 |
| Qwen2.5 | strings | 0.0† | 6.2† | 3.1† | 0.0 |
| Qwen2.5 | lists | 6.2† | 0.0† | 6.2 | 0.0 |
| Qwen2.5 | gsm8k | 18.8† | 12.5† | 12.5† | 0.0 |
| Qwen2.5 | cruxeval | 50.0† | 50.0† | 50.0† | 0.0 |
| Qwen2.5 | trivia | 56.2 | 37.5 | 37.5 | 6.2 |
| Qwen2.5 | popqa | 31.2 | 15.6† | 31.2† | 0.0† |
| Llama | code | 0.0† | 56.2† | 18.8† | 0.0 |
| Llama | strings | 0.0† | 0.0† | 0.0† | 6.2 |
| Llama | lists | 0.0† | 31.2† | 0.0 | 6.2 |
| Llama | gsm8k | 6.2† | 12.5† | 0.0† | 0.0 |
| Llama | cruxeval | 25.0 | 21.9† | 6.2† | 6.2 |
| Llama | trivia | 43.8 | 37.5 | 12.5† | 0.0† |
| Llama | popqa | 18.8 | 46.9† | 21.9† | 0.0† |

## 3. Pooled: correct samples per reachable item (each model once, each task once)

| rung | median correct samples [CI] | Q1 / Q3 | share 1-2 [CI] | share 3-5 [CI] | share 6-9 [CI] | share 10-16 [CI] |
|---|---|---|---|---|---|---|
| computing | 12.45 [11.35, 13.00] | 8.82 / 14.40 | 8.8 [+6.1, +11.9] | 9.7 [+6.8, +13.0] | 14.4 [+11.1, +17.9] | 67.2 [+62.5, +71.4] |
| trivia | 5.00 [3.50, 7.00] | 2.00 / 10.50 | 29.7 [+21.6, +38.2] | 25.2 [+17.5, +34.1] | 16.4 [+9.7, +23.6] | 28.8 [+20.6, +37.4] |
| popqa | 3.00 [1.50, 5.50] | 1.00 / 8.00 | 43.7 [+31.1, +56.8] | 21.8 [+11.0, +33.6] | 16.3 [+7.2, +26.9] | 18.2 [+8.5, +28.9] |

## 4. Pooled: conversion rate inside each bin (%), and lock-in (median share of samples still giving the original wrong answer, %)

| rung | measure | bin 1-2 [CI] | bin 3-5 [CI] | bin 6-9 [CI] | bin 10-16 [CI] |
|---|---|---|---|---|---|
| computing | conversion | 0.0 [+0.0, +0.0] | 12.3 [+4.5, +25.7] | 56.2 [+39.0, +68.9] | 100.0 [+100.0, +100.0] |
| computing | lock-in | 10.6 [+5.0, +23.8] | 19.1 [+11.2, +34.7] | 9.7 [+5.6, +21.9] | 1.9 [+1.2, +5.0] |
| trivia | conversion | 0.0 [+0.0, +0.0] | 5.0 [+0.0, +13.2] | 63.1 [+39.3, +85.5]† | 100.0 [+100.0, +100.0]† |
| trivia | lock-in | 50.0 [+25.0, +62.5] | 37.5 [+18.8, +46.9] | 25.0 [+6.2, +32.8]† | 3.1 [+0.0, +9.4]† |
| popqa | conversion | 0.0 [+0.0, +0.0] | 25.0 [+0.0, +50.0]† | 77.5 [+37.5, +100.0]† | 100.0 [+100.0, +100.0]† |
| popqa | lock-in | 25.0 [+9.4, +48.4] | 31.2 [+3.1, +60.9]† | 26.6 [+6.2, +39.3]† | 0.0 [+0.0, +12.5]† |

## 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI]; per-model point values below)

| measure | bin 1-2 | bin 3-5 | bin 6-9 | bin 10-16 |
|---|---|---|---|---|
| conversion gap | +0.0 [+0.0, +0.0] | +7.3 [-3.1, +22.2] | -6.9 [-35.8, +19.4]† | +0.0 [+0.0, +0.0]† |
| lock-in gap (negative = the wrong answer persists LESS on computing) | -39.4 [-51.3, -8.7] | -18.4 [-29.1, +8.1] | -15.3 [-22.2, +10.2]† | -1.2 [-6.6, +3.1]† |

Per model, computing minus TriviaQA, point values (pp):

* Qwen2.5, conversion: 1-2 +0.0, 3-5 -2.0, 6-9 -19.9, 10-16 +0.0
* Qwen2.5, lock-in: 1-2 -41.2, 3-5 -23.8, 6-9 -23.1, 10-16 -6.2
* Llama, conversion: 1-2 +0.0, 3-5 +16.7, 6-9 +6.1, 10-16 +0.0
* Llama, lock-in: 1-2 -37.5, 3-5 -13.1, 6-9 -7.5, 10-16 +3.8

## 6. Reachable items per rung and model in each bin (the number behind †)

| model | rung | 1-2 | 3-5 | 6-9 | 10-16 |
|---|---|---:|---:|---:|---:|
| Qwen2.5 | computing | 18 | 25 | 40 | 343 |
| Qwen2.5 | trivia | 28 | 20 | 11 | 31 |
| Qwen2.5 | popqa | 12 | 6† | 5† | 5† |
| Qwen2.5 | CRUXEval only | 1† | 6† | 5† | 14 |
| Qwen2.5 | GSM8K only | 5† | 5† | 7† | 187 |
| Llama | computing | 21 | 16 | 26 | 130 |
| Llama | trivia | 11 | 11 | 8† | 9† |
| Llama | popqa | 12 | 6† | 4† | 5† |
| Llama | CRUXEval only | 10 | 6† | 7† | 25 |
| Llama | GSM8K only | 1† | 1† | 3† | 66 |

## 7. Conservative computing check: computing = five tasks, CRUXEval only, GSM8K only, against TriviaQA

### 7a. Overall conversion (converted / reachable, %)

| rung | pooled [CI] | Qwen2.5 [CI] | Llama [CI] |
|---|---|---|---|
| computing | 77.3 [+72.8, +81.4] | 78.7 [+73.6, +83.5] | 75.9 [+69.1, +82.2] |
| CRUXEval only | 61.1 [+49.8, +72.6] | 57.7 [+38.1, +76.7] | 64.6 [+51.1, +77.8] |
| GSM8K only | 94.7 [+91.5, +97.3] | 93.6 [+90.1, +96.7] | 95.8 [+90.4, +100.0] |
| trivia | 40.2 [+31.2, +49.4] | 44.4 [+34.1, +54.7] | 35.9 [+21.2, +51.3] |

### 7b. Overall conversion gap versus TriviaQA (pp)

| gap | pooled [CI] | Qwen2.5 [CI] | Llama [CI] |
|---|---|---|---|
| computing - trivia | +37.1 [+26.7, +46.8] | +34.2 [+22.8, +45.5] | +40.0 [+22.9, +56.2] |
| CRUXEval only - trivia | +21.0 [+6.3, +35.7] | +13.2 [-8.6, +35.1] | +28.7 [+7.8, +48.5] |
| GSM8K only - trivia | +54.5 [+45.1, +63.7] | +49.2 [+38.6, +60.0] | +59.9 [+44.0, +75.6] |

### 7c. By bin of correct samples: conversion (%) and lock-in (%), pooled and per model

| rung | who | measure | bin 1-2 | bin 3-5 | bin 6-9 | bin 10-16 |
|---|---|---|---|---|---|---|
| computing | pooled | conversion | 0.0 [+0.0, +0.0] | 12.3 [+4.5, +25.7] | 56.2 [+39.0, +68.9] | 100.0 [+100.0, +100.0] |
| computing | pooled | lock-in | 10.6 [+5.0, +23.8] | 19.1 [+11.2, +34.7] | 9.7 [+5.6, +21.9] | 1.9 [+1.2, +5.0] |
| computing | Qwen2.5 | conversion | 0.0 [+0.0, +0.0] | 8.0 [+0.0, +20.0] | 43.8 [+27.4, +62.1] | 100.0 [+100.0, +100.0] |
| computing | Qwen2.5 | lock-in | 15.0 [+3.1, +30.6] | 13.8 [+3.8, +39.4] | 14.4 [+5.6, +30.0] | 0.0 [+0.0, +2.5] |
| computing | Llama | conversion | 0.0 [+0.0, +0.0] | 16.7 [+4.2, +41.7] | 68.6 [+40.4, +87.8] | 100.0 [+100.0, +100.0] |
| computing | Llama | lock-in | 6.2 [+3.9, +27.1] | 24.4 [+9.4, +41.4] | 5.0 [+0.0, +21.9] | 3.8 [+2.5, +9.4] |
| CRUXEval only | pooled | conversion | 0.0 [+0.0, +0.0]† | 16.7 [+0.0, +40.0]† | 38.6 [+12.5, +68.0]† | 100.0 [+100.0, +100.0] |
| CRUXEval only | pooled | lock-in | 37.5 [+31.2, +50.0]† | 35.9 [+4.7, +62.5]† | 28.1 [+3.1, +43.8]† | 3.1 [+3.1, +9.4] |
| CRUXEval only | Qwen2.5 | conversion | 0.0 [+0.0, +0.0]† | 0.0 [+0.0, +0.0]† | 20.0 [+0.0, +66.7]† | 100.0 [+100.0, +100.0] |
| CRUXEval only | Qwen2.5 | lock-in | 50.0 [+50.0, +50.0]† | 50.0 [+2.8, +81.2]† | 50.0 [+0.0, +62.5]† | 0.0 [+0.0, +12.5] |
| CRUXEval only | Llama | conversion | 0.0 [+0.0, +0.0] | 33.3 [+0.0, +80.0]† | 57.1 [+16.7, +100.0]† | 100.0 [+100.0, +100.0] |
| CRUXEval only | Llama | lock-in | 25.0 [+12.5, +53.1] | 21.9 [+0.0, +65.6]† | 6.2 [+0.0, +28.1]† | 6.2 [+6.2, +12.5] |
| GSM8K only | pooled | conversion | 0.0 [+0.0, +0.0]† | 0.0 [+0.0, +0.0]† | 61.9 [+21.4, +91.7]† | 100.0 [+100.0, +100.0] |
| GSM8K only | pooled | lock-in | 12.5 [+3.1, +46.9]† | 12.5 [+6.2, +46.9]† | 6.2 [+0.0, +35.4]† | 0.0 [+0.0, +0.0] |
| GSM8K only | Qwen2.5 | conversion | 0.0 [+0.0, +0.0]† | 0.0 [+0.0, +0.0]† | 57.1 [+16.5, +100.0]† | 100.0 [+100.0, +100.0] |
| GSM8K only | Qwen2.5 | lock-in | 18.8 [+0.0, +87.5]† | 12.5 [+0.0, +81.2]† | 12.5 [+0.0, +37.5]† | 0.0 [+0.0, +0.0] |
| GSM8K only | Llama | conversion | 0.0 [+0.0, +0.0]† | 0.0 [+0.0, +0.0]† | 66.7 [+0.0, +100.0]† | 100.0 [+100.0, +100.0] |
| GSM8K only | Llama | lock-in | 6.2 [+6.2, +6.2]† | 12.5 [+12.5, +12.5]† | 0.0 [+0.0, +43.8]† | 0.0 [+0.0, +0.0] |
| trivia | pooled | conversion | 0.0 [+0.0, +0.0] | 5.0 [+0.0, +13.2] | 63.1 [+39.3, +85.5]† | 100.0 [+100.0, +100.0]† |
| trivia | pooled | lock-in | 50.0 [+25.0, +62.5] | 37.5 [+18.8, +46.9] | 25.0 [+6.2, +32.8]† | 3.1 [+0.0, +9.4]† |
| trivia | Qwen2.5 | conversion | 0.0 [+0.0, +0.0] | 10.0 [+0.0, +26.3] | 63.6 [+33.3, +90.9] | 100.0 [+100.0, +100.0] |
| trivia | Qwen2.5 | lock-in | 56.2 [+31.2, +75.0] | 37.5 [+25.0, +50.0] | 37.5 [+0.0, +43.8] | 6.2 [+0.0, +12.5] |
| trivia | Llama | conversion | 0.0 [+0.0, +0.0] | 0.0 [+0.0, +0.0] | 62.5 [+25.0, +100.0]† | 100.0 [+100.0, +100.0]† |
| trivia | Llama | lock-in | 43.8 [+0.0, +62.5] | 37.5 [+0.0, +43.8] | 12.5 [+0.0, +25.0]† | 0.0 [+0.0, +12.5]† |

### 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and per-model point values

| gap | who | measure | bin 1-2 | bin 3-5 | bin 6-9 | bin 10-16 |
|---|---|---|---|---|---|---|
| computing - trivia | pooled | conversion | +0.0 [+0.0, +0.0] | +7.3 [-3.1, +22.2] | -6.9 [-35.8, +19.4]† | +0.0 [+0.0, +0.0]† |
| computing - trivia | pooled | lock-in | -39.4 [-51.3, -8.7] | -18.4 [-29.1, +8.1] | -15.3 [-22.2, +10.2]† | -1.2 [-6.6, +3.1]† |
| computing - trivia | Qwen2.5 | conversion | +0.0 [+0.0, +0.0] | -2.0 [-21.0, +13.3] | -19.9 [-53.3, +15.6] | +0.0 [+0.0, +0.0] |
| computing - trivia | Qwen2.5 | lock-in | -41.2 [-60.9, -13.7] | -23.8 [-38.8, +4.7] | -23.1 [-33.8, +19.4] | -6.2 [-12.5, +0.0] |
| computing - trivia | Llama | conversion | +0.0 [+0.0, +0.0] | +16.7 [+4.2, +41.7] | +6.1 [-41.7, +47.9]† | +0.0 [+0.0, +0.0]† |
| computing - trivia | Llama | lock-in | -37.5 [-53.9, +11.2] | -13.1 [-30.2, +29.4] | -7.5 [-19.5, +11.3]† | +3.8 [-7.5, +9.4]† |
| CRUXEval only - trivia | pooled | conversion | +0.0 [+0.0, +0.0]† | +11.7 [-7.9, +37.4]† | -24.5 [-60.8, +11.9]† | +0.0 [+0.0, +0.0]† |
| CRUXEval only - trivia | pooled | lock-in | -12.5 [-26.4, +15.6]† | -1.6 [-31.2, +32.8]† | +3.1 [-18.8, +28.1]† | +0.0 [-4.7, +6.2]† |
| CRUXEval only - trivia | Qwen2.5 | conversion | +0.0 [+0.0, +0.0]† | -10.0 [-26.3, +0.0]† | -43.6 [-85.7, +10.0]† | +0.0 [+0.0, +0.0] |
| CRUXEval only - trivia | Qwen2.5 | lock-in | -6.2 [-25.0, +18.8]† | +12.5 [-37.5, +43.8]† | +12.5 [-37.5, +53.1]† | -6.2 [-12.5, +6.2] |
| CRUXEval only - trivia | Llama | conversion | +0.0 [+0.0, +0.0] | +33.3 [+0.0, +80.0]† | -5.4 [-60.0, +42.9]† | +0.0 [+0.0, +0.0]† |
| CRUXEval only - trivia | Llama | lock-in | -18.8 [-43.8, +31.2] | -15.6 [-40.6, +43.8]† | -6.2 [-21.9, +25.0]† | +6.2 [-6.2, +12.5]† |
| GSM8K only - trivia | pooled | conversion | +0.0 [+0.0, +0.0]† | -5.0 [-13.1, +0.0]† | -1.2 [-46.1, +37.5]† | +0.0 [+0.0, +0.0]† |
| GSM8K only - trivia | pooled | lock-in | -37.5 [-53.1, -0.7]† | -25.0 [-37.5, +12.5]† | -18.8 [-28.1, +18.8]† | -3.1 [-9.4, +0.0]† |
| GSM8K only - trivia | Qwen2.5 | conversion | +0.0 [+0.0, +0.0]† | -10.0 [-26.3, +0.0]† | -6.5 [-55.6, +46.7]† | +0.0 [+0.0, +0.0] |
| GSM8K only - trivia | Qwen2.5 | lock-in | -37.5 [-62.5, +31.2]† | -25.0 [-46.9, +43.8]† | -25.0 [-43.8, +25.0]† | -6.2 [-12.5, +0.0] |
| GSM8K only - trivia | Llama | conversion | +0.0 [+0.0, +0.0]† | +0.0 [+0.0, +0.0]† | +4.2 [-71.4, +63.6]† | +0.0 [+0.0, +0.0]† |
| GSM8K only - trivia | Llama | lock-in | -37.5 [-56.2, +6.2]† | -25.0 [-31.2, +12.5]† | -12.5 [-25.0, +31.2]† | +0.0 [-12.5, +0.0]† |

## 8. Broken without parsing failures (positive = the wrong consensus broke; control on the same items; pp)

Original = all selected items. Without low_valid = the selected items whose cot fate (samples 9-16) is not `low_valid`.

| model | task | selected | low_valid items excluded | broken, original [CI] | broken, low_valid excluded [CI] |
|---|---|---:|---:|---|---|
| Qwen2.5 | code | 95 | 0 | +84.2 [+76.8, +91.0] | +84.2 [+76.8, +91.0] |
| Qwen2.5 | strings | 49 | 0 | +89.8 [+81.2, +97.4] | +89.8 [+81.2, +97.4] |
| Qwen2.5 | lists | 63 | 0 | +87.3 [+80.0, +94.0] | +87.3 [+80.0, +94.0] |
| Qwen2.5 | gsm8k | 214 | 0 | +78.5 [+73.0, +83.6] | +78.5 [+73.0, +83.6] |
| Qwen2.5 | cruxeval | 32 | 0 | +59.4 [+42.1, +76.0] | +59.4 [+42.1, +76.0] |
| Qwen2.5 | trivia | 159 | 3 | +64.2 [+56.2, +72.2] | +64.7 [+56.8, +72.8] |
| Qwen2.5 | popqa | 98 | 0 | +54.1 [+43.3, +64.6] | +54.1 [+43.3, +64.6] |
| Llama | code | 15 | 1 | +80.0 [+57.1, +100.0] | +85.7 [+63.6, +100.0] |
| Llama | strings | 31 | 0 | +61.3 [+41.4, +80.0] | +61.3 [+41.4, +80.0] |
| Llama | lists | 34 | 0 | +73.5 [+61.1, +87.5] | +73.5 [+61.1, +87.5] |
| Llama | gsm8k | 72 | 0 | +79.2 [+69.2, +88.3] | +79.2 [+69.2, +88.3] |
| Llama | cruxeval | 59 | 1 | +64.4 [+52.0, +76.9] | +63.8 [+51.3, +76.6] |
| Llama | trivia | 59 | 14 | +67.8 [+55.7, +79.7] | +62.2 [+48.6, +76.4] |
| Llama | popqa | 118 | 29 | +46.6 [+36.8, +55.3] | +41.6 [+30.0, +51.7] |

| pooled rung | broken, original [CI] | broken, low_valid excluded [CI] |
|---|---|---|
| computing | +75.8 [+71.6, +80.0] | +76.3 [+72.2, +80.4] |
| trivia | +66.0 [+58.7, +73.3] | +63.5 [+55.6, +72.1] |
| popqa | +50.3 [+43.1, +57.3] | +47.8 [+39.9, +55.1] |
| CRUXEval only | +61.9 [+51.2, +72.3] | +61.6 [+50.8, +72.2] |
| GSM8K only | +78.8 [+73.1, +84.3] | +78.8 [+73.1, +84.3] |
