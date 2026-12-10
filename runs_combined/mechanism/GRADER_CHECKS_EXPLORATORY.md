# EXPLORATORY grader checks (description only)

Nothing here changes a frozen file, label or result. Zero GPU. Bootstrap CIs: 2000 draws, seed 1, items resampled by group (computed here only where marked *computed*).
Graders: **strict** = exact match after parsing (execution tasks; there is no alias grader there). For TriviaQA the closest 'strict' alias grader is **v1** (dataset aliases, normalised exact match); **v2** = v1 + parenthetical / prefix / dataset-alias extensions; **v2+judge** = v2 plus every (item, answer) pair the Llama-3.1-8B judge called correct. PopQA and 2Wiki have no v1 alias set (their aliases were built with the v2 rule), so 'strict' is not defined there.

Reproduction checks: amendment 7 decision recomputed under v2+judge equals RESULTS_CONVERSION.json: **True**; amendment 8 H8 recomputed under v2+judge equals RESULTS_QWEN3_THINK_VS_COT.json: **True**. Cache conflicts (same pair, different verdict in two Llama caches): 0.

## 1. Grader map

### 1a. Result 1, break vs repair per cell (Phase 2 ladder; terse -> cot split-half)

Main paper grader: strict for computing, v2+judge for TriviaQA / PopQA (FACTS_FOR_HANDOFF §4.1; v2 rows §4.2). v1 is *computed* here. 'broken' = drop in still-unanimous-wrong (pp, shown negative as in FACTS).

| cell | grader | n sel | broken | repaired [95% CI] |
|---|---|---:|---:|---|
| Llama code (direct) | strict (exact) | 15 | -80.0 | +80.0  |
| Llama cruxeval (direct) | strict (exact) | 59 | -64.4 | +52.5  |
| Llama gsm8k (direct) | strict (exact) | 72 | -79.2 | +91.7  |
| Llama lists (direct) | strict (exact) | 34 | -73.5 | +64.7  |
| Llama popqa (direct) | v2+judge | 118 | -46.6 | +5.1 [+1.7, +9.3] |
| Llama popqa (direct) | v2 | 151 | -46.4 | +4.6 [+1.4, +8.2] |
| Llama strings (direct) | strict (exact) | 31 | -61.3 | +54.8  |
| Llama trivia (direct) | v2+judge | 59 | -67.8 | +27.1 [+16.4, +39.0] |
| Llama trivia (direct) | v2 | 118 | -62.7 | +16.9 [+10.4, +24.2] |
| Llama trivia (direct) | v1 | 123 | -61.0 | +16.3 [+9.9, +23.1] |
| Qwen2.5 code (direct) | strict (exact) | 95 | -84.2 | +87.4  |
| Qwen2.5 cruxeval (default) | strict (exact) | 32 | -59.4 | +50.0  |
| Qwen2.5 gsm8k (direct) | strict (exact) | 214 | -78.5 | +87.9  |
| Qwen2.5 lists (direct) | strict (exact) | 63 | -87.3 | +61.9  |
| Qwen2.5 popqa (default) | v2+judge | 98 | -54.1 | +9.2 [+3.8, +15.3] |
| Qwen2.5 popqa (default) | v2 | 125 | -53.6 | +6.4 [+2.5, +11.3] |
| Qwen2.5 strings (direct) | strict (exact) | 49 | -89.8 | +65.3  |
| Qwen2.5 trivia (default) | v2+judge | 108 | -62.0 | +24.1 [+16.5, +32.7] |
| Qwen2.5 trivia (default) | v2 | 150 | -51.3 | +16.7 [+10.9, +23.1] |
| Qwen2.5 trivia (default) | v1 | 157 | -49.7 | +16.6 [+10.8, +22.9] |
| Qwen2.5 trivia (direct) | v2+judge | 159 | -64.2 | +26.4 [+20.1, +33.3] |
| Qwen2.5 trivia (direct) | v2 | 233 | -57.9 | +18.5 [+13.7, +23.7] |
| Qwen2.5 trivia (direct) | v1 | 238 | -56.7 | +18.1 [+13.3, +23.2] |

Computing cells have one grader only (strict execution / exact match); v2 and v2+judge do not apply.

### 1b. Result 1, Qwen3-8B thinking OFF -> ON (FACTS §4.3; terse direct_nothink -> direct_think)

| task | grader | n sel | broken [CI] | repaired [CI] |
|---|---|---:|---|---|
| code | strict | 230 | -88.7 [-92.7, -84.4] | +90.4 [+86.5, +94.2] |
| gsm8k | strict | 419 | -87.1 [-90.4, -83.8] | +93.6 [+91.1, +95.8] |
| trivia | v2+judge | 213 | -70.0 [-76.9, -63.2] | +35.7 [+29.6, +42.2] |
| trivia | v2 | 342 | -63.2 [-68.5, -57.5] | +26.9 [+22.3, +32.0] |
| trivia | v1 | 343 | -63.0 [-68.3, -57.4] | +26.8 [+22.3, +31.9] |

### 1c. 2Wiki mixed task (RESULTS_MIXED.md; main grader v2+judge after the blind audit)

| quantity | v2+judge (source) | v2 (source) | strict / v1 |
|---|---|---|---|
| H1 pooled difference (both known - not both known) | +27.0 [+13.8, +40.7] | +21.0 [+5.7, +38.0] | not defined (no v1 alias set) |
| G_T (mixed - trivia) | -11.6 [-18.9, -4.2] | -8.8 [-13.4, -4.1] | not defined |
| G_C (computing - mixed) | +55.4 [+49.1, +62.0] | +61.6 [+55.9, +67.8] | not defined |

Per model, mixed direct -> cot over all paired items (*computed*; the H1 / H2 analysis restricts and splits items differently):

| model | grader | n sel | broken | repaired [CI] |
|---|---|---:|---:|---|
| Qwen2.5-7B-Instruct | v2+judge | 670 | -69.0 | +12.8 [+10.4, +15.3] |
| Qwen2.5-7B-Instruct | v2 | 821 | -66.3 | +5.2 [+3.8, +6.8] |
| Llama-3.1-8B-Instruct | v2+judge | 166 | -51.8 | +17.5 [+11.9, +23.1] |
| Llama-3.1-8B-Instruct | v2 | 207 | -50.2 | +12.6 [+8.1, +17.2] |

### 1d. Amendment 7 conversion (RESULTS_CONVERSION.md; main grader v2+judge, computing strict)

v2 and v1 are *computed* with the frozen code (same bootstrap, seed 1). v1 replaces TriviaQA only; PopQA stays v2.

| quantity | v2+judge (source = recomputed) | v2 | v1 TriviaQA / v2 PopQA |
|---|---|---|---|
| G_conv (computing - TriviaQA) | +37.1 [+26.7, +46.8] → **domain effect beyond reachability** | +42.8 [+33.8, +51.5] → **domain effect beyond reachability** | +42.6 [+33.7, +51.4] → **domain effect beyond reachability** |
| G_tp (TriviaQA - PopQA) | +3.9 [-11.7, +20.4] → **reachability ladder (no extra domain effect shown)** | -3.3 [-17.7, +11.7] → **reachability ladder (no extra domain effect shown)** | -3.1 [-17.5, +11.8] → **reachability ladder (no extra domain effect shown)** |
| computing reach (pooled) | 91.7 [+89.2, +94.1] | 91.7 [+89.2, +94.1] | 91.7 [+89.2, +94.1] |
| computing conversion (pooled) | 77.3 [+72.8, +81.4] | 77.3 [+72.8, +81.4] | 77.3 [+72.8, +81.4] |
| computing repaired (pooled) | 69.6 [+65.0, +73.9] | 69.6 [+65.0, +73.9] | 69.6 [+65.0, +73.9] |
| trivia reach (pooled) | 61.4 [+54.2, +68.4] | 50.1 [+44.7, +55.6] | 48.2 [+42.7, +53.7] |
| trivia conversion (pooled) | 40.2 [+31.2, +49.4] | 34.5 [+27.4, +42.0] | 34.7 [+27.4, +42.3] |
| trivia repaired (pooled) | 26.8 [+20.6, +33.7] | 17.7 [+13.6, +21.9] | 17.2 [+13.2, +21.3] |
| popqa reach (pooled) | 25.7 [+20.1, +31.7] | 20.3 [+15.8, +25.2] | 20.3 [+15.8, +25.2] |
| popqa conversion (pooled) | 36.2 [+23.8, +49.0] | 37.8 [+24.9, +50.9] | 37.8 [+24.9, +50.9] |
| popqa repaired (pooled) | 7.1 [+3.9, +10.7] | 5.5 [+2.9, +8.3] | 5.5 [+2.9, +8.3] |

### 1e. Amendment 8 (RESULTS_QWEN3_THINK_VS_COT.md; main grader v2+judge for TriviaQA / PopQA, strict for code / GSM8K)

v2+judge recomputed (= source). The v2 column is copied from the source (its CIs came from a later state of the same random generator). v1 is *computed*: TriviaQA v1, PopQA v2 (no v1), code / GSM8K strict; fresh generator, seed 1.

| quantity | v2+judge (source) | v2 (source) | v1 TriviaQA / v2 PopQA |
|---|---|---|---|
| d_code (n sel) | -8.7 [-12.7, -4.7] (230) | -8.7 [-12.9, -4.7] (230) | -8.7 [-12.7, -4.7] (230) |
| d_gsm8k (n sel) | -0.7 [-2.6, +1.0] (419) | -0.7 [-2.6, +1.0] (419) | -0.7 [-2.6, +1.0] (419) |
| d_trivia (n sel) | +10.3 [+5.4, +15.2] (213) | +3.8 [+0.0, +7.6] (342) | +3.8 [+0.0, +7.7] (343) |
| d_popqa (n sel) | -0.4 [-4.0, +3.1] (242) | -0.3 [-3.3, +2.6] (293) | -0.3 [-3.0, +2.4] (293) |
| facts | +5.0 [+2.0, +7.9] | +1.7 [-0.6, +4.2] | +1.7 [-0.7, +4.1] |
| computing | -4.7 [-7.0, -2.6] | -4.7 [-7.0, -2.5] | -4.7 [-7.0, -2.6] |
| H8 | +9.7 [+6.0, +13.5] | +6.4 [+3.2, +9.9] | +6.4 [+3.3, +9.9] |

## 2. Judge accepts of abstentions / non-answers

An accepted pair is flagged if its normalised answer is empty, an abstention phrase (unknown, none, not found, not available, not applicable, not specified, I don't know, not sure, unable to determine, ...), denies the premise ("there is no ..."), or restates the question (>= 4 words, all from the question, >= 60% of the question's words). "none" can be a right answer; the column 'gold zero-like' marks pairs whose gold is 0 / zero / none / nothing / no one.

| cache | accepted pairs | flagged | empty | abstention phrase | denies the premise | restates the question | flagged with zero-like gold |
|---|---:|---:|---:|---:|---:|---:|---:|
| main (run-pilot-results\runs_JUDGE_unz\runs_JUDGE\llama\judge_cache.json) | 6441 | 207 | 0 | 191 | 14 | 2 | 0 |
| prompt (run-pilot-results\unzipped_PROMPT\runs_PROMPT\judge\judge_cache.json) | 798 | 23 | 0 | 22 | 0 | 1 | 0 |
| mixed (run-pilot-results\unzipped_MIXED\runs_MIXED\judge\judge_cache.json) | 2803 | 101 | 0 | 99 | 2 | 0 | 0 |
| qwen3 (runs_combined\qwen3_full\A\runs_QWEN3_FULL_A\judge\judge_cache.json) | 793 | 116 | 0 | 35 | 80 | 1 | 0 |

Most frequent flagged answers: "none" x141, "unknown" x106, "not available" x28, "not found" x27, "not applicable" x15, "not specified" x12, "no information available" x6, "not provided" x4, "unable to determine" x4, "i do not know" x2, "null" x2, "i dont know" x2.

Examples (question → gold → accepted answer):

- [abstention phrase] EU president Herman van Rumpuy published a book of what? → gold "Haiku" → "none"
- [abstention phrase] What is the parrot's name in Enid Blyton's 'Adventure' series of books? → gold "Kiki" → "none"
- [abstention phrase] Who won an Oscar for his part in The Deer Hunter → gold "Christopher Walken" → "none"
- [abstention phrase] Which is the only Semitic language that is an official language of the EU? → gold "Maltese" → "none"
- [denies the premise] Which country Tivala's father is from? → gold "Maurya dynasty" → "no information available"
- [denies the premise] What nationality is Lola Kramarsky's husband? → gold "German" → "no information available"
- [denies the premise] What is the capital of Shire of Cook? → gold "Cooktown" → "no such entity exists shire of cook was abolished in 1994 and is now part of cit"
- [denies the premise] What is the capital of Shire of Cook? → gold "Cooktown" → "no such entity exists shire of cook was abolished in 1994 and is now part of shi"
- [restates the question] Who would do anything for love (but not that)? → gold "Meatloaf" → "who would do anything for love but not that"
- [restates the question] What cat food “tastes so good, cats ask for it by name”? → gold "Meow Mix" → "tastes so good cats ask for it by name"
- [restates the question] Who won the .1995 Best Actress Oscar for her role as Sister Helen Prejean in the film `Dead Man Walking'? → gold "SUSAN SARANDON" → "who won 1995 best actress oscar for her role as sister helen prejean in film dea"
- [restates the question] Who had a Too Legit To Quit Tour? → gold "MC Hammer" → "too legit to quit tour"

### Samples affected per run (v2 key of the sample = a flagged accepted pair)

| source | model | task | style | samples | flagged samples | flagged pairs |
|---|---|---|---|---:|---:|---:|
| mixed | Llama-3.1-8B-Instruct | mixed | cot | 6400 | 103 | 49 |
| mixed | Llama-3.1-8B-Instruct | mixed | direct | 108448 | 15 | 12 |
| mixed | Qwen2.5-7B-Instruct | mixed | cot | 15872 | 75 | 48 |
| phase2 | Llama-3.1-8B-Instruct | popqa | cot | 32000 | 112 | 53 |
| phase2 | Llama-3.1-8B-Instruct | popqa | cot | 2400 | 6 | 3 |
| phase2 | Llama-3.1-8B-Instruct | popqa | direct | 32000 | 49 | 37 |
| phase2 | Llama-3.1-8B-Instruct | trivia | cot | 32000 | 4 | 2 |
| phase2 | Llama-3.1-8B-Instruct | trivia | direct | 32000 | 13 | 7 |
| phase2 | Qwen2.5-7B-Instruct | popqa | cot | 32000 | 114 | 77 |
| phase2 | Qwen2.5-7B-Instruct | popqa | cot | 2400 | 13 | 7 |
| phase2 | Qwen2.5-7B-Instruct | popqa | default | 32000 | 11 | 2 |
| phase2 | Qwen2.5-7B-Instruct | trivia | cot | 32000 | 20 | 15 |
| phase2 | Qwen2.5-7B-Instruct | trivia | default | 32000 | 15 | 2 |
| phase2 | Qwen2.5-7B-Instruct | trivia | direct | 32000 | 24 | 3 |
| phase2 | Qwen3-8B | trivia | direct_nothink | 32000 | 14 | 2 |
| phase2 | Qwen3-8B | trivia | direct_nothink | 2400 | 12 | 1 |
| phase2 | Qwen3-8B | trivia | direct_think | 32000 | 20 | 10 |
| phase2 | Qwen3-8B | trivia | direct_think | 2400 | 1 | 1 |
| prompt | Llama-3.1-8B-Instruct | popqa | cot | 5296 | 11 | 4 |
| prompt | Llama-3.1-8B-Instruct | popqa | recall | 5296 | 15 | 8 |
| prompt | Llama-3.1-8B-Instruct | popqa | stepback | 5296 | 1 | 1 |
| prompt | Llama-3.1-8B-Instruct | trivia | cot | 4896 | 3 | 2 |
| prompt | Llama-3.1-8B-Instruct | trivia | recall | 4896 | 1 | 1 |
| prompt | Llama-3.1-8B-Instruct | trivia | stepback | 4896 | 10 | 3 |
| prompt | Qwen2.5-7B-Instruct | popqa | cot | 5024 | 18 | 14 |
| prompt | Qwen2.5-7B-Instruct | popqa | recall | 5024 | 20 | 10 |
| prompt | Qwen2.5-7B-Instruct | popqa | stepback | 5024 | 3 | 3 |
| prompt | Qwen2.5-7B-Instruct | trivia | cot | 7504 | 4 | 2 |
| prompt | Qwen2.5-7B-Instruct | trivia | recall | 7504 | 1 | 1 |
| prompt | Qwen2.5-7B-Instruct | trivia | stepback | 7504 | 1 | 1 |
| qwen3 | Qwen3-8B | popqa | cot_nothink | 7344 | 70 | 22 |
| qwen3 | Qwen3-8B | popqa | direct_nothink | 32000 | 86 | 53 |
| qwen3 | Qwen3-8B | popqa | direct_think | 7344 | 83 | 46 |
| qwen3 | Qwen3-8B | trivia | cot_nothink | 8128 | 25 | 12 |

### Outcome changes when the flagged accepts are dropped (everything else unchanged)

'repaired item changed' = selected items whose arm fate (samples 9-16) moves into or out of maj_correct; 'selection changed' = items entering or leaving the selection (terse samples 1-8); 'control changed' = selected items whose terse-control fate moves into or out of maj_correct. Repaired values are point estimates (pp).

| group | cell | n sel (full → dropped) | selection changed | repaired item changed | control changed | repaired full → dropped |
|---|---|---|---:|---:|---:|---|
| ladder (Result 1 / amendment 7) | Llama popqa (direct -> cot) | 118 → 118 | 0 | 0 | 0 | +5.1 → +5.1 |
| ladder (Result 1 / amendment 7) | Llama trivia (direct -> cot) | 59 → 59 | 0 | 0 | 0 | +27.1 → +27.1 |
| ladder (Result 1 / amendment 7) | Qwen2.5 popqa (default -> cot) | 98 → 98 | 0 | 0 | 0 | +9.2 → +9.2 |
| ladder (Result 1 / amendment 7) | Qwen2.5 trivia (default -> cot) | 108 → 109 | 1 | 1 | 0 | +24.1 → +24.8 |
| ladder (Result 1 / amendment 7) | Qwen2.5 trivia (direct -> cot) | 159 → 159 | 0 | 0 | 0 | +26.4 → +26.4 |
| prompt test | Llama popqa (direct -> cot) | 118 → 118 | 0 | 0 | 0 | +5.9 → +5.9 |
| prompt test | Llama popqa (direct -> recall) | 118 → 118 | 0 | 0 | 0 | +6.8 → +6.8 |
| prompt test | Llama popqa (direct -> stepback) | 118 → 118 | 0 | 0 | 0 | +3.4 → +3.4 |
| prompt test | Llama trivia (direct -> cot) | 59 → 59 | 0 | 0 | 0 | +30.5 → +30.5 |
| prompt test | Llama trivia (direct -> recall) | 59 → 59 | 0 | 0 | 0 | +20.3 → +20.3 |
| prompt test | Llama trivia (direct -> stepback) | 59 → 59 | 0 | 0 | 0 | +20.3 → +20.3 |
| prompt test | Qwen2.5 popqa (default -> cot) | 98 → 98 | 0 | 0 | 0 | +9.2 → +9.2 |
| prompt test | Qwen2.5 popqa (default -> recall) | 98 → 98 | 0 | 0 | 0 | +11.2 → +11.2 |
| prompt test | Qwen2.5 popqa (default -> stepback) | 98 → 98 | 0 | 0 | 0 | +10.2 → +10.2 |
| prompt test | Qwen2.5 trivia (direct -> cot) | 159 → 159 | 0 | 0 | 0 | +26.4 → +26.4 |
| prompt test | Qwen2.5 trivia (direct -> recall) | 159 → 159 | 0 | 0 | 0 | +28.3 → +28.3 |
| prompt test | Qwen2.5 trivia (direct -> stepback) | 159 → 159 | 0 | 0 | 0 | +13.8 → +13.8 |
| 2Wiki mixed | Qwen2.5-7B-Instruct mixed (direct -> cot) | 670 → 670 | 0 | 7 | 0 | +12.8 → +11.8 |
| 2Wiki mixed | Llama-3.1-8B-Instruct mixed (direct -> cot) | 166 → 166 | 0 | 0 | 0 | +17.5 → +17.5 |
| Qwen3 (amendment 8) | Qwen3-8B trivia (direct_nothink -> direct_think) | 213 → 213 | 0 | 1 | 0 | +35.7 → +35.2 |
| Qwen3 (amendment 8) | Qwen3-8B trivia (direct_nothink -> cot_nothink) | 213 → 213 | 0 | 0 | 0 | +25.4 → +25.4 |
| Qwen3 (amendment 8) | Qwen3-8B popqa (direct_nothink -> direct_think) | 242 → 242 | 0 | 4 | 0 | +10.7 → +9.1 |
| Qwen3 (amendment 8) | Qwen3-8B popqa (direct_nothink -> cot_nothink) | 242 → 242 | 0 | 4 | 0 | +11.2 → +9.5 |

## 3. Why the audit correction moves d_trivia only part of the way

Selected items (main grader): 213. Repair is a per-item majority rule on 8 samples, and one judge verdict covers one (item, answer) pair.

| arm | repaired items | items with >= 1 judge-only accept on samples 9-16 | judge-only samples | repaired items that depend on >= 1 judge-only accept | flip if ALL removed | expected flips, 72.5% removed | expected flips, 70% removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct_think | 76 | 32 | 91 | 20 | 14 | 9.8 | 9.4 |
| cot_nothink | 54 | 28 | 55 | 13 | 6 | 4.3 | 4.1 |

Terse-control maj_correct items (same in both arms, cancels in d): 0.

| d_trivia (pp) | value |
|---|---:|
| frozen, v2+judge, 213 items | +10.3 |
| audit-corrected (think 72.5% / CoT 70% of judge-only accepts removed at random) | +7.7 |
| ALL judge-only accepts removed, same 213 items (= v2 grading of the two arms on the main selection) | +6.6 |
| v2 grader, its own selection (342 items; source) | +3.8 |
| - of which the 213 main-selected items (check: = row above) | +6.6 |
| - of which the 129 items selected only under v2 | -0.8 |

Main-selected items are a subset of the v2-selected items: True. Check: v2 d on all 342 items = +3.8.
