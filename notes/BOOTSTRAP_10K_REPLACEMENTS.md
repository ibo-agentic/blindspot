# Confidence intervals at 10,000 seeded draws: old -> new (EXPLORATORY helper, nothing in the repo was changed)

**What this file is.** For every CI that is printed in a table or result file behind the paper, the old value (frozen: 500 item draws for TriviaQA / PopQA and 1,000 group draws for computing in Table 1; 2,000 draws, seed 1 in the amendment 7 and 8 files) and the new value at **10,000 draws**. Only entries whose printed value changes are listed. Point estimates never change (same data), and none of the changes below alters a sign, a label, or whether a CI contains 0, except where flagged **CROSSES 0** or **LABEL**.

**Limits you need to know.**
1. The paper text is not in the repository, so I cannot see "Table B1", "Table 3" or the main-text sentences. I mapped them to the files that feed them. **Assumption:** Table 1 = `runs_combined/paper/table1_main.tex` (v2+judge for TriviaQA / PopQA), Table B1 = `table1_v2_appendix.tex` (v2 grader), Table 2 = `runs_combined/mechanism/RESULTS_CONVERSION.md`, the lock-in / bins numbers = `RESULTS_CONVERSION_BINS_EXPLORATORY.md`, Table 3 = `RESULTS_QWEN3_THINK_VS_COT.md` (amendment 8). If the paper numbers Tables differently, the mapping in the section headers tells you which file each block replaces. Numbers in the paper text that are copied from these files change in the same way.
2. Seeds: Table 1 numbers use seed 0 (`exp1.regress_stats` default; recorded in the gate that reproduces the frozen master table, `scripts/exploratory/gate_EXPLORATORY.py`). The Table 2, bins and Table 3 files were rerun with their own frozen scripts, unchanged and read-only (`conversion_analysis.py`, `conversion_bins_exploratory.py`, `qwen3_think_vs_cot_analysis.py`), each with its recorded **seed 1**, via `scripts/exploratory/run_frozen_10k_EXPLORATORY.py`; their point estimates reproduce the frozen files exactly.
3. **Qwen3 TriviaQA in Table 1.** The frozen CIs (`runs_combined/phase2/extra_checks.json`, copied to `master_table.json`) could **not** be reproduced at 500, 1,000, 2,000 or 5,000 draws with seed 0 or 1: the point estimates match exactly, the CI ends differ by up to 0.7 pp. The draw count and seed of the old values are not recorded. The new values are computed with seed 0, 10,000 draws, and should replace them.
4. Rerun detail for Table 3: the frozen script's default roots now contain duplicate Qwen3 runs (`qwen3_full/*/stored_terse`) and it stops; I passed the roots of the original run explicitly (S1/p2b, S2/p2b, qwen3_full A and B run folders) and the judge caches (Llama cache + `qwen3_full/A/.../judge/judge_cache.json`). Point estimates reproduce the frozen file.

## 1. Table 1 (main, v2+judge for TriviaQA / PopQA)

Source: `runs_combined/paper/table1_main.tex`; old = value printed there (rounded to pp); new = same cell at 10,000 draws, seed 0 (rounded the same way). The column `n` is unchanged in every row.

**Result: CIs whose containment of 0 changes: conversion_bins_exploratory.md line 123 bin 3-5; conversion_bins_exploratory.md line 156 bin 1-2. Table 1 / B1 checks the same for each cell (flag CROSSES 0 in the first two sections).**

| location | model | task (prompt) | n | column | old printed | new printed (10,000 draws, seed 0) | unrounded CI ends, old -> new |
|---|---|---|---|---|---|---|---|
| line 14 | Llama-3.1-8B | Code (direct) | 15 | Broken | -80 [-100, -58] | -80 [-100, -57] | -100.0, -57.9 -> -100.0, -57.1 |
| line 14 | Llama-3.1-8B | Code (direct) | 15 | Repaired | +80 [+58, +100] | +80 [+57, +100] | +58.3, +100.0 -> +57.1, +100.0 |
| line 12 | Qwen2.5-7B | Code (default) | 27 | Broken | -74 [-90, -59] | -74 [-89, -57] | -90.5, -58.8 -> -89.5, -56.7 |
| line 12 | Qwen2.5-7B | Code (default) | 27 | Repaired | +63 [+45, +79] | +63 [+46, +80] | +45.5, +79.0 -> +46.2, +80.0 |
| line 13 | Qwen2.5-7B | Code (direct) | 95 | Repaired | +87 [+79, +94] | +87 [+80, +94] | +79.3, +93.5 -> +80.0, +93.8 |
| line 15 | Qwen3-8B | Code (think off$\to$on) | 230 | Repaired | +90 [+87, +94] | +90 [+86, +94] | +86.6, +94.3 -> +86.3, +94.1 |
| line 25 | Llama-3.1-8B | CRUXEval (direct) | 59 | Repaired | +53 [+40, +64] | +53 [+39, +65] | +40.0, +64.3 -> +39.4, +65.5 |
| line 24 | Qwen2.5-7B | CRUXEval (default) | 32 | Repaired | +50 [+33, +67] | +50 [+32, +68] | +33.3, +66.7 -> +32.3, +67.5 |
| line 22 | Llama-3.1-8B | GSM8K (direct) | 72 | Broken | -79 [-88, -70] | -79 [-88, -69] | -88.3, -69.9 -> -88.2, -69.4 |
| line 20 | Qwen2.5-7B | GSM8K (default) | 146 | Repaired | +87 [+82, +92] | +87 [+81, +92] | +81.9, +92.1 -> +81.3, +92.2 |
| line 19 | Llama-3.1-8B | Lists (direct) | 34 | Broken | -74 [-88, -62] | -74 [-88, -61] | -87.9, -61.7 -> -87.5, -60.5 |
| line 19 | Llama-3.1-8B | Lists (direct) | 34 | Repaired | +65 [+48, +79] | +65 [+47, +81] | +48.1, +79.4 -> +47.4, +80.6 |
| line 18 | Qwen2.5-7B | Lists (direct) | 63 | Repaired | +62 [+51, +72] | +62 [+50, +73] | +50.7, +72.5 -> +50.0, +72.9 |
| line 33 | Llama-3.1-8B | PopQA (direct) | 118 | Broken | -47 [-56, -36] | -47 [-56, -37] | -56.2, -35.9 -> -56.3, -36.9 |
| line 33 | Llama-3.1-8B | PopQA (direct) | 118 | Repaired | +5 [+2, +10] | +5 [+2, +9] | +1.6, +9.9 -> +1.6, +9.4 |
| line 32 | Qwen2.5-7B | PopQA (default) | 98 | Broken | -54 [-65, -42] | -54 [-65, -43] | -65.4, -42.5 -> -64.7, -43.1 |
| line 32 | Qwen2.5-7B | PopQA (default) | 98 | Repaired | +9 [+3, +15] | +9 [+4, +15] | +3.1, +15.3 -> +3.9, +15.2 |
| line 17 | Llama-3.1-8B | Strings (direct) | 31 | Broken | -61 [-79, -41] | -61 [-79, -42] | -79.0, -41.4 -> -79.4, -41.9 |
| line 16 | Qwen2.5-7B | Strings (direct) | 49 | Repaired | +65 [+51, +79] | +65 [+51, +78] | +51.2, +78.6 -> +51.4, +77.8 |
| line 29 | Llama-3.1-8B | TriviaQA (direct) | 59 | Broken | -68 [-79, -56] | -68 [-79, -55] | -79.1, -55.8 -> -79.2, -55.4 |
| line 27 | Qwen2.5-7B | TriviaQA (default) | 108 | Broken | -62 [-72, -51] | -62 [-72, -52] | -72.4, -51.3 -> -71.7, -51.9 |
| line 28 | Qwen2.5-7B | TriviaQA (direct) | 159 | Repaired | +26 [+20, +32] | +26 [+20, +33] | +20.1, +32.4 -> +19.7, +33.3 |
| line 30 | Qwen3-8B | TriviaQA (think off$\to$on) | 213 | Repaired | +36 [+30, +43] | +36 [+29, +42] | +29.8, +42.7 -> +29.3, +42.3 |

23 changed cell(s). Cells not listed print identically after rounding.

## 2. Table B1 (appendix, v2 grader for TriviaQA / PopQA) [assumed to be table1_v2_appendix.tex]

Source: `runs_combined/paper/table1_v2_appendix.tex`; old = value printed there (rounded to pp); new = same cell at 10,000 draws, seed 0 (rounded the same way). The column `n` is unchanged in every row.

| location | model | task (prompt) | n | column | old printed | new printed (10,000 draws, seed 0) | unrounded CI ends, old -> new |
|---|---|---|---|---|---|---|---|
| line 14 | Llama-3.1-8B | Code (direct) | 15 | Broken | -80 [-100, -58] | -80 [-100, -57] | -100.0, -57.9 -> -100.0, -57.1 |
| line 14 | Llama-3.1-8B | Code (direct) | 15 | Repaired | +80 [+58, +100] | +80 [+57, +100] | +58.3, +100.0 -> +57.1, +100.0 |
| line 12 | Qwen2.5-7B | Code (default) | 27 | Broken | -74 [-90, -59] | -74 [-89, -57] | -90.5, -58.8 -> -89.5, -56.7 |
| line 12 | Qwen2.5-7B | Code (default) | 27 | Repaired | +63 [+45, +79] | +63 [+46, +80] | +45.5, +79.0 -> +46.2, +80.0 |
| line 13 | Qwen2.5-7B | Code (direct) | 95 | Repaired | +87 [+79, +94] | +87 [+80, +94] | +79.3, +93.5 -> +80.0, +93.8 |
| line 15 | Qwen3-8B | Code (think off$\to$on) | 230 | Repaired | +90 [+87, +94] | +90 [+86, +94] | +86.6, +94.3 -> +86.3, +94.1 |
| line 25 | Llama-3.1-8B | CRUXEval (direct) | 59 | Repaired | +53 [+40, +64] | +53 [+39, +65] | +40.0, +64.3 -> +39.4, +65.5 |
| line 24 | Qwen2.5-7B | CRUXEval (default) | 32 | Repaired | +50 [+33, +67] | +50 [+32, +68] | +33.3, +66.7 -> +32.3, +67.5 |
| line 22 | Llama-3.1-8B | GSM8K (direct) | 72 | Broken | -79 [-88, -70] | -79 [-88, -69] | -88.3, -69.9 -> -88.2, -69.4 |
| line 20 | Qwen2.5-7B | GSM8K (default) | 146 | Repaired | +87 [+82, +92] | +87 [+81, +92] | +81.9, +92.1 -> +81.3, +92.2 |
| line 19 | Llama-3.1-8B | Lists (direct) | 34 | Broken | -74 [-88, -62] | -74 [-88, -61] | -87.9, -61.7 -> -87.5, -60.5 |
| line 19 | Llama-3.1-8B | Lists (direct) | 34 | Repaired | +65 [+48, +79] | +65 [+47, +81] | +48.1, +79.4 -> +47.4, +80.6 |
| line 18 | Qwen2.5-7B | Lists (direct) | 63 | Repaired | +62 [+51, +72] | +62 [+50, +73] | +50.7, +72.5 -> +50.0, +72.9 |
| line 33 | Llama-3.1-8B | PopQA (direct) | 151 | Broken | -46 [-55, -37] | -46 [-55, -38] | -55.4, -37.1 -> -55.0, -37.6 |
| line 32 | Qwen2.5-7B | PopQA (default) | 125 | Broken | -54 [-63, -43] | -54 [-63, -44] | -63.3, -43.4 -> -62.8, -44.2 |
| line 17 | Llama-3.1-8B | Strings (direct) | 31 | Broken | -61 [-79, -41] | -61 [-79, -42] | -79.0, -41.4 -> -79.4, -41.9 |
| line 16 | Qwen2.5-7B | Strings (direct) | 49 | Repaired | +65 [+51, +79] | +65 [+51, +78] | +51.2, +78.6 -> +51.4, +77.8 |
| line 29 | Llama-3.1-8B | TriviaQA (direct) | 118 | Repaired | +17 [+11, +24] | +17 [+10, +24] | +10.7, +23.5 -> +10.4, +24.0 |
| line 28 | Qwen2.5-7B | TriviaQA (direct) | 233 | Broken | -58 [-63, -51] | -58 [-65, -51] | -63.5, -50.9 -> -64.5, -51.0 |
| line 28 | Qwen2.5-7B | TriviaQA (direct) | 233 | Repaired | +18 [+13, +23] | +18 [+14, +24] | +13.5, +23.2 -> +13.6, +23.6 |
| line 30 | Qwen3-8B | TriviaQA (think off$\to$on) | 342 | Broken | -63 [-68, -58] | -63 [-69, -58] | -68.3, -57.5 -> -68.5, -57.7 |

21 changed cell(s). Cells not listed print identically after rounding.

## 3. Qwen3-8B TriviaQA (thinking off -> on): Table 1 rows and amendment-8 table

| quantity | grader | old (frozen) | new (10,000 draws) | note |
|---|---|---|---|---|
| Broken, n = 213 | v2+judge (main) | -70.0 [-76.6, -62.8] | -70.0 [-76.6, -63.1] | old draw count / seed not recorded; new seed 0 |
| Repaired, n = 213 | v2+judge (main) | +35.7 [+29.8, +42.7] | +35.7 [+29.3, +42.3] | old draw count / seed not recorded; new seed 0 |
| Broken, n = 342 | v2 (sensitivity) | -63.2 [-68.3, -57.5] | -63.2 [-68.5, -57.7] | old draw count / seed not recorded; new seed 0 |
| Repaired, n = 342 | v2 (sensitivity) | +26.9 [+22.4, +31.7] | +26.9 [+22.3, +31.7] | old draw count / seed not recorded; new seed 0 |

The amendment-8 effects (d_t = repaired(think) - repaired(CoT), paired) are in the file diff of section 6 (Table 3).

## 4. Table 2 and pooled conversion gaps (amendment 7)

Old: `runs_combined/mechanism/RESULTS_CONVERSION.md` (2,000 draws, seed 1). New: same frozen script, `--boot 10000`, seed 1 (reach, conversion, repaired and the gaps G_conv, G_tp). Listed = every table cell whose printed text changes.

| old file line | table | row | column | old | new |
|---|---|---|---|---|---|
| 9 | B. Decision (pooled conversion; each model once, each task o | G_conv (computing - TriviaQA) | pooled [95% CI] | +37.1 [+26.7, +46.8] | +37.1 [+26.6, +46.9] |
| 9 | B. Decision (pooled conversion; each model once, each task o | G_conv (computing - TriviaQA) | Qwen2.5 point [CI] | +34.2 [+22.8, +45.5] | +34.2 [+22.9, +45.5] |
| 9 | B. Decision (pooled conversion; each model once, each task o | G_conv (computing - TriviaQA) | Llama point [CI] | +40.0 [+22.9, +56.2] | +40.0 [+22.9, +56.4] |
| 10 | B. Decision (pooled conversion; each model once, each task o | G_tp (TriviaQA - PopQA) | pooled [95% CI] | +3.9 [-11.7, +20.4] | +3.9 [-12.1, +19.5] |
| 10 | B. Decision (pooled conversion; each model once, each task o | G_tp (TriviaQA - PopQA) | Qwen2.5 point [CI] | +1.6 [-19.3, +23.1] | +1.6 [-19.7, +23.1] |
| 10 | B. Decision (pooled conversion; each model once, each task o | G_tp (TriviaQA - PopQA) | Llama point [CI] | +6.3 [-16.3, +30.6] | +6.3 [-17.7, +29.0] |
| 16 | A. Pooled values | computing | reach, pooled [CI] | 91.7 [+89.2, +94.1] | 91.7 [+89.2, +94.2] |
| 16 | A. Pooled values | computing | conversion, pooled [CI] | 77.3 [+72.8, +81.4] | 77.3 [+72.9, +81.4] |
| 16 | A. Pooled values | computing | repaired, pooled [CI] | 69.6 [+65.0, +73.9] | 69.6 [+65.1, +74.0] |
| 17 | A. Pooled values | trivia | reach, pooled [CI] | 61.4 [+54.2, +68.4] | 61.4 [+53.9, +68.5] |
| 17 | A. Pooled values | trivia | conversion, pooled [CI] | 40.2 [+31.2, +49.4] | 40.2 [+30.9, +49.7] |
| 17 | A. Pooled values | trivia | repaired, pooled [CI] | 26.8 [+20.6, +33.7] | 26.8 [+20.1, +33.7] |
| 18 | A. Pooled values | popqa | reach, pooled [CI] | 25.7 [+20.1, +31.7] | 25.7 [+20.0, +31.7] |
| 18 | A. Pooled values | popqa | conversion, pooled [CI] | 36.2 [+23.8, +49.0] | 36.2 [+24.0, +49.4] |
| 18 | A. Pooled values | popqa | repaired, pooled [CI] | 7.1 [+3.9, +10.7] | 7.1 [+3.9, +10.8] |
| 24 | A. Per model and task | Qwen2.5 / code | conversion rate [CI] | 89.5 [+83.1, +94.8] | 89.5 [+83.0, +94.9] |
| 25 | A. Per model and task | Qwen2.5 / strings | share reachable [CI] | 85.7 [+75.9, +94.2] | 85.7 [+76.1, +94.1] |
| 25 | A. Per model and task | Qwen2.5 / strings | conversion rate [CI] | 76.2 [+62.9, +87.5] | 76.2 [+62.5, +87.5] |
| 26 | A. Per model and task | Qwen2.5 / lists | share reachable [CI] | 93.7 [+87.7, +98.5] | 93.7 [+87.5, +98.5] |
| 26 | A. Per model and task | Qwen2.5 / lists | conversion rate [CI] | 76.3 [+66.0, +85.5] | 76.3 [+66.1, +85.7] |
| 27 | A. Per model and task | Qwen2.5 / gsm8k | share reachable [CI] | 95.3 [+92.3, +97.9] | 95.3 [+92.3, +98.0] |
| 27 | A. Per model and task | Qwen2.5 / gsm8k | conversion rate [CI] | 93.6 [+90.1, +96.7] | 93.6 [+90.0, +96.7] |
| 28 | A. Per model and task | Qwen2.5 / cruxeval | share reachable [CI] | 81.2 [+66.7, +93.9] | 81.2 [+66.7, +93.5] |
| 28 | A. Per model and task | Qwen2.5 / cruxeval | conversion rate [CI] | 57.7 [+38.1, +76.7] | 57.7 [+38.2, +76.7] |
| 29 | A. Per model and task | Qwen2.5 / trivia | share reachable [CI] | 56.6 [+48.9, +64.3] | 56.6 [+49.0, +64.5] |
| 29 | A. Per model and task | Qwen2.5 / trivia | conversion rate [CI] | 44.4 [+34.1, +54.7] | 44.4 [+33.7, +54.7] |
| 30 | A. Per model and task | Qwen2.5 / popqa | share reachable [CI] | 28.6 [+20.0, +38.0] | 28.6 [+19.7, +37.6] |
| 30 | A. Per model and task | Qwen2.5 / popqa | conversion rate [CI] | 42.9 [+24.1, +62.1] | 42.9 [+24.2, +61.9] |
| 32 | A. Per model and task | Llama / strings | share reachable [CI] | 90.3 [+79.2, +100.0] | 90.3 [+78.4, +100.0] |
| 32 | A. Per model and task | Llama / strings | conversion rate [CI] | 67.9 [+50.0, +85.7] | 67.9 [+50.0, +85.3] |
| 33 | A. Per model and task | Llama / lists | share reachable [CI] | 91.2 [+82.4, +100.0] | 91.2 [+82.1, +100.0] |
| 33 | A. Per model and task | Llama / lists | conversion rate [CI] | 64.5 [+47.1, +79.4] | 64.5 [+46.7, +80.6] |
| 34 | A. Per model and task | Llama / gsm8k | conversion rate [CI] | 95.8 [+90.4, +100.0] | 95.8 [+90.5, +100.0] |
| 35 | A. Per model and task | Llama / cruxeval | share reachable [CI] | 81.4 [+70.8, +91.2] | 81.4 [+70.9, +90.9] |
| 35 | A. Per model and task | Llama / cruxeval | conversion rate [CI] | 64.6 [+51.1, +77.8] | 64.6 [+50.0, +78.0] |
| 36 | A. Per model and task | Llama / trivia | share reachable [CI] | 66.1 [+53.4, +77.4] | 66.1 [+53.7, +78.3] |
| 36 | A. Per model and task | Llama / trivia | conversion rate [CI] | 35.9 [+21.2, +51.3] | 35.9 [+20.8, +51.4] |
| 37 | A. Per model and task | Llama / popqa | share reachable [CI] | 22.9 [+15.6, +30.8] | 22.9 [+15.4, +30.7] |
| 37 | A. Per model and task | Llama / popqa | conversion rate [CI] | 29.6 [+12.5, +47.8] | 29.6 [+13.0, +48.1] |
| 62 | Sensitivity: finished-only (labels shown are NOT used by rul | computing | conversion, pooled [CI] | 77.2 [+72.7, +81.5] | 77.2 [+72.7, +81.4] |
| 63 | Sensitivity: finished-only (labels shown are NOT used by rul | trivia | conversion, pooled [CI] | 44.7 [+34.4, +54.6] | 44.7 [+34.5, +55.2] |
| 64 | Sensitivity: finished-only (labels shown are NOT used by rul | popqa | conversion, pooled [CI] | 40.5 [+26.9, +54.0] | 40.5 [+26.3, +54.4] |
| 65 | (text) | | | * G_conv (computing - TriviaQA): +32.5 [+21.6, +43.3] -> domain effect beyond reachability | * G_conv (computing - TriviaQA): +32.5 [+21.0, +43.4] -> domain effect beyond reachability |
| 66 | (text) | | | * G_tp (TriviaQA - PopQA): +4.2 [-13.0, +21.7] -> reachability ladder (no extra domain effect shown) | * G_tp (TriviaQA - PopQA): +4.2 [-13.1, +21.8] -> reachability ladder (no extra domain effect shown) |
| 72 | Sensitivity: Qwen2.5 TriviaQA from the `default` cell (label | computing | conversion, pooled [CI] | 77.3 [+72.9, +81.4] | 77.3 [+72.9, +81.3] |
| 73 | Sensitivity: Qwen2.5 TriviaQA from the `default` cell (label | trivia | conversion, pooled [CI] | 43.9 [+33.9, +54.1] | 43.9 [+33.9, +54.2] |
| 74 | Sensitivity: Qwen2.5 TriviaQA from the `default` cell (label | popqa | conversion, pooled [CI] | 36.2 [+23.6, +49.6] | 36.2 [+23.9, +49.2] |
| 75 | (text) | | | * G_conv (computing - TriviaQA): +33.4 [+22.3, +44.0] -> domain effect beyond reachability | * G_conv (computing - TriviaQA): +33.4 [+22.2, +44.2] -> domain effect beyond reachability |
| 76 | (text) | | | * G_tp (TriviaQA - PopQA): +7.7 [-8.6, +23.3] -> reachability ladder (no extra domain effect shown) | * G_tp (TriviaQA - PopQA): +7.7 [-8.5, +23.1] -> reachability ladder (no extra domain effect shown) |

45 changed cell(s).

## 5. Bins, lock-in and conservative computing (exploratory)

Old: `runs_combined/mechanism/RESULTS_CONVERSION_BINS_EXPLORATORY.md` (2,000 draws, seed 1). New: same frozen script, `--boot 10000`, seed 1 (includes the lock-in gap -39.4 [-51.3, -8.7] (computing minus TriviaQA)). Listed = every table cell whose printed text changes.

| old file line | table | row | column | old | new |
|---|---|---|---|---|---|
| 47 | 3. Pooled: correct samples per reachable item (each model on | computing | median correct samples [CI] | 12.45 [11.35, 13.00] | 12.45 [11.35, 13.05] |
| 47 | 3. Pooled: correct samples per reachable item (each model on | computing | share 1-2 [CI] | 8.8 [+6.1, +11.9] | 8.8 [+6.1, +11.7] |
| 47 | 3. Pooled: correct samples per reachable item (each model on | computing | share 3-5 [CI] | 9.7 [+6.8, +13.0] | 9.7 [+6.7, +12.9] |
| 47 | 3. Pooled: correct samples per reachable item (each model on | computing | share 6-9 [CI] | 14.4 [+11.1, +17.9] | 14.4 [+11.0, +18.0] |
| 47 | 3. Pooled: correct samples per reachable item (each model on | computing | share 10-16 [CI] | 67.2 [+62.5, +71.4] | 67.2 [+62.5, +71.7] |
| 48 | 3. Pooled: correct samples per reachable item (each model on | trivia | share 1-2 [CI] | 29.7 [+21.6, +38.2] | 29.7 [+21.1, +38.5] |
| 48 | 3. Pooled: correct samples per reachable item (each model on | trivia | share 3-5 [CI] | 25.2 [+17.5, +34.1] | 25.2 [+17.3, +33.8] |
| 48 | 3. Pooled: correct samples per reachable item (each model on | trivia | share 6-9 [CI] | 16.4 [+9.7, +23.6] | 16.4 [+9.4, +23.8] |
| 48 | 3. Pooled: correct samples per reachable item (each model on | trivia | share 10-16 [CI] | 28.8 [+20.6, +37.4] | 28.8 [+20.5, +37.2] |
| 49 | 3. Pooled: correct samples per reachable item (each model on | popqa | share 1-2 [CI] | 43.7 [+31.1, +56.8] | 43.7 [+30.5, +57.1] |
| 49 | 3. Pooled: correct samples per reachable item (each model on | popqa | share 3-5 [CI] | 21.8 [+11.0, +33.6] | 21.8 [+11.3, +33.3] |
| 49 | 3. Pooled: correct samples per reachable item (each model on | popqa | share 6-9 [CI] | 16.3 [+7.2, +26.9] | 16.3 [+7.1, +26.9] |
| 49 | 3. Pooled: correct samples per reachable item (each model on | popqa | share 10-16 [CI] | 18.2 [+8.5, +28.9] | 18.2 [+8.4, +29.3] |
| 55 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | computing / conversion | bin 3-5 [CI] | 12.3 [+4.5, +25.7] | 12.3 [+4.2, +25.6] |
| 55 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | computing / conversion | bin 6-9 [CI] | 56.2 [+39.0, +68.9] | 56.2 [+39.6, +69.4] |
| 56 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | computing / lock-in | bin 1-2 [CI] | 10.6 [+5.0, +23.8] | 10.6 [+5.2, +23.7] |
| 56 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | computing / lock-in | bin 3-5 [CI] | 19.1 [+11.2, +34.7] | 19.1 [+11.6, +35.2] |
| 56 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | computing / lock-in | bin 6-9 [CI] | 9.7 [+5.6, +21.9] | 9.7 [+5.9, +22.3] |
| 57 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | trivia / conversion | bin 3-5 [CI] | 5.0 [+0.0, +13.2] | 5.0 [+0.0, +12.5] |
| 57 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | trivia / conversion | bin 6-9 [CI] | 63.1 [+39.3, +85.5]† | 63.1 [+38.9, +86.2]† |
| 58 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | trivia / lock-in | bin 6-9 [CI] | 25.0 [+6.2, +32.8]† | 25.0 [+6.2, +31.2]† |
| 59 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | popqa / conversion | bin 6-9 [CI] | 77.5 [+37.5, +100.0]† | 77.5 [+40.1, +100.0]† |
| 60 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | popqa / lock-in | bin 3-5 [CI] | 31.2 [+3.1, +60.9]† | 31.2 [+3.1, +59.4]† |
| 60 | 4. Pooled: conversion rate inside each bin (%), and lock-in  | popqa / lock-in | bin 6-9 [CI] | 26.6 [+6.2, +39.3]† | 26.6 [+6.2, +39.1]† |
| 66 | 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI | conversion gap | bin 3-5 | +7.3 [-3.1, +22.2] | +7.3 [-3.3, +21.7] |
| 66 | 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI | conversion gap | bin 6-9 | -6.9 [-35.8, +19.4]† | -6.9 [-35.3, +20.4]† |
| 67 | 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI | lock-in gap (negative = the wrong answer persists LESS on computing) | bin 1-2 | -39.4 [-51.3, -8.7] | -39.4 [-51.8, -9.4] |
| 67 | 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI | lock-in gap (negative = the wrong answer persists LESS on computing) | bin 3-5 | -18.4 [-29.1, +8.1] | -18.4 [-28.8, +9.0] |
| 67 | 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI | lock-in gap (negative = the wrong answer persists LESS on computing) | bin 6-9 | -15.3 [-22.2, +10.2]† | -15.3 [-21.6, +10.0]† |
| 67 | 5. Within-bin gaps, computing minus TriviaQA (pp; pooled [CI | lock-in gap (negative = the wrong answer persists LESS on computing) | bin 10-16 | -1.2 [-6.6, +3.1]† | -1.2 [-6.2, +3.1]† |
| 97 | 7a. Overall conversion (converted / reachable, %) | computing | pooled [CI] | 77.3 [+72.8, +81.4] | 77.3 [+72.9, +81.4] |
| 97 | 7a. Overall conversion (converted / reachable, %) | computing | Qwen2.5 [CI] | 78.7 [+73.6, +83.5] | 78.7 [+73.4, +83.7] |
| 97 | 7a. Overall conversion (converted / reachable, %) | computing | Llama [CI] | 75.9 [+69.1, +82.2] | 75.9 [+69.0, +82.5] |
| 98 | 7a. Overall conversion (converted / reachable, %) | CRUXEval only | pooled [CI] | 61.1 [+49.8, +72.6] | 61.1 [+49.1, +73.0] |
| 98 | 7a. Overall conversion (converted / reachable, %) | CRUXEval only | Qwen2.5 [CI] | 57.7 [+38.1, +76.7] | 57.7 [+38.2, +76.7] |
| 98 | 7a. Overall conversion (converted / reachable, %) | CRUXEval only | Llama [CI] | 64.6 [+51.1, +77.8] | 64.6 [+50.0, +78.0] |
| 99 | 7a. Overall conversion (converted / reachable, %) | GSM8K only | Qwen2.5 [CI] | 93.6 [+90.1, +96.7] | 93.6 [+90.0, +96.7] |
| 99 | 7a. Overall conversion (converted / reachable, %) | GSM8K only | Llama [CI] | 95.8 [+90.4, +100.0] | 95.8 [+90.5, +100.0] |
| 100 | 7a. Overall conversion (converted / reachable, %) | trivia | pooled [CI] | 40.2 [+31.2, +49.4] | 40.2 [+30.9, +49.7] |
| 100 | 7a. Overall conversion (converted / reachable, %) | trivia | Qwen2.5 [CI] | 44.4 [+34.1, +54.7] | 44.4 [+33.7, +54.7] |
| 100 | 7a. Overall conversion (converted / reachable, %) | trivia | Llama [CI] | 35.9 [+21.2, +51.3] | 35.9 [+20.8, +51.4] |
| 106 | 7b. Overall conversion gap versus TriviaQA (pp) | computing - trivia | pooled [CI] | +37.1 [+26.7, +46.8] | +37.1 [+26.6, +46.9] |
| 106 | 7b. Overall conversion gap versus TriviaQA (pp) | computing - trivia | Qwen2.5 [CI] | +34.2 [+22.8, +45.5] | +34.2 [+22.9, +45.5] |
| 106 | 7b. Overall conversion gap versus TriviaQA (pp) | computing - trivia | Llama [CI] | +40.0 [+22.9, +56.2] | +40.0 [+22.9, +56.4] |
| 107 | 7b. Overall conversion gap versus TriviaQA (pp) | CRUXEval only - trivia | pooled [CI] | +21.0 [+6.3, +35.7] | +21.0 [+5.5, +35.9] |
| 107 | 7b. Overall conversion gap versus TriviaQA (pp) | CRUXEval only - trivia | Qwen2.5 [CI] | +13.2 [-8.6, +35.1] | +13.2 [-8.6, +35.0] |
| 107 | 7b. Overall conversion gap versus TriviaQA (pp) | CRUXEval only - trivia | Llama [CI] | +28.7 [+7.8, +48.5] | +28.7 [+7.6, +49.0] |
| 108 | 7b. Overall conversion gap versus TriviaQA (pp) | GSM8K only - trivia | pooled [CI] | +54.5 [+45.1, +63.7] | +54.5 [+44.6, +64.2] |
| 108 | 7b. Overall conversion gap versus TriviaQA (pp) | GSM8K only - trivia | Qwen2.5 [CI] | +49.2 [+38.6, +60.0] | +49.2 [+38.5, +60.2] |
| 108 | 7b. Overall conversion gap versus TriviaQA (pp) | GSM8K only - trivia | Llama [CI] | +59.9 [+44.0, +75.6] | +59.9 [+43.9, +75.6] |
| 114 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / pooled | bin 3-5 | 12.3 [+4.5, +25.7] | 12.3 [+4.2, +25.6] |
| 114 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / pooled | bin 6-9 | 56.2 [+39.0, +68.9] | 56.2 [+39.6, +69.4] |
| 115 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / pooled | bin 1-2 | 10.6 [+5.0, +23.8] | 10.6 [+5.2, +23.7] |
| 115 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / pooled | bin 3-5 | 19.1 [+11.2, +34.7] | 19.1 [+11.6, +35.2] |
| 115 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / pooled | bin 6-9 | 9.7 [+5.6, +21.9] | 9.7 [+5.9, +22.3] |
| 116 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / Qwen2.5 | bin 6-9 | 43.8 [+27.4, +62.1] | 43.8 [+27.7, +62.6] |
| 117 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / Qwen2.5 | bin 1-2 | 15.0 [+3.1, +30.6] | 15.0 [+3.1, +31.2] |
| 118 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / Llama | bin 3-5 | 16.7 [+4.2, +41.7] | 16.7 [+3.3, +40.0] |
| 118 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / Llama | bin 6-9 | 68.6 [+40.4, +87.8] | 68.6 [+40.1, +88.5] |
| 119 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / Llama | bin 1-2 | 6.2 [+3.9, +27.1] | 6.2 [+3.8, +26.2] |
| 119 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / Llama | bin 3-5 | 24.4 [+9.4, +41.4] | 24.4 [+9.4, +42.2] |
| 119 | 7c. By bin of correct samples: conversion (%) and lock-in (% | computing / Llama | bin 6-9 | 5.0 [+0.0, +21.9] | 5.0 [+0.0, +23.4] |
| 120 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / pooled | bin 3-5 | 16.7 [+0.0, +40.0]† | 16.7 [+0.0, +37.5]† |
| 120 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / pooled | bin 6-9 | 38.6 [+12.5, +68.0]† | 38.6 [+12.5, +67.2]† |
| 121 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / pooled | bin 3-5 | 35.9 [+4.7, +62.5]† | 35.9 [+7.8, +64.1]† |
| 121 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / pooled | bin 6-9 | 28.1 [+3.1, +43.8]† | 28.1 [+6.2, +43.8]† |
| 123 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / Qwen2.5 | bin 3-5 | 50.0 [+2.8, +81.2]† | 50.0 [+0.0, +78.1]† **CROSSES 0** |
| 124 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / Llama | bin 3-5 | 33.3 [+0.0, +80.0]† | 33.3 [+0.0, +75.0]† |
| 124 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / Llama | bin 6-9 | 57.1 [+16.7, +100.0]† | 57.1 [+14.3, +100.0]† |
| 125 | 7c. By bin of correct samples: conversion (%) and lock-in (% | CRUXEval only / Llama | bin 1-2 | 25.0 [+12.5, +53.1] | 25.0 [+12.5, +50.0] |
| 126 | 7c. By bin of correct samples: conversion (%) and lock-in (% | GSM8K only / pooled | bin 6-9 | 61.9 [+21.4, +91.7]† | 61.9 [+21.4, +92.9]† |
| 127 | 7c. By bin of correct samples: conversion (%) and lock-in (% | GSM8K only / pooled | bin 6-9 | 6.2 [+0.0, +35.4]† | 6.2 [+0.0, +37.5]† |
| 128 | 7c. By bin of correct samples: conversion (%) and lock-in (% | GSM8K only / Qwen2.5 | bin 6-9 | 57.1 [+16.5, +100.0]† | 57.1 [+16.7, +100.0]† |
| 132 | 7c. By bin of correct samples: conversion (%) and lock-in (% | trivia / pooled | bin 3-5 | 5.0 [+0.0, +13.2] | 5.0 [+0.0, +12.5] |
| 132 | 7c. By bin of correct samples: conversion (%) and lock-in (% | trivia / pooled | bin 6-9 | 63.1 [+39.3, +85.5]† | 63.1 [+38.9, +86.2]† |
| 133 | 7c. By bin of correct samples: conversion (%) and lock-in (% | trivia / pooled | bin 6-9 | 25.0 [+6.2, +32.8]† | 25.0 [+6.2, +31.2]† |
| 134 | 7c. By bin of correct samples: conversion (%) and lock-in (% | trivia / Qwen2.5 | bin 3-5 | 10.0 [+0.0, +26.3] | 10.0 [+0.0, +25.0] |
| 134 | 7c. By bin of correct samples: conversion (%) and lock-in (% | trivia / Qwen2.5 | bin 6-9 | 63.6 [+33.3, +90.9] | 63.6 [+33.3, +91.7] |
| 135 | 7c. By bin of correct samples: conversion (%) and lock-in (% | trivia / Qwen2.5 | bin 1-2 | 56.2 [+31.2, +75.0] | 56.2 [+31.2, +71.9] |
| 143 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / pooled | bin 3-5 | +7.3 [-3.1, +22.2] | +7.3 [-3.3, +21.7] |
| 143 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / pooled | bin 6-9 | -6.9 [-35.8, +19.4]† | -6.9 [-35.3, +20.4]† |
| 144 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / pooled | bin 1-2 | -39.4 [-51.3, -8.7] | -39.4 [-51.8, -9.4] |
| 144 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / pooled | bin 3-5 | -18.4 [-29.1, +8.1] | -18.4 [-28.8, +9.0] |
| 144 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / pooled | bin 6-9 | -15.3 [-22.2, +10.2]† | -15.3 [-21.6, +10.0]† |
| 144 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / pooled | bin 10-16 | -1.2 [-6.6, +3.1]† | -1.2 [-6.2, +3.1]† |
| 145 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Qwen2.5 | bin 3-5 | -2.0 [-21.0, +13.3] | -2.0 [-20.0, +13.3] |
| 145 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Qwen2.5 | bin 6-9 | -19.9 [-53.3, +15.6] | -19.9 [-53.8, +16.2] |
| 146 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Qwen2.5 | bin 3-5 | -23.8 [-38.8, +4.7] | -23.8 [-38.8, +3.7] |
| 146 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Qwen2.5 | bin 6-9 | -23.1 [-33.8, +19.4] | -23.1 [-33.1, +19.4] |
| 147 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Llama | bin 3-5 | +16.7 [+4.2, +41.7] | +16.7 [+3.3, +40.0] |
| 147 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Llama | bin 6-9 | +6.1 [-41.7, +47.9]† | +6.1 [-40.0, +49.2]† |
| 148 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Llama | bin 1-2 | -37.5 [-53.9, +11.2] | -37.5 [-55.5, +12.5] |
| 148 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Llama | bin 3-5 | -13.1 [-30.2, +29.4] | -13.1 [-31.2, +28.9] |
| 148 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Llama | bin 6-9 | -7.5 [-19.5, +11.3]† | -7.5 [-18.8, +12.5]† |
| 148 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | computing - trivia / Llama | bin 10-16 | +3.8 [-7.5, +9.4]† | +3.8 [-6.2, +9.4]† |
| 149 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / pooled | bin 3-5 | +11.7 [-7.9, +37.4]† | +11.7 [-7.9, +34.6]† |
| 149 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / pooled | bin 6-9 | -24.5 [-60.8, +11.9]† | -24.5 [-60.4, +13.3]† |
| 150 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / pooled | bin 1-2 | -12.5 [-26.4, +15.6]† | -12.5 [-28.1, +15.6]† |
| 150 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / pooled | bin 3-5 | -1.6 [-31.2, +32.8]† | -1.6 [-29.7, +34.4]† |
| 150 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / pooled | bin 6-9 | +3.1 [-18.8, +28.1]† | +3.1 [-17.0, +29.7]† |
| 151 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Qwen2.5 | bin 3-5 | -10.0 [-26.3, +0.0]† | -10.0 [-25.0, +0.0]† |
| 151 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Qwen2.5 | bin 6-9 | -43.6 [-85.7, +10.0]† | -43.6 [-85.7, +11.1]† |
| 152 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Qwen2.5 | bin 1-2 | -6.2 [-25.0, +18.8]† | -6.2 [-21.9, +18.8]† |
| 152 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Qwen2.5 | bin 6-9 | +12.5 [-37.5, +53.1]† | +12.5 [-28.1, +53.1]† |
| 153 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Llama | bin 3-5 | +33.3 [+0.0, +80.0]† | +33.3 [+0.0, +75.0]† |
| 153 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Llama | bin 6-9 | -5.4 [-60.0, +42.9]† | -5.4 [-61.1, +50.0]† |
| 154 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Llama | bin 3-5 | -15.6 [-40.6, +43.8]† | -15.6 [-40.6, +53.1]† |
| 154 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | CRUXEval only - trivia / Llama | bin 10-16 | +6.2 [-6.2, +12.5]† | +6.2 [-3.1, +12.5]† |
| 155 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | GSM8K only - trivia / pooled | bin 3-5 | -5.0 [-13.1, +0.0]† | -5.0 [-12.5, +0.0]† |
| 155 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | GSM8K only - trivia / pooled | bin 6-9 | -1.2 [-46.1, +37.5]† | -1.2 [-46.6, +39.3]† |
| 156 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | GSM8K only - trivia / pooled | bin 1-2 | -37.5 [-53.1, -0.7]† | -37.5 [-53.1, +1.6]† **CROSSES 0** |
| 157 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | GSM8K only - trivia / Qwen2.5 | bin 3-5 | -10.0 [-26.3, +0.0]† | -10.0 [-25.0, +0.0]† |
| 157 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | GSM8K only - trivia / Qwen2.5 | bin 6-9 | -6.5 [-55.6, +46.7]† | -6.5 [-57.1, +44.4]† |
| 159 | 7d. Within-bin gaps versus TriviaQA (pp), pooled [CI] and pe | GSM8K only - trivia / Llama | bin 6-9 | +4.2 [-71.4, +63.6]† | +4.2 [-72.7, +66.7]† |
| 168 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / code | broken, original [CI] | +84.2 [+76.8, +91.0] | +84.2 [+76.8, +91.2] |
| 168 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / code | broken, low_valid excluded [CI] | +84.2 [+76.8, +91.0] | +84.2 [+76.8, +91.2] |
| 169 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / strings | broken, original [CI] | +89.8 [+81.2, +97.4] | +89.8 [+81.4, +97.2] |
| 169 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / strings | broken, low_valid excluded [CI] | +89.8 [+81.2, +97.4] | +89.8 [+81.4, +97.2] |
| 170 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / lists | broken, original [CI] | +87.3 [+80.0, +94.0] | +87.3 [+79.7, +94.4] |
| 170 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / lists | broken, low_valid excluded [CI] | +87.3 [+80.0, +94.0] | +87.3 [+79.7, +94.4] |
| 171 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / gsm8k | broken, original [CI] | +78.5 [+73.0, +83.6] | +78.5 [+72.7, +83.9] |
| 171 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / gsm8k | broken, low_valid excluded [CI] | +78.5 [+73.0, +83.6] | +78.5 [+72.7, +83.9] |
| 173 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / trivia | broken, original [CI] | +64.2 [+56.2, +72.2] | +64.2 [+56.1, +72.1] |
| 173 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / trivia | broken, low_valid excluded [CI] | +64.7 [+56.8, +72.8] | +64.7 [+56.6, +72.8] |
| 174 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / popqa | broken, original [CI] | +54.1 [+43.3, +64.6] | +54.1 [+43.2, +64.6] |
| 174 | 8. Broken without parsing failures (positive = the wrong con | Qwen2.5 / popqa | broken, low_valid excluded [CI] | +54.1 [+43.3, +64.6] | +54.1 [+43.2, +64.6] |
| 175 | 8. Broken without parsing failures (positive = the wrong con | Llama / code | broken, original [CI] | +80.0 [+57.1, +100.0] | +80.0 [+56.2, +100.0] |
| 176 | 8. Broken without parsing failures (positive = the wrong con | Llama / strings | broken, original [CI] | +61.3 [+41.4, +80.0] | +61.3 [+41.9, +80.0] |
| 176 | 8. Broken without parsing failures (positive = the wrong con | Llama / strings | broken, low_valid excluded [CI] | +61.3 [+41.4, +80.0] | +61.3 [+41.9, +80.0] |
| 177 | 8. Broken without parsing failures (positive = the wrong con | Llama / lists | broken, original [CI] | +73.5 [+61.1, +87.5] | +73.5 [+60.0, +87.9] |
| 177 | 8. Broken without parsing failures (positive = the wrong con | Llama / lists | broken, low_valid excluded [CI] | +73.5 [+61.1, +87.5] | +73.5 [+60.0, +87.9] |
| 178 | 8. Broken without parsing failures (positive = the wrong con | Llama / gsm8k | broken, original [CI] | +79.2 [+69.2, +88.3] | +79.2 [+69.1, +88.0] |
| 178 | 8. Broken without parsing failures (positive = the wrong con | Llama / gsm8k | broken, low_valid excluded [CI] | +79.2 [+69.2, +88.3] | +79.2 [+69.1, +88.0] |
| 179 | 8. Broken without parsing failures (positive = the wrong con | Llama / cruxeval | broken, original [CI] | +64.4 [+52.0, +76.9] | +64.4 [+51.9, +76.5] |
| 179 | 8. Broken without parsing failures (positive = the wrong con | Llama / cruxeval | broken, low_valid excluded [CI] | +63.8 [+51.3, +76.6] | +63.8 [+51.0, +76.0] |
| 180 | 8. Broken without parsing failures (positive = the wrong con | Llama / trivia | broken, original [CI] | +67.8 [+55.7, +79.7] | +67.8 [+55.4, +79.4] |
| 180 | 8. Broken without parsing failures (positive = the wrong con | Llama / trivia | broken, low_valid excluded [CI] | +62.2 [+48.6, +76.4] | +62.2 [+47.1, +76.3] |
| 181 | 8. Broken without parsing failures (positive = the wrong con | Llama / popqa | broken, original [CI] | +46.6 [+36.8, +55.3] | +46.6 [+36.8, +56.1] |
| 181 | 8. Broken without parsing failures (positive = the wrong con | Llama / popqa | broken, low_valid excluded [CI] | +41.6 [+30.0, +51.7] | +41.6 [+30.1, +52.7] |
| 185 | 8. Broken without parsing failures (positive = the wrong con | computing | broken, original [CI] | +75.8 [+71.6, +80.0] | +75.8 [+71.6, +79.8] |
| 185 | 8. Broken without parsing failures (positive = the wrong con | computing | broken, low_valid excluded [CI] | +76.3 [+72.2, +80.4] | +76.3 [+72.1, +80.2] |
| 186 | 8. Broken without parsing failures (positive = the wrong con | trivia | broken, original [CI] | +66.0 [+58.7, +73.3] | +66.0 [+58.6, +73.1] |
| 186 | 8. Broken without parsing failures (positive = the wrong con | trivia | broken, low_valid excluded [CI] | +63.5 [+55.6, +72.1] | +63.5 [+55.1, +71.6] |
| 187 | 8. Broken without parsing failures (positive = the wrong con | popqa | broken, original [CI] | +50.3 [+43.1, +57.3] | +50.3 [+43.0, +57.5] |
| 187 | 8. Broken without parsing failures (positive = the wrong con | popqa | broken, low_valid excluded [CI] | +47.8 [+39.9, +55.1] | +47.8 [+39.8, +55.7] |
| 188 | 8. Broken without parsing failures (positive = the wrong con | CRUXEval only | broken, original [CI] | +61.9 [+51.2, +72.3] | +61.9 [+51.3, +72.3] |
| 188 | 8. Broken without parsing failures (positive = the wrong con | CRUXEval only | broken, low_valid excluded [CI] | +61.6 [+50.8, +72.2] | +61.6 [+50.9, +72.0] |
| 189 | 8. Broken without parsing failures (positive = the wrong con | GSM8K only | broken, original [CI] | +78.8 [+73.1, +84.3] | +78.8 [+73.0, +84.2] |
| 189 | 8. Broken without parsing failures (positive = the wrong con | GSM8K only | broken, low_valid excluded [CI] | +78.8 [+73.1, +84.3] | +78.8 [+73.0, +84.2] |

149 changed cell(s).

## 6. Table 3: Qwen3-8B native thinking vs CoT prompting (amendment 8)

Old: `runs_combined/mechanism/RESULTS_QWEN3_THINK_VS_COT.md` (2,000 draws, seed 1). New: same frozen script, `--boot 10000`, seed 1 (H8, d_t, headroom-adjusted d, gates). Listed = every table cell whose printed text changes.

| old file line | table | row | column | old | new |
|---|---|---|---|---|---|
| 32 | Primary (main graders) | Facts = mean(d_trivia, d_popqa) | value [95% CI], pp | +5.0 [+2.0, +7.9] | +5.0 [+2.0, +8.0] |
| 38 | Primary (main graders) | code | d_t = repaired(think) - repaired(CoT) [95% CI], pp | -8.7 [-12.7, -4.7] | -8.7 [-13.0, -4.7] |
| 40 | Primary (main graders) | trivia | d_t = repaired(think) - repaired(CoT) [95% CI], pp | +10.3 [+5.4, +15.2] | +10.3 [+5.5, +15.3] |
| 41 | Primary (main graders) | popqa | d_t = repaired(think) - repaired(CoT) [95% CI], pp | -0.4 [-4.0, +3.1] | -0.4 [-3.9, +3.1] |
| 49 | Pooled d (same paired bootstrap as H8) | d_facts = mean(d_trivia, d_popqa) | value [95% CI], pp | +5.0 [+2.0, +7.9] | +5.0 [+2.0, +8.0] |
| 56 | Headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)), a | code | adjusted d_t [95% CI], % of headroom | -1000.0 [-2700.0, -250.0] | -1000.0 [-2800.0, -250.0] |
| 57 | Headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)), a | gsm8k | draws with headroom < 5 pp | 25.7% | 26.4% |
| 57 | Headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)), a | gsm8k | adjusted d_t [95% CI], % of headroom | -12.5 [-57.1, +15.6] | -12.5 [-57.1, +16.1] |
| 58 | Headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)), a | trivia | adjusted d_t [95% CI], % of headroom | +13.8 [+7.1, +20.0] | +13.8 [+7.5, +20.2] |
| 59 | Headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)), a | popqa | adjusted d_t [95% CI], % of headroom | -0.5 [-4.7, +3.5] | -0.5 [-4.5, +3.4] |
| 63 | (text) | | | all tasks, unstable included (reference): Facts (trivia, popqa) +6.7 [+3.0, +10.4]; Computing (code, gsm8k) -506.3 [-137 | all tasks, unstable included (reference): Facts (trivia, popqa) +6.7 [+3.0, +10.4]; Computing (code, gsm8k) -506.3 [-140 |
| 71 | Finished-only (items where both arms are not low-valid) | Facts = mean(d_trivia, d_popqa) | value [95% CI], pp | +5.1 [+2.1, +8.0] | +5.1 [+2.1, +8.2] |
| 73 | Finished-only (items where both arms are not low-valid) | H8 = Facts - Computing | value [95% CI], pp | +9.3 [+5.5, +13.1] | +9.3 [+5.6, +13.2] |
| 77 | Finished-only (items where both arms are not low-valid) | code | d_t = repaired(think) - repaired(CoT) [95% CI], pp | -8.7 [-13.1, -4.8] | -8.7 [-13.0, -4.8] |
| 78 | Finished-only (items where both arms are not low-valid) | gsm8k | d_t = repaired(think) - repaired(CoT) [95% CI], pp | +0.2 [-1.5, +1.9] | +0.2 [-1.3, +1.8] |
| 79 | Finished-only (items where both arms are not low-valid) | trivia | d_t = repaired(think) - repaired(CoT) [95% CI], pp | +10.5 [+5.5, +15.3] | +10.5 [+5.8, +15.6] |
| 80 | Finished-only (items where both arms are not low-valid) | popqa | d_t = repaired(think) - repaired(CoT) [95% CI], pp | -0.4 [-3.8, +3.0] | -0.4 [-4.0, +3.2] |
| 86 | v2 grader for trivia and popqa (no judge) | Facts = mean(d_trivia, d_popqa) | value [95% CI], pp | +1.7 [-0.6, +4.2] | +1.7 [-0.7, +4.1] |
| 87 | v2 grader for trivia and popqa (no judge) | Computing = mean(d_code, d_gsm8k) | value [95% CI], pp | -4.7 [-7.0, -2.5] | -4.7 [-7.0, -2.6] |
| 88 | v2 grader for trivia and popqa (no judge) | H8 = Facts - Computing | value [95% CI], pp | +6.4 [+3.2, +9.9] | +6.4 [+3.1, +9.8] |
| 92 | v2 grader for trivia and popqa (no judge) | code | d_t = repaired(think) - repaired(CoT) [95% CI], pp | -8.7 [-12.9, -4.7] | -8.7 [-12.8, -4.7] |
| 94 | v2 grader for trivia and popqa (no judge) | trivia | d_t = repaired(think) - repaired(CoT) [95% CI], pp | +3.8 [+0.0, +7.6] | +3.8 [+0.0, +7.8] |
| 95 | v2 grader for trivia and popqa (no judge) | popqa | d_t = repaired(think) - repaired(CoT) [95% CI], pp | -0.3 [-3.3, +2.6] | -0.3 [-3.3, +2.5] |
| 103 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | code / direct_think | conversion [CI] | 92.2 [+88.8, +95.3] | 92.2 [+88.7, +95.4] |
| 105 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | gsm8k / direct_think | reach [CI] | 95.7 [+93.8, +97.6] | 95.7 [+93.6, +97.6] |
| 106 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | gsm8k / cot_nothink | conversion [CI] | 97.1 [+95.4, +98.6] | 97.1 [+95.3, +98.5] |
| 107 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | trivia / direct_think | reach [CI] | 59.6 [+53.0, +66.3] | 59.6 [+53.1, +66.2] |
| 107 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | trivia / direct_think | conversion [CI] | 61.4 [+53.1, +69.8] | 61.4 [+53.0, +69.7] |
| 108 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | trivia / cot_nothink | reach [CI] | 60.6 [+53.8, +67.1] | 60.6 [+54.0, +67.1] |
| 108 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | trivia / cot_nothink | conversion [CI] | 44.2 [+35.2, +53.0] | 44.2 [+35.6, +52.9] |
| 109 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | popqa / direct_think | reach [CI] | 32.2 [+26.2, +38.1] | 32.2 [+26.4, +38.2] |
| 109 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | popqa / direct_think | conversion [CI] | 34.6 [+24.0, +45.7] | 34.6 [+24.1, +45.5] |
| 110 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | popqa / cot_nothink | reach [CI] | 33.1 [+27.2, +38.7] | 33.1 [+27.1, +39.1] |
| 110 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | popqa / cot_nothink | conversion [CI] | 40.0 [+29.3, +51.0] | 40.0 [+29.6, +51.2] |
| 114 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts / reach | think [CI] | 45.9 [+41.3, +50.3] | 45.9 [+41.6, +50.4] |
| 114 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts / reach | CoT [CI] | 46.8 [+42.2, +51.1] | 46.8 [+42.5, +51.2] |
| 114 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts / reach | think - CoT [CI] | -0.9 [-4.8, +3.1] | -0.9 [-5.0, +3.3] |
| 115 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts / conv | think [CI] | 48.0 [+41.0, +54.7] | 48.0 [+41.4, +54.9] |
| 115 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts / conv | CoT [CI] | 42.1 [+35.1, +49.1] | 42.1 [+35.2, +49.1] |
| 115 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts / conv | think - CoT [CI] | +5.9 [-1.2, +13.3] | +5.9 [-1.1, +13.2] |
| 116 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | computing / reach | think [CI] | 97.9 [+96.9, +98.8] | 97.9 [+96.8, +98.8] |
| 117 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | computing / conv | think [CI] | 95.0 [+93.2, +96.7] | 95.0 [+93.1, +96.7] |
| 117 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | computing / conv | CoT [CI] | 98.3 [+97.4, +99.2] | 98.3 [+97.3, +99.2] |
| 117 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | computing / conv | think - CoT [CI] | -3.4 [-5.3, -1.5] | -3.4 [-5.4, -1.4] |
| 118 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts - computing / reach | think - CoT [CI] | +0.1 [-4.0, +4.1] | +0.1 [-4.1, +4.3] |
| 119 | G. EXPLORATORY: reachability, conversion, bins, lock-in (thi | facts - computing / conv | think - CoT [CI] | +9.3 [+1.8, +16.8] | +9.3 [+1.9, +16.8] |

45 changed cell(s).
