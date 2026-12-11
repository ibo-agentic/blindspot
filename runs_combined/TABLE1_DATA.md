# TABLE 1 DATA: Result 1 (terse -> CoT split-half), one row per cell and grader

Compiled 2026-12-11. Values are **copied as printed** in the cited source lines (not recomputed, not re-rounded). Nothing in a source file was changed.

**Sources and abbreviations**
* **MT** = `runs_combined/phase2/master_table.md` (n sel, break = "consensus broken" column, repair = "repaired" column; item bootstrap 500 draws for TriviaQA / PopQA, program/item-group bootstrap 1000 draws for computing). Frozen Phase 2 output (commit 7272b47).
* **RC** = `runs_combined/phase2/main/regress.clean.txt` (strict section, lines 2-24): the only printed source of the **arm shares** (still-UW and maj-correct, control and CoT) for computing cells and for the **v2** fact rows. Its fact rows use 1000 group-bootstrap draws, so its CIs differ slightly from MT; only its arm shares are used here. Frozen Phase 2 output.
* **GV** = `runs_combined/phase2/graders_v2/graders.txt`: prints still-UW (control, CoT, rounded to whole %) and the break / repair diffs for every grader incl. **v1**; it does **not** print the maj-correct share of each arm. Frozen Phase 2 output.
* **XC** = `runs_combined/phase2/extra_checks.txt` (Qwen3 trivia).
* **GC** = `runs_combined/mechanism/GRADER_CHECKS_EXPLORATORY.md` (**EXPLORATORY**; 2000 draws, seed 1 where marked computed).
* **RM** = `runs_combined/mechanism/RESULTS_MIXED.md` (amendment 5, frozen). **RL** = `runs_combined/mechanism/RESULTS_LCB.md` (amendment 6, frozen).
* "n.p." = not printed in any of the listed sources (would need recomputation, which was not done).
* Break = still-UW(CoT) - still-UW(control), negative = consensus broke. Repair = maj-correct(CoT) - maj-correct(control). The control's maj-correct share is 0.0% in every RC row.
* Pair for Qwen3 = terse `direct_nothink` -> `direct_think` (thinking OFF -> ON), not a CoT prompt.

| model | task | terse style | n selected | grader | still-UW CoT % | still-UW control % | break diff pp [95% CI] | repaired CoT % | repaired control % | repair diff pp [95% CI] | source file:line | frozen/exploratory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | code | direct | 15 | strict | 0.0% | 80.0% | -80pp [-100, -58] | 80.0% | 0.0% | +80pp [+58, +100] | MT:3; RC:5 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | code | default | 27 | strict | 7.4% | 81.5% | -74pp [-90, -59] | 63.0% | 0.0% | +63pp [+45, +79] | MT:4; RC:12 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | code | direct | 95 | strict | 0.0% | 84.2% | -84pp [-91, -77] | 87.4% | 0.0% | +87pp [+79, +94] | MT:5; RC:13 | frozen (Phase 2) |
| Qwen3-8B | code | direct_nothink (-> direct_think) | 230 | strict | 0.4% | 89.1% | -89pp [-93, -85] | 90.4% | 0.0% | +90pp [+87, +94] | MT:6; RC:22 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | strings | direct | 31 | strict | 3.2% | 64.5% | -61pp [-79, -41] | 54.8% | 0.0% | +55pp [+37, +73] | MT:19; RC:6 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | strings | direct | 49 | strict | 0.0% | 89.8% | -90pp [-97, -81] | 65.3% | 0.0% | +65pp [+51, +79] | MT:20; RC:14 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | lists | direct | 34 | strict | 0.0% | 73.5% | -74pp [-88, -62] | 64.7% | 0.0% | +65pp [+48, +79] | MT:13; RC:7 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | lists | direct | 63 | strict | 0.0% | 87.3% | -87pp [-95, -80] | 61.9% | 0.0% | +62pp [+51, +72] | MT:14; RC:15 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | GSM8K | direct | 72 | strict | 1.4% | 80.6% | -79pp [-88, -70] | 91.7% | 0.0% | +92pp [+85, +97] | MT:9; RC:8 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | GSM8K | default | 146 | strict | 5.5% | 82.9% | -77pp [-84, -71] | 87.0% | 0.0% | +87pp [+82, +92] | MT:10; RC:16 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | GSM8K | direct | 214 | strict | 4.7% | 83.2% | -79pp [-84, -73] | 87.9% | 0.0% | +88pp [+83, +92] | MT:11; RC:17 | frozen (Phase 2) |
| Qwen3-8B | GSM8K | direct_nothink (-> direct_think) | 419 | strict | 3.3% | 90.5% | -87pp [-90, -84] | 93.6% | 0.0% | +94pp [+91, +96] | MT:12; RC:23 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | CRUXEval | direct | 59 | strict | 3.4% | 67.8% | -64pp [-77, -52] | 52.5% | 0.0% | +53pp [+40, +64] | MT:7; RC:10 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | CRUXEval | default | 32 | strict | 3.1% | 62.5% | -59pp [-76, -42] | 50.0% | 0.0% | +50pp [+33, +67] | MT:8; RC:20 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | TriviaQA | direct | 59 | v2+judge (main) | 14% | 81% | -68pp [-79, -56] | n.p. | n.p. | +27pp [+16, +39] | MT:21; GV:45 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | TriviaQA | direct | 118 | v2 | 19.5% | 82.2% | -63pp [-72, -53] | 16.9% | 0.0% | +17pp [+11, +24] | MT:22; RC:9 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | TriviaQA | direct | 123 | v1 | 22% | 83% | -61pp [-70,-51] | n.p. | n.p. | +16pp [+10,+23] | GV:29 (also GC:25, -61.0 / +16.3 [+9.9, +23.1], exploratory CI) | frozen (Phase 2 output; v1 is not a paper grader) |
| Qwen2.5-7B-Instruct | TriviaQA | default | 108 | v2+judge (main) | 22% | 84% | -62pp [-72, -51] | n.p. | n.p. | +24pp [+16, +32] | MT:23; GV:103 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | TriviaQA | default | 150 | v2 | 30.0% | 81.3% | -51pp [-60, -42] | 16.7% | 0.0% | +17pp [+11, +23] | MT:24; RC:18 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | TriviaQA | default | 157 | v1 | 31% | 81% | -50pp [-58,-41] | n.p. | n.p. | +17pp [+11,+23] | GV:87 (also GC:35, -49.7 / +16.6 [+10.8, +22.9], exploratory CI) | frozen (Phase 2 output; v1 is not a paper grader) |
| Qwen2.5-7B-Instruct | TriviaQA | direct | 159 | v2+judge (main) | 16% | 81% | -64pp [-72, -56] | n.p. | n.p. | +26pp [+20, +32] | MT:25; GV:128 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | TriviaQA | direct | 233 | v2 | 23.6% | 81.5% | -58pp [-63, -51] | 18.5% | 0.0% | +18pp [+13, +23] | MT:26; RC:19 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | TriviaQA | direct | 238 | v1 | 25% | 82% | -57pp [-62,-50] | n.p. | n.p. | +18pp [+13,+23] | GV:112 (also GC:38, -56.7 / +18.1 [+13.3, +23.2], exploratory CI) | frozen (Phase 2 output; v1 is not a paper grader) |
| Qwen3-8B | TriviaQA | direct_nothink (-> direct_think) | 213 | v2+judge (main) | n.p. | n.p. | -70pp [-77, -63] | n.p. | n.p. | +36pp [+30, +43] | MT:27; XC:3 | frozen (Phase 2) |
| Qwen3-8B | TriviaQA | direct_nothink (-> direct_think) | 342 | v2 | 21.3% | 84.5% | -63pp [-68, -58] | 26.9% | 0.0% | +27pp [+22, +32] | MT:28; RC:24; XC:2 | frozen (Phase 2) |
| Qwen3-8B | TriviaQA | direct_nothink (-> direct_think) | 343 | v1 | n.p. | n.p. | -63.0 [-68.3, -57.4] | n.p. | n.p. | +26.8 [+22.3, +31.9] | GC:50 | **exploratory** (computed in GC) |
| Llama-3.1-8B-Instruct | PopQA | direct | 118 | v2+judge (main) | 28% | 75% | -47pp [-56, -36] | n.p. | n.p. | +5pp [+2, +10] | MT:15; GV:74 | frozen (Phase 2) |
| Llama-3.1-8B-Instruct | PopQA | direct | 151 | v2 | 28.5% | 74.8% | -46pp [-55, -37] | 4.6% | 0.0% | +5pp [+1, +8] | MT:16; RC:11 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | PopQA | default | 98 | v2+judge (main) | 28% | 82% | -54pp [-65, -42] | n.p. | n.p. | +9pp [+3, +15] | MT:17; GV:157 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | PopQA | default | 125 | v2 | 30.4% | 84.0% | -54pp [-63, -43] | 6.4% | 0.0% | +6pp [+2, +11] | MT:18; RC:21 | frozen (Phase 2) |
| Qwen2.5-7B-Instruct | 2Wiki (mixed) | direct | 670 | v2+judge (main) | n.p. | n.p. | -69.0 (no CI) | n.p. | n.p. | +12.8 [+10.4, +15.3] | RM:36 (repaired +12.8, no CI, no n); GC:64 (n, break, CI) | frozen value (A5, RM:36); n / break / CI **exploratory** (GC) |
| Qwen2.5-7B-Instruct | 2Wiki (mixed) | direct | 821 | v2 | n.p. | n.p. | -66.3 (no CI) | n.p. | n.p. | +5.2 [+3.8, +6.8] | GC:65 | **exploratory** (A5 reports v2 only as pooled G_T / G_C, RM:44) |
| Llama-3.1-8B-Instruct | 2Wiki (mixed) | direct | 166 | v2+judge (main) | n.p. | n.p. | -51.8 (no CI) | n.p. | n.p. | +17.5 [+11.9, +23.1] | RM:37 (repaired +17.5, no CI, no n); GC:66 | frozen value (A5, RM:37); n / break / CI **exploratory** (GC) |
| Llama-3.1-8B-Instruct | 2Wiki (mixed) | direct | 207 | v2 | n.p. | n.p. | -50.2 (no CI) | n.p. | n.p. | +12.6 [+8.1, +17.2] | GC:67 | **exploratory** |
| Qwen2.5-7B-Instruct | LiveCodeBench execution | direct | 88 | strict | n.p. | n.p. | n.p. | n.p. | n.p. | +51.1 (no CI for this value; H3 gap CI below) | RL:13 | frozen (A6) |

**Notes on the table**
* **CI conventions differ by source.** MT prints break / repair rounded to whole pp; GV prints whole pp with CIs without spaces; GC prints one decimal. They are copied as printed, not harmonised. The one-decimal Result 1 values with MT's CIs are also in `runs_combined/mechanism/JUDGE_SELECTION_ONLY_EXPLORATORY.md` (exploratory recomputation; TriviaQA / PopQA / 2Wiki, frozen columns reproduce MT).
* **Mixed sources within a row.** For the v2 fact rows the diffs and CIs are MT (500 item draws) and the arm shares are RC (same selection and fates; RC's own CIs differ). For v2+judge and v1 rows the still-UW shares come from GV (whole %).
* **Not printed anywhere listed:** maj-correct share of the CoT arm under v2+judge / v1; any arm share for 2Wiki and LCB; LCB break; per-model 2Wiki break CI; Qwen3 v2+judge arm shares. They are derivable from the stored runs but were not recomputed (instruction: copy only).
* **LCB is single-model** (Qwen2.5 only, amendment 6); no Llama LCB cell exists.
* **v1** exists for TriviaQA only (PopQA and 2Wiki have no v1 alias set, GC:4).
* **Finished-only repaired** (MT column "repaired, finished cot only") is not in this table; MT:15-18, 21-26.

## (1) Prompt test: recall and Step-Back vs CoT (knowledge cells)

Source: `runs_combined/phase2/prompt_results.md:7-38`, copied verbatim. Decision rule: `runs_combined/phase2/prompt_test.md` ("written 2026-11-28, BEFORE the run", prompt_test.md:3); decision at prompt_results.md:3: **CLAIM STANDS: 'better prompts do not close the gap'** (cells meeting the rule: none, :5). Status: **pre-registered Phase 2 test (frozen; not one of the numbered amendments)**. "accuracy on 200 controls" = vote accuracy terse -> prompt on the 200 control items; "vs cot" = repaired(prompt) - repaired(cot).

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

## (2) Definitions quoted from the amendments

**2Wiki H1** (`runs_combined/mechanism/DECISION_RULES_AMENDMENT_5.md:21-23`, frozen 2026-12-05):

> ### H1 (primary): within-task, format held fixed
>
> Among the selected unanimous-wrong (UW) mixed items, **repaired is higher when BOTH single-hop facts are "known" than when at least one is "not known"**. The task, the prompts and the cot instruction are the same for both groups, so the comparison does not depend on the answer format.

Operational definitions (`DECISION_RULES_AMENDMENT_5.md:53-58`):

> * **Selected items:** unanimous-wrong on terse samples 1-8 under the main grader. **The single-hop questions are asked only for unanimous-wrong items** (no controls, no other items): in practice for the v2-strict unanimous-wrong set, which is a superset of the v2+judge selection because the judge runs afterwards; the analysis keeps the items selected under the main grader.
> * **Single-hop questions (task `mixedhop`):** built from the item's two fact triples with fixed templates (16 hop-1 and 20 hop-2 relations, `exp1.MIXED_HOP1_TEMPLATES` / `MIXED_HOP2_TEMPLATES`). Hop 1 asks the first fact; **hop 2 asks the second fact about the gold bridge entity**, so each fact is tested alone. Terse `direct`, K = 16, same sampling settings.
> * **Known:** the hop's gold is the **strict-plurality answer of its 16 terse samples** under the paper's fate rule (`exp1._fate`, minimum 12 valid samples: fate `maj_correct`; a hop with fewer than 12 valid samples is not known). **Both known** = both hops known. **Not both known** = at least one hop not known.
> * **Untagged (excluded and counted):** items whose first-fact subject is not the entity named in the question (`template_ok` false: 939 of the 6,778 items) and items without both single-hop runs.
> * **Repaired (as the master table):** among the items of a group, the share whose cot fate (samples 9-16) is majority-correct minus the share whose terse control fate (samples 9-16) is, per model.
> * **Difference D** = repaired(both known) − repaired(not both known), per model; **pooled D** = the mean of the two models' D. **CI:** item bootstrap per model with the selection re-applied in every draw (single-hop-tagged items resampled, the main-grader selection mask applied), 2,000 draws, seed 0, percentile.

**2Wiki H2** (`DECISION_RULES_AMENDMENT_5.md:25-27`):

> ### H2 (secondary): the ordering trivia < mixed < computing
>
> Each model's repaired(mixed) lies between **its own** stored repaired(trivia) and its own stored repaired(computing mean).

**G_T and G_C** (`DECISION_RULES_AMENDMENT_5.md:70-71`):

> * **Reference values (stored runs, not re-run):** per model, its **own** stored trivia (**v2+judge**, terse **`direct` cell**; the v2-graded value is used only in the case named in the judge gate above) and its **own** computing mean (gsm8k `direct` and CRUXEval, strict; CRUXEval `direct` for Llama and `default` for Qwen, the only Qwen terse CRUXEval run). For orientation, the v2+judge values of `master_table.md`: trivia +26 (Qwen) / +27 (Llama), computing +69 / +72.5 pp.
> * **Gaps:** G_T = repaired(mixed) − repaired(trivia); G_C = repaired(computing) − repaired(mixed); **pooled** = the mean over the two models of the per-model gaps. **CI:** unpaired item bootstrap per task and model as the ordering test of `paper_analysis.py` (items resampled independently in each task), 2,000 draws, seed 0, percentile.

Outcomes (`DECISION_RULES_AMENDMENT_5.md:73-78`):

> 
> | outcome | condition |
> |---|---|
> | **FAILS** | pooled G_T ≤ 0 (mixed behaves like knowledge) or pooled G_C ≤ 0 (mixed behaves like computing) |
> | **SUPPORTS** | both pooled gaps > 0, **both CI lower bounds > 0**, and trivia < mixed < computing in each model |
> | **PARTIAL** | both pooled gaps > 0 but a CI lower bound ≤ 0, or one model breaks the order |

Results (RM:25, 32): H1 pooled D **+27.0 pp [+13.8, +40.7] SUPPORTS**; G_T **-11.6 pp [-18.9, -4.2]**, G_C **+55.4 pp [+49.1, +62.0]**, H2 **FAILS-low** (RM:23).

**LCB H3** (`runs_combined/mechanism/DECISION_RULES_AMENDMENT_6.md:26-28`, frozen 2026-12-05):

> ### H3 (secondary, single-model): LiveCodeBench code execution repairs above trivia
> 
> **H3: for Qwen2.5-7B-Instruct, the repaired of LiveCodeBench code execution is above its own stored trivia repaired.** The ladder of the master table puts computing far above trivia; H3 asks whether a second code-execution task, not written by us and not CRUXEval, also sits above trivia. It is a cross-task comparison on one model (see Limits).

Definitions and outcomes (`DECISION_RULES_AMENDMENT_6.md:45-58`):

> ## H3: definitions and outcomes
> 
> * **Trivia reference (stored, not re-run):** Qwen2.5-7B-Instruct's own stored trivia repaired under **v2+judge**, terse **`direct` cell** (the `v2+judge (main)` row of `master_table.md`; +26 pp).
> * **Gap:** G = repaired(LiveCodeBench, Qwen) − repaired(trivia v2+judge, Qwen `direct`).
> * **CI:** unpaired bootstrap as the ordering test of `paper_analysis.py`: LiveCodeBench problems and trivia items are resampled independently in each draw, the selection re-applied in every draw, 2,000 draws, seed 0, percentile.
> * **"Clearly positive" means: the 95% CI lower bound is > 0.**
> * **Outcomes** (after the gates; the numbers are always reported). **H3 can never be SUPPORTS:**
> 
> | outcome | condition |
> |---|---|
> | **UNDERPOWERED** | fewer than 30 selected items. Replaces the other outcomes |
> | **FAILS** | gap ≤ 0 |
> | **PARTIAL (single-model)** | gap CI lower bound > 0 |
> | **INCONCLUSIVE** | gap > 0 but the CI crosses 0 (lower bound ≤ 0) |

Result (RL:3, 12-13): gap **+24.7 pp [+10.9, +38.3]**; LCB +51.1 pp (88 selected), trivia +26.4 pp (159); **PARTIAL (single-model)**.

## (3) Ordering test: `runs_combined/phase2/paper_numbers.txt:4-11` (verbatim)

```
2. ORDERING TEST: repaired(computing) > repaired(trivia) > repaired(PopQA), per model family
   computing = macro-average over code, strings, lists, gsm8k, CRUXEval (execution + gsm8k + CRUXEval); items resampled by group inside each task; gaps in pp, 95% bootstrap CIs.
   [v2      ] Qwen2.5 trivia-direct  computing +70.5pp [+65.3,+75.9] | trivia +18.5 [+13.8,+23.8] | PopQA  +6.4 [+2.3,+11.0] | gap computing-trivia +52.0 [+44.6,+59.1] (P>0 1.000) | gap trivia-PopQA +12.1 [+5.5,+18.6] (P>0 0.999) | min computing task +50pp (cruxeval)
   [v2      ] Qwen2.5 trivia-default computing +70.5pp [+65.1,+75.8] | trivia +16.7 [+11.0,+23.0] | PopQA  +6.4 [+2.5,+11.0] | gap computing-trivia +53.8 [+45.6,+61.8] (P>0 1.000) | gap trivia-PopQA +10.3 [+3.2,+17.2] (P>0 0.996) | min computing task +50pp (cruxeval)
   [v2      ] Llama                  computing +68.8pp [+61.3,+75.7] | trivia +16.9 [+10.7,+24.2] | PopQA  +4.6 [+1.5,+8.3] | gap computing-trivia +51.8 [+41.5,+61.4] (P>0 1.000) | gap trivia-PopQA +12.3 [+5.1,+20.0] (P>0 1.000) | min computing task +53pp (cruxeval)
   [v2+judge] Qwen2.5 trivia-direct  computing +70.5pp [+65.3,+75.4] | trivia +26.4 [+19.9,+33.5] | PopQA  +9.2 [+3.8,+15.2] | gap computing-trivia +44.1 [+35.0,+52.3] (P>0 1.000) | gap trivia-PopQA +17.2 [+8.7,+26.1] (P>0 1.000) | min computing task +50pp (cruxeval)
   [v2+judge] Qwen2.5 trivia-default computing +70.5pp [+65.0,+75.6] | trivia +24.1 [+16.3,+32.7] | PopQA  +9.2 [+4.0,+15.3] | gap computing-trivia +46.4 [+36.5,+55.9] (P>0 1.000) | gap trivia-PopQA +14.9 [+4.9,+24.8] (P>0 0.999) | min computing task +50pp (cruxeval)
   [v2+judge] Llama                  computing +68.8pp [+61.5,+75.7] | trivia +27.1 [+16.1,+39.1] | PopQA  +5.1 [+1.7,+9.5] | gap computing-trivia +41.6 [+27.6,+55.0] (P>0 1.000) | gap trivia-PopQA +22.0 [+10.5,+34.1] (P>0 1.000) | min computing task +53pp (cruxeval)
```

**Status: frozen output, but NOT pre-registered by any amendment (post-hoc Phase 2 analysis).**
* The file is unchanged since commit 7272b47 (2026-11-29). It was produced in Phase 2 together with the master table; `PHASE2_REPORT.md:3` states the box taxonomy was revised after the Phase 2 results, and no decision-rule file fixed this test before it was run.
* `DECISION_RULES.md:68-69, 92-104` (2026-11-29) pre-registers the **same ordering** (computing > trivia > PopQA, both gap CIs > 0) only for the **third model family** replication (computing = gsm8k + CRUXEval only, 2000 draws), not for these six rows.
* Amendments 5 (`:71`), 6 (`:49`) and 7 (`:11, 26-27`) reuse its definition / bootstrap ("as the ordering test of `paper_analysis.py`"), which does not make the Phase 2 rows themselves pre-registered.
* **CONTRADICTION:** `runs_combined/FACTS_FOR_HANDOFF_v3.md:680` labels the ordering test "[frozen, Phase 2]"; that is right for the file but should not be read as pre-registered. The claim "uses no cutoff" (robustness.md:7) refers to the +40 / +20 box cutoffs only; the repair rates still rest on unanimous selection on 8 samples and the >= 6-of-8 fate rule.
