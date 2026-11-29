# Phase 2 report (S1 + S2 + S3 + final judge job)

**Taxonomy revised after Phase 2 results.** The box definitions below were changed after seeing the Phase 2 data (repair instead of consensus-breaking as the fixability criterion; "UNKNOWN" = decodable but not repairable). They are therefore not pre-registered; treat the boxes as a description of these data.

Status: all probe fits and all v2+judge refits are finished. Nothing was committed.
Reproduce (all in `runs_combined/phase2/`): `build_master.py` (master table), `refit_judge.py` (Type A refit under v2+judge), `extra_checks.py` (Qwen3 trivia under the judge, temperature, non-completion), `temperature.py`, `exp1.py graders|compare|regress|killer|probemetrics|ksens|power|concentration` into `main/`, `graders_v2/`, `judge/`.
Correction to an earlier draft: the first `graders` run had accidentally paired the Qwen trivia terse runs with the 400-item T=1.0 cot runs of phase 2e; all trivia / PopQA numbers here use the matching 2000-item T=0.7 cot runs.

## 1. Definitions

* **Decodable (YES)** = the headline probe (`real_post_linear_unanonly`, nested layer selection, grouped CV, headline = repeat 0 with group-bootstrap CI) beats the placebo probe AND the output baseline (length + log-prob), paired group-bootstrap CI of the AUROC difference > 0. NO = it does not. The text TF-IDF baseline is a separate column; "text explains signal" = the probe does not beat text.
* **Repairable (yes)** = split-half effect on "majority becomes CORRECT" >= +40 pp with CI lower bound > +20 pp. **Not repairable (no)** = effect <= +20 pp. In between = intermediate (box left unclassified). Split-half: unanimous-wrong (UW) items are selected on terse samples 1-8; control = terse 9-16; cot / thinking = samples 9-16; effect = cot - control. *Consensus broken* = drop of "still unanimous-wrong"; *repaired* = gain of "majority correct". Both are in the table.
* **Boxes.** SLIP = decodable + repairable. UNCOMPUTED = not decodable + repairable. UNKNOWN = decodable + not repairable. Not decodable + not repairable = "not observed" (no cell fell here). Intermediate repair = "unclassified" with a note.
* **Grader.** Execution tasks: strict. Trivia / PopQA: **v2+judge (main; Llama-3.1-8B judge, kappa 0.82)**; v2 is the sensitivity row. For the main rows the probes were **refit under the v2+judge labels with the method of `analyze` (5 repeats)** on a relabelled copy of each run (steps that become analysis steps only under the judge have no stored hidden state and are dropped: 4-29 per run); the same Type A / AUROC is used everywhere for those rows. The v2 rows use the analysis of the original runs. Qwen3 thinking trivia runs are re-graded with v2+judge too (labels only; no hidden states exist for them).
* "SLIP" here means the box above, not a hand-labelled error type (the manual `error_taxonomy.csv` has not been coded).

## 2. Master table (every model x task)

| model | task | grader | n UW | Type A [95% CI] | AUROC [95% CI] | ΔAUROC vs placebo [CI] | ΔAUROC vs output [CI] | ΔAUROC vs text [CI] | decodable | n sel | consensus broken [CI] | repaired [CI] | repaired, finished cot only [CI] | repairable | box | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | code (direct) | strict | 54 | 0.44 [0.27, 0.60] | 0.77 [0.70, 0.84] | +0.27 [+0.18, +0.37] | -0.01 [-0.08, +0.06] | +0.24 [+0.14, +0.35] | NO | 15 | -80pp [-100, -58] | +80pp [+58, +100] | - | yes | **UNCOMPUTED** |  |
| Qwen2.5-7B-Instruct | code (default) | strict | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 27 | -74pp [-90, -59] | +63pp [+45, +79] | - | yes | **unclassified** | decodability not measured |
| Qwen2.5-7B-Instruct | code (direct) | strict | 356 | 0.60 [0.52, 0.71] | 0.89 [0.87, 0.91] | +0.08 [+0.05, +0.11] | +0.04 [+0.02, +0.07] | +0.13 [+0.09, +0.16] | YES | 95 | -84pp [-91, -77] | +87pp [+79, +94] | - | yes | **SLIP** |  |
| Qwen3-8B | code (direct_nothink) | strict | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 230 | -89pp [-93, -85] | +90pp [+87, +94] | - | yes | **unclassified** | decodability not measured |
| Llama-3.1-8B-Instruct | cruxeval (direct) | strict | 40 | 0.28 [0.02, 0.53] | 0.70 [0.60, 0.80] | +0.05 [-0.06, +0.16] | +0.13 [+0.00, +0.26] | +0.02 [-0.10, +0.15] | NO (text explains signal) | 59 | -64pp [-77, -52] | +53pp [+40, +64] | - | yes | **UNCOMPUTED** |  |
| Qwen2.5-7B-Instruct | cruxeval (default) | strict | 21 | 0.37 [0.13, 0.63] | 0.78 [0.67, 0.88] | +0.20 [+0.04, +0.34] | +0.42 [+0.25, +0.60] | +0.19 [+0.03, +0.37] | YES | 32 | -59pp [-76, -42] | +50pp [+33, +67] | - | yes | **SLIP** | underpowered: 21 UW items |
| Llama-3.1-8B-Instruct | gsm8k (direct) | strict | 58 | 0.04 [0.00, 0.22] | 0.63 [0.52, 0.73] | +0.20 [+0.06, +0.33] | -0.14 [-0.26, -0.03] | +0.02 [-0.12, +0.14] | NO (text explains signal) | 72 | -79pp [-88, -70] | +92pp [+85, +97] | - | yes | **UNCOMPUTED** |  |
| Qwen2.5-7B-Instruct | gsm8k (default) | strict | 141 | 0.09 [0.00, 0.26] | 0.63 [0.56, 0.70] | +0.10 [+0.02, +0.19] | +0.07 [-0.02, +0.17] | +0.10 [-0.00, +0.20] | NO (text explains signal) | 146 | -77pp [-84, -71] | +87pp [+82, +92] | - | yes | **UNCOMPUTED** |  |
| Qwen2.5-7B-Instruct | gsm8k (direct) | strict | 180 | 0.19 [0.04, 0.28] | 0.65 [0.60, 0.70] | +0.14 [+0.06, +0.22] | -0.05 [-0.11, +0.02] | +0.16 [+0.08, +0.24] | NO | 214 | -79pp [-84, -73] | +88pp [+83, +92] | - | yes | **UNCOMPUTED** |  |
| Qwen3-8B | gsm8k (direct_nothink) | strict | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 419 | -87pp [-90, -84] | +94pp [+91, +96] | - | yes | **unclassified** | decodability not measured |
| Llama-3.1-8B-Instruct | lists (direct) | strict | 116 | 0.75 [0.65, 0.84] | 0.93 [0.91, 0.95] | +0.13 [+0.09, +0.17] | +0.35 [+0.29, +0.41] | +0.04 [+0.02, +0.07] | YES | 34 | -74pp [-88, -62] | +65pp [+48, +79] | - | yes | **SLIP** |  |
| Qwen2.5-7B-Instruct | lists (direct) | strict | 286 | 0.74 [0.67, 0.81] | 0.91 [0.90, 0.93] | +0.13 [+0.10, +0.16] | +0.17 [+0.14, +0.20] | +0.04 [+0.02, +0.06] | YES | 63 | -87pp [-95, -80] | +62pp [+51, +72] | - | yes | **SLIP** |  |
| Llama-3.1-8B-Instruct | popqa (direct) | v2+judge (main) | 99 | 0.29 [0.17, 0.41] | 0.77 [0.72, 0.82] | +0.25 [+0.18, +0.32] | +0.23 [+0.15, +0.30] | +0.00 [-0.05, +0.05] | YES (text explains signal) | 118 | -47pp [-56, -36] | +5pp [+2, +10] | +7pp [+2, +12] | no | **UNKNOWN** |  |
| Llama-3.1-8B-Instruct | popqa (direct) | v2 (sensitivity) | 124 | 0.24 [0.13, 0.34] | 0.70 [0.65, 0.76] | +0.14 [+0.06, +0.22] | +0.07 [+0.00, +0.14] | +0.01 [-0.04, +0.07] | YES (text explains signal) | 151 | -46pp [-55, -37] | +5pp [+1, +8] | +6pp [+2, +10] | no | **UNKNOWN** |  |
| Qwen2.5-7B-Instruct | popqa (default) | v2+judge (main) | 109 | 0.32 [0.16, 0.48] | 0.76 [0.71, 0.81] | +0.19 [+0.12, +0.25] | +0.35 [+0.27, +0.43] | -0.03 [-0.08, +0.02] | YES (text explains signal) | 98 | -54pp [-65, -42] | +9pp [+3, +15] | +9pp [+4, +16] | no | **UNKNOWN** |  |
| Qwen2.5-7B-Instruct | popqa (default) | v2 (sensitivity) | 141 | 0.28 [0.13, 0.49] | 0.74 [0.69, 0.80] | +0.08 [+0.01, +0.15] | +0.14 [+0.07, +0.22] | -0.03 [-0.07, +0.02] | YES (text explains signal) | 125 | -54pp [-63, -43] | +6pp [+2, +11] | +6pp [+2, +11] | no | **UNKNOWN** |  |
| Llama-3.1-8B-Instruct | strings (direct) | strict | 114 | 0.72 [0.60, 0.81] | 0.90 [0.87, 0.93] | +0.17 [+0.12, +0.22] | +0.17 [+0.11, +0.23] | +0.10 [+0.05, +0.14] | YES | 31 | -61pp [-79, -41] | +55pp [+37, +73] | - | yes | **SLIP** |  |
| Qwen2.5-7B-Instruct | strings (direct) | strict | 251 | 0.69 [0.56, 0.77] | 0.90 [0.88, 0.92] | +0.09 [+0.06, +0.12] | +0.21 [+0.17, +0.25] | +0.14 [+0.10, +0.17] | YES | 49 | -90pp [-97, -81] | +65pp [+51, +79] | - | yes | **SLIP** |  |
| Llama-3.1-8B-Instruct | trivia (direct) | v2+judge (main) | 52 | 0.27 [0.12, 0.42] | 0.68 [0.60, 0.76] | +0.10 [-0.01, +0.21] | +0.18 [+0.09, +0.28] | +0.09 [-0.02, +0.21] | NO (text explains signal) | 59 | -68pp [-79, -56] | +27pp [+16, +39] | +36pp [+21, +51] | intermediate | **unclassified** | repair intermediate (+27pp, CI lower +16); not decodable |
| Llama-3.1-8B-Instruct | trivia (direct) | v2 (sensitivity) | 104 | 0.16 [0.05, 0.26] | 0.66 [0.60, 0.72] | +0.17 [+0.09, +0.24] | +0.13 [+0.04, +0.22] | +0.07 [-0.00, +0.14] | YES (text explains signal) | 118 | -63pp [-72, -53] | +17pp [+11, +24] | +20pp [+13, +29] | no | **UNKNOWN** |  |
| Qwen2.5-7B-Instruct | trivia (default) | v2+judge (main) | 117 | 0.32 [0.22, 0.43] | 0.77 [0.73, 0.82] | +0.27 [+0.19, +0.35] | +0.24 [+0.17, +0.30] | +0.24 [+0.17, +0.30] | YES | 108 | -62pp [-72, -51] | +24pp [+16, +32] | +24pp [+16, +33] | intermediate | **unclassified** | repair intermediate (+24pp, CI lower +16); decodable |
| Qwen2.5-7B-Instruct | trivia (default) | v2 (sensitivity) | 161 | 0.23 [0.13, 0.32] | 0.67 [0.62, 0.72] | +0.14 [+0.07, +0.20] | +0.09 [+0.02, +0.16] | +0.14 [+0.09, +0.20] | YES | 150 | -51pp [-60, -42] | +17pp [+11, +23] | +17pp [+11, +23] | no | **UNKNOWN** |  |
| Qwen2.5-7B-Instruct | trivia (direct) | v2+judge (main) | 128 | 0.48 [0.37, 0.59] | 0.84 [0.80, 0.87] | +0.37 [+0.31, +0.44] | +0.39 [+0.33, +0.45] | +0.27 [+0.21, +0.33] | YES | 159 | -64pp [-72, -56] | +26pp [+20, +32] | +27pp [+20, +34] | intermediate | **unclassified** | repair intermediate (+26pp, CI lower +20); decodable |
| Qwen2.5-7B-Instruct | trivia (direct) | v2 (sensitivity) | 190 | 0.37 [0.28, 0.47] | 0.79 [0.76, 0.83] | +0.30 [+0.24, +0.36] | +0.18 [+0.12, +0.23] | +0.23 [+0.18, +0.28] | YES | 233 | -58pp [-63, -51] | +18pp [+13, +23] | +19pp [+14, +24] | no | **UNKNOWN** |  |
| Qwen3-8B | trivia (direct_nothink) | v2+judge (main) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 213 | -70pp [-77, -63] | +36pp [+30, +43] | - | intermediate | **unclassified** | decodability not measured |
| Qwen3-8B | trivia (direct_nothink) | v2 (sensitivity) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 342 | -63pp [-68, -58] | +27pp [+22, +32] | - | intermediate | **unclassified** | decodability not measured |


How to read: `n UW` = unanimous-wrong items used by the probe; `n sel` = items selected on terse samples 1-8 for the split-half; the last numeric column ("repaired, finished cot only") is the non-completion sensitivity (selected items whose cot run finished, control on the same items). Underpowered cells (< 30 UW) are flagged in the note. Qwen2.5 code (default) and the Qwen3 rows have no hidden states.

**Box summary.** SLIP: lists and strings (both models), Qwen code, Qwen CRUXEval (21 UW only). UNCOMPUTED: gsm8k (all three cells), Llama code, Llama CRUXEval. UNKNOWN: PopQA (both models, main and sensitivity rows) and trivia under v2. Unclassified (intermediate repair, +24 to +36 pp): trivia under v2+judge (Qwen default, Qwen direct, Llama [also not decodable]) and Qwen3 trivia (+36). Not observed: not decodable + not repairable.

**The gap between "consensus broken" and "repaired" is itself a finding.** Cot / thinking breaks the wrong consensus almost everywhere (still-UW drop -46 to -94 pp, on every task including trivia and PopQA) but repairs only where the model can compute the answer: execution and gsm8k +50 to +94 pp, trivia +24 to +36 pp under the judge (+17 to +27 under v2), PopQA +5 to +9 pp. On knowledge tasks cot mostly turns a unanimous wrong answer into a scattered wrong answer (cot fates: 46-63% mixed-wrong).

## 3. Answers to the seven questions

**Q1. Qwen3-8B thinking OFF vs ON, full size** (UW share of items; split-half paired; pilot = 150 items):

| task (grader) | OFF [95% CI] | ON [95% CI] | pilot OFF / ON | consensus broken | repaired |
|---|---|---|---|---|---|
| code (800, strict) | 25.8% [22.4, 29.5] | 0.0% [0.0, 0.5] | 34.0% / 0.0% | -89 pp [-93, -85] | +90 pp [+87, +94] |
| gsm8k (1319, strict) | 28.8% [26.0, 31.9] | 1.9% [1.2, 2.8] | 30.7% / 3.3% | -87 pp [-90, -84] | +94 pp [+91, +96] |
| trivia (2000, **v2+judge**, main) | 8.8% (175) | 1.3% (25) | - | -70 pp [-77, -63] | +36 pp [+30, +43] |
| trivia (2000, v2, sensitivity) | 14.4% [12.8, 16.2] | 3.9% [3.0, 4.8] | 11.3% / 3.3% | -63 pp [-68, -58] | +27 pp [+22, +32] |

The pilot's direction and size reproduce at full size. Thinking removes essentially all execution UW errors; on trivia it removes 85% of UW items under the judge but repairs only +36 pp of the selected ones (closest of all knowledge cells to the +40 line, still "intermediate"). Trivia accuracy: OFF 0.639 -> ON 0.729 (v2+judge; v2: 0.519 -> 0.615). No hidden states exist for Qwen3, so no box beyond "unclassified: decodability not measured".

**Q2. CRUXEval.** Qwen2.5 (800 items): only 21 UW items; Type A 0.37 [0.13, 0.63], AUROC 0.78; beats placebo (+0.20) and output (+0.42 [+0.25, +0.60]) -> decodable; repaired +50 pp [+33, +67] -> SLIP, **underpowered (21 UW)**. Llama (800 items, 40 UW): Type A 0.28 [0.02, 0.53], AUROC 0.70; does not beat placebo (+0.05 [-0.06, +0.16]) or text; beats output only at the margin (+0.13 [+0.00, +0.26]) -> not decodable; repaired +53 pp [+40, +64] -> UNCOMPUTED. CRUXEval is repairable for both models (like the toy tasks, unlike PopQA) but decodable only for Qwen, and then on 21 items. Type A sits between the toy tasks (0.44-0.75) and gsm8k (0.04-0.19), with very wide CIs.

**Q3. PopQA by popularity bin** (v2, strict; Qwen2.5 default / Llama direct): accuracy rises with popularity (0.14 -> 0.39 Qwen, 0.14 -> 0.57 Llama); UW share is highest in the rarest bin for Qwen (11.2%) and in the middle for Llama (8.2%, bin 2). Repair is small in every bin (Qwen +2 to +17 pp, Llama 0 to +10 pp; CIs include 0 in most bins; 10-42 selected items per bin). Strict vs lenient parsing changes no conclusion (`popqa_bins.txt`). Under v2+judge the famous-bin repair of Qwen rises to +25 pp (8 items, CI [0, 60]) and Llama bin 3 to +17 pp [+4, +33]; nowhere near +40. Per-bin decodability was **not** computed (9-45 UW items per bin are too few for a probe per bin). Whole-task decodability under the main grader: Qwen PopQA Type A 0.32 [0.16, 0.48] (beats output +0.35 [+0.27, +0.43], text does not add: -0.03), Llama PopQA Type A 0.29 [0.17, 0.41] (beats output +0.23 [+0.15, +0.30], text +0.00) -> both **UNKNOWN** (decodable, not repairable), but the signal is no better than a TF-IDF text baseline.

**Q4. Temperature (phase 2e, Qwen2.5-7B, T=1.0 vs T=0.7, same item ids, terse direct -> cot split-half; trivia under v2+judge, main):**

| task (ids) | T | n sel | consensus broken [95% CI] | repaired [95% CI] |
|---|---|---|---|---|
| code (83) | 1.0 / 0.7 | 11 / 15 | -91 [-100, -71] / -87 [-100, -67] | +91 [+69, +100] / +87 [+68, +100] |
| gsm8k (400) | 1.0 / 0.7 | 44 / 65 | -70 [-85, -56] / -78 [-89, -68] | +91 [+82, +98] / +91 [+83, +97] |
| trivia v2+judge (400) | 1.0 / 0.7 | 19 / 37 | -53 [-79, -24] / -76 [-89, -61] | +11 [0, +27] / +35 [+19, +51] |
| trivia v2 (400) | 1.0 / 0.7 | 24 / 46 | -54 [-76, -30] / -61 [-76, -45] | +8 [0, +22] / +22 [+10, +34] |

Descriptive (`temperature.txt`): the UW share falls from 15.8% to 9.0% (code), 14.3% to 8.5% (gsm8k), 9.8% to 4.5% (trivia) at T=1.0 (differences -5 to -7 pp, CIs exclude 0), accuracy is unchanged, and every UW item at T=1.0 is also UW at T=0.7. **Does the taxonomy still hold?** For execution and gsm8k yes: repair is +87 to +91 pp at both temperatures, so they stay "repairable" (SLIP / UNCOMPUTED depends only on decodability, which was not measured at T=1.0 because no hidden states exist for phase 2e). For trivia the repair estimate drops at T=1.0 (+11 vs +35 pp on the same items; the T=1.0 CI [0, +27] is compatible with "not repairable", the T=0.7 one [+19, +51] with "intermediate"); the T=1.0 cells have only 19-24 selected items, so the difference is suggestive, not established. Direction of the taxonomy (execution repairable, knowledge not) holds at both temperatures. Manual error taxonomy not done.

**Q5. Phase 2a in three lines.** (1) At 1,319-2,000 items per task, Qwen2.5 UW share is 17.8% code, 12.6% strings, 14.3% lists, 13.6% gsm8k (direct), 9.5% trivia (v2; 6.4% under v2+judge); Llama 2.7% / 5.7% / 5.8% / 4.4% / 5.2% (2.6% under the judge). (2) Decodability: lists and strings YES for both models (Type A 0.69-0.75, AUROC 0.90-0.93); code YES for Qwen (0.60), NO for Llama; gsm8k NO (0.04-0.19); Qwen trivia and PopQA YES (Type A 0.32-0.48); for Qwen trivia the probe beats the text baseline (+0.24 to +0.27 AUROC), for PopQA it does not (-0.03 / +0.00), Llama trivia NO under the judge. (3) Equal-power check (`main/power/power.txt`): gsm8k is clearly less decodable than lists (both models), strings (Llama), code and CRUXEval (Qwen); not distinguishable from trivia.

**Q6. Judge evaluation.** Llama-3.1-8B judge vs hand labels: kappa 0.82, false-accept 3.8% (Qwen2.5-7B judge weaker; `judge/`). Final job: 71,445 pairs judged by Llama (6,441 correct = 9.0%, 64,093 incorrect, 909 ambiguous); 25,677 pairs cross-checked by Qwen. **Self-bias +3.3 pp [2.5, 4.2]**: Llama calls 11.5% of its own pairs correct vs 3.5% for Qwen; on pairs with no Llama answer the gap is already 4.7 pp (Llama is simply more lenient), so about 3.3 pp of the Llama-only gap is extra leniency toward its own answers (~750 pairs, ~1% of all pairs). Small enough to use Llama as the main judge.

**Q7. Trivia and PopQA, v2+judge (main) next to v2 (sensitivity)** (strict, 2000 items; `graders_v2/graders.txt`; v3 changes accuracy by +2 to +4 pp and nothing else):

| model, task (style) | UW items v2 -> v2+judge | Type A v2 (orig. analysis) -> v2+judge (refit) | repaired v2 -> v2+judge | box v2 -> v2+judge |
|---|---|---|---|---|
| Llama trivia (direct) | 104 -> 52 | 0.16 [0.05, 0.26] -> 0.27 [0.12, 0.42] | +17 [+11, +24] -> +27 [+16, +39] | UNKNOWN -> unclassified (not decodable, intermediate) |
| Qwen trivia (default) | 161 -> 117 | 0.23 [0.13, 0.32] -> 0.32 [0.22, 0.43] | +17 [+11, +23] -> +24 [+16, +32] | UNKNOWN -> unclassified (decodable, intermediate) |
| Qwen trivia (direct) | 190 -> 128 | 0.37 [0.28, 0.47] -> 0.48 [0.37, 0.59] | +18 [+13, +23] -> +26 [+20, +32] | UNKNOWN -> unclassified (decodable, intermediate) |
| Llama PopQA (direct) | 124 -> 99 | 0.24 [0.13, 0.34] -> 0.29 [0.17, 0.41] | +5 [+1, +8] -> +5 [+2, +10] | UNKNOWN -> UNKNOWN |
| Qwen PopQA (default) | 141 -> 109 | 0.28 [0.13, 0.49] -> 0.32 [0.16, 0.48] | +6 [+2, +11] -> +9 [+3, +15] | UNKNOWN -> UNKNOWN |

The judge removes a quarter to a half of the strict UW items on trivia (correct paraphrases), raises trivia repair by 7-10 pp (never to +40) and lifts Type A by 0.05-0.11 (CIs overlap for every pair). The old 0.42-vs-0.28 mismatch for Qwen PopQA is gone: one method, one number (0.32 under the judge, 0.28 under v2).

**Non-completion sensitivity (Llama cot).** Llama cot loses 16-25% of the selected trivia / PopQA items to non-completion (no valid answer in 8 samples). Repaired computed only on items where cot finished (control on the same items): Llama trivia v2+judge +27 -> **+36 pp** [+21, +51] (n 45 of 59), v2 +17 -> +20 pp [+13, +29]; Llama PopQA v2+judge +5 -> +7 pp [+2, +12], v2 +5 -> +6 pp. Qwen cot completes (<= 2% low-valid) and does not change. So non-completion biases Llama's repair estimate downward by 2-9 pp; the box is unchanged (PopQA still not repairable; Llama trivia still intermediate, now at the +36 level of Qwen3).

## 4. Claims check

The paper text is not in this repository; the claims are the ones the experiment design tests. Edit the wording if yours differs.

| # | claim | verdict | deciding number |
|---|---|---|---|
| 1 | Unanimous-wrong steps are a real, sizeable phenomenon (not sampling noise) | **HOLDS** | UW share 4-18% on execution / gsm8k (Qwen code 17.8% [16.0, 19.7]); knowledge tasks 1.3-9.5% depending on grader (Llama trivia v2+judge 2.6%, n=52); every UW item at T=1.0 is also UW at T=0.7 |
| 2 | Hidden states decode UW steps beyond placebo, text and output baselines on execution tasks | **WEAK** | decodable in 5 of 7 execution cells; Llama code fails vs output (-0.01 [-0.08, +0.06]); Llama CRUXEval does not beat placebo; Qwen CRUXEval has only 21 UW; Qwen code margin over output is small (+0.04 [+0.02, +0.07]) |
| 3 | The probe beats the output baseline in general | **WEAK** | fails on Llama code, Llama gsm8k (-0.14 [-0.26, -0.03]), Qwen gsm8k direct (-0.05 [-0.11, +0.02]), Qwen gsm8k default (+0.07 [-0.02, +0.17]) |
| 4 | Decodability is higher for execution than for reasoning (gsm8k) | **HOLDS** | equal-power AUROC difference vs gsm8k: Llama lists +0.26 [+0.10, +0.43], strings +0.19 [+0.01, +0.37]; Qwen code +0.27 [+0.01, +0.50], lists +0.25 [+0.01, +0.47]; not distinguishable for Llama code (+0.16 [-0.04, +0.33]) or vs trivia |
| 5 | Cot repairs UW errors on execution tasks but not on knowledge tasks | **HOLDS** | repaired: execution / gsm8k +50 to +94 pp (CI lower bounds >= +33) vs trivia +24 to +36 pp (judge; +17 to +27 v2) and PopQA +5 to +9 pp; no knowledge cell reaches +40 |
| 6 | Cot "fixes" is not just cot breaking consensus | **HOLDS** (and is a finding) | consensus broken -46 to -94 pp on every task, repaired only on execution: trivia -64 to -70 vs +24 to +36, PopQA -47 vs +5 |
| 7 | Thinking mode (Qwen3) removes UW errors at full size | **HOLDS** | OFF -> ON: code 25.8% -> 0.0%, gsm8k 28.8% -> 1.9%, trivia 8.8% -> 1.3% (v2+judge); repaired +90 / +94 / +36 pp |
| 8 | Box assignments are independent of the grader | **FAILS for trivia, HOLDS for PopQA and execution** | trivia moves from UNKNOWN (v2: repaired +17 to +18) to unclassified/intermediate (v2+judge: +24 to +27; Qwen3 +36); PopQA stays UNKNOWN (+5 to +9); Llama trivia flips from decodable (v2) to not decodable (judge, placebo diff -0.01..+0.21) |
| 9 | Results do not depend on temperature | **WEAK** | UW share falls 5-7 pp at T=1.0, accuracy unchanged; execution repair identical (+87 to +91); trivia repair +35 -> +11 pp on 19-37 items |
| 10 | CRUXEval behaves like the toy execution tasks | **WEAK** | Qwen: SLIP but only 21 UW items; Llama: not decodable (UNCOMPUTED), Type A 0.28 [0.02, 0.53] |
| 11 | Knowledge (PopQA / trivia) UW errors are not repairable by cot ("missing knowledge") and are decodable (UNKNOWN box) | **HOLDS for PopQA, WEAK for trivia** | PopQA: decodable (Type A 0.29-0.32) and not repairable (+5 to +9 pp) -> UNKNOWN for both models; but text TF-IDF explains the PopQA signal. Trivia (judge): repair +24 to +36 pp, intermediate, not UNKNOWN |
| 12 | The Llama judge can be used as main judge | **HOLDS** | self-bias +3.3 pp [2.5, 4.2]; kappa 0.82, false-accept 3.8% |

## 5. Surprises

1. **The judge moves trivia across a box boundary.** Under v2, trivia is UNKNOWN (repair +17 to +18 pp); under v2+judge it is intermediate (+24 to +27 pp) and Qwen3 thinking reaches +36 pp. Strict alias matching hides part of the repair (an unanimous "wrong" answer that is a correct paraphrase counts as unrepaired when cot gives another correct paraphrase). PopQA is stable.
2. **No cell is "not decodable + not repairable".** Llama trivia under the judge comes closest (not decodable, repair +27 pp).
3. **Text explains the knowledge-task signal.** For PopQA (both models) the probe adds nothing over TF-IDF of the reply text (-0.03 .. +0.00), although it beats placebo and output.
4. **Decodability and repairability are independent**: gsm8k is repaired 87-94% but not decodable; PopQA is decodable but not repairable.
5. **Llama code is repairable (+80 pp) but the probe does not beat the output baseline**: UNCOMPUTED, not SLIP.
6. **Higher temperature halves the UW share but not accuracy**: the UW items are a stable core; the 16-sample unanimity count is temperature-sensitive.
7. **Non-completion biases Llama's repair downward** (+27 -> +36 pp on trivia under the judge).
8. Two probe fits crashed with MemoryError at 5 workers (Qwen strings, Llama PopQA direct) and were re-run with 2 workers; a bug in `concentration` (unknown task family for CRUXEval / PopQA) was fixed in `exp1.py`, so `exp1.py` differs from the version that produced the Phase 2 samples (that copy is kept in each `unzipped_S*` folder); sampling code is unchanged.

## 6. Open items

* Manual error taxonomy (`exp1.py taxonomy` -> `error_taxonomy.csv`) is not coded; "SLIP" is the box definition, not a labelled error type.
* Per-popularity-bin decodability for PopQA was not computed (too few UW items per bin).
* `killer` and `probemetrics` in `main/` were run before the Llama PopQA fit finished (Llama PopQA absent there); the master table uses `analysis.json` directly and is complete.
* The box thresholds were chosen after seeing the data (see the note at the top).

## 7. Analyses for the paper (`paper_analysis.py`; numbers in `paper_numbers.txt` / `.json`; figures in `figures/`)

**Figures.** `figures/decodability_vs_repair_main.{pdf,png}` (trivia / PopQA under v2+judge) and `..._v2.{pdf,png}` (appendix, v2 grading): x = Type A with CI, y = repaired with CI, one dot per model x task (x prompt), marker = model family, colour = task type. The regions are shaded by repair level (repairable >= +40, intermediate, not repairable <= +20); the box inside a band is given by the marker (filled = decodable by the paired-baseline criterion, hollow = not), because decodability is not a function of Type A alone (Llama code has Type A 0.44 but does not beat the output baseline). Not plotted (no hidden states): Qwen2.5 code (default), Qwen3.

**Ordering test.** repaired(computing) > repaired(trivia) > repaired(PopQA), per model family; computing = macro-average of code, strings, lists, gsm8k, CRUXEval; items resampled by group inside each task; gaps in pp [95% bootstrap CI]:

| grader | family (trivia prompt) | computing | trivia | PopQA | gap computing - trivia | gap trivia - PopQA |
|---|---|---|---|---|---|---|
| v2 | Qwen2.5 (direct) | +70.5 | +18.5 | +6.4 | +52.0 [+44.6, +59.1] | +12.1 [+5.5, +18.6] |
| v2 | Qwen2.5 (default) | +70.5 | +16.7 | +6.4 | +53.8 [+45.6, +61.8] | +10.3 [+3.2, +17.2] |
| v2 | Llama | +68.8 | +16.9 | +4.6 | +51.8 [+41.5, +61.4] | +12.3 [+5.1, +20.0] |
| v2+judge | Qwen2.5 (direct) | +70.5 | +26.4 | +9.2 | +44.1 [+35.0, +52.3] | +17.2 [+8.7, +26.1] |
| v2+judge | Qwen2.5 (default) | +70.5 | +24.1 | +9.2 | +46.4 [+36.5, +55.9] | +14.9 [+4.9, +24.8] |
| v2+judge | Llama | +68.8 | +27.1 | +5.1 | +41.6 [+27.6, +55.0] | +22.0 [+10.5, +34.1] |

The ordering holds in all six comparisons, both gaps have CIs that exclude 0 (bootstrap P(gap > 0) >= 0.996), and the weakest computing task (CRUXEval, +50 / +53 pp) still exceeds the best knowledge cell (+27 pp). The gaps shrink by 6-10 pp under the judge but stay large. (Tasks are different item sets, so the gaps are unpaired bootstrap differences, not paired by item.)

**Popularity trend (PopQA, both models pooled).** Outcome = a selected terse-unanimous-wrong item becomes majority-correct under cot (the control is 0% majority-correct by construction), logistic regression on log10(s_pop) with a Llama indicator:

| grader | n selected (repaired) | slope per +1 log10(s_pop) [95% CI] | odds ratio per decade | bootstrap CI of slope | p |
|---|---|---|---|---|---|
| v2+judge (main) | 216 (15) | +0.92 [+0.32, +1.52] | 2.51 [1.38, 4.57] | [+0.34, +1.60] | 0.003 |
| v2 | 276 (15) | +0.52 [+0.01, +1.03] | 1.69 [1.01, 2.81] | [-0.03, +1.07] | 0.044 |

Per family (v2+judge): Qwen +1.05 [+0.29, +1.80] (98 items, 9 repaired), Llama +0.70 [-0.32, +1.71] (118 items, 6 repaired). Repaired / selected by bin, pooled (v2+judge, rare -> famous): 1/52 (2%), 4/65 (6%), 2/44 (5%), 6/36 (17%), 2/19 (11%). So repair increases with popularity, significantly under the judge, borderline under v2 (the bootstrap CI includes 0). Caveat: only 15 repaired events in total, the logit fit did not converge in some bootstrap resamples, the family term is -0.94 (Llama repairs less), and even the most popular bins stay below +20 pp.

**Decodability vs repair (Spearman, Type A vs repaired across cells with hidden states).** Main (v2+judge): 16 cells, rho = -0.10, cell-bootstrap 95% CI [-0.62, +0.55] (with measurement error [-0.57, +0.52]), Pearson -0.00. v2: rho = -0.01 [-0.56, +0.65]. Computing cells only (n = 11): rho = -0.46 (no CI computed; n is small); knowledge cells only (n = 5): -0.10 (main) / +0.10 (v2). So decodability and repair are uncorrelated across cells (rho ~ 0), with CIs too wide (16 cells) to exclude a moderate correlation of either sign; the negative trend within computing cells is a point estimate only.

**Probe vs text (TF-IDF) on knowledge tasks (the clarification).** "Text explains the signal" is correct for PopQA; my earlier chat phrase "text adds nothing" was wrong. Unanimous-only fits, v2+judge, AUROC [95% CI]; paired difference probe - baseline:

| cell | probe | text | output | placebo | probe - text | probe - output | probe - placebo |
|---|---|---|---|---|---|---|---|
| Llama PopQA | 0.771 | 0.771 | 0.544 | 0.521 | +0.000 [-0.048, +0.045] | +0.227 [+0.150, +0.296] | +0.250 [+0.182, +0.319] |
| Qwen PopQA | 0.761 | 0.793 | 0.408 | 0.575 | -0.031 [-0.082, +0.022] | +0.354 [+0.270, +0.434] | +0.186 [+0.121, +0.252] |
| Llama trivia | 0.680 | 0.587 | 0.499 | 0.585 | +0.094 [-0.017, +0.206] | +0.181 [+0.089, +0.277] | +0.096 [-0.009, +0.209] |
| Qwen trivia (default) | 0.775 | 0.537 | 0.534 | 0.500 | +0.237 [+0.171, +0.302] | +0.240 [+0.174, +0.299] | +0.274 [+0.192, +0.348] |
| Qwen trivia (direct) | 0.835 | 0.570 | 0.443 | 0.463 | +0.266 [+0.208, +0.325] | +0.393 [+0.331, +0.449] | +0.372 [+0.309, +0.439] |

PopQA: the probe equals the text baseline (both models), so text alone explains the decodable signal there (the hidden state adds nothing over the reply text). Qwen trivia: the probe beats text by +0.24 to +0.27, so the signal is not text. Llama trivia: the probe's advantage over text (+0.09) and over placebo (+0.10) has a CI that includes 0 (not decodable by the criterion).
