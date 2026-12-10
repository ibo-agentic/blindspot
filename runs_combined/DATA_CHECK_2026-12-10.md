# BlindSpot read-only data check, 2026-12-10

Scope: 30 items, A1–F30. Rules followed:
* No existing file was edited, moved or deleted.
* Nothing was committed or pushed.
* No GPU was used.
* No freeze, hash or register script was run.
* Hashes were computed with `hashlib.sha256` on the file bytes.

**How the recomputations were run.** The repo's own scripts were run unmodified through a wrapper (`%TEMP%\bs_check\redirect_run.py`). The wrapper redirects every write aimed at the repo into `%TEMP%\bs_check\<job>\`. Outputs were compared byte-for-byte with the repo files. Where a script has no output file for a value, a temp mirror (`%TEMP%\bs_check\extras.py`) called the same `exp1` functions with the same arguments and seeds, and compared the result with the stored JSON.

## Counts

| verdict | items |
|---|---:|
| PASS-recomputed (repo code, same seed) | **16** |
| PASS-printed | **11** |
| FAIL | **3** (items 9, 15, 24) |
| CANNOT CHECK | **0** |
| total | 30 |

All recomputations used the seed of the original run. None needed a different seed.

### Recomputation log

| job | script (unmodified) | result |
|---|---|---|
| conv | `mechanism/conversion_analysis.py` | `RESULTS_CONVERSION.md` + `.json` **byte-identical** |
| bins | `mechanism/conversion_bins_exploratory.py` | `RESULTS_CONVERSION_BINS_EXPLORATORY.md` + `.json` **byte-identical** |
| q3 | amendment 8 analysis | `RESULTS_QWEN3_THINK_VS_COT.md` + `.json` **byte-identical** |
| h8rm | `mechanism/h8_judge_removed_EXPLORATORY.py` | `.md` + `.json` **byte-identical** |
| audit | `mechanism/qwen3_trivia_audit.py score --labels mechanism/qwen3_trivia_blind_audit_LABELLED.csv` | `AUDIT_QWEN3_TRIVIA_RESULTS.md` + `.json` **byte-identical** |
| cluster | `mechanism/qwen3_trivia_audit_cluster_EXPLORATORY.py --labels <same>` | `.json` **byte-identical**; `.md` differs only in line 3, which prints the labels path (see fix 5) |
| extras (a) | mirror of `exp1 regress`, `regress_stats`, n_boot 1000, seed 0 | 14 of 14 execution cells (Llama, Qwen2.5, Qwen3 code / gsm8k) equal `phase2/main/regression_control.json` |
| extras (b) | mirror of `exp1 graders`, `_split_half_block`, n_boot 500, seed 0 | 13 of 13 trivia / PopQA rows (v1 / v2 / v2+judge) equal `phase2/graders_v2/trivia_graders.json` |
| extras (c) | mirror of `extra_checks.py` section A | Qwen3 trivia v2 and v2+judge equal `phase2/extra_checks.json` |
| extras (d) | plain medians, new (description only) | see item 13 |

## Items

Source paths are under `runs_combined/` unless they start with `exp1.py`. MT = `phase2/master_table.md`; TG-csv = `phase2/graders_v2/trivia_graders.csv`; M = `runs_combined/mechanism/`.

| # | item | value as printed | 95% CI as printed | n | grader | source + line | tag | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Setup | **Models:** Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-8B. **Sampling:** K = 16, T = 0.7, top-p 0.95. **Selection** = terse samples 1–8 all valid, identical and wrong. **Control** = terse samples 9–16; **arm** = arm samples 9–16. | – | – | – | `exp1.py:5003` (`--k` default 16), `:5004` (`--temperature` 0.7), `:1595` vLLM `top_p=0.95` (hard-coded), `:1650` HF `top_p=0.95`, `:2836` `_selected`, `:2846` `sel.append(_selected(kt[:8]…))`, `:2847` control `kt[8:16]`, `:2848` arm `kc[8:16]`; M/conversion_analysis.py:33 `REF_TEMPERATURE, REF_K, REF_TOP_P = 0.7, 16, 0.95`. top-p is **not stored** in the run configs (M/RESULTS_CONVERSION.md section D). | frozen code | PASS-printed |
| 2 | Definitions | Code quoted below the table. **Repaired:** share(arm fate = maj_correct) − share(control fate = maj_correct). **maj_correct:** the truth is the **strict plurality** of the valid samples, min_valid 6 of 8. **Broken:** share(control still_uw) − share(arm still_uw). **Reachable:** ≥ 1 correct among all stored arm samples. **Converted:** `_fate` on all arm samples, min_valid = ceil(0.75·n) = 12 of 16, equals maj_correct. | – | – | – | `exp1.py:2822–2832` (`_fate`; plurality test at `:2830`); M/conversion_analysis.py:23 (`MIN_VALID_FRACTION` 0.75), `:53–56` (reach / conv), `:85–89` (repaired), `:91–96` (broken) | frozen code | PASS-printed |
| 3 | UW items per cell | **n UW** (all 16 terse samples) / **n selected** (split-half), main grader. **Code:** Llama 54 / **15**; Qwen2.5 direct 356 / 95; Qwen2.5 default n/a / 27; Qwen3 n/a / 230. **CRUXEval:** Llama 40 / 59; Qwen2.5 21 / 32. **gsm8k:** Llama 58 / 72; Qwen2.5 default 141 / 146; direct 180 / 214; Qwen3 – / 419. **Lists:** Llama 116 / 34; Qwen2.5 286 / 63. **Strings:** Llama 114 / 31; Qwen2.5 251 / 49. **Trivia:** Llama 52 / 59; Qwen2.5 default 117 / 108; direct 128 / 159; Qwen3 – / 213. **PopQA:** Llama 99 / 118; Qwen2.5 109 / 98; Qwen3 – / 242. **LCB:** 88 selected (Qwen2.5 only). **2Wiki:** selected Qwen2.5 670, Llama 166 (H1-tagged subsets 592 / 147). | – | as listed | strict (execution); v2+judge (trivia, PopQA, 2Wiki) | MT:3–28 (columns n UW, n sel); M/RESULTS_LCB.md:9; M/RESULTS_MIXED.md:18–33; M/RESULTS_QWEN3_THINK_VS_COT.md:24 | frozen | PASS-printed. **Note:** "Llama code 15" is the number **selected**, not UW (UW = 54). |
| 4 | Graders by task | **strict** (execution / exact match): code, strings, lists, gsm8k, CRUXEval (sandbox), LCB. **v2+judge** (main): TriviaQA, PopQA, 2Wiki. Sensitivity: v2 (all three); v1 only for TriviaQA (PopQA and 2Wiki have no v1 alias set). Judge = Llama-3.1-8B-Instruct, prompt v2, judges only the main grader's wrong pairs. | – | – | – | FACTS_FOR_HANDOFF.md:208–218; M/GRADER_CHECKS_EXPLORATORY.md:3 (untracked) | frozen | PASS-printed |
| 5 | Break 46–90 per cell | Main grader: true min **−46.6** (Llama PopQA, printed −47); true max **−89.6** (Qwen2.5 strings, printed −90). v2 rows: min **−46.4** (Llama PopQA v2). Qwen3: −89 code, −87 gsm8k, −70 trivia. | e.g. Llama PopQA −47 [−56, −36]; Qwen2.5 strings −90 [−97, −81] | 15–419 per cell | strict / v2+judge (v2 rows for "46") | MT:15, 16, 20; TG-csv rows 18, 32 | frozen | **PASS-recomputed** (all cells, seed 0). "46" holds only with the v2 row or the unrounded −46.6; main grader with MT rounding gives **47–90**. |
| 6 | Repaired per cell, v2+judge / v2 / v1 | **Llama trivia** +27.1 / +16.9 / +16.3. **Qwen2.5 trivia default** +24.1 / +16.7 / +16.6. **Qwen2.5 trivia direct** +26.4 / +18.5 / +18.1. **Llama PopQA** +5.1 / +4.6 / –. **Qwen2.5 PopQA** +9.2 / +6.4 / –. **Qwen3 trivia (think ON)** +35.7 / +26.9 / (v1 +26.8, exploratory). Execution cells (strict only): see item 3 rows of MT, e.g. Llama code +80, Qwen2.5 code direct +87, gsm8k +87–94, Qwen3 code +90. | **Llama trivia:** [+16.1, +39.1] / [+10.7, +23.5] / [+10.2, +22.9]. **Qwen2.5 trivia default:** [+16.1, +32.2] / [+11.0, +23.3] / [+11.2, +22.9]. **Qwen2.5 trivia direct:** [+20.1, +32.4] / [+13.5, +23.2] / [+13.2, +22.7]. **Llama PopQA:** [+1.6, +9.9] / [+1.5, +8.2]. **Qwen2.5 PopQA:** [+3.1, +15.3] / [+2.5, +11.1]. **Qwen3 trivia:** [+29.8, +42.7] / [+22.4, +31.7]. | **Llama trivia** 59 / 118 / 123. **Qwen2.5 trivia default** 108 / 150 / 157. **Qwen2.5 trivia direct** 159 / 233 / 238. **Llama PopQA** 118 / 151. **Qwen2.5 PopQA** 98 / 125. **Qwen3 trivia** 213 / 342 / 343. | as column | TG-csv rows 2, 4, 10, 18, 32, 34, 36, 42, 45, 47, 53, 61, 75; MT:3–28; phase2/extra_checks.json `qwen3_trivia_*`; v1 Qwen3: M/GRADER_CHECKS_EXPLORATORY.md section 1b | frozen (MT / TG); Qwen3 v1 exploratory | **PASS-recomputed** (29 / 29 stored values reproduced, seed 0). Notes below the table. |
| 7 | 2Wiki H1 / H2 / G_T | **H1** pooled D = repaired(both hops known) − repaired(not both known) = **+27.0**, SUPPORTS. Per model: Qwen2.5 +24.7 (28 / 564 selected in the two groups), Llama +29.3 (25 / 122). **H2:** G_T = repaired(mixed) − repaired(trivia) = **−11.6**; G_C = repaired(computing) − repaired(mixed) = **+55.4**; H2 **FAILS-low**. Pooled repaired: trivia +26.8, mixed +15.2, computing +70.5. v2 row: H1 +21.0, G_T −8.8, G_C +61.6. | H1 [+13.8, +40.7]; G_T [−18.9, −4.2]; G_C [+49.1, +62.0]; v2 H1 [+5.7, +38.0] | Qwen2.5 670 / Llama 166 selected (H1-tagged 592 / 147) | v2+judge (main), v2 | Definitions: M/DECISION_RULES_AMENDMENT_5.md:21–27, 51–66 (H1), 68–78 (H2, G_T, G_C). Values: M/RESULTS_MIXED.md:18–33, 44 | frozen (A5) | PASS-printed (not re-run; not an (R) item) |
| 8 | LCB H3 | **PARTIAL (single-model)**: gap repaired(LCB) − repaired(trivia) = **+24.7**; LCB +51.1 vs trivia +26.4 | [+10.9, +38.3] (problem-level bootstrap) | LCB 88 selected (Qwen2.5 only; n_terse 479, n_cot 246); trivia 159 | strict (LCB), v2+judge (trivia) | M/RESULTS_LCB.md:3, 9, 12–13 | frozen (A6) | PASS-printed |
| 9 | Prompt test | Rule verdict: **"CLAIM STANDS: better prompts do not close the gap"**; no cell meets the rule. Accuracy on 200 controls, v2+judge, terse → cot / recall / stepback: Qwen2.5 trivia default 49.5 → 64.0 / **68.0** / 65.5; Qwen2.5 trivia direct 58.5 → 64.0 / 68.0 / 65.5; Llama trivia 74.5 → stepback 73.0; Qwen2.5 PopQA 17.0 → stepback 26.5; Llama PopQA 37.5 → stepback 35.5. Stepback **repair** is below cot: −11 [−19, −4] and −13 [−20, −6] (Qwen2.5 trivia). | as printed | Qwen2.5 trivia 108 / 159, Llama trivia 59, Qwen2.5 PopQA 98, Llama PopQA 118 | v2+judge (v2 rows also) | phase2/prompt_results.md:3, 7–38 (accuracy column; lines 12–14, 18–20, 26, 32, 38) | frozen (pre-registered rule, PT) | **FAIL** (attribution): the 64 → 68% accuracy gain is **recall**, not Step-Back. Step-Back is below cot accuracy in 3 of 5 cells and below cot repair on both Qwen2.5 trivia cells. The verdict line itself is correct. |
| 10 | Popularity regression | **v2+judge:** slope +0.92, **OR 2.51**, **p = 0.003**, **15** repaired events. **v2:** slope +0.52, OR 1.69, p = 0.044, 15 events. | **v2+judge:** slope [+0.32, +1.52]; OR [1.38, 4.57]; bootstrap [+0.34, +1.60]. **v2:** slope [+0.01, +1.03]; OR [1.01, 2.81]; bootstrap **[−0.03, +1.07]** (crosses 0). | v2+judge 216 selected; v2 276 | v2+judge / v2 | phase2/PHASE2_REPORT.md:159–160; phase2/paper_numbers.txt:14, 17; phase2/robustness.md:64 | post-hoc (Phase 2; not pre-registered) | PASS-printed. "OR 2.5" = 2.51. Under v2 the bootstrap CI crosses 0. |
| 11 | Reach / converted per rung | Pooled reach / conversion / repaired: **computing** 91.7 / 77.3 / 69.6; **trivia** 61.4 / 40.2 / 26.8; **PopQA** 25.7 / 36.2 / 7.1. Per cell (selected / reachable / converted): **Qwen2.5** code 95/95/85, strings 49/42/32, lists 63/59/45, gsm8k 214/204/191, CRUXEval 32/26/15, trivia 159/90/40, PopQA 98/28/12. **Llama** code 15/15/13, strings 31/28/19, lists 34/31/20, gsm8k 72/71/68, CRUXEval 59/48/31, trivia 59/39/14, PopQA 118/27/8. | **computing:** reach [89.2, 94.1], conv [72.8, 81.4], repaired [65.0, 73.9]. **trivia:** [54.2, 68.4], [31.2, 49.4], [20.6, 33.7]. **PopQA:** [20.1, 31.7], [23.8, 49.0], [3.9, 10.7]. | reachable items: computing 619, trivia 129, PopQA 55 | strict / v2+judge | M/RESULTS_CONVERSION.md:14–18, 22–37 | frozen (A7) | **PASS-recomputed** (byte-identical, seed 1) |
| 12 | G_conv / G_tp | **G_conv** (computing − trivia) **+37.1**, "domain effect beyond reachability"; Qwen2.5 +34.2, Llama +40.0. **G_tp** (trivia − PopQA) **+3.9**, "reachability ladder (no extra domain effect shown)"; Qwen2.5 +1.6, Llama +6.3. v2: G_conv +42.8, G_tp −3.3. v1 TriviaQA / v2 PopQA: +42.6, −3.1. Labels are the same under all three graders. | **G_conv** [+26.7, +46.8]; **G_tp** [−11.7, +20.4]. **v2:** [+33.8, +51.5], [−17.7, +11.7]. **v1:** [+33.7, +51.4], [−17.5, +11.8]. | as item 11 | v2+judge (frozen); v2, v1 exploratory | M/RESULTS_CONVERSION.md:9–10; v2 / v1: M/GRADER_CHECKS_EXPLORATORY.md section 1d, lines 75–76 (untracked) | frozen (v2+judge); exploratory (v2, v1) | **PASS-recomputed** (byte-identical). **40.2 − 36.2 = 4.0 vs 3.9:** the pooled gap is the mean of the per-model gaps (Qwen2.5 44.4 − 42.9 = 1.6; Llama 35.9 − 29.6 = 6.3; mean 3.9 unrounded). The rung values 40.2 / 36.2 are themselves rounded means, so their difference shows 4.0. Rounding only. |
| 13 | Median 12.45 | Computing **12.45**; trivia 5.00; PopQA 3.00. "Median" = number of correct arm samples (of 16) among reachable selected items, computed as the **mean over models of the mean of per-task medians**. Qwen2.5 (16, 14, 9, 16, 10.5) → 13.1; Llama (14, 11, 8, 16, 10) → 11.8; mean 12.45. **Plain median** over all 619 reachable computing items = **15.0** (Qwen2.5 16, Llama 13). Trivia and PopQA plain medians equal the printed 5 and 3. | computing [11.35, 13.00] | reachable: computing 619, trivia 129, PopQA 55 | strict / v2+judge | M/RESULTS_CONVERSION_BINS_EXPLORATORY.md:47–49; M/conversion_bins_exploratory.py:7, 144 (macro definition); plain median: `%TEMP%\bs_check\extras\extras.json` `medians` | exploratory | **PASS-recomputed** (bins file byte-identical, seed 1; plain median from extras). 12.45 is a macro of medians, not a plain median. |
| 14 | Bins | **Bin 3–5** gap (computing − trivia conversion) **+7.3**. **Lock-in** (share of samples giving the original wrong answer), bin 1–2 gap **−39.4** (computing 10.6 vs trivia 50.0). **CRUXEval-only** − trivia G_conv **+21.0**. Per model: **Qwen2.5 alone +13.2** (CI crosses 0); Llama +28.7. Qwen2.5 computing − trivia, bin 3–5: −2.0. | bin 3–5 [−3.1, +22.2]; lock-in 1–2 [−51.3, −8.7]; CRUXEval-only [+6.3, +35.7]; Qwen2.5 **[−8.6, +35.1]**; Llama [+7.8, +48.5]; Qwen2.5 bin 3–5 [−21.0, +13.3] | per bin as file | strict / v2+judge | M/RESULTS_CONVERSION_BINS_EXPLORATORY.md:56, 58, 66–67, 107, 145 | exploratory | **PASS-recomputed** (byte-identical, seed 1). The Qwen2.5-alone CRUXEval-only CI is the one that crosses 0. |
| 15 | A8 pilot gates / CRUXEval 24% / cap 2048 | **Pilot:** CRUXEval think valid 75.94%, truncation **24.06%** (CRUXEval dropped); other pilot arms valid ≥ 97.81%, truncation ≤ 0.31%. **Cap:** 2048 tokens for both Qwen3 arms (Qwen2.5 / Llama cot used 1024). "≥ 98.03% valid / ≤ 1.96% truncation" are the **full-run** gate extremes (gsm8k direct_think), not pilot numbers. | – | pilot 40 items × 16; full gsm8k 8,880 samples | – | M/RESULTS_QWEN3_PILOT.md:20–33; M/DECISION_RULES_AMENDMENT_8.md:32–35, 88–89; M/RESULTS_QWEN3_THINK_VS_COT.md:15 | frozen | **FAIL** (label): 98.03 / 1.96 belong to the full run, not the pilot. CRUXEval 24% and cap 2048 PASS. |
| 16 | A8 selected counts | code 230, gsm8k 419, trivia 213, PopQA 242 (gate ≥ 30 each) | – | as value | strict / v2+judge | M/RESULTS_QWEN3_THINK_VS_COT.md:24 | frozen (A8) | **PASS-recomputed** (byte-identical) |
| 17 | A8 frozen numbers | **Label:** "native thinking repairs facts beyond CoT prompting". **H8** = Facts − Computing = **+9.7**; Facts +5.0; Computing −4.7. **d per task** (repaired think − repaired CoT): d_code −8.7, d_gsm8k −0.7, d_trivia +10.3, d_popqa −0.4. **d_code split:** CoT repaired **99.1%**, native **90.4%**. These two values are not printed; they are derived from the printed headroom 0.87 pp and d_code −8.70: 228 / 230 vs 208 / 230. | **H8** [+6.0, +13.5]; Facts [+2.0, +7.9]; Computing [−7.0, −2.6]. **d per task:** code [−12.7, −4.7], gsm8k [−2.6, +1.0], trivia [+5.4, +15.2], PopQA [−4.0, +3.1]. | 230 / 419 / 213 / 242 | strict (code, gsm8k), v2+judge (trivia, PopQA) | M/RESULTS_QWEN3_THINK_VS_COT.md:5, 32–34, 38–41, 56 (headroom row); `.json` `H8`, `F_headroom` | frozen (A8) | **PASS-recomputed** (byte-identical, seed 1) |
| 18 | A8, judge-only accepts removed | **Frozen row:** d_trivia +10.3, Facts +5.0, Computing −4.7, H8 +9.7. **All judge-only accepts removed** (v2 on think / CoT): d_trivia **+6.6**, d_popqa −0.4, Facts **+3.1**, Computing −4.7, H8 **+7.8**. **Abstention accepts removed:** d_trivia +9.9, Facts +4.7, H8 +9.4. | **Removed:** d_trivia [+1.8, +11.7]; Facts [+0.2, +6.1]; H8 [+4.2, +11.6]. **Abstentions:** d_trivia [+5.0, +14.6]; H8 [+5.9, +13.0]. | 213 / 242 / 230 / 419 | v2+judge → v2 on arm samples only | M/H8_JUDGE_REMOVED_EXPLORATORY.md:5–9 | exploratory | **PASS-recomputed** (byte-identical) |
| 19 | Audit rows | 40 labelled judge-only accepts per arm. **direct_think:** 11 correct / 29 incorrect / 0 ambiguous; precision 27.5%. **cot_nothink:** 12 / 28 / 0; precision 30.0%. Audit label: **"trivia advantage survives the audit"**. | think [16.1, 42.8]; CoT [18.1, 45.4] (Wilson) | 80 | hand labels vs judge | M/AUDIT_QWEN3_TRIVIA_RESULTS.md:5, 11–14 | frozen (audit protocol) | **PASS-recomputed** (byte-identical; bootstrap 2000, seed 1) |
| 20 | Exploratory trivia think vs CoT | **Conversion:** think 61.4 vs CoT 44.2. **Reach:** 59.6 vs 60.6. **Median lock-in:** 12.5% vs 18.8%. Reachable / converted: 127 / 78 vs 129 / 57. | conversion [53.1, 69.8] vs [35.2, 53.0]; reach [53.0, 66.3] vs [53.8, 67.1] | 213 selected | v2+judge | M/RESULTS_QWEN3_THINK_VS_COT.md:97–108 | exploratory | **PASS-recomputed** (byte-identical) |
| 21 | Computing share | H8 = Facts − Computing = 5.0 + 4.7. Computing share = 4.7 / 9.7 = **48.5%** (frozen). Judge-removed: 4.7 / 7.8 = **60.3%**. | – | – | as items 17 / 18 | M/RESULTS_QWEN3_THINK_VS_COT.md:32–34; M/H8_JUDGE_REMOVED_EXPLORATORY.md:8 | frozen / exploratory | **PASS-recomputed** (arithmetic on recomputed values: 48%, 60%) |
| 22 | Audit protocol hash + commit | sha256 `f8948f229bd280126cf510a0f2f8004b0502b3537d3af3da826a2d6555093fad`, recorded 2026-12-10 08:42; committed in **c9c497d** (2026-12-10 09:10), before the labels and the result (9f3e890, 11:07) | – | – | – | M/AUDIT_QWEN3_TRIVIA_PROTOCOL.sha256.txt; `git log` | frozen | **PASS-recomputed** (hashlib = recorded) |
| 23 | Audit false-accept (FA) | **FA** = 1 − precision on judge-only accepts: think **72.5%**, CoT **70.0%**; difference think − CoT **+2.5**. **Audit-corrected:** d_trivia **+7.7**, H8 **+8.3**. | think [57.2, 83.9]; CoT [54.6, 81.9]; difference [−16.9, +21.7] (Newcombe); corrected d_trivia [+2.3, +13.4], H8 [+4.7, +12.2] | 40 + 40 | hand labels | M/AUDIT_QWEN3_TRIVIA_RESULTS.md:13–16, 22–23 | frozen (audit) | **PASS-recomputed** (byte-identical) |
| 24 | Abstentions 446, largest shift | **Flagged judge accepts:** 207 main + 23 prompt + 101 mixed + 116 Qwen3 = 447 summed; **446** distinct pairs (one pair is in two caches). **Largest shift** when they are dropped: **Qwen3 PopQA CoT repaired +11.2 → +9.5 = 1.7 pp** (think +10.7 → +9.1 = 1.6 pp). Result 1 cells: ≤ 0.7 pp (Qwen2.5 trivia default +24.1 → +24.8). 2Wiki Qwen2.5: 1.0 pp. Headline A8 shifts ≤ 0.4 pp (d_trivia 10.3 → 9.9, H8 9.7 → 9.4). | – | per cell | v2+judge | M/GRADER_CHECKS_EXPLORATORY.md:105–110 (counts), 175–196 (shifts); M/H8_JUDGE_REMOVED_EXPLORATORY.md:3, 9 | exploratory (GRADER_CHECKS is **untracked**) | **FAIL** (by 0.1 pp): any "≤ 1.6 pp" statement is wrong if arm repaired values count; the true largest is 1.7 pp. 446 itself PASS-printed. |
| 25 | Earlier judge validation | κ = **0.82** (correct vs rest; 3-class 0.70); agreement 91.3%. **FA 3.8%** = **3 / 79** among rows hand-labelled **incorrect**. It is **not** a share of the judge's accepts: the judge accepted 9 of 21 hand-ambiguous rows, which this FA does not count. | FA [1.3, 10.6] | **150** rows (149 usable) | Llama-3.1-8B judge vs hand labels | phase2/judge/judge_eval_Llama-3.1-8B-Instruct.txt:1–16; data: phase0/TRIVIA_GRADER_REPORT.md (TriviaQA only, Qwen2.5 + Llama answers) | frozen (Phase 2) | PASS-printed. **Task:** TriviaQA only; not validated on PopQA or 2Wiki. **Definition:** P(judge correct \| hand incorrect). This differs from the A8 audit FA (1 − precision on judge-only accepts, 70–72.5%); the two must not be compared. |
| 26 | Result 1 without the judge; judge adds 7–10 pp | **v2 repaired is positive in every cell:** lowest Llama PopQA +4.6 [+1.5, +8.2]; 2Wiki Qwen2.5 +5.2 [+3.8, +6.8]. **Judge adds (v2+judge − v2), trivia:** Llama +10.2, Qwen2.5 direct +7.9, default +7.4, Qwen3 +8.8. **PopQA:** +0.5 (Llama), +2.8 (Qwen2.5). **2Wiki:** +4.9 (Llama), +7.6 (Qwen2.5). | as item 6 | as item 6 | v2 vs v2+judge | TG-csv (rows as item 6); M/GRADER_CHECKS_EXPLORATORY.md section 1c | frozen (TG / MT); 2Wiki per-model exploratory | **PASS-recomputed.** "7–10 pp" is true for **TriviaQA only**; PopQA gets 0.5–2.8 pp and 2Wiki 4.9–7.6 pp. |
| 27 | Freezes, amendments 1–8 | All 10 recorded hashes = recomputed hashes (table below). The 15 analysis scripts also match their latest entry in `ANALYSIS_SCRIPTS.sha256.txt`. | – | – | – | `*.sha256.txt`; `git log` | frozen | **PASS-recomputed**. Each freeze precedes its data, except A7, which by design re-analyses stored samples and states that no A7 number existed before freezing (A7:3, 8). |
| 28 | Robustness files | **K sensitivity:** e.g. Llama lists repaired at K = 4 / 8 / 16: +19.3 / +42.8 / +64.7. The knowledge < computing ordering holds at every K. **Temperature:** Qwen2.5 T = 1.0 vs 0.7, terse UW share falls, e.g. code direct 9.0% vs 15.8% (−6.8 [−9.3, −4.5]). **Non-completion (Llama cot):** invalid 13.4% trivia, 20.7% PopQA. **Threshold:** **≤ 1 cell** changes box across 9 cutoff pairs (Qwen2.5 trivia default at not-fixable +25). **Ordering:** "uses **no cutoff**". | as files | 16 cells (threshold) | strict / v2+judge | phase2/main/ksens/ksens.txt; phase2/temperature.txt:3–8; phase2/robustness.md:7 (no cutoff), 9–19 (threshold), section 2 (non-completion) | post-hoc (Phase 2) | PASS-printed (all four files exist and are tracked) |
| 29 | Third model family | **Granite-3.1-8B:** fails **validity** (gsm8k terse valid 83.6% < 90%) and **reasoning** (trivia median cot 39 tokens, 31.4% ≥ 40; PopQA 38, 28.7%). Hence no third-family result. **Mistral-7B-v0.3:** passed the frozen rule, but 698 / 800 trivia and 680 / 800 PopQA cot replies are ≤ 1 line (answers directly). | – | 50 items × 16 per task (smoke) | – | M/RESULTS_THIRD_SMOKE.md:5–35 (Granite), Mistral section; rule M/DECISION_RULES_AMENDMENT_4.md | frozen (A4) | PASS-printed |
| 30 | git status / unpushed | `git log origin/main..HEAD`: **empty** (HEAD = origin/main = be6b0ab). **Untracked before this check:** GRADER_CHECKS_EXPLORATORY.{md,json} and grader_checks_EXPLORATORY.py; runs_combined/qwen3_full/A/ and B/ (the A8 run folders); exp1.py / pool copies in run-pilot-results/unzipped_{LCB_PILOT,MIXED,MIXED_PILOT}/ and runs_combined/lcb_full/; "Check of 22 papers … .md". **Added by this check:** the two report files only. | – | – | – | `git status --short` | – | PASS-printed (reported; see fix 6) |

### Code quoted for item 2

`exp1.py:2822–2832`
```python
def _fate(keys, truth, min_valid=6):
    valid = [k for k in keys if k is not None]
    if len(valid) < min_valid:
        return "low_valid"
    c = Counter(valid)
    if len(c) == 1 and valid[0] != truth:
        return "still_uw"
    nt = c.get(truth, 0)
    if nt > 0 and all(nt > v for k, v in c.items() if k != truth):
        return "maj_correct"
    return "mixed_wrong"
```
`exp1.py:2836–2838`
```python
def _selected(keys8, truth):
    return len(keys8) == 8 and all(k is not None for k in keys8) and len(set(keys8)) == 1 and keys8[0] != truth
```
`mechanism/conversion_analysis.py:53–56, 85–96`
```python
need = int(math.ceil(MIN_VALID_FRACTION * len(keys)))          # 0.75 -> 12 of 16
reach.append(any(k == t for k in keys if k is not None))
conv.append(exp1._fate(keys, t, need) == "maj_correct")
...
repaired = ((s * (A["cot"] == MC)).sum() - (s * (A["ctrl"] == MC)).sum()) / n
broken   = ((s * (A["ctrl"] == UW)).sum() - (s * (A["cot"] == UW)).sum()) / n
```

### Notes on item 6

* **Qwen2.5 "direct" vs "default":** these are two terse prompts for the same model and task.
  * `direct` is the one-line answer-only prompt, 96 tokens.
  * `default` is the task's default prompt, 384 tokens.
  * Both are paired with the same cot run.
  * Trivia has both rows: default 108 selected, +24.1; direct 159, +26.4. Code and gsm8k also have both.
  * Amendment 7 (and the 2Wiki / LCB trivia baseline) uses the **direct** row for every Qwen2.5 cell that has one: code 95, strings 49, lists 63, gsm8k 214, trivia 159. CRUXEval (32) and PopQA (98) exist only as `default` (M/RESULTS_CONVERSION.md:24–30).
* **Qwen3 trivia cell in Result 1:** the arm is **native thinking ON** (`direct_nothink` → `direct_think`), not CoT prompting. The A8 CoT-prompting arm (`cot_nothink`) repairs +25.4 on the same 213 items (M/GRADER_CHECKS_EXPLORATORY.md:194).

### Amendment hashes and order (item 27)

| file | recorded sha256 (prefix) = recomputed | recorded time | freeze commit | data it governs and when the data arrived |
|---|---|---|---|---|
| DECISION_RULES.md | 66c61c94 ✓ | 2026-11-29 05:28 | 7272b47 (11-29 07:23) | Recognition / third family. RECOG data unzipped 12-01 10:08; RESULTS_RECOG committed 12-01 (c787644). Freeze first ✓ |
| AMENDMENT_1 | 08272bba ✓ | 11-29 06:11 | 7272b47 | recognition ✓ |
| AMENDMENT_2 | 53adb799 ✓ | 11-29 15:53 | 3d574ec (11-29 16:02) | recognition ✓ |
| AMENDMENT_3 | 178bf1f1 ✓ | 11-29 15:57 | 3d574ec | recognition ✓ |
| AMENDMENT_4 | c7f8e491 ✓ | 12-01 10:17 | c787644 (12-01 10:22) | Granite smoke zip downloaded 12-01 11:39 ✓ |
| AMENDMENT_5 | c7c9f247 ✓ | 12-05 11:14 | b171521 (12-05 11:19); draft b01dc1d 12-03 | 2Wiki full run: zip-entry times 09:06 UTC = 14:36 IST; folder unzipped 14:38; RESULTS_MIXED 20:46 ✓. Pilot (RESULTS_MIXED_PILOT) came before the freeze, as A5 states (no repair number in the pilot). |
| AMENDMENT_6 | 723f0dc9 ✓ | 12-05 15:36 | 9206ab4 (12-05 20:46) | LCB full run: LCB_RUNS.zip 22:47; RESULTS_LCB 23:35 ✓. The LCB pilot was unzipped 14:38, before the freeze (pilot only). |
| AMENDMENT_7 | 5356ff90 ✓ | 12-09 11:31 | 3897fbb (12-09 11:37) | **Stored data (older by design).** RESULTS_CONVERSION 12:02 ✓; A7 states no A7 number existed before the freeze. |
| AMENDMENT_8 | d529366c ✓ | 12-10 02:53 | dc18941 (12-10 03:53) | Qwen3 full zips 12-10 08:26–08:27; RESULTS 08:39 ✓. Pilot (531e65d, 02:26) before freeze, as A8 states. |
| AUDIT protocol | f8948f22 ✓ (full value item 22) | 12-10 08:42 | c9c497d (09:10) | labels / result 9f3e890 11:07 ✓ |

The order is shown at commit and zip-time level only. Run configs store no generation timestamp, so the GPU run times themselves cannot be checked here.

## FAILs and fixes for the paper

1. **Item 9, prompt test.** Do not credit Step-Back with the accuracy gain.
   * The 64 → 68% (Qwen2.5 trivia, 200 controls) is **recall**.
   * Step-Back gives 65.5%, is below cot accuracy in 3 of 5 cells, and repairs less than cot on Qwen2.5 trivia: −11 [−19, −4] and −13 [−20, −6].
   * Keep the rule verdict as printed: "better prompts do not close the gap".
2. **Item 15, Amendment 8 gates.** "98.03% valid / 1.96% truncation" are **full-run** gate extremes (gsm8k think; RESULTS_QWEN3_THINK_VS_COT.md:15).
   * The pilot's arms other than CRUXEval think had valid ≥ 97.81% and truncation ≤ 0.31%.
   * CRUXEval think had 75.94% / 24.06% and was dropped.
   * Relabel accordingly.
3. **Item 24, abstention shift.** The largest shift from dropping the 446 abstention-like judge accepts is **1.7 pp** (Qwen3 PopQA CoT arm repaired). Say "≤ 1.7 pp", or "≤ 0.4 pp on every headline d / H8 value".
4. **Wording fixes:**
   * **Item 3:** "Llama code 15" = **15 selected** (split-half), 54 UW.
   * **Item 5:** with the main grader and MT rounding, the break range is **47–90**; "46" uses the v2 row.
   * **Item 25:** state that FA 3.8% = 3 / 79 hand-incorrect TriviaQA rows (n = 150). It is not an accept-precision and not comparable to the audit FA of 70–72.5%.
   * **Item 26:** "the judge adds 7–10 pp" holds for TriviaQA only (PopQA 0.5–2.8, 2Wiki 4.9–7.6).
   * **Item 13:** say the 12.45 is a macro of per-task medians; the plain median is 15 of 16.
   * **Item 17:** 99.1% / 90.4% are derived (228 / 230, 208 / 230), not printed.
5. **Reproducibility (not a value error):**
   * M/AUDIT_QWEN3_TRIVIA_CLUSTER_EXPLORATORY.md line 3 and the script's default `--labels` point to `qwen3_trivia_blind_audit.csv` in the project root, which no longer exists. The labelled file is `mechanism/qwen3_trivia_blind_audit_LABELLED.csv` (tracked, 9f3e890). With that path the results reproduce exactly.
   * The frozen scorer's default `--labels` (the blank blind sheet) also needs the explicit path.
6. **Commit before handoff (owner's decision):**
   * GRADER_CHECKS_EXPLORATORY.{md,json,py} are untracked, but items 12 (v2 / v1), 24 and 26 cite them.
   * runs_combined/qwen3_full/A/ and B/ (A8 run folders, untracked) hold the data behind A8.
