# DECISION RULES: amendment 6 (LiveCodeBench code execution, hypothesis H3) — **FROZEN**

Drafted 2026-12-02, completed with the owner's decisions of 2026-12-05 and **frozen on 2026-12-05, after the LiveCodeBench pilot and before any LiveCodeBench full-run output**. The H3 text was first drafted inside amendment 5 and moved here; its easy-to-hard trend test was replaced by a gap test on the owner's instruction.

* **Status:** binding.
* **Freezing record:** the sha256 and time of this file are in `DECISION_RULES_AMENDMENT_6.sha256.txt`, and the sha256 of `lcb_analysis.py` in `ANALYSIS_SCRIPTS.sha256.txt`, both recorded **before** the full-run notebook is started. `exp1_LCB.ipynb` refuses to run unless the hash matches.
* **Done before freezing:** the `exp1.py` task `lcbexec`, `lcb_analysis.py`, the tests, both notebooks, the dataset folder, the gold-output check (G2) on CPU, and the pilot (`RESULTS_LCB_PILOT.md`: valid %, selection rate and reasoning check only; no broken, repaired or cot fate was computed). No LiveCodeBench full run exists.
* **Independent of amendment 5:** amendment 5 is frozen; H1 and H2 do not use LiveCodeBench and this amendment does not change them. The 2Wiki full run of amendment 5 had been run when this was frozen; its results file was not opened in preparing this amendment.
* **Unchanged:** `DECISION_RULES.md` and amendments 1-5.
* **Scoping, licence, item counts:** `LCB_EXEC_SCOPING.md`.

## Model: Qwen2.5-7B-Instruct only (decided 2026-12-05, after the pilot)

**Reason:** in the pilot Llama-3.1-8B-Instruct was unanimous-wrong on terse samples 1-8 for **1 of 100** items (about 5 selected expected of 479), far below the 30-item gate. No broken or repaired value was computed in the pilot, for either model.

Pilot quantities, descriptive only (100 items per model):

| quantity | Qwen2.5-7B | Llama-3.1-8B (not run further) |
|---|---|---|
| valid terse / cot | 97.9% / 94.5% | 100.0% / 88.6% |
| unanimous-wrong, terse 1-8 (strict) | 21 of 100 | 1 of 100 |
| reasoning check | pass | pass |

## Hypothesis

### H3 (secondary, single-model): LiveCodeBench code execution repairs above trivia

**H3: for Qwen2.5-7B-Instruct, the repaired of LiveCodeBench code execution is above its own stored trivia repaired.** The ladder of the master table puts computing far above trivia; H3 asks whether a second code-execution task, not written by us and not CRUXEval, also sits above trivia. It is a cross-task comparison on one model (see Limits).

## Data and run (pinned)

* **Dataset:** HF `livecodebench/execution-v2`, **commit `ff6ea0e2a638001006ddcc41259eff23a4283fb2`**, file `data/test-00000-of-00001.parquet`, sha256 `c54e4377642f689758c2ee8664457af1b95ba95813a18208003c7a5a1efa410f` (71,483 bytes). **All 479 items** are used, the 100 pilot items included: 92 LeetCode problems, contests 2023-05-07 to 2023-11-25. Source difficulty: easy 216 items (38 problems), medium 254 (50), hard 9 (4).
* **Item pool:** `lcb_pool.json` sha256 `8d96a1a619407e90d1ee73f734f892672f0f8814c4baf0ec90d4e3c53654d8e5`.
* **Code:** `exp1.py` sha256 `61fce6a66d963a8e5f6132205e26a90742802dc7b8bd3a5546dba5577ae253c4` (the same file as the pilot).
* **Licence:** HF tag `cc` (no variant given) and an MIT code repository; **no separate data licence is stated**; the paper must say this and not claim more.
* **Model and runs:** Qwen2.5-7B-Instruct; terse `direct` and `cot` (the CRUXEval cot sentence, unchanged), K = 16, T = 0.7, top-p 0.95, seed 0, `seed_mode engine`. Terse on all 479 items; cot on the items unanimous-wrong on terse samples 1-8 plus 200 seeded controls. The prompt is **our** CRUXEval-style prompt with the item's call expression, not LiveCodeBench's `[ANSWER]` assert format.
* **Grader:** strict, by execution, as CRUXEval: `literal_parse` plus the sandbox comparison `call == predicted literal`. **No item is dropped** (gate G2).
* **Sandbox allow-list, exactly:** `bisect`, `collections`, `functools`, `heapq`, `itertools`, `math`, `numpy`, `operator`, `typing`. These are the modules the 479 items need and no others (static analysis recorded in the pool header): `numpy` is the only third-party one (1 item), `bisect` is used without an import by 2 items. The names the benchmark's harness supplies implicitly are those of `exp1.LCB_PREAMBLE`. The CRUXEval allow-list is unchanged.
* **Clusters:** items of one problem are not independent. Every bootstrap on LiveCodeBench items resamples **problems** (`question_id`), never items.

## Selected items and repaired

As the master table: *selected* = unanimous-wrong on terse samples 1-8 (strict grading); *repaired* = the share of selected items whose cot samples 9-16 are majority-correct minus the same share for terse samples 9-16 (the control).

## H3: definitions and outcomes

* **Trivia reference (stored, not re-run):** Qwen2.5-7B-Instruct's own stored trivia repaired under **v2+judge**, terse **`direct` cell** (the `v2+judge (main)` row of `master_table.md`; +26 pp).
* **Gap:** G = repaired(LiveCodeBench, Qwen) − repaired(trivia v2+judge, Qwen `direct`).
* **CI:** unpaired bootstrap as the ordering test of `paper_analysis.py`: LiveCodeBench problems and trivia items are resampled independently in each draw, the selection re-applied in every draw, 2,000 draws, seed 0, percentile.
* **"Clearly positive" means: the 95% CI lower bound is > 0.**
* **Outcomes** (after the gates; the numbers are always reported). **H3 can never be SUPPORTS:**

| outcome | condition |
|---|---|
| **UNDERPOWERED** | fewer than 30 selected items. Replaces the other outcomes |
| **FAILS** | gap ≤ 0 |
| **PARTIAL (single-model)** | gap CI lower bound > 0 |
| **INCONCLUSIVE** | gap > 0 but the CI crosses 0 (lower bound ≤ 0) |

## Gates

* **G1, reasoning check (amendment 4), on the Qwen LiveCodeBench cot run:** median cot reply at least 40 tokens **and** at least 50% of replies with at least 40 tokens before the ANSWER line. Failing: **NOT INTERPRETED**; the numbers are still reported.
* **G2, grader on gold outputs:** the sandbox grader must **accept 100% of the 479 recorded gold outputs** and reject the shuffled-wrong-output control. Checked on CPU (479 of 479 accepted, 479 of 479 rejected, `lcb_gold_check.md`) and again by the notebook before any model starts. A failure stops the run. No fix may drop items.
* **G3, power:** at least **30 selected items**. Otherwise **UNDERPOWERED**.

## Pre-specified sensitivity row

* **Finished-only repaired** (the same definition as amendment 5 and the main paper): the **selected items whose cot fate is not `low_valid`**, with the **control on the same items**. Applied to the LiveCodeBench items and to the stored trivia arrays alike. The same gates apply. It does not change the primary verdict.

## Exploratory only (no outcome label, not used for any rule)

1. **Repaired by source difficulty:** easy vs medium (selected counts and repaired with problem-bootstrap CI). **Hard is reported as counts only**, because the hard label has 9 items in 4 problems.
2. **LiveCodeBench vs CRUXEval:** repaired(LiveCodeBench) − repaired(CRUXEval, stored, strict, Qwen `default` cell), unpaired bootstrap as above.
3. The H3 gap without bool-valued answers (47 items).

## Interpretation, written in advance

A sentence applies only when gates G1 and G2 pass and the outcome is not UNDERPOWERED. The phrases are fixed now.

| H3 outcome | what we conclude |
|---|---|
| **PARTIAL (single-model)**, i.e. the CI lower bound is > 0 | "single-model evidence consistent with computing vs facts" |
| **FAILS** | "slip vs missing capability (fact or skill)" |
| **INCONCLUSIVE**, **UNDERPOWERED** or **NOT INTERPRETED** | neither sentence; the numbers are reported |

## Limits, stated in advance (they go into the paper next to the result)

1. **One model.** Nothing is claimed about Llama-3.1-8B or about models in general.
2. **Cross-task comparison:** LiveCodeBench and trivia differ in task, items, answer format (literal vs entity) and grader; H3 does not hold these fixed.
3. **One platform (LeetCode)** and a **contamination risk**: the contests (2023) predate the model's training cut-off.
4. **Source difficulty** is the platform's label, not a measure of difficulty for a 7B model.
5. **Clustering:** 92 problems, so the effective sample is much smaller than 479 items.
6. **Decided after the pilot:** the restriction to one model and the single-model outcome scale were set after seeing the pilot's valid and selection rates (never a repaired value).

## Open items

None. Any later change is a new amendment.
