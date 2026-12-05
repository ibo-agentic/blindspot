# DECISION RULES: amendment 6 (LiveCodeBench code execution, hypothesis H3) — **DRAFT, NOT FROZEN**

Drafted 2026-12-02, **before any LiveCodeBench run** (no pilot, no GPU run, no LiveCodeBench code written). The H3 text was first drafted inside amendment 5 and moved here; its easy-to-hard trend test was replaced by the gap test below on the owner's instruction.
* **Status:** a draft. Nothing here is binding until it is frozen.
* **Freezing means:** the sha256 and time of this file are recorded in `DECISION_RULES_AMENDMENT_6.sha256.txt`, and the sha256 of the analysis script (`lcb_analysis.py`, not yet written) is added to `ANALYSIS_SCRIPTS.sha256.txt`, both **before** the first LiveCodeBench run. **No hash file exists yet.**
* **Independent of amendment 5:** H1 and H2 (the mixed task) do not use LiveCodeBench, and this amendment does not change them. Either can be frozen and run first.
* **Unchanged:** `DECISION_RULES.md` and amendments 1-5 (5 is itself a draft).
* **Scoping, licence, item counts, cost:** `LCB_EXEC_SCOPING.md`; combined GPU estimate: `MIXED_TASK_PLAN.md` section 8.

## Hypothesis

### H3 (secondary): LiveCodeBench code execution repairs above trivia

**H3: the pooled repaired of LiveCodeBench code execution is above each model's own stored trivia repaired (v2+judge).** The ladder of the master table puts computing far above trivia; H3 asks whether a second, independent code-execution task, not written by us and not CRUXEval, also sits above trivia. It is a cross-task comparison (see Limits).

## Data (all pinned before the run)

* **Dataset:** HF `livecodebench/execution-v2`, **commit `ff6ea0e2a638001006ddcc41259eff23a4283fb2`**, file `data/test-00000-of-00001.parquet`, sha256 `c54e4377642f689758c2ee8664457af1b95ba95813a18208003c7a5a1efa410f` (71,483 bytes). **All 479 items** are used: 92 LeetCode problems, contests 2023-05-07 to 2023-11-25. Source difficulty per problem: easy 216 items (38 problems), medium 254 (50), hard 9 (4). The older `livecodebench/execution` is not used (no difficulty field).
* **Licence:** HF tag `cc` (no variant given) and an MIT code repository; **no separate data licence is stated**; the paper must say this and not claim more.
* **Models and runs:** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct; terse `direct` and `cot` (the CRUXEval cot sentence, unchanged), K = 16, T = 0.7, top-p 0.95, seed 0, `seed_mode engine`. Staging as the third family: terse on all 479 items; cot on the items unanimous-wrong on terse samples 1-8 plus 200 seeded controls. The prompt is **our** CRUXEval-style prompt with the item's call expression, not LiveCodeBench's `[ANSWER]` assert format.
* **Grader:** strict, by execution, as CRUXEval: `literal_parse` plus the sandbox comparison `call == predicted literal`. The sandbox needs a variant (full call expression; implicit `typing` / `collections` imports; one item imports `numpy`, which the allow-list blocks). **No item is dropped**: see gate G2.
* **Clusters:** items of one problem are not independent. Every bootstrap on LiveCodeBench items resamples **problems** (`question_id`), never items.

## Selected items and repaired

Exactly as the master table: *selected* = unanimous-wrong on terse samples 1-8 (strict grading); *repaired* = the share of selected items whose cot samples 9-16 are majority-correct minus the same share for terse samples 9-16 (the control), per model.

## H3: definitions and outcomes

* **Reference (stored, not re-run):** each model's **own** stored trivia repaired under **v2+judge** (terse `direct`, the `v2+judge (main)` row of `master_table.md`; for orientation +26 pp Qwen2.5 and +27 pp Llama, with the `direct` terse cell for both).
* **Gap per model:** G_m = repaired(LiveCodeBench, model m) − repaired(trivia v2+judge, model m). **Pooled gap** = the mean of the two models' gaps.
* **CI:** **unpaired bootstrap as the ordering test of `paper_analysis.py`**: LiveCodeBench problems and trivia items are resampled independently in each draw, the selection re-applied in every draw, 2,000 draws, seed 0, percentile. The same LiveCodeBench problems are resampled for both models within a draw.
* **Outcomes** (after the gates; the numbers are always reported):

| outcome | condition |
|---|---|
| **SUPPORTS** | pooled gap's 95% CI lower bound > 0 **and** gap > 0 in each model |
| **PARTIAL** | pooled gap > 0 but the CI crosses 0, **or** at least one model's gap ≤ 0 |
| **FAILS** | pooled gap ≤ 0 |

(A pooled gap > 0 with the CI lower bound > 0 but one model's gap ≤ 0 is PARTIAL by the second clause.)

## Gates

* **G1, reasoning check (amendment 4), per model, on the LiveCodeBench cot run:** median cot reply at least 40 tokens **and** at least 50% of replies with at least 40 tokens before the ANSWER line. Failing G1 for either model: **NOT INTERPRETED**; the numbers are still reported.
* **G2, grader on gold outputs:** before any model run, the sandbox grader must **accept 100% of the 479 recorded gold outputs** (each item's gold output, run through the same parse and sandbox comparison as a model answer). Any rejection stops the run; the grader or the sandbox variant is fixed and the check repeated. The item set stays at 479, so a fix is not allowed to drop items; if a rejection cannot be fixed without dropping an item, this amendment must be revised **before** freezing.
* **G3, power:** **at least 30 selected items per model.** Otherwise the outcome carries the label **UNDERPOWERED** and no interpretation sentence below is used.
* **Unfinished cot:** finished-only repair is reported next to every value; it is not used in the rules.

## Exploratory only (no outcome label, not used for any rule)

1. **Repaired by source difficulty:** easy vs medium (selected counts and repaired with problem-bootstrap CI, per model and pooled). **Hard is reported as counts only** (items, problems, selected items per model; **no repaired value** for hard), because the hard label has 9 items in 4 problems.
2. **LiveCodeBench vs CRUXEval:** per model, repaired(LiveCodeBench) − repaired(CRUXEval, stored, strict), unpaired bootstrap as above.
3. Also reported: the sensitivity row without bool outputs (47 items), both models separately, finished-only repair.

## Interpretation, written in advance

Two sentences are fixed now. Each applies only when the gates pass and the outcome is not UNDERPOWERED.

| H3 outcome | what we conclude (the sentence is fixed now) |
|---|---|
| **FAILS** (pooled repaired at or below the trivia level) | "If LiveCodeBench execution repairs at or below the trivia level, we interpret the ladder as **slip vs missing capability (fact or skill), not computing vs facts**." We then describe the ladder by what the model can do (a skill or a fact it lacks) and not by the task type. The pooled gap's CI is reported next to the sentence; if its upper bound is clearly positive the sentence is worded as "does not repair above trivia". |
| **SUPPORTS** (pooled repaired clearly above trivia) | "If LiveCodeBench execution repairs clearly above the trivia level, we interpret the ladder as **computing vs facts**." A second, independent code-execution task confirms the computing side of the master table's ordering; we do not claim this proves the mechanism. |
| **PARTIAL** | Neither sentence is used. We report that LiveCodeBench lies above trivia in the pooled estimate but not clearly (or not in both models), and the ladder claim stays as H2 of amendment 5 and the master table state it. |
| **UNDERPOWERED, or NOT INTERPRETED (G1)** | No interpretation; the numbers are reported. |

## Limits, stated in advance (they go into the paper next to the result)

1. **Cross-task comparison:** LiveCodeBench and trivia differ in task, items, answer format (literal vs entity) and grader; H3 does not hold these fixed. The exploratory difficulty split is the only within-task comparison and has no power on hard items.
2. **One platform (LeetCode)** and a **contamination risk**: the contests (2023) predate both models' training cut-offs.
3. **Source difficulty** is the platform's label, not a measure of difficulty for a 7B-8B model; "hard" has 9 items and is never analysed as a stratum.
4. **Clustering:** 92 problems, so the effective sample is much smaller than 479 items.

## Still open before freezing

*(Updated 2026-12-05.)* The files are built and tested: the `exp1.py` task `lcbexec`, `lcb_analysis.py`, the tests, `exp1_LCB_PILOT.ipynb` and `exp1_LCB.ipynb`, and the dataset folder `kaggle_upload/blindspot-lcb/`. G2 has been run on CPU: 479 of 479 gold outputs accepted and the shuffled-wrong control rejected 479 of 479 (`lcb_gold_check.md`). No model has been run on LiveCodeBench. Still open:

1. **The LiveCodeBench pilot** (100 items per model: valid %, selection rate, reasoning check only) has not been run.
2. **Recording at freezing:** the hash file of this amendment, and the sha256 of `lcb_analysis.py` in `ANALYSIS_SCRIPTS.sha256.txt`, **before** the full run; then rebuild `exp1_LCB.ipynb`.
3. **Text to settle before freezing:** the sandbox allow-list (`bisect, collections, functools, heapq, itertools, math, numpy, operator, typing`, with implicit imports; it is in `exp1.py` and the pool header but not in this text), and what "clearly positive" means in the FAILS wording rule (`lcb_analysis.py` uses: CI upper bound > 0).
4. Whether the stored trivia reference should use the `direct` terse cell for Qwen2.5 (as written) or `default`: the master table has both (+26 and +24 pp).
