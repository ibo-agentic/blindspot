# LiveCodeBench code execution: scoping for hypothesis H3 of amendment 6 (not run)

Written 2026-12-02. **Scoping only: nothing was run on a GPU, no model output exists, nothing was committed, no frozen file was changed.**
* **What was done:** public dataset metadata (HF API, GitHub LICENSE / README / prompt file), and the 71 KB execution parquet read in the session scratchpad (not in the repo) to count items and inspect fields. All numbers below are measured on that file, except where marked *not verified*.
* **Written for:** the project owner, who freezes (or edits) `DECISION_RULES_AMENDMENT_6.md`, the draft that holds H3 (moved out of amendment 5 on 2026-12-02; H3 is now a gap test against trivia, not a difficulty trend).
* **Not done:** the recorded outputs were **not** re-executed in our sandbox. A test run of every item in an adapted sandbox was blocked by the session's permission rules (it would execute code from a downloaded dataset), so the grader fit below is based on parsing and reading only. That run is a required first step (section 4).

## 0. Summary

* **Usable now:** `livecodebench/execution-v2`, **479 items from 92 LeetCode problems**, all with source difficulty. No AtCoder in this set.
* **Fit with our pipeline:** good. Outputs are Python literals (all 479 parse with `ast.literal_eval`; `literal_parse` round-trips all 479), inputs are call expressions. The CRUXEval grader needs a small variant (full call expression instead of `f(<input>)`, implicit imports).
* **Main problem for H3: there are only 9 "hard" items** (4 problems; 216 easy, 254 medium). With a selection rate of 5-30%, the hard stratum will have about 0-5 selected items per model. A difficulty trend therefore cannot be read on the hard label; amendment 6 reports hard as counts only and the difficulty split (easy vs medium) as exploratory. Section 2 records the options considered before that decision.
* **Contamination:** the contests are May-Nov 2023, before the training cut-offs of both models. The benchmark's contamination-free design does not apply to Qwen2.5 and Llama-3.1.
* **Cost:** about **1.5-2.9 GPU hours (central 2.0 h)** for both models, terse + cot, K = 16, staged like the third family. No judge (graded by execution). Combined with the mixed task: `MIXED_TASK_PLAN.md` section 8.

## 1. The dataset

| | |
|---|---|
| **HF dataset id** | `livecodebench/execution-v2` (config `default`, split `test`, one parquet file, 71,483 bytes) |
| **Version** | commit `ff6ea0e2a638001006ddcc41259eff23a4283fb2` (last modified 2024-11-26; created 2024-04-11). Pin this commit. |
| **Older version** | `livecodebench/execution` (479 rows, last modified 2024-03-12): **same 479 rows but without `question_id`, `contest_id`, `contest_date`, `difficulty`**, and no licence tag. Not suitable: no difficulty. |
| **Licence** | HF tag `license: cc` (no version or variant given, so not a precise licence). The code repository `LiveCodeBench/LiveCodeBench` is **MIT** (LICENSE file, GitHub reports `MIT`). The data card states no separate licence. The items are LeetCode contest code and inputs, so the original problem text is not included; the paper must say "licence tag `cc`, repository MIT" and not claim more. **Confirm before the paper cites it.** |
| **Items** | **479** (`numsteps` 497-996, median 627) from **92 distinct problems** (`question_id`); 5.2 items per problem on average, at most 6 |
| **Fields** | `question_id`, `id` (`sample_<n>`), `function_name`, `code`, `input` (call expression), `output` (literal), `numsteps` (execution trace steps), `problem_id`, `contest_id`, `contest_date`, `difficulty` |
| **Source difficulty kept?** | **Yes, per item** (consistent within a problem): **easy 216 items (38 problems), medium 254 (50), hard 9 (4)** |
| **Platform kept?** | Only through `contest_id`, and **all 479 are LeetCode** (302 `weekly-contest-*`, 177 `biweekly-contest-*`). **No AtCoder or Codeforces item** is in the execution set. (The generation set `livecodebench/code_generation_lite`, licence tag `cc`, has all three platforms but no execution items.) |
| **Release dates** | `contest_date` 2023-05-07 to 2023-11-25 (monthly counts: May 62, Jun 69, Jul 86, Aug 74, Sep 80, Oct 60, Nov 48). The generation set's releases v1-v6 reach to Apr 2025, but the execution set has **not been extended**. |
| **Code size** | 2-21 non-empty lines (median 10; easy median 8, medium 12, hard 15) |
| **Answer types** | int 353 (73.7%), bool 47 (9.8%), str 42 (8.8%), list 37 (7.7%); longest output 46 characters |

## 2. The hard-stratum problem (history: options considered before amendment 6)

* **Only 9 hard items in 4 problems.** The unanimous-wrong selection keeps a fraction (our stored CRUXEval rates: Qwen2.5 4%, Llama 7% of items; LiveCodeBench is harder, so assume 5-30%). Expect **0-5 selected hard items per model**, against a 20-pooled-items rule (the earlier trend-test draft; no longer used).
* **Items are clustered:** 92 problems, so the bootstrap must resample **problems**, not items; the effective sample is much smaller than 479.
* **Options (the owner decides):**
  1. **Merge medium + hard** as the "upper" stratum (263 items, 54 problems) and test easy vs upper. This was the fallback in the earlier trend-test draft; it is not in amendment 6. A LeetCode medium is not "hard", so the sentence "hard items repair at or below the trivia level" then reads "upper-difficulty items", and the paper must say so.
  2. **Use a continuous difficulty axis available for every item**: `numsteps` (trace length) or code length tertiles. Not a source label, so it is exploratory.
  3. **Extend the set** with hard items: build execution items from the generation set's hard problems. This needs a reference solution and test inputs, which the generation set does not store (hidden tests are encoded), so it is a new dataset, not a scoping step. Not recommended now.
  4. **Do not run H3** and keep the difficulty check on the stored computing cells (`runs_combined/checks/DIFFICULTY_CHECK.md`) as the only evidence.

## 3. Fit with our code

| piece | fit | what is needed |
|---|---|---|
| **Answer parsing** `literal_parse` + `py_canon` | Fits. All 479 recorded outputs round-trip. | Nothing. |
| **Answer format** | Our CRUXEval prompt asks for `ANSWER: <python literal>`. LiveCodeBench's own prompt asks for `assert <call> == <literal>` inside `[ANSWER]` tags. Use ours (same as the stored computing cells); do **not** mix formats. | A new task name (`lcbexec`) with the loader and prompt. |
| **Prompt format** | LiveCodeBench: few-shot `[PYTHON] ... assert f(x) == ?? [/PYTHON]`, with a step-by-step variant for cot. Ours: system + user, code in a fence, "The function is called as: ...", terse = one line, cot = the CRUXEval cot sentence, K = 16, T = 0.7. | Prompt text only; the call line becomes the item's full `input` (it already contains the function name). |
| **Sandbox grader** `crux_exec` | Needs a variant. The runner evaluates `f(<input>)` with a function named `f`; here the function has its own name and `input` is already the whole call. Also 318 items use `List[...]` and 35 use `Counter(` etc. without importing them (LiveCodeBench's harness imports them implicitly); 1 item imports `numpy` (blocked by the allow-list); 17 items import something explicitly. | A runner that evaluates the full call and pre-imports `typing`, `collections`, `math`, `heapq`, `bisect`, `itertools`, `functools`, `string`, `re`; the item with `numpy` is dropped or rewritten. |
| **Item verification** | `build_cruxeval` drops items whose recorded output does not reproduce in the sandbox. Same rule needed. | **Run all 479 items through the variant sandbox before any model run (CPU, minutes). Not done in this scoping.** |
| **Boolean outputs** | 47 items (9.8%) have a two-answer space, so "unanimous" and a lucky cot are cheap. | Report the result with and without them as a sensitivity row. |
| **`exp1.py`** | A new task needs a patch (loader, prompt, parse, `--task` choice, report order) as the mixed task did. | New `exp1.py` hash, new notebook; old notebooks keep their pinned hashes. |
| **Selection, repaired, bootstrap** | Unchanged (master-table definitions), except resampling by problem (`question_id`). | `lcb_analysis.py`, hashed before any run. |

## 4. GPU estimate (not measured; from stored timings)

* **Method:** same as `MIXED_TASK_PLAN.md` section 3. Seconds per item from the stored CRUXEval runs (the closest task: a function, an input, a literal answer; `sampling_seconds` and rows in `sample_config.json`), K = 16, 2 x T4, vLLM.
* **Stored s/item (800-item run):** CRUXEval terse Llama 0.82, Qwen 1.85 (the Qwen terse cell had a 384-token cap; `direct` caps at 96, so 0.8 is plausible); CRUXEval cot Qwen 5.16, Llama 9.56.
* **Assumption for LiveCodeBench:** code is longer than CRUXEval functions, so cot and terse times scale by 1.0-1.5 (central 1.2). **This factor is a guess.**
* **Staged like the third family:** terse on all 479 items; cot on the items unanimous-wrong on terse samples 1-8 plus 200 seeded controls. Since 200 controls are 42% of the set, the cot item count is selected + 200, i.e. **250 / 300 / 350** for 50 / 100 / 150 selected items (about 10 / 21 / 31%).

| step | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| model download and load | 5 min | 5 min |
| engine starts (2 x about 80 s) | 3 | 3 |
| terse, 479 items | 6-15 min | 6-14 min |
| cot, 250-350 items (central 300) | 22-45 min (31) | 40-84 min (57) |
| **model total** | **36-68 min (central 48)** | **54-106 min (central 74)** |

* **Total: about 1.5-2.9 GPU hours, central 2.0 h.** No LLM judge (execution grading, CPU). Sandbox verification and grading run on CPU; the cot grading of about 300 items x 16 samples takes a few minutes (the stored CRUXEval grading took several minutes per 800-item run).
* **If the bool items or the numpy item are dropped:** the item count falls by 1-10%; time falls by the same.
* **Option A (cot on all 479, no staging):** Qwen 479 x 5.16 x 1.2 = 49 min, Llama 479 x 9.56 x 1.2 = 92 min; about 2.4 h total. It gives full-set cot accuracy, which the rule does not need.
* **Not verified:** the 1.0-1.5 length factor, the selection rate on this task, and Kaggle quota.

## 5. Risks

* **No hard stratum** (section 2): hard is counts only in amendment 6; the gap test of H3 does not need it.
* **Contamination:** LeetCode contests of 2023 are public and predate Llama-3.1 (knowledge cut-off Dec 2023) and Qwen2.5. The models may have seen the problems and solutions, though not these exact input/output pairs.
* **One platform only** (LeetCode): the "platform" generalisation cannot be tested.
* **Small effective sample** (92 problems) and clustered items.
* **Different task, different items:** the comparison with trivia is across tasks and difficulty scales, as for the other cross-task comparisons.
* **Grader fit unverified** until the sandbox run of all items.
