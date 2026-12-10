# DECISION RULES: amendment 8 (Qwen3-8B: native thinking vs CoT prompting) — FROZEN WHEN COMMITTED

Drafted 2026-12-10 from `DECISION_RULES_AMENDMENT_8_DRAFT.md` (kept, not deleted). **Written before any Qwen3 number of this amendment exists.** Only a validity-only pilot has been run (section J); no correctness,
repair, selection, reachability, conversion or lock-in number was computed for Qwen3 under this amendment (the numbers quoted in section 1 are the already published ones).

* **Status:** binding once this file, its `.sha256.txt` and `qwen3_think_vs_cot_analysis.py` are committed. The hashes are in `DECISION_RULES_AMENDMENT_8.sha256.txt` and `ANALYSIS_SCRIPTS.sha256.txt`. The script refuses to run if this file's sha256 differs from the record.
* **Unchanged:** `DECISION_RULES.md`, amendments 1-7 and every existing analysis script. This amendment adds new files and changes none.
* **Status in the paper:** only H8 (rule D) with its gates (rule E) is a pre-registered primary result. F is a sensitivity (no label). G is exploratory and must be labelled exploratory everywhere.

## 1. What is already known (stored runs; quoted exactly from `runs_combined/phase2/master_table.md`, lines 6, 12, 27, 28)

Qwen3-8B, thinking OFF (`direct_nothink`, selection) vs thinking ON (`direct_think`), same one-line prompt, same items. Columns: n sel, consensus broken [95% CI], repaired [95% CI].

| model | task | grader | n sel | consensus broken [CI] | repaired [CI] |
|---|---|---|---|---|---|
| Qwen3-8B | code (direct_nothink) | strict | 230 | -89pp [-93, -85] | +90pp [+87, +94] |
| Qwen3-8B | gsm8k (direct_nothink) | strict | 419 | -87pp [-90, -84] | +94pp [+91, +96] |
| Qwen3-8B | trivia (direct_nothink) | v2+judge (main) | 213 | -70pp [-77, -63] | +36pp [+30, +43] |
| Qwen3-8B | trivia (direct_nothink) | v2 (sensitivity) | 342 | -63pp [-68, -58] | +27pp [+22, +32] |

**Not computed for Qwen3-8B, and unknown:** anything involving the CoT-prompting arm (`cot_nothink`); anything for PopQA; conversion, reachability, correct-sample bins and lock-in for any Qwen3 arm. The stored runs have no Qwen3 run with the CoT prompt and thinking off,
and none for PopQA. The pilot (section J) showed validity only.

## A. Scope

* **Model:** `Qwen/Qwen3-8B` only.
* **Arms** (same item ids in all three):

| arm | prompt | `enable_thinking` | exp1 style | max new tokens |
|---|---|---|---|---|
| terse (selection on samples 1-8, fresh control = samples 9-16) | one-line terse prompt | off | `direct_nothink` | 96 |
| native thinking | the same one-line terse prompt | on | `direct_think` | 2048 |
| CoT prompting | the CoT prompt used for Qwen2.5 / Llama | off | `cot_nothink` | 2048 |

* **Tasks:** code and gsm8k (computing); trivia and popqa (facts). **CRUXEval is dropped:** the pilot showed 24.06% of native-think replies truncated at the 2048-token cap (valid 75.94%), which would bias the computing think arm downward. Strings and lists are not included.
* **Settings, all runs:** K = 16, temperature 0.7, top-p 0.95 (fixed in `exp1.py`), seed 0, seed mode engine, max new tokens as in the table. vLLM version is recorded per run (`sample_config.json`; the stored runs used 0.34.0, the pilot 0.35.0) and reported.
* **exp1.py:** new runs use the derived `kaggle_upload/blindspot-qwen3/exp1.py`, sha256 `c88ace49075abf6fdf49fa269a071730b4dadf69e0514a3b7af0412ce85c8afe` (= the repository's `exp1.py` `61fce6a6...` plus the one prompt style `cot_nothink`, see section I). The stored runs were made with `e7be16abb16fe1a00721339442ac30e7ff8998633a5acfcc77aa30135a970ba4`.

## B. Staging

* **Stored, reused (no GPU):** code, gsm8k and trivia `direct_nothink` and `direct_think` (all items: code 800 of the 2000-item list, gsm8k 1319, trivia 2000). The stored think runs are used only for the items of the analysis set (below).
* **New runs:** popqa `direct_nothink` on all 2000 items of the seed-0 list; popqa `direct_think` and `cot_nothink` on the staged items; `cot_nothink` on the staged items of code, gsm8k and trivia.
* **Staged items** = the items unanimous-wrong on terse samples 1-8 (`exp1._selected` under the v2 / strict grader without judge, as `exp1.py stage_ids` does; this is a superset of the main-grader selection, because the judge can only turn a wrong answer into a correct one) plus **200 random control items per task**.
  The controls are drawn with the fixed seed **0**: `random.Random(0).sample(all item ids of the terse run in row order, 200)` (`stage_ids --seed 0 --n_control 200`). The same staged id file is used for the think and the CoT run of a task.
* **Analysis set** of a task = the items present in all three arms (terse, think, CoT). The analysis refuses to run if an item selected on terse samples 1-8 (v2) is missing from the think or CoT run (staging incomplete).

## C. Graders and definitions (exactly as the main paper)

* **Graders:** strict re-parse of the stored texts for code and gsm8k; **v2 + judge (main)** and **v2 (sensitivity)** for trivia and popqa, via `exp1._keys_for` of the repository `exp1.py` (grading functions identical to the derived file).
* **Judge:** the same model and pipeline as the main paper: Llama-3.1-8B-Instruct, prompt version v2, vLLM, `exp1.py judge_trivia` in pairs mode (`--pair_subset all`). It judges every distinct (item, normalized answer) pair that the v2 grader calls wrong. The earlier cache (71,445 pairs, `judge_cache.json` of `runs_JUDGE`, which already contains the stored Qwen3 trivia answers)
  is passed as `--prev_judge_cache`, so only new pairs are judged (session A of section K does this for the new popqa and trivia runs). **How `judge_ok` is filled:** the analysis builds `{item key: set of normalized answers whose verdict is "correct"}` from the old cache united with the new one and passes it as `judge=` to `exp1._keys_for`, which puts it into the item's
  `meta["judge_ok"]`; `trivia_parse` then returns the item's truth key for an answer in that set (including the 120-character-prefix condition of the repository `exp1.py`). A verdict "incorrect" or "ambiguous", or no verdict, leaves the answer wrong. The number of wrong answers on selected items with no verdict is reported (judge coverage), not gated.
* **Selected / consensus broken / repaired / low-valid / fates:** `exp1._selected`, `exp1._fate` (strict plurality, low_valid below the main-paper minimum), `exp1.split_half_arrays` with the half "b": repaired = majority-correct share on samples 9-16 of the arm minus the same on the terse control samples 9-16, over the selected items;
  consensus broken = drop in the still-unanimous-wrong share. Computed by `conversion_analysis.build_cell` / `repaired`, imported unchanged.
* **Bootstrap:** 2000 draws, seed 1, items resampled by `group` within each task (one resample per task and draw, shared by the think and CoT arms: paired), 95% percentile interval. A draw in which a task has no selected item is dropped from the interval.

## D. Primary hypothesis H8 and decision rule

* **H8:** native thinking repairs facts more than computing, beyond what CoT prompting does. For each task t: d_t = repaired(`direct_think`) - repaired(`cot_nothink`) on the same selected items (pp).
  **Facts** = mean(d_trivia, d_popqa); **Computing** = mean(d_code, d_gsm8k). **H8 statistic = Facts - Computing**, with its bootstrap 95% CI.
* **Label** (only after the gates of rule E pass): **"native thinking repairs facts beyond CoT prompting"** if the CI lower bound > 0; **"reverse"** if the CI upper bound < 0; **"no extra effect shown"** otherwise (including a bound exactly 0). NaN anywhere -> NOT EVALUABLE. Descriptive, not causal.

## E. Gates (checked before the label is reported)

* **Every arm in every task** (terse, think, CoT; all four tasks): valid-answer rate >= 90% and truncation rate (share of samples hitting the token cap, `finish == "length"`) <= 5%, over all 16 samples of every item of the analysis set. A sample is valid when the parser returns an answer (the stored parser: an unclosed think block and a truncated sample are invalid).
* **Every task:** >= 30 selected items.
* **If any gate fails** the label is **NOT EVALUABLE** for H8, the failing gate is reported by name, and **no rescue analysis counts as primary** (no re-selection of items, no exclusion of the failing arm, no other threshold).

## F. Sensitivities (reported, no label)

Finished-only repaired (items where neither arm is low-valid); the v2 grader (no judge) for trivia and popqa; d_t per task with CIs.

**Added before any full-run data existed (2026-12-10, before this amendment was first committed):** computing repair under native thinking is already known to be near ceiling (+90 and +94 pp, section 1), so H8 could be positive through a ceiling effect alone
(computing cannot gain much over CoT prompting if CoT prompting is also near ceiling). Two further sensitivities, no label; **H8, its gates and its label are unchanged:**

* **Pooled d:** d_facts = mean(d_trivia, d_popqa) and d_computing = mean(d_code, d_gsm8k), each with its bootstrap 95% CI (the same paired draws as H8).
* **Headroom-adjusted H8:** for each task, headroom h_t = 100 - repaired(`cot_nothink`) in pp, and a_t = d_t / h_t (reported as % of the headroom, 100 x d_t / h_t). Adjusted H8 = mean(a_trivia, a_popqa) - mean(a_code, a_gsm8k), with the CI from the same paired draws.
  A task is **unstable** if h_t < 5 pp in the point estimate or in more than 5% of the bootstrap draws; it is reported as unstable, and the adjusted value is given without it (the group mean over its remaining task; NaN if a group has none). The value with all tasks is shown for reference only.
  A draw with h_t <= 0 for a kept task is dropped from that interval.

## G. Exploratory (reported and labelled EXPLORATORY; not a frozen rule)

For the think and the CoT arm: reachability, conversion among reachable items, correct-sample bins and lock-in, defined as in amendment 7 and `conversion_bins_exploratory.py`: reachable = at least 1 of the arm's 16 samples correct; converted = strict plurality correct on all 16 with at least 12 valid;
conversion = converted / reachable; bins by the number of correct samples (1-2, 3-5, 6-9, 10-16; bins with fewer than 10 items marked); lock-in = samples giving the original unanimous wrong answer, with the median share and the conversion rate per bin. Per task, and pooled as Facts / Computing (mean of the two tasks) with the think - CoT difference and bootstrap CIs.

## I. Implementation notes (from the draft, kept)

* `cot_nothink` is a new exp1 prompt style: the ordinary `cot` prompt with the Qwen3 template switch `enable_thinking=False` and a **2048-token** cap. (The existing `cot` style on Qwen3 would leave the template default, thinking on.)
* **Token cap:** the Qwen3 CoT arm uses 2048 new tokens, the same as the think arm, whereas the Qwen2.5 / Llama `cot` runs used 1024: the arms should differ only in the prompt and the thinking switch, so a cap cannot truncate one arm more than the other.
* **Which exp1.py (decided):** the derived `kaggle_upload/blindspot-qwen3/exp1.py` is kept and is NOT merged into the repository's `exp1.py` (which stays unmodified; the hashes pinned by earlier tests and notebooks remain valid). `qwen3_exp1_patch.py` derives it by exactly three edits; `test_qwen3_pilot.py` checks that all old styles and tasks give identical steps.
* **Comparison with the code that made the stored runs** (`e7be16abb16f...`, found at `run-pilot-results/unzipped_S1/exp1.py`, `unzipped_S2/exp1.py`): for `direct_nothink` / `direct_think` the prompt text, `apply_prompt_style`, the chat-template call (`enable_thinking` True / False), the sampler (top-p 0.95, canary), the argparse defaults, the token caps (96 / 2048)
  and the answer parser (`<think>` handling) are the same, and re-building the item lists with the derived file reproduces the stored rows exactly (id, system, user, truth, style, thinking) for code 800, gsm8k 1319 and trivia 2000. Differences that do not affect sampling or parsing: `--ids_file` and two extra `sample_config.json` fields; two extra `parse_answer` branches for other tasks;
  one extra accepted-answer condition in `trivia_parse` (`n[:120] in judge_ok`, relevant only when judge decisions are present, i.e. at grading); more tasks and styles in the tables.

## J. The pilot (validity only; not reused)

`exp1_QWEN3_PILOT` on Kaggle (40 PopQA and 40 CRUXEval items on three arms, 40 TriviaQA items on the CoT arm; K = 16) reported only validity (`runs_combined/mechanism/RESULTS_QWEN3_PILOT.md`). Findings that set this plan: CRUXEval native thinking 75.94% valid and 24.06% truncated at 2048 tokens (dropped, rule A);
every other arm >= 97.8% valid and <= 0.31% truncated; the CoT arm (`cot_nothink`, 2048 tokens) was 0% truncated and reasons (median 99-354 tokens, answer-only 0%); no correctness number was computed. Pilot samples are not part of any analysis.

## K. Notebooks and GPU time (two independent Kaggle sessions)

Both use the dataset `kaggle_upload/blindspot-qwen3/` (files and sha256 in its `MANIFEST.txt`, checked in the first cell with the amendment hash; the notebooks refuse to run if anything differs) and write `runs_QWEN3_FULL_A.zip` / `runs_QWEN3_FULL_B.zip`. **Session B does not use any output of session A** (and the reverse); each stages its own items from the stored terse runs shipped in the dataset.

| notebook | content | time estimate (pilot-based) |
|---|---|---|
| `exp1_QWEN3_A.ipynb` (facts) | popqa terse (all 2000), stage ids, popqa think and CoT on the staged items; trivia stage ids and CoT on the staged items (342 + 200); Llama-3.1-8B judge on the new wrong pairs (needs HF_TOKEN) | about 3.4 h |
| `exp1_QWEN3_B.ipynb` (computing) | code and gsm8k stage ids and CoT on the staged items (230 + 200, 419 + 200) | 2.3 - 6.1 h |

Estimates from `qwen3_gpu_estimate_plan.py` (measured pilot seconds per item; popqa selected = 150 assumed, trivia 342 and code / gsm8k 230 / 419 from `master_table.md`). The time guard of both notebooks is 11 h; re-running resumes. After both sessions, unzip both into `runs_combined/qwen3_full/` (judge cache at `runs_combined/qwen3_full/judge/judge_cache.json`) and run `qwen3_think_vs_cot_analysis.py`.

## L. Analysis script

`runs_combined/mechanism/qwen3_think_vs_cot_analysis.py` (tested on synthetic data only, `test_qwen3_think_vs_cot.py`, before any result). It refuses to run if this file's sha256 differs from `DECISION_RULES_AMENDMENT_8.sha256.txt`, if any run differs from the settings of rule A (model, K, T, seed, seed mode, token cap, exp1.py hash, prompt style),
if two runs exist for one (task, arm), if a run is missing, or if the staging is incomplete. It writes `RESULTS_QWEN3_THINK_VS_COT.md/.json`. It imports `conversion_analysis.py` (amendment 7, frozen) unchanged.

## M. Not decided here

No multiple-comparison correction is applied (H8 is the single primary statistic). If a gate fails the plan is not rescued inside this amendment; a new amendment would be needed. The popqa selected count (150) and the judge time (0.5 h) in the time estimate are assumptions.
