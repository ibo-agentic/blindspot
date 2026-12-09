# DECISION RULES: amendment 7 (reachability, abstention and settings audit of the repair ladder) — **FROZEN WHEN COMMITTED**

Drafted 2026-12-09. **Zero GPU. Analysis of already-stored samples only.** Written **before any number of this analysis exists**: the script `conversion_analysis.py` has been tested on synthetic data only and has not been run on the stored runs.

* **Status:** binding once this file and `conversion_analysis.py` are committed and pushed. Their sha256 are in `DECISION_RULES_AMENDMENT_7.sha256.txt` and `ANALYSIS_SCRIPTS.sha256.txt`. The script refuses to run if this file's sha256 differs from the recorded one.
* **Unchanged:** `DECISION_RULES.md` and amendments 1-6, and every existing analysis script. This amendment adds a new script and changes none.
* **Why:** a literature check suggests that the repair ladder (computing > TriviaQA > PopQA) may simply track how often the right answer is reachable at all under chain of thought. Test this with rules fixed before any result.
* **Not seen before freezing:** no reachable, conversion, abstention or settings number was computed or looked at. Only file names, the stored run-config key names and the existing master table (already part of the paper) were read to write the rules.
* **Status in the paper (rule E):** every output of this amendment is **exploratory** unless it is produced exactly by the rules below, with this amendment's hash.

## Data and cells (pinned, identical to the existing ordering test of `paper_analysis.py`)

* **Runs:** the roots in `runs_combined/phase2/roots.txt`, loaded with `exp1._discover_runs` and `exp1._terse_cot_pairs`, as in `paper_analysis.py`.
* **Models:** Qwen2.5-7B-Instruct ("Qwen2.5") and Llama-3.1-8B-Instruct ("Llama"). Qwen3-8B has no chain-of-thought arm and is **excluded from A, B and C**; it appears in D.
* **Cells (terse arm that selects the items):**

| task | Qwen2.5 | Llama |
|---|---|---|
| code, strings, lists, gsm8k | `direct` | `direct` |
| CRUXEval | `default` | `direct` |
| TriviaQA | `direct` (primary); `default` (sensitivity row, no label) | `direct` |
| PopQA | `default` | `direct` |

* **Main grader (same as the existing repair numbers):** strict re-parse of the stored texts for the five computing tasks; **v2+judge** for TriviaQA and PopQA (same judge cache and `exp1._keys_for(..., judge=...)` call as `paper_analysis.py`). A sample whose parse is `None` (no valid answer line, truncated, echoed placeholder) is **invalid**.
* **Selected item:** unanimous-wrong on terse samples 1-8 (all 8 valid, identical, wrong), exactly `exp1._selected`.
* **"Computing":** the macro-average over code, strings, lists, gsm8k and CRUXEval (each task counts once), as in the ordering test.
* **Bootstrap (same settings as the ordering test):** 2,000 draws, generator seed 1, percentile 95% interval. In every draw each cell's items are resampled by their `group` field (the bootstrap unit already used for repaired; it is the item itself except where several items share a group), independently per model and task, and the selection is re-applied inside every draw. A pooled value in a draw is the mean of the two models' values of that same draw.

## A. Reachability test

All **stored chain-of-thought samples** of an item are used (K = 16 for the stored runs; the number of samples per item, minimum / median / maximum, and the total over the selected items are reported **per task and model**). Selection uses terse samples only, so no chain-of-thought sample takes part in selecting.

* **Reachable:** at least one stored CoT sample of the selected item is correct under the main grader.
* **Converted:** reachable **and** the correct answer is the **strict plurality** among the valid CoT samples (its count exceeds the count of every other answer), judged by `exp1._fate` on all stored CoT samples with `min_valid` = 0.75 × K = 12 valid samples. (This is the repair definition's plurality rule; it differs from *repaired* in using all 16 samples rather than samples 9-16, and in having no terse control. A selected item with fewer than 12 valid CoT samples is reachable if any sample is correct but cannot be converted.)
* **Conversion rate:** converted / reachable (undefined when a cell has no reachable item).
* **Reported per model and task:** selected items; reachable items and **share reachable** (reachable / selected) with 95% CI; converted items and **conversion rate** with 95% CI.
* **Pooled** (computing, TriviaQA, PopQA): for each model, computing = the macro-average of the five task values, TriviaQA and PopQA each one cell; **pooled = the mean of the two models' values** (each model once, each task once, so that the large selected counts of one model or of gsm8k do not dominate). Pooled share reachable and pooled conversion rate are reported with bootstrap 95% CIs.
* **Sensitivity row (no label effect):** the same on the selected items whose cot fate is not `low_valid` (samples 9-16, `min_valid` 6), the finished-only definition of amendments 5 and 6. And a second row with Qwen2.5 TriviaQA taken from the `default` cell.

## B. Decision rule

For each gap, let the pooled value and its bootstrap interval be as above:

* **G_conv = pooled computing conversion − pooled TriviaQA conversion**, and **G_tp = pooled TriviaQA conversion − pooled PopQA conversion**.
* For each gap separately, the label is:

| condition | label |
|---|---|
| the **lower 95% CI bound of the pooled gap is > 0**, **and** the gap's **point estimate is > 0 in Qwen2.5 and in Llama separately** | **"domain effect beyond reachability"** |
| anything else | **"reachability ladder (no extra domain effect shown)"** |
| a cell of the gap has no reachable item (undefined) | **"NOT EVALUABLE"** (reported; no sentence applies) |

* "The same sign holds in both models" means a **positive point estimate** in each model; each model's own interval is reported but does not enter the label.
* The size and direction of every gap, including a negative one, are always reported next to the label.
* There is **no minimum number of selected items** in this amendment (the rule is stated as given); the selected counts are in the tables, and a cell with few items is visible there.
* **Interpretation, fixed now:** "reachable" is measured on **the same chain-of-thought samples** as the repair outcome. The comparison is therefore **descriptive and not causal**. A "domain effect beyond reachability" label says only that conversion differs across domains among items that were reachable; it does not say why.

## C. Abstention audit

Per model and task (CoT arm exists: Qwen2.5 and Llama; the same cells as above).

* **Broken (existing meaning):** the selected item's cot fate (samples 9-16, `exp1._fate`, `min_valid` 6) is **not `still_uw`**. This counts a `low_valid` item as broken, as the existing "consensus broken" column does. The **broken rate** of a set of selected items is the share with control fate `still_uw` minus the share with cot fate `still_uw` (positive = the consensus broke; the master table prints the same quantity with the opposite sign).
* **Abstention-like sample:** a sample the **existing valid-answer parser** maps to `None`. **No new rule and no refusal detector is added.** Of these, samples whose stored `finish` is `length` (truncated) are counted separately. A refusal or "unknown" that is written **after an `ANSWER:` line parses as an ordinary (wrong) answer and is not counted**; this is a limit of the existing parser and is stated in the results.
* **Reported:** among the broken selected items, the number of items (and how many are `low_valid`), and the share of their CoT samples 9-16 that are unparseable (and truncated); the same shares for the selected items that are not broken, for contrast.
* **Recomputation with those samples excluded.** The existing fate rule already ignores invalid samples in the vote, so the exclusion acts through the items they affect. Repaired and broken are recomputed, with the control on the same items, on:
  1. **all selected items** (the existing numbers);
  2. **finished-only:** selected items whose cot fate is not `low_valid`;
  3. **fully parsed:** selected items with **no invalid sample among samples 9-16 of either arm** (terse control and CoT).
* **Pre-stated flag:** for each model, the **ladder ordering** of computing (macro) > TriviaQA > PopQA is read from the point values of repaired and of broken. **If excluding changes the ordering of those three rungs in either measure, in either model, the results flag it.** The ordering of the individual cells is also printed and any change flagged separately. Point values only; no interval enters the flag.

## D. Settings audit

For **every stored run** (each `sample_config.json` under the roots, duplicates across roots included) print per model and arm (terse, CoT; Qwen3: thinking on / thinking off): task, prompt style, temperature, top-p, maximum new tokens, number of samples K, seed and seed mode, backend, the exp1.py hash, and a prompt template id.

* **Not stored:** the stored configs hold **no top-p field and no prompt-template hash**; these are printed as "not stored", and top-p 0.95 is shown only as the constant of `exp1.py` (line `top_p=0.95` of the sampler), not as a stored value. The template id printed is `task/prompt_style` plus the `exp1.py` hash where stored.
* **Expected maximum new tokens:** the rule of `exp1.py`: the `--max_tokens` argument if set, else the style value of `STYLE_MAX_TOKENS`, else the task value of `MAX_TOKENS`.
* **A run is flagged** when its temperature is not 0.7, its K is not 16, its maximum new tokens differ from the expected value, or its `exp1.py` hash is stored and differs from the other stored hashes of the same model and task. **A group is flagged** when the terse and CoT arms of one model and task differ in temperature or K, when the two models differ in temperature or K on one task, or when the same model, task and style stored in several roots differs in any printed setting. Different maximum new tokens between terse and CoT arms are **by design** (96 vs 1024) and are not flagged.
* Nothing is changed or re-run; the table is descriptive.

## Outputs

`RESULTS_CONVERSION.md` and `RESULTS_CONVERSION.json`, written by `conversion_analysis.py`. Every number in any write-up is copied from them.

## Limits, stated in advance

1. **Same samples:** reachable and the repair outcome use the same CoT samples, so conversion is constrained by reachability by construction. Descriptive, not causal.
2. **No terse control in conversion:** conversion is not corrected for regression to the mean; repaired is, and is reported next to it in C.
3. **Parser limit:** refusals and "unknown" answers that carry an `ANSWER:` line are not detectable without a new rule and are not counted as abstentions.
4. **Few selected items in some cells** (and none reachable in a cell makes its conversion undefined).
5. **Pooling by macro-average** treats each model and each computing task equally; item-pooled values would weight cells by their selected counts and are not reported.
6. **Grader dependence:** TriviaQA and PopQA use v2+judge; the judge is a model, and a wrong judge verdict changes both reachable and converted.

## Open items

None. Any later change is a new amendment.
