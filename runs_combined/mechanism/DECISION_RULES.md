# DECISION RULES: recognition test and third model family

Written 2026-11-29, **before any GPU run** of either test. The SHA-256 of this file and its modification time are recorded in `DECISION_RULES.sha256.txt`. After a run, this file may only be extended by a dated note at the end; the rules above that note are not changed.

Each section has two parts:
* **Rules as decided:** the project owner's rules, copied as given.
* **Operational definitions:** added when this file was written, to make the rules computable. The analysis code must follow them.

---

## 1. Recognition test

### Rules as decided

* **Score:** mean log-prob per token. Compared: gold vs a same-type foil from another item.
* **Sanity:** gold beats foil in ≥ 90% of the always-correct set. Otherwise the results are not interpreted.
* **Supports "missing knowledge":** the PopQA-unrepaired win rate is within 15 pp of 50%, **AND** it is below the trivia-repaired win rate, with the 95% CI of the gap above 0.
* **Contradicts:** PopQA-unrepaired win rate ≥ 75%.
* **Otherwise:** inconclusive, reported as is.
* **Gold vs the model's own wrong answer** is reported but not used for the decision.

### Operational definitions

**Score:**
* **Context:** the item's stored terse chat prompt (the same `system` / `user` and terse prompt style as in the run that selected it), followed by the assistant turn starting with `ANSWER:`.
* **Candidate continuation:** `" " + candidate` followed by the model's end-of-turn token (taken from its chat template).
* **Score:** the mean natural-log probability per token of those continuation tokens (candidate + end-of-turn), teacher-forced, HF transformers in fp16.

**Candidates:**
* **gold** = the dataset's gold value as written (`meta.value`).
* **foil** = the gold value of **another** item of the same task, drawn with seed 0. Same type means:
  * PopQA: same property (`meta.prop`);
  * trivia: same kind (numeric vs non-numeric gold, by the numeric-gold rule of `gold_presence_sensitivity.py`).
  * The foil's normalized form must differ from every accepted form of the item's gold and from the model's own wrong answer.

**Win and win rate:**
* **Win** = score(gold) > score(foil). A tie counts as 0.5.
* **Win rate** = mean win over the items of a set, pooled over both models (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct).

**Sets** (selection and repair exactly as in the master table: v2+judge grader, Llama-3.1-8B judge cache, split-half selection on terse samples 1-8, repaired = cot fate on samples 9-16 is majority-correct):
* **always-correct:** per model × task (trivia, PopQA), 200 items drawn with seed 0 among the items whose 16 terse samples are all valid and all correct (v2+judge).
* **PopQA-unrepaired:** selected PopQA items that are not repaired. Llama `direct`, Qwen `default`.
* **trivia-repaired:** selected trivia items that are repaired.
  * Llama: `direct`.
  * Qwen: the `direct` cell plus items selected only in the `default` cell, each scored under the prompt of its own cell.
* Also scored and reported (not used for the decision): trivia-unrepaired, PopQA-repaired.

**Thresholds:**
* **Sanity:** the pooled always-correct win rate (point estimate, 4 model × task blocks) ≥ 0.90.
* **"Within 15 pp of 50%":** |win rate(PopQA-unrepaired) − 0.50| ≤ 0.15 (point estimate).
* **Gap** = win rate(trivia-repaired) − win rate(PopQA-unrepaired). 95% CI: percentile bootstrap, resampling items within each set × model block, 10,000 draws, seed 0. The condition is CI lower bound > 0.

**Order of evaluation:**
1. Sanity. If it fails: **NOT INTERPRETED**.
2. Contradicts (win rate ≥ 0.75).
3. Supports.
4. Otherwise INCONCLUSIVE.

The two outcome conditions cannot both hold.

---

## 2. Third model family

### Rules as decided

* **Smoke test**, 50 items per task: the canary passes, ≥ 90% valid terse and ≥ 80% valid cot replies. Otherwise switch from Mistral-7B-Instruct-v0.3 to Granite-3.1-8B-Instruct.
* **Replicates:** repaired computing > trivia > PopQA, both gap CIs > 0 (v2+judge).
* **Partial:** the order holds but a CI crosses 0. **Fails:** the order flips.
* **Underpowered:** tasks with < 30 selected items are reported as underpowered.
* **The result is reported in the paper whatever it is.**

### Operational definitions

**Models:**
* First choice `mistralai/Mistral-7B-Instruct-v0.3`; fallback `ibm-granite/granite-3.1-8b-instruct`.
* If the fallback also fails the smoke test, there is no third-family result. That outcome is reported.
* If a model's chat template rejects a system message, the system text is prepended to the user message. This is logged in `sample_config.json` (`system_in_user: true`) and reported.

**Smoke test:**
* Tasks gsm8k, CRUXEval, trivia, PopQA. The first 50 items of the seed-0 item list of each task (`--pool_steps` = the full size).
* Terse style `direct` and `cot`, K = 16, T = 0.7, seed 0, `seed_mode engine`.
* **Valid reply:** a sample with a parsed answer key (strict parser, not truncated), i.e. `key` not null in `samples.jsonl`.
* **Pass** iff the canary passed in all 8 smoke runs **and**, for **each** of the four tasks, ≥ 90% of the terse samples and ≥ 80% of the cot samples are valid.

**Staged run** (main data):
* Terse `direct` on the full item lists: gsm8k 1319, CRUXEval 800, trivia 2000, PopQA 2000.
* Then `cot` on the items selected as unanimous-wrong on terse samples 1-8 under **v2 strict** (a superset of the v2+judge selection, because the judge only turns wrong answers into right ones), plus 200 control items per task drawn with seed 0.
* Then the Llama-3.1-8B judge (prompt v2) on the new wrong trivia / PopQA pairs.

**Analysis** (main grader v2+judge for trivia / PopQA, strict for gsm8k / CRUXEval; split-half definitions identical to the master table):
* repaired(computing) = mean of repaired(gsm8k) and repaired(CRUXEval).
* Gaps:
  * G1 = repaired(computing) − repaired(trivia);
  * G2 = repaired(trivia) − repaired(PopQA).
* 95% CIs by item bootstrap within each task (selection re-applied in each draw, as `regress_stats`), percentile, 2000 draws.

**Outcomes:**

| outcome | condition |
|---|---|
| **Replicates** | G1 > 0 and G2 > 0, both CI lower bounds > 0 |
| **Partial** | G1 > 0 and G2 > 0 (point estimates), at least one CI lower bound ≤ 0 |
| **Fails** | G1 ≤ 0 or G2 ≤ 0 (order flips) |

* **Underpowered:** a task with < 30 selected items is marked underpowered in every table. If trivia or PopQA is underpowered, the outcome is reported with the label "underpowered".
* **Reported alongside, not used for the outcome:** finished-only repair (cot low-valid excluded), consensus broken, v2-only numbers.
* **Reporting:** whatever the outcome, it is reported in the paper.
