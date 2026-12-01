# DECISION RULES: amendment 4 (reasoning check for the third model family)

Written 2026-12-01, **after** the first third-family smoke run (Mistral) and **before** any further third-family GPU run (no Granite smoke run, no exp1_THIRD run yet).
* **Unchanged:** `DECISION_RULES.md` and amendments 1-3.
* **This amendment's own hash:** sha256 and time are in `DECISION_RULES_AMENDMENT_4.sha256.txt`.

## Reason

* Mistral-7B-Instruct-v0.3 passed the validity smoke test of DECISION_RULES.md section 2. Its cot replies on trivia and PopQA, however, are almost all a single `ANSWER:` line, so its cot is not reasoning.
* The figures (from `run-pilot-results/unzipped_THIRD_SMOKE/`, computed with `third_family_analysis.reasoning_check`):

  | task | ANSWER-only replies | median tokens | replies with ≥ 40 tokens before the ANSWER line |
  |---|---|---|---|
  | trivia | 87.2% | 8 | 0.1% |
  | PopQA | 85.0% | 9 | 0.1% |
  | gsm8k | 0% | 204 | 100% |
  | CRUXEval | 0% | 304 | 100% |

* A "cot vs terse" repair comparison on the knowledge tasks would then compare terse with terse.

## New rule (as decided)

* **Reasoning check:** the third-family model must also pass a reasoning check **on every task**: median cot reply ≥ 40 tokens **AND** ≥ 50% of cot replies have ≥ 40 tokens before the ANSWER line.
* **Mistral fails it** on trivia and PopQA, so the model switches to **Granite-3.1-8B-Instruct**.
* **Granite** is smoke-tested with the same validity rules (section 2) plus this check.
* **If Granite fails either check,** there is no third-family result, and that is reported.

## Operational definitions

* **Data:** the cot smoke run of each task (gsm8k, CRUXEval, trivia, PopQA; 50 items × 16 samples). All samples count, including invalid ones.
* **Cot reply length:** the stored generation length `n_tokens` of the sample.
* **Tokens before the ANSWER line** = `n_tokens` × (characters before the last `ANSWER:` in the reply ÷ characters of the reply), rounded down.
  * This is a proportional estimate from the stored token count; no tokenizer is needed.
  * A reply without an `ANSWER:` line counts all its `n_tokens`.
  * Code: `third_family_analysis.tokens_before_answer`.
* **Pass, per task:** median `n_tokens` ≥ 40 **and** the share of replies with ≥ 40 tokens before the ANSWER line ≥ 0.50.
* **Pass for the model:** all four tasks pass.
* **Chosen model:** a model is chosen iff it passes the validity check (unchanged, `exp1.py smoke_check`) **and** the reasoning check.
  * The only eligible candidate is Granite-3.1-8B-Instruct; Mistral is no longer eligible.
  * Code: `third_family_analysis.reasoning_section` (new; the earlier functions and outcomes are unchanged).
* **Notebooks:**
  * The THIRD_SMOKE notebook runs Granite only. It applies both checks with the same definitions and writes `smoke_decision.json` with `validity_pass`, `reasoning_pass`, the per-task numbers and `amendment: 4`.
  * `exp1_THIRD.ipynb` refuses to start unless that file names Granite and has `validity_pass` and `reasoning_pass` both true.
  * Granite is sampled in fp16 on T4 (vLLM `dtype="half"`, as all runs). The smoke notebook stops with a clear message if a run's outputs are empty or its log-probabilities are NaN.

## For information (not part of the rule)

* Applied to the main Qwen2.5 / Llama cot runs, every run passes these thresholds on all replies (`runs_combined/checks/COT_LENGTH_CHECK.md`).
* The closest are the Qwen2.5 knowledge runs:
  * trivia: median 49 tokens, 52.3% reasoned;
  * PopQA: median 58 tokens, 67.3% reasoned.
* Restricted to the selected unanimous-wrong items, Qwen2.5 PopQA would fall just below (median 44, 49.8%).
