# Third-family smoke test: results (frozen rule)

Source: `third-model family smoke test.zip`, unzipped to `run-pilot-results/unzipped_THIRD_SMOKE/`.
* **Rule:** `DECISION_RULES.md` section 2, applied with `third_family_analysis.py smoke_section`. The script's sha256 is `2094e6ed…`, equal to `ANALYSIS_SCRIPTS.sha256.txt`, and it was run unmodified.
* **Run checks:** `status.json` shows all 8 runs ok and `smoke_check` PASS. Every `sample_config.json` has `exp1_sha256` `4c490f41…`, vLLM 0.34.0 and `system_in_user: false`. `smoke_decision.json` records `decision_rules_sha256` `66c61c94…` (= `DECISION_RULES.sha256.txt`).

## !! Factual finding outside the frozen rule (no decision taken)

* **Mistral-7B-Instruct-v0.3 mostly answers the cot prompt on trivia and PopQA directly**, without reasoning. The rule only checks valid replies and the canary, so it passes. This needs a decision before the THIRD run.

  | task | cot replies with ≤ 1 non-empty line | median tokens | mean tokens |
  |---|---|---|---|
  | trivia | 698 of 800 | 8 | 16.5 |
  | PopQA | 680 of 800 | 9 | 20.1 |

  Typical reply: ` ANSWER: Jim Devine`.
* **With the identical prompt pattern, gsm8k and CRUXEval cot reason normally:**

  | task | one-line replies | median tokens | mean tokens |
  |---|---|---|---|
  | gsm8k | 0 of 800 | 204 | 224 |
  | CRUXEval | – | – | 343 |

## Per task (Mistral-7B-Instruct-v0.3; Granite was not run because Mistral passed)

| task | canary (distinct of 16, 3 prompts) | valid terse | need | valid cot | need | rule |
|---|---|---|---|---|---|---|
| gsm8k | [16, 16, 16] ok | 96.1% | ≥ 90% | 91.9% | ≥ 80% | pass |
| CRUXEval | [16, 16, 16] ok | 93.1% | ≥ 90% | 95.5% | ≥ 80% | pass |
| trivia | [16, 16, 16] ok | 99.9% | ≥ 90% | 100.0% | ≥ 80% | pass |
| PopQA | [16, 16, 16] ok | 99.4% | ≥ 90% | 99.0% | ≥ 80% | pass |

* **Rule result:** PASS, so the chosen model is `mistralai/Mistral-7B-Instruct-v0.3`.
* **Agreement:** the notebook's `smoke_decision.json` chose the same model, consistent with the rule.

## Time per step

* **What is measured:** `sampling_seconds` in each `sample_config.json`. It includes the vLLM engine start and the canary, but not the model download.
* **Logs:** no notebook log and no `timing.json` are in the zip.

| run (50 items, K = 16) | seconds | mean tokens / sample | truncated samples |
|---|---|---|---|
| gsm8k direct (first run: includes first engine compile) | 302 | 10.5 | 8 / 800 |
| gsm8k cot | 315 | 223.7 | 1 / 800 |
| CRUXEval direct | 123 | 20.9 | 39 / 800 |
| CRUXEval cot | 463 | 343.0 | 8 / 800 |
| trivia direct | 104 | 9.8 | 0 / 800 |
| trivia cot | 118 | 16.5 | 0 / 800 |
| PopQA direct | 99 | 12.5 | 2 / 800 |
| PopQA cot | 111 | 20.1 | 0 / 800 |
| **sum** | **1,634 s = 27 min** | | |

## Estimate for the full exp1_THIRD run (Mistral)

**Assumptions:**
* **Per-run start-up:** about 95 s, taken from the shortest runs (PopQA / trivia direct, where generation is a few seconds).
* **Per-item seconds** = (seconds − 95) / 50:

  | task | terse s/item | cot s/item |
  |---|---|---|
  | gsm8k | ~0.2 (the 302 s gsm8k terse run includes the first engine compile) | 4.4 |
  | CRUXEval | 0.56 | 7.4 |
  | trivia | 0.18 | 0.45 |
  | PopQA | 0.07 | 0.32 |

  Batches of 50 are less efficient than full runs, so these rates are upper-ish.
* **Selection rate** on the 50 smoke items (unanimous-wrong on terse samples 1-8, strict / v2), and the resulting cot items (selected + 200 controls − expected overlap):

  | task | selected of 50 | cot items, full run |
  |---|---|---|
  | gsm8k | 7 (14%) | ≈ 360 |
  | CRUXEval | 9 (18%) | ≈ 310 |
  | trivia | 7 (14%) | ≈ 450 |
  | PopQA | 6 (12%) | ≈ 420 |

**Time by part:**

| part | estimate |
|---|---|
| terse, full lists (1319 / 800 / 2000 / 2000) | ≈ 1,200 s = 0.35 h |
| cot, staged items | ≈ 1,570 + 2,280 + 200 + 130 s ≈ 1.15 h |
| engine starts, 8 × ~95 s | ≈ 0.2 h |
| model download | ≈ 5 min |
| judge (Llama-3.1-8B, new trivia / PopQA wrong pairs; throughput never measured; earlier assumption 0.07 s/pair + load; likely 6-15k pairs) | ≈ 0.2-0.5 h |
| **total** | **≈ 2-2.5 h** (range 1.7-3 h), well inside the 11 h guard |

**Caveat:** trivia / PopQA cot is cheap here only because Mistral writes almost no reasoning on those tasks (see the finding above).
