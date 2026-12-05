# 2WikiMultihopQA pilot: results and sizing of the full run

Written 2026-12-05, from `2WikiMultihopQA results.zip` (unzipped to `run-pilot-results/unzipped_MIXED_PILOT/`). CPU only. Nothing was committed, no frozen file was changed, **amendment 5 was not edited**.
**Not computed, by rule:** broken, repaired, any fate under cot, or any comparison of cot accuracy with terse accuracy.
**Written for:** the project owner, to set `FULL_RUN_N` and decide on the Llama format problem before freezing amendment 5.

## 0. Problems (read first)

1. **Llama often omits the `ANSWER:` line.** Valid terse 75.3%, valid cot 67.5% (Qwen: 100% and 99.5%). Almost all invalid samples are replies without `ANSWER:`.
   * Terse: 394 of 396 invalid samples are bare answers or sentences without `ANSWER:`. 32 of 100 items have fewer than 12 valid samples.
   * Cot: 435 samples have no `ANSWER:` line and 83 are cut off at 1,024 tokens. 55 of 100 items have fewer than 12 valid samples.
   * **Consequence for the full run:** under the paper's rule, an item needs at least 6 valid samples among 9-16 to get a fate. **49 of the 100 Llama pilot items have fewer than 6 valid cot samples in 9-16** (terse control half: 29). Such items count as "low valid", never as majority-correct, so Llama's repaired would be pushed down by format, not by knowledge. This affects H1 and H2 for Llama.
   * For scale (stored runs, strict): Llama trivia terse 87.7% / cot 86.6% valid, Llama PopQA terse 95.4% / cot 79.3%. The mixed task is clearly worse.
2. **The selection rate is too low for the requested target on Llama** (section 3): at least 120 selected items per model cannot be reached within the pool.

**Everything else passed.**

## 1. Provenance checks

| check | result |
|---|---|
| `status.json` | all 4 steps `ok` |
| `exp1.py` sha256 in all 4 `sample_config.json`, the report and the zip's `exp1.py` | `455d3982cfddfa1a...` (the recorded pilot hash) |
| `mixed_pool.json` sha256 | `a9d4e01adbdcf462...` (matches) |
| model ids | `Qwen/Qwen2.5-7B-Instruct` (commit `a09a3545`), `meta-llama/Llama-3.1-8B-Instruct` (commit `0e9e39f2`) |
| `system_in_user` | `false` in all 4 runs |
| items | the first 100 of the seed-0 list of 2,000, same ids in all 4 runs; prompts, system text and gold equal a local rebuild |
| settings | K = 16, T = 0.7, seed 0 (engine), vLLM 0.34.0, tp 2; terse `direct` (96 tokens), `cot` (1,024) |
| canary (fresh samples differ) | passed (15-16 distinct of 16) |
| my recomputation vs the notebook's `pilot_report.json` | identical (items, valid %, selection count, reasoning check) |
| notebook file itself | not in the zip, so its sha256 cannot be checked from the output |

## 2. Pilot quantities (100 items per model)

| quantity | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| valid terse (strict / v2) | 100.0% | **75.3%** |
| valid cot | 99.5% | **67.5%** |
| items with < 12 valid samples, terse / cot | 0 / 0 | 32 / 55 |
| reasoning check (amendment 4) | **PASS** | **PASS** |
| median cot tokens (p90, max) | 73 (117, 229) | 152 (351, 1,024) |
| replies with >= 40 tokens before ANSWER | 83.4% | 99.8% |
| ANSWER-only replies | 0.0% | 0.0% |
| **unanimous-wrong on terse samples 1-8** (strict / v2, no judge) | **7 of 100** (95% Wilson 3.4-13.7%) | **2 of 100** (0.55-7.0%) |
| cut-off (length) rate, terse | 0.00% | 0.06% (1 sample) |
| cut-off rate, cot | 0.00% | **5.19%** (83 samples, in 38 items) |

The selection rate is an **upper bound** for the main grader: the judge accepts further answers. In the stored runs, moving from v2 to v2+judge kept 50-78% of the selected items.

### Format-only sensitivity: lenient parsing (a bare one-line answer is accepted)

Not the registered grader; shown because it bears on the Llama problem.

| | Qwen strict / lenient | Llama strict / lenient |
|---|---|---|
| valid terse | 100 / 100% | 75.3 / **99.8%** |
| valid cot | 99.5 / 99.9% | 67.5 / 67.9% |
| unanimous-wrong, terse 1-8 | 7 / 7 | 2 / **5** |

Lenient parsing repairs Llama's **terse** format but **not its cot** format.

## 3. `FULL_RUN_N`

**Requested rule:** smallest N with an expected >= 120 selected items per model, using the 95% lower bound of the pilot selection rate. Pool: 6,778 items.

| model, parsing | rate (lower bound) | N for 120 at the lower bound | N for 120 at the point rate |
|---|---|---:|---:|
| Qwen, strict | 7.0% (3.43%) | 3,497 | 1,715 |
| **Llama, strict** | 2.0% (0.55%) | **21,811 (3.2 x the pool)** | 6,000 |
| Llama, lenient (would need a rule change) | 5.0% (2.15%) | 5,571 | 2,400 |

**The rule cannot be met: N would exceed the pool.** Best option:

> **Proposed `FULL_RUN_N` = 6778 (the whole pool).**

Expected selected items at N = 6,778:

| | strict, point (lower bound) | main grader v2+judge, if it keeps 50-78%: point (lower bound) |
|---|---|---|
| Qwen2.5-7B | 474 (233) | 237-370 (116-181) |
| Llama-3.1-8B | 136 (37) | **68-106 (19-29)** |

* **Gate G3 (>= 30 per model):** met for Qwen with a wide margin. For Llama it is met at the point estimate but **can fail if the true rate is near the lower bound** (2 items out of 100 is very little information).
* **H1's two groups (>= 20 pooled each):** the pooled count is large (about 300-480 at the point estimate, before the 13.9% of items that cannot be tagged). Whether both groups reach 20 depends on the share of selected items with both single facts known, **which the pilot did not measure**.
* **The full pool** is 5,229 compositional and 1,549 inference items, 671 with a date answer.

### GPU hours for the staged full run at N = 6,778

Seconds per item come from the stored trivia runs (terse 0.30-0.32, with 0.5 as the high case; cot Qwen 0.72-1.4, Llama 4.1-5.4). The pilot's own times are dominated by engine start-up at 100 items, so they only bound these figures (Llama cot: 602 s for 100 items).

| step | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| terse, 6,778 items | 34-56 min | 34-56 min |
| cot on selected + 200 controls | about 660 items, 8-15 min | about 330 items, 23-30 min |
| single-hop questions, selected only | about 950, 5-8 min | about 270, 2 min |
| model load and 3 engine starts | 17 min | 17 min |
| **model total** | **64-96 min** | **76-105 min** |

* **Judge** (Llama-3.1-8B, wrong answers of the staged items and the single-hop questions): at most about 15,000 pairs (about 6 distinct terse and up to 10 distinct cot answers per item); at 0.07-0.2 s per pair plus loading, **20-55 min**. The judge speed has never been measured here.
* **Total: about 2.7-4.3 GPU hours**, under the 5-hour limit and inside one Kaggle session (guard 11 h). Kaggle's weekly quota was not checked.

## 4. Decisions needed before freezing amendment 5

1. **`FULL_RUN_N` = 6778?** The amendment's text also says "with N = 2,000: 1,530 compositional and 470 inference items" and its proposed sizing rule asks for 100 selected; both would need updating.
2. **The Llama format problem.** Options:
   * **(a) Keep the registered grader** and report it: add the Llama valid rates and the low-valid share next to every Llama number, and finished / valid-only repair as a sensitivity. No code change. **My recommendation**, unless the Llama rows are essential to the paper: then Qwen carries the power and Llama's repaired must be read with caution.
   * **(b) Add lenient parsing as a pre-registered sensitivity row.** The cot stage must then also cover the lenient-selected items (`stage_ids` uses strict), so it needs an `exp1.py` change, a new hash and a rebuilt notebook, plus an analysis change. About 15-20 extra Llama GPU minutes. It does not fix the cot format.
   * **(c) Change the format instruction for Llama** and pilot again. This breaks "the same cot sentence as trivia / PopQA" and with it the comparison in H2.
3. After the decision: write `FULL_RUN_N: 6778` into the amendment, freeze it (hash file and the two script hashes), and rebuild `exp1_MIXED.ipynb`. The full run uses the newer `exp1.py` (`61fce6a6...`), whose mixed code is byte-identical to the pilot's.

## 5. Reproduce

* Pilot quantities: `py -3.14 runs_combined/mechanism/mixed_analysis.py --pilot_root run-pilot-results/unzipped_MIXED_PILOT/runs_MIXED_PILOT --out_md <file.md>`
* Cut-off rates, invalid reasons, lenient figures, half-sample validity and the sizing arithmetic were computed with short scripts in the session scratchpad (not kept in the repo), using `exp1._keys_for`, `exp1._selected` and 95% Wilson intervals.
