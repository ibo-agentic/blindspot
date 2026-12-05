# LiveCodeBench pilot: results

Written 2026-12-05 from `live condebench execution.zip` (found in the Downloads folder; unzipped to `run-pilot-results/unzipped_LCB_PILOT/`; its `__pycache__` was not extracted). CPU only. Amendment 6 is still a draft and was not edited.
**Not computed, by rule:** broken, repaired, any fate under cot, or any comparison of cot accuracy with terse accuracy.

## Verdict

**The pilot does not clear the power gate for Llama.** The expected number of selected items on all 479 items is about **5** (upper 95% bound 26), and G3 needs 30 per model. Under the draft as written, H3 would be labelled UNDERPOWERED and no interpretation sentence could be used. Everything else passed; Qwen is well powered (about 101 expected).

## 1. Run checks

| check | result |
|---|---|
| `status.json` | all 4 steps `ok` |
| `exp1.py` sha256 (4 configs, report, zip copy) | `61fce6a6...` (current) |
| `lcb_pool.json` sha256 | `8d96a1a6...` (equals `kaggle_upload/blindspot-lcb/`) |
| model ids (commits) | Qwen/Qwen2.5-7B-Instruct (`a09a3545`), meta-llama/Llama-3.1-8B-Instruct (`0e9e39f2`) |
| `system_in_user` | false in all 4 |
| items | 100 per run; same ids, prompts, system text and gold as a local rebuild |
| settings | K = 16, T = 0.7, seed 0 (engine), vLLM 0.34.0; max tokens 96 terse, 1,024 cot |
| gold check (G2) | 479 of 479 gold accepted, 479 of 479 wrong controls rejected |
| local recomputation vs the notebook's `pilot_report.json` | identical |

## 2. Pilot quantities (100 items per model, 61 problems)

| quantity | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| valid terse | 97.9% | 100.0% |
| valid cot | 94.5% | 88.6% |
| cut off (length), terse | 0.00% | 0.00% |
| cut off (length), cot | **5.44%** (87 samples, 24 items) | **11.06%** (177 samples, 44 items) |
| finished without a parsable answer, terse / cot | 34 / 1 | 0 / 6 |
| items with < 12 of 16 valid, terse / cot | 3 / 9 | 0 / 17 |
| reasoning check (amendment 4) | PASS (median 444.5 tokens, 100% >= 40) | PASS (median 480, 100% >= 40) |
| **unanimous-wrong, terse 1-8 (strict)** | **21 of 100** | **1 of 100** |
| 95% CI, Wilson (items) | 14.2-30.0% | 0.18-5.45% |
| 95% CI, problem bootstrap | 12.8-30.6% | 0.0-3.2% |
| **expected selected on 479** | **101** (68-144) | **4.8** (0.8-26) |
| sandbox grading errors | 0 of 545 (item, answer) pairs | 0 of 669 pairs |

* The sandbox counts come from a local re-grading on Windows of every distinct (item, answer) pair that differs textually from the gold (terse and cot). The Kaggle output does not log errors separately.
* The Wilson interval treats items as independent. The bootstrap resamples problems, which is how amendment 6 treats clusters.
* The 100 pilot items are part of the 479, so the full run's count will include them.

## 3. What would need to change in amendment 6 before freezing

The pilot does not pass as the draft stands, so the first point is a decision. Nothing was edited and nothing is frozen.

1. **Power rule (needed).** Either do not run H3, or adopt amendment 5's rule: a model with < 30 selected is left out, the outcome is labelled "single-model" (here Qwen only) and capped at PARTIAL. Under that rule H3 can never reach SUPPORTS, so the "computing vs facts" sentence could not be used. `lcb_analysis.py` and its tests would need the same change.
2. **Finished-only definition.** The draft does not define it. `lcb_analysis.py` uses "cot samples 9-16 all finished", while amendment 5 and the main paper use "cot fate is not low_valid". Pick one and write it in; with these cut-off rates it matters.
3. **Settle the open text:** the sandbox allow-list, the meaning of "clearly positive", and the Qwen trivia cell (`direct` or `default`).
4. **Out-of-date statements:** amendment 5 is now frozen (the draft calls it a draft); the pilot has been run; LiveCodeBench code and `lcb_analysis.py` exist.
5. **At freezing:** write the hash file, record the sha256 of `lcb_analysis.py`, rebuild `exp1_LCB.ipynb`.
