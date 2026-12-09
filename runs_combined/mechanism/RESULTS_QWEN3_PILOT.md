# RESULTS: Qwen3-8B pilot for amendment 8 (DRAFT), validity only

Validity only. No accuracy, selection, repair, reachability or conversion number was computed or is reported. Amendment 8, `exp1.py` and the notebook were not edited.

## 2. Integrity checks

- **File used:** `C:\projectslindspot\qwen 3 pilot run results.zip` (160,629 bytes, saved 10-12-2026 02:21; the only file matching "qwen 3 pilot"). Unzipped to `runs_combined/qwen3_pilot/` (it contains the dataset copy of `exp1.py` and the three id files, `runs_QWEN3_PILOT.zip` and the unzipped `runs_QWEN3_PILOT/`).
- **Kaggle log: NONE FOUND.** The newest `.log`/`.txt` files in Downloads are from 05-12-2026 (`notebook823aef104b(*).log` and same-size `.txt` copies, 230,476 bytes), older than this run and from an earlier notebook; I did not use them. So the "every input hash check says OK" line and "no traceback" could not be read from a log. What the output shows instead:
  - **Input hashes (indirect):** the `exp1.py` and the three id files extracted from the zip have exactly the sha256 values in `kaggle_upload/blindspot-qwen3/MANIFEST.txt` (exp1.py `c88ace49...`); each run's `sample_config.json` records `exp1_sha256` = `c88ace49075a...`. The first notebook cell stops the notebook on any mismatch, so a run that produced these files passed it, but the printed OK / DOES NOT MATCH lines themselves are not available.
  - **Model:** `Qwen/Qwen3-8B` in all 7 `sample_config.json` (also in `__huggingface_repos__.json`, commit b968826d...). Settings in all 7: K 16, T 0.7, seed 0, seed mode engine, min_valid 12, tp 2, vllm backend, `system_in_user` false; max new tokens 96 (direct_nothink) and 2048 (direct_think, cot_nothink); n_steps 40 of pool 800 (cruxeval) / 2000 (popqa, trivia). **vLLM version was 0.35.0** (the stored Qwen3 runs used 0.34.0): noted, not a failure.
  - **Finished, no traceback (indirect):** `status.json` has all 7 stages `ok`, all 7 `sample_config.json` done-markers and all 7 `validity/*.json` exist, and `validity_report.json` is complete. A traceback line could not be searched without the log.
  - **No truth or labels in the output:** no `samples.jsonl` and no file with `samples` in its name, in the unzipped folder or inside `runs_QWEN3_PILOT.zip`. The `sample_config.json` files hold the command arguments only (the key `labels` is the empty command-line option `--labels ''`).

Result: nothing failed; two items (log lines) are verified only indirectly, because no log exists.

## 3. Validity table (copied from `runs_QWEN3_PILOT/validity_report.json`)

| task | arm | exp1 style | replies | valid-answer rate | truncation rate (hit token cap) | median tokens | share with >= 40 tokens before the answer | share answer-only |
|---|---|---|---|---|---|---|---|---|
| popqa | terse | direct_nothink | 640 (40 items x 16) | 100.00% | 0.00% | 7 | 0.00% | 100.00% |
| popqa | think | direct_think | 640 (40 items x 16) | 99.84% | 0.16% | 223 | 100.00% | 0.00% |
| popqa | cot | cot_nothink | 640 (40 items x 16) | 100.00% | 0.00% | 99 | 99.53% | 0.00% |
| cruxeval | terse | direct_nothink | 640 (40 items x 16) | 97.81% | 0.31% | 11 | 0.00% | 100.00% |
| cruxeval | think | direct_think | 640 (40 items x 16) | 75.94% | 24.06% | 566.5 | 100.00% | 0.00% |
| cruxeval | cot | cot_nothink | 640 (40 items x 16) | 99.84% | 0.00% | 354 | 100.00% | 0.00% |
| trivia | cot | cot_nothink | 640 (40 items x 16) | 100.00% | 0.00% | 116 | 98.44% | 0.00% |

(The JSON holds fractions rounded to 4 decimals; shown here as percentages. Terse and CoT/think arms use caps 96 / 2048 / 2048 tokens. The >= 40-token and answer-only shares are measured on the whole stored reply, including the think block.)

## 4. Flags (thresholds: valid < 90%, truncation > 5%, think/CoT answer-only > 5%, think/CoT share with 40+ tokens before the answer under 50%)

- **cruxeval / direct_think: FLAGGED twice.** Valid rate 75.94% (below 90%) and truncation 24.06% (above 5%): about one reply in four hits the 2048-token cap while thinking, and a truncated reply has no answer. Native thinking on CRUXEval would lose a quarter of its samples. The valid rate is lower than the truncation rate's complement only by rounding, so the loss is essentially all truncation.
- No other arm is flagged: all other valid rates are 97.81% or higher (cruxeval terse 97.81% with 0.31% truncation is the lowest), all other truncation rates are 0.31% or lower, answer-only share is 0% in every think and CoT arm, and 98.44% or more of think/CoT replies have 40+ tokens before the answer.
- Readings, not rules: the CoT arm (cot_nothink) does reason (median 99-354 tokens) and with the 2048 cap does not truncate (0% in all three tasks). The terse arm is answer-only in 100% of replies, as intended.

## 5. Full-run GPU estimate with the measured pilot speeds (`runs_combined/mechanism/qwen3_gpu_estimate_pilot.py`)

The pilot stores only medians (no mean token lengths), so measured seconds per item (sampling_seconds / 40 items) were used instead of token counts. Terse pilot times (2.66 and 7.18 s/item) are dominated by fixed overhead at 40 items, so the stored terse 0.5 s/item is kept.

```
pilot seconds per item (40 items, K=16, T4 x2):
  cruxeval  cot_nothink      15.75
  cruxeval  direct_nothink    2.66
  cruxeval  direct_think     53.37
  popqa     cot_nothink       4.83
  popqa     direct_nothink    7.18
  popqa     direct_think     11.96
  trivia    cot_nothink       6.05
CoT arm: Qwen3 pilot s/item / stored Qwen2.5 cot s/item: {'popqa': 5.31, 'cruxeval': 3.01, 'trivia': 8.07}

FULL RUN (hours of sampling; low / high):
  popqa terse (all 2000 items)            0.28 /  0.28
  cruxeval terse (all 800 items)          0.11 /  0.11
  popqa think (new run, 320 items)        1.06 /  1.06
  cruxeval think (new run, 260 items)     3.85 /  3.85
  code CoT arm (430 items)                1.00 /  2.68
  gsm8k CoT arm (619 items)               1.26 /  3.38
  trivia CoT arm (413 items)              0.69 /  0.69
  popqa CoT arm (320 items)               0.43 /  0.43
  cruxeval CoT arm (260 items)            1.14 /  1.14
  sampling 9.83 / 13.63 h + 9 stages x 100s start-up 0.25 h = 10.08 / 13.88 h
  caveats: the CoT code/gsm8k figures extrapolate the Qwen3/Qwen2.5 ratio of the other tasks (no Qwen3 pilot data for them); pilot batches are small (640 sequences), so long-tail items weigh more than in a
  full run: the think/CoT figures are probably somewhat high. Selected counts for popqa (120) and cruxeval (60) are assumptions.
```

Compared with the earlier assumption-based estimate (7.9 h): **about 10.1 h (if the CoT arm on code and gsm8k costs as little as the ratio seen on CRUXEval) up to about 13.9 h (ratio seen on TriviaQA)**. Main drivers: CRUXEval native thinking costs 53.4 s per item (3.85 h for 260 items; was assumed 1.4 h), and the CoT arm is 3-8 times slower than the Qwen2.5 CoT runs. That is longer than one Kaggle session (12 h), so it must be split over at least two. Caveat: pilot batches are small, so the long-tail replies weigh more than in the full run and the think/CoT figures are probably somewhat high; the code and gsm8k CoT figures are extrapolations; the popqa (120) and cruxeval (60) selected counts are assumptions.
