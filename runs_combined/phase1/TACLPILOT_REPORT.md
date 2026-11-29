# taclpilot (Phase 1) results

Source: `run-pilot-results/unzipped_tacl/runs_tacl/` (from `tacl-results.zip`), 150 items per run, K = 16, sample only. 13 of the 17 runs are in the original zip; the other 4 came with `taclpilot_fix` (vLLM 0.34 instead of 0.33, see "taclpilot_fix").

## Per run (strict labelling; lenient in brackets where it differs)
| model | task | style | unan-wrong (share [95% CI]) | vote acc | mean tokens | trunc % | low-valid % | GPU s (sampling) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | gsm8k | direct | 23 (15.3% [9.7, 23.0]) | 0.252 | 7 | 0.0 | 2.0 (0.0) | 118 |
| Qwen2.5-7B | cruxeval | default | 3 (2.0% [0.4, 5.8]) | 0.447 | 107 | 3.9 | 6.7 | 316 |
| Qwen2.5-7B | cruxeval | cot | 0 (0.0% [0.0, 2.5]) | 0.727 | 362 | 3.0 | 3.3 | 883 |
| Qwen2.5-7B | popqa | default | 10 (6.7% [3.2, 12.3]) | 0.271 (0.238) | 10 | 0.0 | **16.0 (0.0)** | 114 |
| Qwen2.5-7B | popqa | cot | 5 (3.3% [1.1, 7.8]) | 0.272 | 58 | 0.0 | 0.7 (0.0) | 199 |
| Llama-8B | cruxeval | direct | 7 (4.7% [1.9, 9.6]) | 0.368 | 14 | 0.3 | 0.7 | 336 (incl. model download) |
| Llama-8B | cruxeval | cot | 0 (0.0% [0.0, 2.5]) | 0.694 | 384 | 3.4 | 3.3 | 1504 |
| Llama-8B | popqa | direct | 11 (7.3% [3.7, 13.1]) | 0.310 (0.324) | 7 | 0.0 | 4.7 (0.0) | 118 |
| Llama-8B | popqa | cot | 6 (4.0% [1.5, 8.7]) | 0.551 | 172 | 2.8 | **30.0 (30.0)** | 616 |
| Qwen3-8B | trivia | think OFF | 17 (11.3% [6.6, 18.1]) | 0.531 | 7 | 0.0 | 0.0 | 375 (incl. model download) |
| Qwen3-8B | trivia | think ON | 5 (3.3% [1.1, 7.8]) | 0.639 | 311 | 1.0 | 0.7 | 1395 |
| Qwen3-8B | gsm8k | think ON | 5 (3.3% [1.1, 7.8]) | 0.959 | 397 | 2.6 | 2.7 | 1917 |
| Qwen3-8B | code | think ON | 0 (0.0% [0.0, 2.5]) | 0.973 | 244 | 0.0 | 0.0 | 857 |

## Qwen3 thinking ON: real token lengths and time (the main surprise: much shorter than assumed)
Mean tokens per sample (95% CI over items): trivia **311 [276, 351]**, gsm8k **397 [348, 453]**, code **244 [232, 257]** (assumed 700 / 1300 / 1200). Medians 186 / 287 / 235,
p90 661 / 682 / 395; the cap of 2048 is hit by 1.0% / 2.6% / 0.0% of samples. Throughput 576 / 524 / 774 tokens/s, i.e. **8.6 / 12.1 / 5.0 GPU s per item** with a 100 s start-up
(assumed 14.9 / 27.7 / 25.6). The one-line `direct` prompt ("Do NOT explain") does not stop the thinking block, but the thinking stays short; a prompt that invites reasoning may give much
longer thinking, so these lengths are properties of this prompt.

## Does parsing work?
* **Qwen3 thinking ON:** yes. All 2400 samples of each run contain the `<think>` block; 2376 / 2338 / 2399 contain `</think>` followed by an `ANSWER:` line (the rest are cap hits);
  the only invalid samples are the truncated ones (1.0%, 2.6%, 0.0%) plus one unparseable trivia reply. The parser reads only what follows the last `</think>`.
* **Qwen3 thinking OFF:** yes. No think tags in the output, 0 invalid samples out of 2400, 7 tokens on average.
* **CRUXEval:** yes. Invalid samples (1.2-5.7%) are truncations at the cap and answers that are not Python literals (`raise IndexError(...)`, `IndexError`, `'  '.replace(...)`),
  which is expected. The sandbox hit 0 errors or timeouts over 1373 distinct wrong answers; stored labels equal a fresh re-grade for 150 / 150 items. Accuracy matches the literature range
  for 7-8B models (0.37-0.45 terse, 0.69-0.73 with cot).
* **PopQA:** yes, with the same format issue as trivia. Qwen default: 14.0% of samples are bare answers or an empty `ANSWER:` (lenient parsing recovers all of them). **Llama cot has 30% low-valid steps**:
  366 of 2400 samples are multi-line reasoning that never writes an `ANSWER:` line (plus 68 cap hits), not a parser bug. Accuracy rises with popularity as it should
  (Qwen 13% / 7% / 7% / 30% / 43% across the five s_pop bins, Llama 13% / 23% / 10% / 43% / 57%).

## taclpilot_fix: the 4 missing runs (merged)
Source: `run-pilot-results/unzipped_tacl_fix/runs_tacl_fix/` (from `runs_tacl_fix results.zip`). **This session used vLLM 0.34; the earlier taclpilot runs used 0.33** (the version is not stored in
`sample_config.json`; taken from the Kaggle session). 150 items per run, K = 16, T = 0.7, `seed_mode=engine`, tp = 2.

**Completeness:** all 4 runs have `sample_config.json` and 150 / 150 rows in `samples.jsonl`; `status.json` = ok for all four; 0 samples without log-prob. Canary distinct counts (3 open-ended prompts, K = 16;
pass iff median >= 4): Qwen2.5 trivia direct [15, 16, 16], Qwen2.5 code direct [15, 16, 16], Qwen3 gsm8k nothink [16, 16, 16], Qwen3 code nothink [16, 16, 16] -> all pass. Distinct counts on the first 5 real
prompts (info only) are mostly 1 (e.g. [1, 1, 1, 1, 1] for gsm8k): terse prompts are near-deterministic, as in the earlier runs. Low-valid %: 0.0 / 0.0 / 0.7 / 0.0 (Qwen2.5 trivia, Qwen2.5 code, Qwen3 gsm8k, Qwen3 code).

| model | task | style | unan-wrong (share [95% CI]) | vote acc | mean tokens | trunc % | low-valid % | GPU s (sampling) | s/item |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | trivia | direct | 16 (10.7% [6.1, 17.3]) | 0.548 | 7 | 0.0 | 0.0 | 301 | 2.00 |
| Qwen2.5-7B | code | direct | 26 (17.3% [11.3, 25.4]) | 0.312 | 7 | 0.0 | 0.0 | 160 | 1.06 |
| Qwen3-8B | gsm8k | think OFF | 46 (30.7% [22.5, 40.9]) | 0.306 | 8 | 0.3 | 0.7 | 375 | 2.50 |
| Qwen3-8B | code | think OFF | 51 (34.0% [25.3, 44.7]) | 0.311 | 7 | 0.0 | 0.0 | 182 | 1.21 |

(s/item here includes the first batches' warm-up and the per-prompt cost of a short answer; the first run of a model includes its download in `timing.json`, not in these sampling seconds.)

### Qwen3-8B thinking OFF vs ON (same 150 items, strict labelling; lenient is identical)
| task | thinking | vote acc | unan-wrong | low-valid % | mean tokens | GPU s / item |
|---|---|---|---|---|---|---|
| gsm8k | OFF | 0.306 | 46 (30.7%) | 0.7 | 8 | 2.50 |
| gsm8k | ON | 0.959 | 5 (3.3%) | 2.7 | 397 | 12.78 |
| code | OFF | 0.311 | 51 (34.0%) | 0.0 | 7 | 1.21 |
| code | ON | 0.973 | 0 (0.0%) | 0.0 | 244 | 5.71 |
| trivia | OFF | 0.531 | 17 (11.3%) | 0.0 | 7 | 2.50 |
| trivia | ON | 0.639 | 5 (3.3%) | 0.7 | 311 | 9.30 |

Paired (of the thinking-OFF unanimous-wrong items, what thinking ON makes of them):
| task | n_uw (OFF) | still unanimous-wrong | mixed | unanimous-correct | low-valid | vote now correct |
|---|---|---|---|---|---|---|
| gsm8k | 46 | 4 | 1 | 40 | 1 | 41 / 46 |
| code | 51 | 0 | 24 | 27 | 0 | 48 / 51 |
| trivia | 17 | 2 | 14 | 1 | 0 | 8 / 17 |

Reading: thinking removes almost all unanimous errors on the execution-style tasks (gsm8k 46 -> 5, code 51 -> 0; 40 and 27 of the items become unanimously correct) but not the knowledge ones (trivia: only 8 of 17
get the right vote; 14 become mixed, i.e. the wrong consensus breaks without being replaced by the right one). Cost is 5x (gsm8k, code) to 3.7x (trivia) the GPU time per item. The gsm8k thinking-OFF rate (30.7%)
is high partly because the one-line prompt makes the model guess a number with no working; this contrast is a property of the prompt, not of the model's ability.

### Qwen2.5-7B direct vs default (same items)
| task | style | items | vote acc | unan-wrong | mean tokens | s/item |
|---|---|---|---|---|---|---|
| code | default (reasoningpilot, 400 items) | 150 common | 0.879 (400 items) | 22 / 400 (5.5%) | 40 | 1.17 |
| code | direct | 150 | 0.312 | 26 (17.3%) | 7 | 1.06 |
| trivia | default (knowledgefull, 2000 items) | 147 common | 0.569 (2000 items) | 161 / 2000 (8.1%) | 10 | 0.33 |
| trivia | direct | 150 | 0.548 | 16 (10.7%) | 7 | 2.00 |

Paired: code default -> direct: of the 6 default unanimous-wrong items on the 150 common items, 0 stay unanimous-wrong, all 6 become mixed, 0 / 6 vote correct (direct unanimous-wrong rises from 6 to 26). Trivia
default -> direct (147 common ids; 3 of the 150 direct ids are not in the deduped default run): 9 default unanimous-wrong items, 6 stay unanimous-wrong, 2 mixed, 1 unanimous-correct, 1 / 9 vote correct
(lenient: 11 items, 7 stay, 1 / 11). So forcing a bare answer on code destroys accuracy (0.88 -> 0.31) and creates many new unanimous errors, while on trivia the two styles agree (0.57 vs 0.55) and the same
errors persist. Note: the trivia s/item are not comparable (the 2000-item run amortises start-up and batches better).

## Measured facts that change the Phase 2 estimate
vLLM start-up ~100 s per run (not 66 s), the first run of each model also contains its download; taclpilot total 9926 s = **2.76 h** (estimate 4.4 h). Other measured s/item: Qwen2.5 gsm8k direct 0.12,
cruxeval default 1.44, cruxeval cot 5.2, popqa default 0.09, popqa cot 0.66; Llama popqa direct 0.12, popqa cot 3.4, cruxeval cot 9.4.
