# Qwen3-8B: native thinking vs CoT prompting (amendment 8)

All values in pp unless a count. Bootstrap: 2000 draws, seed 1, items resampled by group within each task. Descriptive, not causal.

## Label (H8): **native thinking repairs facts beyond CoT prompting**

## E. Gates

| task | arm | samples | valid rate | truncation | valid >= 90% | truncation <= 5% |
|---|---|---:|---:|---:|---|---|
| code | direct_nothink | 5872 | 99.73% | 0.00% | yes | yes |
| code | direct_think | 5872 | 100.00% | 0.00% | yes | yes |
| code | cot_nothink | 5872 | 100.00% | 0.00% | yes | yes |
| gsm8k | direct_nothink | 8880 | 99.97% | 0.03% | yes | yes |
| gsm8k | direct_think | 8880 | 98.03% | 1.96% | yes | yes |
| gsm8k | cot_nothink | 8880 | 99.37% | 0.14% | yes | yes |
| trivia | direct_nothink | 8128 | 100.00% | 0.00% | yes | yes |
| trivia | direct_think | 8128 | 98.84% | 1.14% | yes | yes |
| trivia | cot_nothink | 8128 | 99.36% | 0.63% | yes | yes |
| popqa | direct_nothink | 7344 | 100.00% | 0.00% | yes | yes |
| popqa | direct_think | 7344 | 99.81% | 0.19% | yes | yes |
| popqa | cot_nothink | 7344 | 99.69% | 0.08% | yes | yes |

Selected items per task: code 230, gsm8k 419, trivia 213, popqa 242 (gate: >= 30 each).

## D. Primary: H8

### Primary (main graders)

| quantity | value [95% CI], pp |
|---|---|
| Facts = mean(d_trivia, d_popqa) | +5.0 [+2.0, +7.9] |
| Computing = mean(d_code, d_gsm8k) | -4.7 [-7.0, -2.6] |
| H8 = Facts - Computing | +9.7 [+6.0, +13.5] |

| task | selected | d_t = repaired(think) - repaired(CoT) [95% CI], pp |
|---|---:|---|
| code | 230 | -8.7 [-12.7, -4.7] |
| gsm8k | 419 | -0.7 [-2.6, +1.0] |
| trivia | 213 | +10.3 [+5.4, +15.2] |
| popqa | 242 | -0.4 [-4.0, +3.1] |

## F. Sensitivities (no label)

### Pooled d (same paired bootstrap as H8)

| quantity | value [95% CI], pp |
|---|---|
| d_facts = mean(d_trivia, d_popqa) | +5.0 [+2.0, +7.9] |
| d_computing = mean(d_code, d_gsm8k) | -4.7 [-7.0, -2.6] |

### Headroom-adjusted H8 (d_t / (100 - repaired(cot_nothink)), as % of the headroom)

| task | headroom, pp | draws with headroom < 5 pp | stability | adjusted d_t [95% CI], % of headroom |
|---|---:|---:|---|---|
| code | 0.9 | 100.0% | **UNSTABLE** | -1000.0 [-2700.0, -250.0] |
| gsm8k | 5.7 | 25.7% | **UNSTABLE** | -12.5 [-57.1, +15.6] |
| trivia | 74.6 | 0.0% | stable | +13.8 [+7.1, +20.0] |
| popqa | 88.8 | 0.0% | stable | -0.5 [-4.7, +3.5] |

stable tasks only (the reported value): Facts (trivia, popqa) +6.7 [+3.0, +10.4]; Computing (none) nan [nan, nan]; **adjusted H8 = nan [nan, nan]**

all tasks, unstable included (reference): Facts (trivia, popqa) +6.7 [+3.0, +10.4]; Computing (code, gsm8k) -506.3 [-1375.5, -132.4]; **adjusted H8 = +512.9 [+139.9, +1382.4]**

Unstable tasks (headroom < 5 pp in the point estimate or in more than 5% of draws): code, gsm8k.

### Finished-only (items where both arms are not low-valid)

| quantity | value [95% CI], pp |
|---|---|
| Facts = mean(d_trivia, d_popqa) | +5.1 [+2.1, +8.0] |
| Computing = mean(d_code, d_gsm8k) | -4.2 [-6.5, -2.1] |
| H8 = Facts - Computing | +9.3 [+5.5, +13.1] |

| task | selected | d_t = repaired(think) - repaired(CoT) [95% CI], pp |
|---|---:|---|
| code | 230 | -8.7 [-13.1, -4.8] |
| gsm8k | 412 | +0.2 [-1.5, +1.9] |
| trivia | 209 | +10.5 [+5.5, +15.3] |
| popqa | 241 | -0.4 [-3.8, +3.0] |

### v2 grader for trivia and popqa (no judge)

| quantity | value [95% CI], pp |
|---|---|
| Facts = mean(d_trivia, d_popqa) | +1.7 [-0.6, +4.2] |
| Computing = mean(d_code, d_gsm8k) | -4.7 [-7.0, -2.5] |
| H8 = Facts - Computing | +6.4 [+3.2, +9.9] |

| task | selected | d_t = repaired(think) - repaired(CoT) [95% CI], pp |
|---|---:|---|
| code | 230 | -8.7 [-12.9, -4.7] |
| gsm8k | 419 | -0.7 [-2.6, +1.0] |
| trivia | 342 | +3.8 [+0.0, +7.6] |
| popqa | 293 | -0.3 [-3.3, +2.6] |

## G. EXPLORATORY: reachability, conversion, bins, lock-in (think vs CoT; not a frozen rule)

Reachable = >= 1 correct sample of the arm among its 16; converted = strict plurality correct on all 16 with >= 12 valid; conversion = converted / reachable (amendment 7). Lock-in share = samples giving the original unanimous wrong answer / 16.

| task | arm | selected | reachable | converted | reach [CI] | conversion [CI] | median lock-in (reachable) |
|---|---|---:|---:|---:|---|---|---:|
| code | direct_think | 230 | 230 | 212 | 100.0 [+100.0, +100.0] | 92.2 [+88.8, +95.3] | 6.2% |
| code | cot_nothink | 230 | 230 | 229 | 100.0 [+100.0, +100.0] | 99.6 [+98.6, +100.0] | 0.0% |
| gsm8k | direct_think | 419 | 401 | 392 | 95.7 [+93.8, +97.6] | 97.8 [+96.2, +99.0] | 0.0% |
| gsm8k | cot_nothink | 419 | 409 | 397 | 97.6 [+96.0, +99.0] | 97.1 [+95.4, +98.6] | 0.0% |
| trivia | direct_think | 213 | 127 | 78 | 59.6 [+53.0, +66.3] | 61.4 [+53.1, +69.8] | 12.5% |
| trivia | cot_nothink | 213 | 129 | 57 | 60.6 [+53.8, +67.1] | 44.2 [+35.2, +53.0] | 18.8% |
| popqa | direct_think | 242 | 78 | 27 | 32.2 [+26.2, +38.1] | 34.6 [+24.0, +45.7] | 15.6% |
| popqa | cot_nothink | 242 | 80 | 32 | 33.1 [+27.2, +38.7] | 40.0 [+29.3, +51.0] | 12.5% |

| group | measure | think [CI] | CoT [CI] | think - CoT [CI] |
|---|---|---|---|---|
| facts | reach | 45.9 [+41.3, +50.3] | 46.8 [+42.2, +51.1] | -0.9 [-4.8, +3.1] |
| facts | conv | 48.0 [+41.0, +54.7] | 42.1 [+35.1, +49.1] | +5.9 [-1.2, +13.3] |
| computing | reach | 97.9 [+96.9, +98.8] | 98.8 [+98.0, +99.5] | -1.0 [-1.7, -0.2] |
| computing | conv | 95.0 [+93.2, +96.7] | 98.3 [+97.4, +99.2] | -3.4 [-5.3, -1.5] |
| facts - computing | reach | | | +0.1 [-4.0, +4.1] |
| facts - computing | conv | | | +9.3 [+1.8, +16.8] |

Bins (reachable selected items by number of correct samples of 16; bins with fewer than 10 items are marked *small*):

| task | arm | bin | items | share of reachable | conversion | median lock-in |
|---|---|---|---:|---:|---:|---:|
| code | direct_think | 1-2 | 1 *small* | 0.4 | 0.0 | 93.8 |
| code | direct_think | 3-5 | 5 *small* | 2.2 | 0.0 | 75.0 |
| code | direct_think | 6-9 | 18 | 7.8 | 33.3 | 50.0 |
| code | direct_think | 10-16 | 206 | 89.6 | 100.0 | 6.2 |
| code | cot_nothink | 1-2 | 1 *small* | 0.4 | 0.0 | 0.0 |
| code | cot_nothink | 3-5 | 0 *small* | 0.0 | nan | nan |
| code | cot_nothink | 6-9 | 0 *small* | 0.0 | nan | nan |
| code | cot_nothink | 10-16 | 229 | 99.6 | 100.0 | 0.0 |
| gsm8k | direct_think | 1-2 | 1 *small* | 0.2 | 0.0 | 0.0 |
| gsm8k | direct_think | 3-5 | 4 *small* | 1.0 | 0.0 | 0.0 |
| gsm8k | direct_think | 6-9 | 5 *small* | 1.2 | 40.0 | 0.0 |
| gsm8k | direct_think | 10-16 | 391 | 97.5 | 99.7 | 0.0 |
| gsm8k | cot_nothink | 1-2 | 8 *small* | 2.0 | 0.0 | 0.0 |
| gsm8k | cot_nothink | 3-5 | 1 *small* | 0.2 | 0.0 | 0.0 |
| gsm8k | cot_nothink | 6-9 | 8 *small* | 2.0 | 62.5 | 0.0 |
| gsm8k | cot_nothink | 10-16 | 392 | 95.8 | 100.0 | 0.0 |
| trivia | direct_think | 1-2 | 29 | 22.8 | 0.0 | 62.5 |
| trivia | direct_think | 3-5 | 18 | 14.2 | 11.1 | 21.9 |
| trivia | direct_think | 6-9 | 21 | 16.5 | 81.0 | 31.2 |
| trivia | direct_think | 10-16 | 59 | 46.5 | 100.0 | 0.0 |
| trivia | cot_nothink | 1-2 | 48 | 37.2 | 0.0 | 43.8 |
| trivia | cot_nothink | 3-5 | 19 | 14.7 | 5.3 | 31.2 |
| trivia | cot_nothink | 6-9 | 21 | 16.3 | 71.4 | 12.5 |
| trivia | cot_nothink | 10-16 | 41 | 31.8 | 100.0 | 0.0 |
| popqa | direct_think | 1-2 | 31 | 39.7 | 0.0 | 18.8 |
| popqa | direct_think | 3-5 | 18 | 23.1 | 5.6 | 18.8 |
| popqa | direct_think | 6-9 | 13 | 16.7 | 76.9 | 25.0 |
| popqa | direct_think | 10-16 | 16 | 20.5 | 100.0 | 6.2 |
| popqa | cot_nothink | 1-2 | 34 | 42.5 | 0.0 | 25.0 |
| popqa | cot_nothink | 3-5 | 13 | 16.2 | 15.4 | 12.5 |
| popqa | cot_nothink | 6-9 | 11 | 13.8 | 72.7 | 18.8 |
| popqa | cot_nothink | 10-16 | 22 | 27.5 | 100.0 | 6.2 |

## Run settings (vLLM version recorded per run)

| task | arm | exp1.py | vLLM | n_steps | sampling_seconds |
|---|---|---|---|---:|---:|
| code | cot_nothink | c88ace49075a | 0.35.0 | 367 | 1529 |
| code | direct_nothink | e7be16abb16f | 0.34.0 | 800 | 290 |
| code | direct_think | e7be16abb16f | 0.34.0 | 800 | 4067 |
| gsm8k | cot_nothink | c88ace49075a | 0.35.0 | 555 | 2859 |
| gsm8k | direct_nothink | e7be16abb16f | 0.34.0 | 1319 | 827 |
| gsm8k | direct_think | e7be16abb16f | 0.34.0 | 1319 | 17599 |
| popqa | cot_nothink | c88ace49075a | 0.35.0 | 459 | 1021 |
| popqa | direct_nothink | c88ace49075a | 0.35.0 | 2000 | 743 |
| popqa | direct_think | c88ace49075a | 0.35.0 | 459 | 3505 |
| trivia | cot_nothink | c88ace49075a | 0.35.0 | 508 | 1905 |
| trivia | direct_nothink | e7be16abb16f | 0.34.0 | 2000 | 875 |
| trivia | direct_think | e7be16abb16f | 0.34.0 | 2000 | 18998 |

## Judge coverage (diagnostic)

Wrong (item, answer) samples on the v2-selected items of the knowledge tasks that have NO judge verdict in the supplied caches (counted as wrong):

| task | arm | wrong samples | without a verdict |
|---|---|---:|---:|
| trivia | direct_nothink | 5447 | 0 |
| trivia | direct_think | 4061 | 0 |
| trivia | cot_nothink | 4235 | 0 |
| popqa | direct_nothink | 4676 | 0 |
| popqa | direct_think | 4287 | 0 |
| popqa | cot_nothink | 4274 | 0 |
