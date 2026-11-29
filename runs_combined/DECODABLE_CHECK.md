# DECODABLE CHECK — how the "decodable" rule labels the 16 master-table cells

Compiled 2026-11-29. CPU only. Uses existing results; no file was changed and nothing was recomputed except the rule logic. The read-only script is in the session scratchpad (`decodable_check.py`).

* **Source of every number:** `runs_combined/phase2/master_table.json` (field `dec`). `build_master.py` copied that field from:
  * `analysis.json` of each run (execution rows);
  * `run-pilot-results/relabel_judge/<root>/<run>/analysis.json`, the v2+judge refits (trivia / PopQA main rows) (`runs_combined/phase2/build_master.py:2-3, 23, 42-43`).
* **Check:** Rule A recomputed from these numbers equals the stored `high` flag in all 16 cells (asserted in the script).
* **Scope:** the 16 cells are the master-table cells with hidden states under the main grading (strict for execution, v2+judge for trivia / PopQA). The v2 sensitivity rows are excluded.

## 1. The pass criterion in the code

**Rule A (current master-table rule)**, `runs_combined/phase2/build_master.py:69-74`:

```python
def decod(a):
    pr = {p["probe"]: p for p in a["probes"]}[HEAD]
    d = {nm: a.get(blk, {}).get(HEAD) for nm, blk in (("placebo", "paired_vs_placebo"), ("output", "paired_vs_output_combined"), ("text", "paired_vs_text"))}
    high = bool(d["placebo"] and d["output"] and d["placebo"]["auroc_diff_ci"][0] > 0 and d["output"]["auroc_diff_ci"][0] > 0)
    ...
                text_flag=bool(d["text"] and d["text"]["auroc_diff_ci"][0] <= 0), ...
```

* **Pass** = the 95% CI lower bound of the paired **AUROC** difference (headline probe − baseline) is > 0 against the **placebo AND the output** baseline.
* **Not used by Rule A:**
  * the Type A difference;
  * the text baseline, which only sets the "text explains signal" note (`text_flag`: text AUROC-difference CI lower bound ≤ 0).
* **Headline probe** `HEAD = real_post_linear_unanonly`. Baselines:
  * `placebo_post_linear_unanonly`
  * `output_len_logprob_unanonly`
  * `text_post_tfidf_unanonly`

**The differences and their CIs** (`exp1.py:1733-1752`, `paired_tests`):
* `auroc_diff = AUROC(probe) − AUROC(baseline)` (line 1743).
* `typeA_diff = (TPR@10%FPR(probe) − TPR@10%FPR(baseline)) / 0.9` (line 1744). This is not clipped at 0, unlike the reported Type A share.
* `auroc_diff_ci = group_bootstrap_diff(...)` (line 1746).
* `typeA_diff_ci` = the TPR-difference CI / 0.9 (lines 1747-1748).
* The code's own flag `probe_beats_baseline` = AUROC-diff CI lower bound > 0 **and** Type A-diff CI lower bound > 0 (line 1749). It is stored but **not used** by the master table.

**Rule B (as requested)** = Rule A **and** the Type A difference vs the **text** baseline has a 95% CI lower bound > 0.

**Two sensitivity variants:**
* **Rule B-auc** = Rule A and the text **AUROC** difference CI lower bound > 0.
* The code's own flag for all three baselines ("full") is in the table's last rule column.

## 2. Bootstrap interval type and grouping

* **Interval:** **percentile** bootstrap, 2.5th / 97.5th percentile (`group_bootstrap_diff`, `exp1.py:1608-1621`).
  * **Paired:** both scores are evaluated on the same resampled groups in each draw.
  * **1000 resamples**: the default `n_boot=1000`; `paired_tests` passes none (line 1746). Seed 0. Draws giving NaN are dropped.
* **What is resampled:** groups (`groups[unan]`), on the unanimous steps only (`y_u, g_u`; `exp1.py:1915` in `analyze`, `1815` in `rescore`).
* **Scores:** out-of-fold scores of repeat 0 of the 5-repeat grouped CV (`keep[variant] = (oofs[0], …)`, `exp1.py:1671, 1889`).
* **Grouping for GSM8K and CRUXEval:** **each item is its own group** (`"group": sid` with `sid` = item id; `exp1.py` `build_gsm8k` line 809 and `build_cruxeval` line 902). Verified in the stored runs: group == id for every row.

  | run | rows / groups |
  |---|---|
  | Llama gsm8k direct | 1319 / 1319 |
  | Qwen gsm8k default | 1319 / 1319 |
  | Qwen gsm8k direct | 1319 / 1319 |
  | Llama CRUXEval direct | 800 / 800 |
  | Qwen CRUXEval default | 800 / 800 |

  * GSM8K and CRUXEval items are independent, so item-level resampling is the grouped bootstrap there.
  * Trivia and PopQA are also grouped by item.
  * For contrast, code / strings / lists are grouped by **program** of 8 statements (e.g. Qwen code direct: 2000 rows in 250 groups; group `code_p61` for id `code_p61_l2`).

## 3. All 16 cells

* AUROC and Type A of the headline probe: unanimous steps; group-bootstrap 95% CI.
* Δ = probe − baseline [95% CI].
* Labels: YES = decodable.

| cell (model, task, prompt, grader) | n UW | Type A | AUROC | Δ AUROC vs placebo | Δ Type A vs placebo | Δ AUROC vs output | Δ Type A vs output | Δ AUROC vs text | Δ Type A vs text | **Rule A** | **Rule B** | Rule B-auc | code flag, all 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama code (direct, strict) | 54 | 0.44 [0.27, 0.60] | 0.773 [0.700, 0.842] | +0.274 [+0.176, +0.372] | +0.473 [+0.278, +0.604] | −0.011 [−0.082, +0.060] | +0.103 [−0.113, +0.320] | +0.242 [+0.135, +0.351] | +0.370 [+0.173, +0.531] | NO | NO | NO | NO |
| Qwen code (direct, strict) | 356 | 0.60 [0.52, 0.71] | 0.891 [0.868, 0.912] | +0.080 [+0.051, +0.110] | +0.159 [+0.044, +0.334] | +0.044 [+0.019, +0.072] | +0.087 [−0.033, +0.224] | +0.126 [+0.094, +0.159] | +0.287 [+0.160, +0.391] | YES | YES | YES | NO |
| Llama CRUXEval (direct, strict) | 40 | 0.28 [0.02, 0.53] | 0.702 [0.598, 0.800] | +0.054 [−0.060, +0.164] | +0.111 [−0.150, +0.361] | +0.130 [+0.005, +0.255] | +0.222 [−0.064, +0.511] | +0.021 [−0.098, +0.146] | −0.028 [−0.351, +0.313] | NO | NO | NO | NO |
| Qwen CRUXEval (default, strict) | **21** | 0.37 [0.13, 0.63] | 0.778 [0.668, 0.882] | +0.198 [+0.044, +0.341] | +0.317 [+0.000, +0.622] | +0.421 [+0.247, +0.597] | +0.370 [+0.101, +0.675] | +0.192 [+0.027, +0.366] | +0.106 [−0.202, +0.423] | YES | **NO** | YES | NO |
| Llama gsm8k (direct, strict) | 58 | 0.04 [0.00, 0.22] | 0.632 [0.520, 0.731] | +0.201 [+0.059, +0.334] | −0.019 [−0.182, +0.214] | −0.143 [−0.256, −0.031] | −0.230 [−0.624, +0.078] | +0.019 [−0.120, +0.144] | −0.096 [−0.287, +0.106] | NO | NO | NO | NO |
| Qwen gsm8k (default, strict) | 141 | 0.09 [0.00, 0.26] | 0.627 [0.561, 0.695] | +0.105 [+0.019, +0.195] | −0.016 [−0.184, +0.180] | +0.074 [−0.016, +0.167] | +0.071 [−0.075, +0.252] | +0.100 [−0.001, +0.199] | +0.032 [−0.102, +0.231] | NO | NO | NO | NO |
| Qwen gsm8k (direct, strict) | 180 | 0.19 [0.04, 0.28] | 0.654 [0.600, 0.704] | +0.135 [+0.064, +0.221] | +0.136 [−0.035, +0.237] | −0.047 [−0.112, +0.018] | −0.068 [−0.236, +0.101] | +0.157 [+0.082, +0.236] | +0.130 [−0.025, +0.252] | NO | NO | NO | NO |
| Llama lists (direct, strict) | 116 | 0.75 [0.65, 0.84] | 0.933 [0.910, 0.953] | +0.132 [+0.093, +0.169] | +0.441 [+0.288, +0.605] | +0.353 [+0.293, +0.411] | +0.738 [+0.602, +0.858] | +0.044 [+0.017, +0.072] | +0.192 [+0.052, +0.347] | YES | YES | YES | YES |
| Qwen lists (direct, strict) | 286 | 0.74 [0.67, 0.81] | 0.914 [0.896, 0.931] | +0.133 [+0.101, +0.162] | +0.346 [+0.252, +0.440] | +0.171 [+0.137, +0.205] | +0.396 [+0.283, +0.506] | +0.037 [+0.017, +0.056] | +0.152 [+0.047, +0.279] | YES | YES | YES | YES |
| Llama PopQA (direct, v2+judge) | 99 | 0.29 [0.17, 0.41] | 0.771 [0.723, 0.816] | +0.250 [+0.182, +0.319] | +0.292 [+0.157, +0.418] | +0.227 [+0.150, +0.296] | +0.325 [+0.174, +0.460] | +0.000 [−0.048, +0.045] | +0.011 [−0.144, +0.175] | YES | **NO** | NO | NO |
| Qwen PopQA (default, v2+judge) | 109 | 0.32 [0.16, 0.48] | 0.761 [0.711, 0.811] | +0.186 [+0.121, +0.252] | +0.143 [−0.010, +0.356] | +0.354 [+0.270, +0.434] | +0.377 [+0.210, +0.544] | −0.031 [−0.082, +0.022] | +0.020 [−0.135, +0.203] | YES | **NO** | NO | NO |
| Llama strings (direct, strict) | 114 | 0.72 [0.60, 0.81] | 0.901 [0.871, 0.932] | +0.170 [+0.115, +0.224] | +0.458 [+0.275, +0.586] | +0.170 [+0.111, +0.229] | +0.526 [+0.364, +0.669] | +0.096 [+0.055, +0.144] | +0.409 [+0.256, +0.507] | YES | YES | YES | YES |
| Qwen strings (direct, strict) | 251 | 0.69 [0.56, 0.77] | 0.901 [0.878, 0.920] | +0.089 [+0.062, +0.115] | +0.283 [+0.151, +0.389] | +0.208 [+0.171, +0.249] | +0.478 [+0.354, +0.606] | +0.138 [+0.099, +0.174] | +0.332 [+0.192, +0.452] | YES | YES | YES | YES |
| Llama trivia (direct, v2+judge) | 52 | 0.27 [0.12, 0.42] | 0.680 [0.600, 0.757] | +0.096 [−0.009, +0.209] | +0.278 [+0.067, +0.431] | +0.181 [+0.089, +0.277] | +0.363 [+0.212, +0.505] | +0.094 [−0.017, +0.206] | +0.150 [−0.073, +0.347] | NO | NO | NO | NO |
| Qwen trivia (default, v2+judge) | 117 | 0.32 [0.22, 0.43] | 0.775 [0.729, 0.817] | +0.274 [+0.192, +0.348] | +0.237 [+0.111, +0.398] | +0.240 [+0.174, +0.299] | +0.294 [+0.192, +0.426] | +0.237 [+0.171, +0.302] | +0.323 [+0.209, +0.444] | YES | YES | YES | YES |
| Qwen trivia (direct, v2+judge) | 128 | 0.48 [0.37, 0.59] | 0.835 [0.798, 0.871] | +0.372 [+0.309, +0.439] | +0.477 [+0.352, +0.605] | +0.393 [+0.331, +0.449] | +0.530 [+0.412, +0.643] | +0.266 [+0.208, +0.325] | +0.399 [+0.273, +0.529] | YES | YES | YES | YES |

Counts: Rule A 10 of 16 decodable; Rule B 7 of 16; Rule B-auc 8 of 16; code flag on all three baselines 7 of 16.

## 4. Cells whose label changes (Rule A → Rule B)

| cell | Rule A → Rule B | reason (text baseline) | box (repair unchanged) |
|---|---|---|---|
| **Qwen2.5-7B CRUXEval (default)** | YES → NO | Δ Type A vs text +0.106 [−0.202, +0.423]; its Δ AUROC vs text +0.192 [+0.027, +0.366] does pass | SLIP → **UNCOMPUTED** (repaired +50 [+33, +67]) |
| **Llama-3.1-8B PopQA (direct, v2+judge)** | YES → NO | Δ Type A vs text +0.011 [−0.144, +0.175] (Δ AUROC +0.000 [−0.048, +0.045]) | UNKNOWN → **"not observed" cell** (not decodable + not repairable; repaired +5 [+2, +10]) |
| **Qwen2.5-7B PopQA (default, v2+judge)** | YES → NO | Δ Type A vs text +0.020 [−0.135, +0.203] (Δ AUROC −0.031 [−0.082, +0.022]) | UNKNOWN → **"not observed" cell** (repaired +9 [+3, +15]) |

No cell changes from NO to YES; Rule B can only remove cells.

**Under Rule B-auc** (text AUROC instead of Type A): only the two PopQA cells change. Qwen CRUXEval stays decodable (SLIP).

**Consequences for the taxonomy** (box rule `build_master.py:77-95`; repair cutoffs +40 with CI lower bound > +20 / ≤ +20, lines 83-84):
* Under Rule B (and B-auc), **UNKNOWN becomes empty**. Both PopQA cells move to "not decodable + not repairable", which is currently reported as "not observed".
* Under Rule B, Qwen CRUXEval moves SLIP → UNCOMPUTED. It has only 21 UW items, below the `MIN_UW = 30` underpowered flag (`build_master.py:22`).
* The three trivia cells stay "unclassified" (intermediate repair) under every rule.

**Code flag on all three baselines.** Requiring the code's own flag against all three baselines (AUROC **and** Type A CIs > 0) also drops:
* **Qwen code (direct):** Δ Type A vs output +0.087 [−0.033, +0.224].
* **Qwen CRUXEval:** Δ Type A vs placebo lower bound +0.000, not > 0.

Under that rule Qwen code would move SLIP → UNCOMPUTED, leaving 7 decodable cells: lists ×2, strings ×2, Qwen trivia ×2 and none else.

## 5. Notes

* **Type A-difference CIs are much wider than AUROC-difference CIs**, because TPR at a single FPR is a noisier statistic. Rule B is therefore stricter than Rule B-auc mostly through noise in small cells (Qwen CRUXEval: 21 UW).
* **Type A vs its difference:** the Type A share is clipped at 0 (`exp1.py:1633`); the Type A difference is not (line 1744). A cell can show Type A 0.04 and a negative difference (Llama gsm8k).
* **The output baseline** is `output_len_logprob`: a 2-feature logistic regression on answer length and the majority answer's mean log-prob.
* **The text baseline** is a character 3-5-gram TF-IDF logistic regression on the user prompt + the normalized majority answer (`exp1.py:1724-1727`).
