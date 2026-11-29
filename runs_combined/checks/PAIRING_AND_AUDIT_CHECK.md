# Pairing trace, row-117 check, blind PopQA audit

Compiled 2026-11-29. CPU only. No existing file was changed. The scripts and their raw outputs are in this folder:

| file | what |
|---|---|
| `trace_pairs.py` → `trace_pairs_output.txt` | item 1 |
| `judge_eval_without_row117.py` → `judge_eval_without_row117_output.txt` | item 2 |
| `make_popqa_blind_audit.py`, `score_popqa_blind_audit.py` and the audit files | item 3 |

## 1. Which terse run is paired with which cot run

### 1.1 How the code pairs runs

* **Discovery** (`exp1.py:2307-2316`, `_discover_runs`): roots in the given order; inside each root, `sorted(glob(root/**/samples.jsonl, recursive=True))`.
* **Pairing in `regress`** (execution rows of the master table; `runs_combined/phase2/main/regress.clean.txt`):
  * Key = (model, task, prompt style). The **first run found wins** (`exp1.py:2451`: `if key not in runs and cfg.get("k", 16) >= 16`).
  * Pairs: `default→cot`, `direct→cot`, `direct_nothink→direct_think` (`exp1.py:2454`).
  * Items = terse ids that also exist in the cot run (`exp1.py:2469`). A pair with fewer than 50 common items is skipped (`2470`).
* **Pairing in `graders`** (trivia / PopQA rows, v2 and v2+judge; `runs_combined/phase2/graders_v2/`) and in `extra_checks.py` section C (finished-only):
  * `_terse_cot_pairs` (`exp1.py:2827-2834`): the same first-found-wins rule, terse ∈ {default, direct} → `cot`.
  * Called at `exp1.py:4051`; common ids at `4067`; split-half needs ≥ 20 ids (`3953`).
* **Hidden-state numbers** (`runs_combined/phase2/build_master.py:17, 35-45`): the same root list (`roots.txt`). It takes the first folder per key from `root/*/sample_config.json` and its `analysis.json`; v2+judge refits come from `run-pilot-results/relabel_judge/*/<same folder name>/analysis.json`.
* **Root order** (`runs_combined/phase2/roots.txt`):
  1. `unzipped_S1/runs_S1/p2a`
  2. `S1/p2b`
  3. `S2/p2b`
  4. `S2/p2c`
  5. `S3/p2d`
  6. `knowledgefull`
  7. `journalrun`
  8. `reasoningpilot`
  9. `tacl`
  10. `tacl_fix`

  The T = 1.0 runs (`S1/p2e`) are **not** in the list.
* **Evidence that this is what produced the stored numbers:**
  * The exact command lines are not stored. However, `trace_pairs.py` emulates the rule over `roots.txt` and recomputes n_selected (v2, strict) for every pair.
  * All **20** values equal the stored ones: `main/regress.clean.txt` lines 5-24, and `graders_v2` v2 rows: Qwen trivia 150 / 233, Llama trivia 118, Qwen PopQA 125, Llama PopQA 151.
  * The emulation also asserts that `regress` and `_terse_cot_pairs` choose the same folders.

### 1.2 The pairs

All folders are under `run-pilot-results/`. "Shadowed" = a later run with the same key that the first-found rule ignores. Group counts are bootstrap groups among the common items.

**The 16 master-table cells with hidden states, plus the probe-less rows:**

| cell | terse run (selection + control) | cot run | terse n / cot n | common items (groups) | n selected v2 (stored) | shadowed runs |
|---|---|---|---|---|---|---|
| Llama code direct | `unzipped_journalrun/runs_journal/Llama-3.1-8B-Instruct__code__direct` | `unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__code__cot` | 2000 / 400 | **400 (50 programs)** | 15 | terse: reasoningpilot `…code__direct` (400) |
| Llama strings direct | `unzipped_journalrun/…/Llama-3.1-8B-Instruct__strings__direct` | `unzipped_knowledgefull/…/Llama-3.1-8B-Instruct__strings__cot` | 2000 / 400 | **400 (50)** | 31 | terse: reasoningpilot |
| Llama lists direct | `unzipped_journalrun/…/Llama-3.1-8B-Instruct__lists__direct` | `unzipped_knowledgefull/…/Llama-3.1-8B-Instruct__lists__cot` | 2000 / 400 | **400 (50)** | 34 | terse: reasoningpilot |
| Llama gsm8k direct | `unzipped_knowledgefull/…/Llama-3.1-8B-Instruct__gsm8k__direct` | `unzipped_knowledgefull/…/Llama-3.1-8B-Instruct__gsm8k__cot` | 1319 / 1319 | 1319 (1319) | 72 | – |
| Llama CRUXEval direct | `unzipped_S2/runs_S2/p2c/Llama-3.1-8B-Instruct__cruxeval__direct` | `unzipped_S2/runs_S2/p2c/Llama-3.1-8B-Instruct__cruxeval__cot` | 800 / 800 | 800 (800) | 59 | tacl 150-item direct + cot |
| Llama trivia direct | `unzipped_knowledgefull/…/Llama-3.1-8B-Instruct__trivia__direct` | `unzipped_knowledgefull/…/Llama-3.1-8B-Instruct__trivia__cot` | 2000 / 2000 | 2000 (2000) | 118 | – |
| Llama PopQA direct | `unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__direct` | `unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__cot` | 2000 / 2000 | 2000 (2000) | 151 | tacl 150-item direct + cot |
| Qwen code direct | `unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__code__direct` | `unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__code__cot` | 2000 / 400 | **400 (50)** | 95 | terse: tacl_fix 150-item |
| Qwen strings direct | `unzipped_S1/…/p2a/Qwen2.5-7B-Instruct__strings__direct` | `unzipped_reasoningpilot/…/Qwen2.5-7B-Instruct__strings__cot` | 2000 / 400 | **400 (50)** | 49 | – |
| Qwen lists direct | `unzipped_S1/…/p2a/Qwen2.5-7B-Instruct__lists__direct` | `unzipped_reasoningpilot/…/Qwen2.5-7B-Instruct__lists__cot` | 2000 / 400 | **400 (50)** | 63 | – |
| Qwen gsm8k default | `unzipped_knowledgefull/…/Qwen2.5-7B-Instruct__gsm8k` | `unzipped_knowledgefull/…/Qwen2.5-7B-Instruct__gsm8k__cot` | 1319 / 1319 | 1319 | 146 | – |
| Qwen gsm8k direct | `unzipped_S1/…/p2a/Qwen2.5-7B-Instruct__gsm8k__direct` | `unzipped_knowledgefull/…/Qwen2.5-7B-Instruct__gsm8k__cot` (the **same** cot run as the default cell) | 1319 / 1319 | 1319 | 214 | terse: tacl 150-item |
| Qwen CRUXEval default | `unzipped_S2/…/p2c/Qwen2.5-7B-Instruct__cruxeval` | `unzipped_S2/…/p2c/Qwen2.5-7B-Instruct__cruxeval__cot` | 800 / 800 | 800 | 32 | tacl 150-item default + cot |
| Qwen trivia default | `unzipped_knowledgefull/…/Qwen2.5-7B-Instruct__trivia` | `unzipped_knowledgefull/…/Qwen2.5-7B-Instruct__trivia__cot` | 2000 / 2000 | 2000 | 150 | – |
| Qwen trivia direct | `unzipped_S1/…/p2a/Qwen2.5-7B-Instruct__trivia__direct` | `unzipped_knowledgefull/…/Qwen2.5-7B-Instruct__trivia__cot` (the **same** cot run as the default cell) | 2000 / 2000 | 2000 | 233 | terse: tacl_fix 150-item |
| Qwen PopQA default | `unzipped_S3/…/p2d/Qwen2.5-7B-Instruct__popqa` | `unzipped_S3/…/p2d/Qwen2.5-7B-Instruct__popqa__cot` | 2000 / 2000 | 2000 | 125 | tacl 150-item default + cot |
| Qwen code default (no hidden states) | `unzipped_reasoningpilot/…/Qwen2.5-7B-Instruct__code` | `unzipped_reasoningpilot/…/Qwen2.5-7B-Instruct__code__cot` | 400 / 400 | 400 (50) | 27 | – |
| Qwen3 code, nothink → think | `unzipped_S1/runs_S1/p2b/Qwen3-8B__code__direct_nothink` | `unzipped_S1/runs_S1/p2b/Qwen3-8B__code__direct_think` | 800 / 800 | 800 (247 programs) | 230 | tacl_fix nothink / tacl think (150 each) |
| Qwen3 gsm8k | `unzipped_S2/runs_S2/p2b/Qwen3-8B__gsm8k__direct_nothink` | `unzipped_S2/runs_S2/p2b/Qwen3-8B__gsm8k__direct_think` | 1319 / 1319 | 1319 | 419 | tacl_fix / tacl 150 each |
| Qwen3 trivia | `unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_nothink` | `unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_think` | 2000 / 2000 | 2000 | 342 | tacl 150 each |

**Notes on the pairs:**

* **Synthetic tasks use only 400 of the 2000 hidden-state items.** For the six code / strings / lists cells the terse run has 2000 items but the cot run only 400. The split-half (broken / repaired) therefore uses **400 items = 50 whole programs**: all 8 lines of programs 0-49, i.e. the 400-item run nested in the 2000-item run by id. The probe's Type A uses all 2000.
* **One cot run serves two Qwen cells.** Qwen gsm8k (default and direct) and Qwen trivia (default and direct) each share the same cot run. So the two cells per task are not independent on the cot side.
* **Different sessions on the two sides.** Several pairs combine a terse run and a cot run from different sessions (journalrun / S1 vs knowledgefull / reasoningpilot). No run stores versions before S1, so whether the vLLM versions match is unknown.
* **Qwen3 trivia** in the master table comes from `extra_checks.py` section A, which names the two folders explicitly (`runs_combined/phase2/extra_checks.py:63-64`; the same pair as above). Qwen3 code and gsm8k come from `regress`.
* **PopQA / trivia under v2+judge** use the same pairs (graders `_terse_cot_pairs`); only the labels change.

### 1.3 The 83-item code set at T = 1.0

Source: `runs_combined/phase2/extra_checks.py:78-89`, section B.

* **Ids used:** the intersection of four id sets (line 85):
  * `unzipped_S1/runs_S1/p2e/Qwen2.5-7B-Instruct__code__direct` (T = 1.0, 400 items);
  * `…/p2e/…__code__cot` (T = 1.0, 400);
  * `…/p2a/…__code__direct` (T = 0.7, 2000);
  * `unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__code__cot` (T = 0.7, 400; line 78).
* **Why only 83:** the p2e configs have `n_steps 400, pool_steps 2000`. `--pool_steps` builds the 2000-item list and keeps its **first 400** (`exp1.py:1251-1253`, `4404`). Because `build_code` shuffles the 2000 items, these 400 come from **205** programs.
  * The reasoningpilot cot run was built as a 400-item list: all 8 lines of programs 0-49.
  * The two sets overlap in **83 items from 38 programs**.
  * The other overlaps are all 400: p2e direct ∩ p2e cot, p2e ∩ p2a, p2a ∩ reasoningpilot (`trace_pairs_output.txt`, `CODE83` lines).
* **Grouping:** split-half on these 83 items, grouped by program (`extra_checks.py:42`). n selected: 11 at T = 1.0, 15 at T = 0.7 (`extra_checks.txt`).
* **gsm8k and trivia:** the T = 1.0 vs 0.7 comparison uses all 400 p2e items, because those 400 are nested in the full 1319 / 2000-item T = 0.7 runs.
* **Correction to the temperature section of `FACTS_FOR_HANDOFF.md`** (§4.10, which marked this "unverified"): the 83 are confirmed as the overlap explained above.

## 2. Hand audit: row 117 and the judge figures

* **Do the reported judge figures include row 117?** Yes. `judge_eval` keeps every row that has a hand label and a judge verdict (`exp1.py` `cmd_judge_eval`, the row filter on its first line), and it prints "150 rows" (`runs_combined/phase2/judge/judge_eval_*.txt`).
* **Where the exclusion does happen:** only the false-negative analysis of the grader (`grader_sensitivity`) drops tie-artefact rows (`exp1.py:3021-3024`). That is the "149 usable rows" in `runs_combined/phase0/TRIVIA_GRADER_REPORT.md` §1.
* **Which row is "row 117":**
  * It is a **0-based index**: data row 118, spreadsheet row 119, `trivia_qw_15839`, Llama, gold "Tony Blair", terse answer "tony blair", vote share 0.333 (the 5/5/5 tie).
  * The hand label is correct; **both judges also say correct**.
  * (Data row 117 counted 1-based is a different row, "1759" vs gold "1723-1792". It is also Llama / hand-correct / judge-correct, so dropping it gives the same figures.)

| judge | subset | n | κ (correct vs rest) | agreement | 3-class κ | false-accept | false-reject |
|---|---|---|---|---|---|---|---|
| **Llama-3.1-8B** | as reported (150) | 150 | 0.815 | 91.3% | 0.699 | 3/79 = 3.8% [1.3, 10.6] | 1/50 = 2.0% [0.4, 10.5] |
| | **without row 117** | 149 | **0.813** | 91.3% | 0.697 | **3/79 = 3.8% [1.3, 10.6]** | **1/49 = 2.0% [0.4, 10.7]** |
| | Llama answers only, without 117 | 74 | 0.811 | 90.5% | 0.668 | 2/27 = 7.4% [2.1, 23.4] | 1/36 = 2.8% [0.5, 14.2] |
| | Qwen answers only (row 117 is a Llama row) | 75 | 0.764 | 92.0% | 0.665 | 1/52 = 1.9% [0.3, 10.1] | 0/13 = 0.0% [0.0, 22.8] |
| **Qwen2.5-7B** | as reported (150) | 150 | 0.702 | 87.3% | 0.546 | 1/79 = 1.3% [0.2, 6.8] | 14/50 = 28.0% [17.5, 41.7] |
| | **without row 117** | 149 | **0.697** | 87.2% | 0.541 | **1/79 = 1.3% [0.2, 6.8]** | **14/49 = 28.6% [17.8, 42.4]** |

* **Computation:** the same formulas as `cmd_judge_eval`: Cohen's κ via `exp1._kappa`, Wilson CIs via `exp1._wilson`.
* **Inputs:** the judged audit files `run-pilot-results/unzipped_S1/judge/{Llama-3.1-8B-Instruct,Qwen2.5-7B-Instruct}_audit_judged.csv`. Their row order is identical to `runs_combined/phase0/trivia_audit_labeled.csv` (asserted).
* **Effect:** the change is at the third decimal of κ. The false-accept rate is unchanged.

## 3. Blind PopQA audit sheet

Files in this folder:

| file | purpose | open before labelling? |
|---|---|---|
| `popqa_blind_audit.csv` | **the sheet to label**: 100 rows; columns `row_id, question, gold, aliases, model_answer, hand_label` (empty) | yes |
| `popqa_blind_audit_README.txt` | label definitions and instructions | yes |
| `popqa_blind_audit_KEY.csv` | per `row_id`: item id, judge verdict, answer model, which models produced the answer, source (terse unanimous / cot), stratum population, weight, popularity | **no** |
| `popqa_blind_audit_strata.json` | population counts per stratum (it reveals the design, not the rows) | **no** |
| `make_popqa_blind_audit.py` | generator (seed 20261129) | – |
| `score_popqa_blind_audit.py` | scorer | – |

**Design** (`make_popqa_blind_audit.py`, docstring):
* **Items:** PopQA items selected as unanimous-wrong on terse samples 1-8 under v2 (strict), the split-half selection behind the PopQA repair numbers. Qwen2.5-7B `default` (125 items) and Llama-3.1-8B `direct` (151 items), runs `S3/p2d`.
* **Pairs:** distinct (item, normalized answer) pairs that v2 grades wrong, from:
  * the terse unanimous answer;
  * every one of the 16 cot samples of those items.
* **Verdict:** the main Llama judge cache (`run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`, prompt v2). The 14 ambiguous pairs are excluded; no pair lacks a verdict.
* **Answer model:** a pair produced by both models (30 pairs) is assigned to one of them at random (seeded).
* **Strata and sample:**

  | stratum (judge verdict, answer model) | population N | sampled | weight N/25 |
  |---|---|---|---|
  | correct, Llama | 79 | 25 | 3.16 |
  | correct, Qwen | 75 | 25 | 3.00 |
  | incorrect, Llama | 388 | 25 | 15.52 |
  | incorrect, Qwen | 507 | 25 | 20.28 |

  Rows are shuffled. Of the 100 sampled pairs: 71 come only from cot samples, 26 from both, 3 only from the terse answer.
* **Shown to the labeller:** `model_answer` is the answer text the judge saw (`exp1.judge_answer_text`). `aliases` are the normalized accepted forms other than the gold (truncated at 300 characters).
* **Blindness limit:** the answer's wording can still hint at the model.

**Scoring** (`score_popqa_blind_audit.py`): `python runs_combined/checks/score_popqa_blind_audit.py` once every `hand_label` is filled. It refuses to run otherwise (checked on the empty sheet).
* **Weights:** each row is weighted by N_s / 25, which corrects for the 50 / 50 judge-correct / incorrect design and the per-model split. The estimates then refer to all 1049 eligible pairs.
* **Reports, overall and per answer model:**
  * hand-correct share of the eligible pairs;
  * judge precision P(hand correct | judge correct);
  * P(hand correct | judge incorrect);
  * false-accept rate P(judge correct | hand not correct);
  * false-reject rate P(judge incorrect | hand correct);
  * weighted agreement and Cohen's κ (correct vs rest);
  * stratified-bootstrap 95% CIs (10,000 draws).
* **Ambiguous labels:** main analysis = not correct; sensitivity = correct.
* **Tests, on fake label files in the session scratchpad, not in this folder:**
  * labels equal to the judge verdicts give κ = 1, false-accept / false-reject 0, and a hand-correct share of 154/1049 = 14.7%, as expected;
  * 20%-noise labels give sensible intermediate values with CIs.
