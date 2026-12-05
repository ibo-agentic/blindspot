# runs_combined/mechanism — contents and main results

Built 2026-11-29. CPU only. No existing file was changed and nothing was committed.

| file | what |
|---|---|
| `gold_presence.py` | parts A and B (one script; definitions in its docstring) |
| `gold_presence.md` | **part A tables**: per cell, per group (computing / trivia / PopQA), Qwen3 rows, PopQA by popularity bin |
| `gold_presence_items.csv` | one row per selected item (19 cells, 2,214 rows) |
| `gold_in_reasoning_spotcheck.txt` | 20 gold-in-reasoning hits printed with context |
| `unrepaired_audit.csv` | **part B sheet to label** (100 rows, shuffled, no model names) |
| `unrepaired_audit_README.txt` | failure-type definitions and rules |
| `unrepaired_audit_KEY.csv` | model, cell, cot statistics per row; **do not open before labelling** |
| `PLAN.md` | **part C**: recognition-test and third-family plans, GPU-time estimates, proposed decision rules (not run). Superseded for the rules by `DECISION_RULES.md` |
| `gold_presence_sensitivity.py` / `.md` | (added 2026-11-29) part A with numeric-gold items excluded, next to the original rows |
| `outdated_gold_check.csv` | (added) 50 random unrepaired trivia items for you to judge for outdated or wrong golds (empty column) |
| `DECISION_RULES.md` + `DECISION_RULES.sha256.txt` | (added) **frozen rules** for the recognition test and the third family; sha256 and time recorded before any notebook was built |
| `make_recognition_items.py` → `recognition_items.json` | (added) the 1,285 recognition items (embedded in `exp1_RECOG.ipynb`) |
| `recognition_analysis.py` | (added) applies the recognition rule mechanically to the downloaded scores |
| `NOTEBOOKS.md` | (added) run order and expected time of `exp1_RECOG`, `exp1_THIRD_SMOKE`, `exp1_THIRD` |
| `DECISION_RULES_AMENDMENT_1.md` + `.sha256.txt` | (added) trivia foil = most similar question (TF-IDF); reported-only foil-difficulty and PopQA checks |
| `foil_examples.txt` | (added) 15 random (question, gold, foil) triples per task, to check the foils before the run |
| `third_family_analysis.py` | (added) applies DECISION_RULES section 2 to the THIRD / THIRD_SMOKE outputs (tested: `test_third_family.py`) |
| `ANALYSIS_SCRIPTS.sha256.txt` | (added) sha256 of `third_family_analysis.py` and `recognition_analysis.py`, recorded before any GPU result |
| `compare_grading_code.py` / `.txt` | (added) grading-code comparison of today's `exp1.py` with the Phase 2 copy (e7be16abb1) |

## Pairing and checks

* **Pairs:** the runs are paired exactly as `exp1.py` pairs them (see `runs_combined/checks/PAIRING_AND_AUDIT_CHECK.md`).
* **Repaired item:** cot fate on samples 9-16 is majority-correct.
* **Grader:** strict for computing; v2+judge for trivia / PopQA.
* **Selected-item counts:** all 19 equal the stored split-half counts.

## Part A in brief (pooled, 95% item-bootstrap CI; `gold_presence.md`)

| group | items NOT repaired | ≥ 1 of 16 cot samples correct, among NOT repaired | gold in cot reasoning, among NOT repaired | gold in reasoning but no cot sample correct (among NOT repaired with 0 correct) |
|---|---|---|---|---|
| computing (11 cells) | 177 of 810 | **69% [63, 76]** | – | – |
| trivia (3 cells) | 242 of 326 | **40% [34, 46]** | 43% [37, 49] | 16% [10, 22] |
| PopQA (2 cells) | 201 of 216 | **20% [15, 26]** | 25% [19, 31] | 12% [7, 17] |

**Reading:**
* **Computing:** in the unrepaired computing items, cot still produces the right answer in at least one of 16 samples 69% of the time. It is there, but not as the majority.
* **PopQA:** the gold shows up in any cot sample for only 20% of unrepaired items. It is mentioned anywhere in the reasoning in 25%.
* **Trivia** is in between.
* **PopQA by popularity bin** (both models; bins 0-3, n 36-65 each): gold-in-reasoning among unrepaired items is 12%, 21%, 21%, 27%. The most popular bin is much higher (82%), but on only 17 items.
* **Qwen3 thinking:** on trivia, the gold is in the reasoning for 48% of unrepaired items.

## Spot check of gold_in_reasoning (20 hits, `gold_in_reasoning_spotcheck.txt`)

Sampled first from hits on items where no cot sample is correct (65 such hits of 372).

| verdict | hits | which |
|---|---|---|
| **Genuine** (the reply names the gold as an entity / fact, usually as a candidate it then rejects or lists) | 14 | #2, #3, #5, #6, #7, #8, #9, #10, #13, #15, #16, #18, #19, #20 |
| **False match** (a number word inside unrelated text) | 2 | #4 "four" in "one of four grand slam tournaments"; #17 "five" in "won ... five more times" |
| **Gold string present but the gold itself is outdated** (time-dependent question) | 4 | #1, #11, #14 gold "Joe Biden" for the US vice-president question (replies name Biden as president); #12 gold "2001" for the most recent UK census |

* About **2 of 20 (10%) are clear false matches**, plus 4 that hinge on outdated golds.
* Numeric golds written as words are the main false-match source. A stricter variant would skip gold forms that are pure numbers or number words. Not applied; the numbers above use the rule as written.
* Note: #15 matched the alias "guy bolton" for gold "Howard Lindsay". It is an accepted PopQA answer for that item, not a false match.

## Part B

* **Sample:** 100 unrepaired selected items, 25 per model × task (trivia, PopQA), seed 20261129, shuffled.
* **Pools:**

  | model | task | unrepaired items |
  |---|---|---|
  | Llama | trivia | 43 |
  | Llama | PopQA | 112 |
  | Qwen2.5 | trivia | 152 (the union of the default and direct selections, one row per item) |
  | Qwen2.5 | PopQA | 89 |

* **Shown per row:**
  * `final_cot_answer` = the answer line of the cot **majority** answer over all 16 cot samples;
  * `cot_reply` = one full cot reply ending in that answer.
  * If no cot sample was valid, the answer says so and the reply is the first sample.
* **Labels:** failure_type ∈ {confident_wrong_fact, gold_mentioned_not_chosen, grader_miss, refusal_or_unsure, other}; precedence rule in the README.

## Re-running the tests and checks: Python version (added 2026-12-03)

* **Use `py -3.14`** (the Windows launcher), from the repo root, **without `-I`**: `py -3.14 -W ignore test_mixed.py`, and likewise every `test_*.py` and `py -3.14 runs_combined/checks/v2judge_repro.py`. This interpreter has numpy, scipy, scikit-learn, statsmodels, matplotlib, torch (2.11.0+cpu) and transformers (5.17.0), which the tests and the reproduction check need.
* **Why not `-I`:** `-I` hides the user-site packages. `v2judge_repro.py` then stops with `No module named 'statsmodels'`, and `test_analysis.py` fails because its `exp1.py hidden` subprocess does not inherit `-I`. `-I` also ignores `PYTHONIOENCODING`; use `-X utf8` for scripts that print non-ASCII text (e.g. `py -3.14 -X utf8 runs_combined/mechanism/mixed_template_review.py`).
* **Other interpreters on this machine:** `python` in Git Bash is a different 3.14 without numpy; `py -3.13` has numpy and torch but **no statsmodels**, so the repro check and the ordering / popularity code do not run there. (`runs_combined/examples/make_examples.py` and `runs_combined/checks/difficulty_check.py` were run with `py -3.13 -I`; they need only numpy and pyarrow.)
* **Run time (this machine, CPU):** all 22 test files together take about 22 minutes (`test_tacl.py` 5.5 min, `test_analysis.py` and `test_knowledge.py` 4.5 min each); `v2judge_repro.py` a few minutes. Tests regenerate `runs_syn/tiny__mult/*` (tracked); a passing run leaves `git status` clean there.
* **Rebuild the mixed notebooks and the Kaggle folder:** `NB_ONLY=exp1_MIXED_PILOT.ipynb,exp1_MIXED.ipynb py -3.14 make_notebook.py` (copies `exp1.py` into `kaggle_upload/blindspot-mixed/`, rewrites `MANIFEST.txt` and the sha256 checks in both notebooks; the other notebooks are skipped).
* **Rebuild the LiveCodeBench notebooks and their Kaggle folder (added 2026-12-03):** `NB_ONLY=exp1_LCB_PILOT.ipynb,exp1_LCB.ipynb py -3.14 make_notebook.py` (copies `exp1.py` into `kaggle_upload/blindspot-lcb/`, needs `lcb_pool.json` there; `exp1_LCB.ipynb` embeds the amendment-6 hash once `DECISION_RULES_AMENDMENT_6.sha256.txt` exists). After any change to `exp1.py`, rerun `py -3.14 runs_combined/mechanism/lcb_gold_check.py` (gate G2; `test_lcb.py` checks that `lcb_gold_check.json` was made with the current `exp1.py`).
* **The 2Wiki pilot is pinned:** `exp1_MIXED_PILOT.ipynb` and `kaggle_upload/blindspot-mixed-pilot/` (exp1.py `455d3982...`) are the record of what the pilot ran with; `make_notebook.py` skips the pilot notebook unless `REBUILD_MIXED_PILOT=1`. `NB_ONLY=exp1_MIXED.ipynb py -3.14 make_notebook.py` rebuilds only the full-run notebook and `kaggle_upload/blindspot-mixed/`.
* **Pool of the LiveCodeBench task:** `py -3.13 -I runs_combined/mechanism/lcb_build_pool.py --parquet <file> [--download]` (needs pyarrow; refuses a parquet whose sha256 is not the pinned `c54e4377...`).
