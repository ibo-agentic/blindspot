# Mechanism notebooks: run order and expected time (built 2026-11-29, not run)

* **Generator:** `make_notebook.py`, with `NB_ONLY=exp1_RECOG.ipynb,exp1_THIRD_SMOKE.ipynb,exp1_THIRD.ipynb`. That filter writes only these three notebooks; the earlier notebooks keep the `exp1.py` they were run with.
* **Rules:** frozen in `DECISION_RULES.md`, sha256 `66c61c9419fe27ea…` (`DECISION_RULES.sha256.txt`). Every notebook prints the hash, and the hash was recorded before the notebooks were built.
* **Every notebook writes:**
  * `status.json`;
  * per run, a config with `versions` and `exp1_sha256`: `sample_config.json` for sampling runs, `recognition_config.json` for the recognition runs;
  * a zip of its output folder (`/kaggle/working/runs_<MODE>.zip`).
* **Recovery:** all three are resumable (re-running skips finished stages) and stop retrying on deterministic errors (exit 3).

| order | notebook | what it does | needs | expected time (2 × T4) |
|---|---|---|---|---|
| 1 | `exp1_RECOG.ipynb` | Teacher-forced mean log-prob per token of gold / same-type foil / own wrong answer after the stored terse prompt + `ANSWER:`. 1,285 items (embedded, = `recognition_items.json`): 485 selected trivia / PopQA items + 800 always-correct. Qwen2.5-7B and Llama-3.1-8B. HF transformers fp16; no vLLM install. | Internet, HF_TOKEN (Llama) | **about 20-40 min**: ≈ 3,055 forward passes × ≤ 0.125 s (stored hidden-state step timings, which include model load) ≈ 6-7 min, plus 2 model downloads / loads |
| 2 | `exp1_THIRD_SMOKE.ipynb` | 50 items per task (gsm8k, CRUXEval, trivia, PopQA), terse `direct` + `cot`, K = 16. Applies the frozen smoke rule (`exp1.py smoke_check`). Mistral-7B-Instruct-v0.3 first; Granite-3.1-8B-Instruct only if Mistral fails. Writes `smoke_decision.json`. | Internet, HF_TOKEN (Mistral is gated: accept its terms) | **25-40 min** if Mistral passes; **50-80 min** if Granite is also run (per model: 8 vLLM starts, terse 50 × 1.8 s, cot 50 × 8-22 s from the stored Qwen / Llama per-item times) |
| 3 | `exp1_THIRD.ipynb` | Terse `direct` K = 16 on all items (1319 / 800 / 2000 / 2000). Then `stage_ids` (selected on terse 1-8 + 200 seeded controls per task). Then `cot` K = 16 on those ids. Then the Llama-3.1-8B judge on the new wrong trivia / PopQA pairs. | Attach `smoke_decision.json` from step 2 (otherwise it defaults to Mistral); optionally the old Llama `judge_cache.json`; Internet; HF_TOKEN | **about 2.5-4 h**: terse 0.6-0.9 h + cot on ~1,300-1,450 items 0.8-2.1 h + loads ~0.7 h + judge ~0.3-0.5 h; time guard 11 h |

**Order and parallelism:**
* Steps 1 and 2 are independent and can run in parallel sessions if the GPU quota allows.
* Step 3 needs step 2's `smoke_decision.json`.
* **Total GPU time:** about 3.5-5.5 h (or about 4-6 h if Granite is needed).

**Behaviour if a chat template rejects a system message:**
* `exp1.chat_prompt` puts the system text at the start of the user message and prints a NOTE once.
* `sample_config.json` then has `system_in_user: true`, which the THIRD run summary prints.
* Qwen and Llama templates accept the system role, so their behaviour is unchanged (tested).

**After the runs (CPU):**

| result | analysis |
|---|---|
| recognition | `python runs_combined/mechanism/recognition_analysis.py --scores_root <unzipped runs_RECOG>`. Applies DECISION_RULES section 1 mechanically and writes `recognition_results.md` / `.json`. Tested on synthetic scores for every branch. |
| third family | (added 2026-11-29) `python runs_combined/mechanism/third_family_analysis.py --third_root <unzipped runs_THIRD> --smoke_root <unzipped runs_THIRD_SMOKE> --judge_cache run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`. Applies DECISION_RULES section 2 (smoke thresholds; replicates / partial / fails; < 30 selected = underpowered). Tested on fake outputs for every outcome (`test_third_family.py`). Hash in `ANALYSIS_SCRIPTS.sha256.txt`. |

**Amendment 1** (`DECISION_RULES_AMENDMENT_1.md`, sha256 in `DECISION_RULES_AMENDMENT_1.sha256.txt`):
* The trivia foil is now the gold of the most similar other trivia question (TF-IDF cosine); PopQA foils are unchanged.
* Two reported-only checks were added (foil difficulty per task; PopQA unrepaired vs always-correct).
* `exp1_RECOG.ipynb` was regenerated alone after it and prints both rule hashes. The other notebooks were not touched.
