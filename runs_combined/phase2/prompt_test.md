# Prompt test: do better "thinking" prompts repair knowledge errors?

## Decision rule (written 2026-11-28, BEFORE the run; not to be changed after seeing the results)

Main grader v2+judge; v2 is reported alongside. A *cell* = model x task x terse prompt that defined the selection (Qwen trivia default, Qwen trivia direct, Llama trivia, Qwen PopQA, Llama PopQA).

* If **neither** new prompt (recall, stepback) reaches **repaired >= +40 pp** in any cell, **and** no paired gain over the same-session cot re-run has a **95% CI lower bound > +15 pp**, the claim stands: **"better prompts do not close the gap"**.
* If **one does** (in any cell, under v2+judge), we report it honestly and change the claim to: **"plain CoT does not repair knowledge errors; structured recall prompts partly do"**, naming the cells and prompts that met the rule.
* Applied mechanically by `prompt_analysis.py` (`decision()`), tested in `test_prompt.py`. Under v2 only (not v2+judge), a hit is reported but does not change the claim.

## Design

* **Question.** Is the low repair of knowledge errors (trivia +24 to +27 pp, PopQA +5 to +9 pp under v2+judge, vs +50 to +94 pp on computing tasks) only a property of our plain cot prompt?
* **Prompts** (knowledge tasks only; they replace exactly the instruction sentence that cot replaces; system prompt, question, `ANSWER:` line and grading are identical to cot; max_tokens 1024):
  * `recall`: "Before answering, write down the key facts you remember about the people, places, dates or things in the question, in 2-5 short lines. Then use those facts to reason to the answer."
  * `stepback` (Step-Back prompting, Zheng et al., 2023): "First ask yourself a more general background question about this topic and answer it. Then use that background to answer the original question."
  * `cot`: the plain cot prompt, **re-run in the same Kaggle session** on the same items (same vLLM version), so recall and stepback are compared with cot under identical conditions.
* **Sampling**: K = 16, T = 0.7, seed 0, seed_mode engine, the item list of the original runs (2000 items, seed 0) filtered with `--ids_file`.
* **Items** (`prompt_items.json`, made by `prompt_items.py` from the stored runs; the selection is NOT changed): per model x task, the union of the items selected as unanimous-wrong on terse samples 1-8 (over the terse prompts and over v2 / v2+judge), plus a seeded random 200-item control sample for overall accuracy.

| model x task | selected (union) | per selection | control | items sampled per prompt |
|---|---|---|---|---|
| Qwen2.5-7B trivia | 296 | default v2 150, default v2+judge 108, direct v2 233, direct v2+judge 159 | 200 (27 overlap) | 469 |
| Llama-3.1-8B trivia | 118 | direct v2 118, direct v2+judge 59 | 200 (12 overlap) | 306 |
| Qwen2.5-7B PopQA | 125 | default v2 125, default v2+judge 98 | 200 (11 overlap) | 314 |
| Llama-3.1-8B PopQA | 151 | direct v2 151, direct v2+judge 118 | 200 (20 overlap) | 331 |

* **Control** for the split-half: the stored terse samples 9-16 (unchanged). New prompts are scored on their samples 9-16 (same convention as the cot analysis).
* **Grading**: v2 and v2+judge. The notebook judges only the NEW wrong (item, answer) pairs (Llama-3.1-8B, judge prompt v2; `--prev_judge_cache` skips the 71,445 pairs judged before); the analysis merges both caches.

## Analysis (fixed now: `prompt_analysis.py`)

For each model x task x selection x prompt (cot, recall, stepback), under v2 and v2+judge: consensus broken, repaired (split-half, group bootstrap 95% CI), repaired on finished replies only, low-valid share, paired difference recall - cot and stepback - cot on the same selected items (item bootstrap 95% CI), overall accuracy on the 200 control items. Then the decision rule above. The script reproduces the stored numbers when fed the stored cot run (Llama PopQA: 151 / 118 selected, broken -46 pp, repaired +5 pp, finished-only +7 pp; `test_prompt.py`).

## Notebook and GPU estimate

`exp1_PROMPT.ipynb` (MODE fixed `PROMPT`, 12 cells): install, embedded exp1.py (sha256 printed), config with the embedded item ids, HF-token cell, sampling loop (12 runs, Qwen first, cot first within a model x task; skip when done; time guard 11 h; exit 3 not retried, other crashes retried once; status.json; RUN SUMMARY), judge cell (only after all 12 runs). The vLLM canary runs inside every sampling run (as in all earlier runs). Output: `/kaggle/working/runs_PROMPT/` (12 run folders, `judge/judge_cache.json`, `status.json`).

**HF_TOKEN** is needed: the 6 Llama-3.1-8B sampling runs and the judge step (Llama-3.1-8B). The 6 Qwen runs do not need it.

**Optional input dataset**: the earlier Llama judge cache (`run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`, 4.6 MB) as a Kaggle dataset; then only new pairs are judged. Without it all wrong pairs of the 12 runs are judged (same result, about 10-20 min more).

GPU estimate (2 x T4, vLLM; from the stored cot runs on exactly these items: tokens per sample and seconds per item):

| part | basis | estimate |
|---|---|---|
| cot re-runs (4) | Qwen trivia 6 min, Qwen PopQA 4 min, Llama trivia 21 min, Llama PopQA 19 min | 50 min |
| recall + stepback (8) | 1.5x cot each (range 1-2.5x: longer replies, more cap hits) | 150 min (100-250) |
| model load + canary | 12 runs x 4-6 min | 50-70 min |
| judge | new pairs about 8-15k (old cot produced 5.6k distinct wrong pairs on these items; recall / stepback add new ones), 0.07 s/pair (not measured) + load | 15-25 min |
| **total** | | **about 4.5 h (range 3.5-6.5 h)**; fits one session (budget 11 h) |
