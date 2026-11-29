# GPU plans (not run): recognition test and a third model family

Written 2026-11-29. Nothing was run on a GPU.
* **Timings:** taken from the stored runs.
  * Sampling: `sampling_seconds`, `startup_s` and `n_steps` in each `sample_config.json`.
  * Forward passes: the `hidden …` entries of each `timing.json` divided by 2 × the rows in `post_ids.json` (pre + post pass).
* **Hardware assumed:** Kaggle 2 × T4 as before.
* **Decision rules:** the rules below are **proposals**. Fix them (edit or approve) **before** any run; afterwards they are frozen like the prompt-test rule.

## 1. Recognition test: does the model prefer the gold when it is shown?

**Question.** The model says the same wrong answer 8 times out of 8 and cot does not repair it. When the gold answer is *given*, does the model score it higher than its own wrong answer, or than a same-type wrong foil? This separates "knowledge present but not retrieved" from "knowledge absent".

**Items.** The selected trivia / PopQA items: the union over v2 and v2+judge selections and over the terse prompts, as in `runs_combined/phase2/prompt_items.json` "selected".

| model | task | items |
|---|---|---|
| Qwen2.5-7B | trivia | 296 |
| Llama-3.1-8B | trivia | 118 |
| Qwen2.5-7B | PopQA | 125 |
| Llama-3.1-8B | PopQA | 151 |
| **total** | | **690** |

* **Calibration set:** 200 random items per model × task that are **unanimous-correct** on the terse samples (800 items). On these the gold is the model's own answer, so the test should prefer it almost always. If it does not, the scoring is broken.

**Scoring.** Teacher-forced log-probability, HF transformers in fp16 (the same loading code as `exp1.py cmd_hidden`).
* **Context:** the stored terse chat prompt of the item (the same `system` / `user`, the same style as the selection: Llama `direct`, Qwen `default` / `direct`).
* **Continuation:** the assistant turn `ANSWER: <candidate>` followed by the model's end-of-turn token. The end-of-turn token penalizes a candidate that is only a prefix (e.g. "Paris" for "Paris Hilton").
* **Score per candidate:** mean log-prob over the candidate tokens + end-of-turn; the sum is also stored.
* **Candidates per item:**
  * **W** = the model's unanimous wrong answer (terse samples 1-8, raw answer-line text);
  * **G** = the best-scoring of the gold value and up to 3 accepted aliases (4 forms at most);
  * **F** = one **foil**: the gold of another selected item with the same PopQA property (trivia: another item's gold of the same answer type, numeric vs not), chosen with a fixed seed.

**Primary quantities, per model × task:**
* **R_W** = share of items with score(G) > score(W). The model prefers the gold over its own answer.
* **R_F** = share of items with score(G) > score(F). The model ranks the gold above a plausible same-type wrong answer.
* **Calibration:** R_F on the unanimous-correct set.
* **By popularity:** for PopQA, R_W and R_F by popularity bin and the logistic slope on log10(s_pop), as for repair.

**Proposed decision rule** (95% CIs by item bootstrap, pooled over the two models per task):

| outcome | condition |
|---|---|
| **Knowledge present, not retrieved** | R_F CI lower bound > 60% **and** R_W ≥ 25% (CI lower > 15%) |
| **Knowledge absent** | R_F CI upper bound < 60% **and** R_W ≤ 10% |
| **Partial** | otherwise; report the numbers |

* **Validity:** the test counts only if calibration R_F on unanimous-correct items is ≥ 90%. Otherwise the scoring method is not trusted and no verdict is given.
* **Paper wording, if "absent" holds for PopQA and "present" for trivia:** "cot fails on PopQA because the fact is missing; on trivia part of the failure is retrieval".

**GPU time estimate:**
* **Speed:** the hidden-state steps on these tasks ran at 0.109-0.125 s per forward pass (Qwen trivia 0.109-0.114, Qwen PopQA 0.111, Llama trivia 0.125, Llama PopQA 0.123). This includes model loading, one prompt per pass, and `output_hidden_states`; it is an upper bound.
* **Forward passes:**
  * selected items: 690 × (1 W + ≤ 4 G + 1 F) ≈ 4,140;
  * calibration: 800 × (1 G + 1 F) = 1,600;
  * total ≈ 5,740.
* **Time:** ≈ 5,740 × 0.125 s ≈ **12 min** of forward passes, plus model load / download about 5-10 min per model.
* **Total: about 30-40 min** for both models in one T4 session, or less with batching.
* **Code needed (CPU-testable first):**
  * a small `recognition` subcommand: build the candidates from the stored runs, write a candidates file, score with teacher forcing;
  * an offline test with a tiny model, as for the other subcommands.

## 2. A third model family on gsm8k, CRUXEval, trivia, PopQA (terse + cot, K = 16, no hidden states)

**Purpose.** Test whether the ordering repaired(computing) > repaired(trivia) > repaired(PopQA) holds outside Qwen and Llama. Here computing = gsm8k and CRUXEval only.

**Setup:**
* The same prompts, items (seed 0), K = 16, T = 0.7, top-p 0.95, seed 0, `seed_mode engine`, canary.
* Terse style `direct`, plus `cot`.
* Grading: v2 + the Llama-3.1-8B judge (prompt v2) for trivia / PopQA; strict for the other two.
* The Llama judge is a third party for this family, so the self-bias issue does not arise.

**Candidates** (7-9B instruct, not Qwen / Llama). Support in **vLLM 0.34** is **not verified here**. Check the architecture in vLLM's supported-models list and run the smoke gate below before the full run.
* T4 GPUs have **no bf16**, as the code itself notes (`exp1.py` `_check_finite` message). The sampler always loads `dtype="half"` (`exp1.py:1143`), so a model that is numerically unstable in fp16 cannot be used without code changes.

| model | size | why | precision / risks |
|---|---|---|---|
| `mistralai/Mistral-7B-Instruct-v0.3` | 7.2B | a widely used non-Qwen / non-Llama instruct model; fits fp16 on 2 × T4 | fp16 generally used; **gated on Hugging Face** (accept the terms; HF token); **check that its chat template accepts the system message** (`chat_prompt` sends system + user) |
| `ibm-granite/granite-3.1-8b-instruct` | 8.2B | open (Apache-2.0), not gated, standard decoder | released in bf16; **fp16 behaviour unverified**, so the smoke gate must pass |
| `allenai/OLMo-2-1124-7B-Instruct` | 7.3B | fully open data and weights | released in bf16; **fp16 unverified**, so smoke gate |
| *excluded:* `google/gemma-2-9b-it` | 9.2B | – | **needs bf16** (fp16 overflow is a known Gemma-2 issue), so not usable on T4; also gated |

**Smoke gate** (per model, before the full run; about 10 min):
* 50 items per task, terse + cot;
* the canary passes;
* no empty or garbage outputs (parse rate ≥ 80% terse and ≥ 70% cot);
* terse accuracy within a plausible range (for gsm8k cot ≥ 50%);
* otherwise drop the model.

**GPU time estimate.** The new model's speed and reply lengths are unknown. The range uses the two stored families: Qwen2.5-7B (fast, short cot) and Llama-3.1-8B (slow, long cot). s/item = (sampling_seconds − startup_s) / n_steps from the stored runs.

| task | items | terse s/item (Qwen / Llama) | cot s/item (Qwen / Llama) | terse total | cot total |
|---|---|---|---|---|---|
| gsm8k | 1319 | 0.28 / 0.24 | 2.39 / 4.86 | 5-6 min | 53-107 min |
| CRUXEval | 800 | 1.85 / 0.82 | 5.16 / 9.56 | 11-25 min | 69-127 min |
| trivia | 2000 | 0.29 / 0.30 | 0.72 / 4.06 | 10 min | 24-135 min |
| PopQA | 2000 | 0.31 / 0.48 | 0.87 / 3.45 | 10-16 min | 29-115 min |
| **sum** | | | | **0.6-0.9 h** | **2.9-8.1 h** |

Per-item sources: Qwen gsm8k `knowledgefull` default / cot; CRUXEval `S2/p2c`; trivia `knowledgefull`; PopQA `S3/p2d`; Llama the same runs (`direct` / `cot`).

**Option A: full cot on every item.**
* Sampling 3.5-9.0 h, plus 8 model loads × about 5 min (0.7 h), plus the judge (below).
* **About 4.5-10.5 h.** That is too close to one session's 11 h guard at the Llama end; plan **2 sessions**.

**Option B: staged (recommended).**
* Run terse on all items. Select the split-half UW items on terse samples 1-8 (CPU, in the notebook). Run cot only on those items plus a seeded 200-item control sample per task (`--ids_file`, as in the prompt test).
* The stored Qwen2.5 / Llama terse runs select 4-16% of the items on samples 1-8 (`runs_combined/phase2/main/regress.clean.txt`: e.g. CRUXEval 32-59 of 800, gsm8k 72-214 of 1319, trivia 118-233 and PopQA 125-151 of 2000). That is about 260-435 cot items per task including the controls, i.e. ~1,300-1,450 cot items instead of 6,119.
* Cot time 0.8-2.1 h; **total about 2-3.5 h, one session.**
* It gives everything needed for broken / repaired, finished-only and the ordering test. It does **not** give full-set cot accuracy, only on the 200 controls.

**Judge time:**
* **Pair count:**
  * The existing Llama cache holds 46,815 PopQA and 24,630 trivia pairs over all runs (`runs_JUDGE/llama/judge_cache.json` `n_by_task`). That is roughly 10-12k distinct wrong pairs per model per 2000-item task (terse + full cot).
  * Option A: about 20-30k new pairs. Option B: about 6-10k (the prompt-test judge step judged 9,060 new pairs for 12 staged runs).
* **Throughput:** judge time was **never measured** in this project; no timing is stored for the judge job. The earlier planning assumption of 0.07 s/pair (greedy, 4 tokens, prefix cache) gives Option B about 7-12 min, Option A about 25-35 min, each plus about 5 min load.
* **Budget:** 0.5 h to be safe.

**Totals:**

| plan | GPU time |
|---|---|
| Option B (staged) | **about 2.5-4 h, one session** |
| Option A (full) | **about 5-11 h, two sessions** |
| per extra candidate model run in parallel (Option B) | +2-3.5 h |

**Proposed decision rule** (main grader v2+judge; the same split-half definitions and CIs as the master table; written before the run):

| outcome | condition |
|---|---|
| **Generalizes** | for the new family, gap repaired(computing) − repaired(trivia) and gap repaired(trivia) − repaired(PopQA) both have a 95% CI lower bound > 0 (the ordering test of `paper_analysis.py`, computing = gsm8k + CRUXEval), **and** PopQA repaired ≤ +20 pp |
| **Contradicts** | PopQA repaired ≥ +40 pp with CI lower bound > +20, **or** repaired(trivia) ≥ repaired(computing) |
| **Partial** | otherwise; numbers reported, claim limited to the two families |

* **Validity:** finished-only repair is reported next to every value. If the new model's cot leaves > 30% of selected items unfinished on a task (low-valid fate), that task is flagged and the finished-only number is used for the rule.
