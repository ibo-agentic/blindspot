# DECISION RULES: amendment 9 (compute control: PAD and MORE-TERSE) — FROZEN WHEN COMMITTED

Drafted 2026-12-20. **Written before any number of this amendment exists.** No sample has been generated under the PAD prompt or with the `--sample_seed` option, no new terse sample exists, and nothing in this amendment has been run (the tests of section H are CPU-only and build prompts, not samples). The Result 1 numbers quoted in section 1 are the already published ones.

* **Status:** binding once this file, `prereg/AMENDMENT_9_compute_control.sha256.txt` and the analysis script `scripts/amend9_analysis.py` (section J) are committed. The notebook refuses to run unless this file is attached and its sha256 equals the hash embedded in the notebook.
* **Unchanged:** `DECISION_RULES.md`, amendments 1-8, every existing analysis script, `exp1.py` of the repository and every stored result. This amendment adds new files and changes none. (The amendments 1-8 are in `runs_combined/mechanism/`; this one is in `prereg/` as requested.)
* **Status in the paper:** H9a (rule D) with its gates (rule E) is the pre-registered primary result of this amendment; H9b (rule D) is pre-registered and secondary. Everything in sections F and G is a sensitivity or exploratory and must be labelled as such. A result that fails its gate or its rule is reported as it is, in the paper, with the rule that decided it.

## 1. What is already known (stored runs; quoted from `runs_combined/phase2/master_table.md`, lines 3, 5, 9, 11, 15-18, 21, 22, 25, 26)

Result 1, terse (selection) vs CoT, samples 9-16, same items. Columns: n selected, consensus broken [95% CI], repaired [95% CI] (frozen intervals: `exp1.regress_stats`, n_boot default 1,000, seed 0).

| model | task (selection style) | grader | n sel | broken [CI] | repaired [CI] |
|---|---|---|---|---|---|
| Qwen2.5-7B | code (direct) | strict | 95 | -84pp [-91, -77] | +87pp [+79, +94] |
| Qwen2.5-7B | gsm8k (direct) | strict | 214 | -79pp [-84, -73] | +88pp [+83, +92] |
| Qwen2.5-7B | trivia (direct) | v2+judge (main) | 159 | -64pp [-72, -56] | +26pp [+20, +32] |
| Qwen2.5-7B | trivia (direct) | v2 (sensitivity) | 233 | -58pp [-63, -51] | +18pp [+13, +23] |
| Qwen2.5-7B | popqa (**default**) | v2+judge (main) | 98 | -54pp [-65, -42] | +9pp [+3, +15] |
| Qwen2.5-7B | popqa (**default**) | v2 (sensitivity) | 125 | -54pp [-63, -43] | +6pp [+2, +11] |
| Llama-3.1-8B | code (direct) | strict | 15 | -80pp [-100, -58] | +80pp [+58, +100] |
| Llama-3.1-8B | gsm8k (direct) | strict | 72 | -79pp [-88, -70] | +92pp [+85, +97] |
| Llama-3.1-8B | trivia (direct) | v2+judge (main) / v2 | 59 / 118 | -68pp [-79, -56] / -63pp [-72, -53] | +27pp [+16, +39] / +17pp [+11, +24] |
| Llama-3.1-8B | popqa (direct) | v2+judge (main) / v2 | 118 / 151 | -47pp [-56, -36] / -46pp [-55, -37] | +5pp [+2, +10] / +5pp [+1, +8] |

**Known exploratory facts that motivate this test (disclosed):** (i) for Qwen2.5 the CoT outputs on computing tasks have median 154-226 tokens (`notes/REVIEW_ANALYSES_EXPLORATORY.md`, section I, lines 274 and 281), against medians of 6-7 tokens in the direct style (`notes/FINAL_CHECKS_4.md`, reply-length table: code 7, GSM8K 7, TriviaQA 6; default style 37 / 10 / 9). (ii) Qwen2.5 CoT on TriviaQA / PopQA is short (median 45-66 tokens). (iii) The stored data contain no run in which the model emits many tokens without reasoning, and no run with more than 16 terse samples per item. **This amendment's two arms are those two missing controls.**

## A. Scope

* **Models:** `Qwen/Qwen2.5-7B-Instruct` (primary) and `meta-llama/Llama-3.1-8B-Instruct` (secondary, run only if section I allows; see rule D for how it is reported).
* **Tasks:** code, GSM8K (computing); TriviaQA, PopQA (facts). Strings, lists, CRUXEval, 2Wiki and LiveCodeBench are not included.
* **Items:** ONLY the already-selected Result 1 items (section B). No new item selection. No control items.
* **Arms** (the selection arm and the CoT arm already exist and are NOT re-run):

| arm | prompt | samples per item | max new tokens | source |
|---|---|---|---|---|
| terse, selection | the Result 1 selection style (direct; **PopQA of Qwen2.5: default**, see below) | stored samples 1-8 | 96 (default-style PopQA: 384) | stored |
| terse, **control** | the same prompt, fresh draws | **stored** samples 9-16 | as above | stored |
| CoT | the Result 1 CoT prompt (`cot`) | stored samples 9-16 | 1,024 | stored |
| **PAD** (new, arm a) | selection prompt with its one instruction sentence replaced (rule H) | 8, new | 1,024 | new |
| **MORE-TERSE** (new, arm b) | exactly the selection prompt | 32, new, independent of all stored samples | as the selection arm | new |

* **PopQA for Qwen2.5:** there is no Qwen2.5 PopQA run in the direct style; the Result 1 cell is the **default** style (`prompt_style` default, 98 / 125 items). For this cell the selection arm, the control, the "terse" prompt of MORE-TERSE and the starting prompt of PAD are all the default style (whose instruction sentence is already "Answer directly from your own knowledge."). This is a difference from the three other cells and is reported as such.
* **Sampling settings, new runs:** temperature 0.7, top-p 0.95 (fixed in `exp1.py`), vLLM, tensor parallel 2, seed mode engine. `--seed 0` builds the item list (as in all stored runs); **`--sample_seed 9`** sets the engine seed of the sampler, so that the new samples are independent of the stored seed-0 samples (rule H). Max new tokens: PAD 1,024; MORE-TERSE as the stored selection run (96; Qwen2.5 default-style PopQA 384), checked from `max_tokens_used` after each run.
* **exp1.py:** new runs use the derived `kaggle_upload/blindspot-amend9/exp1.py` (sha256 in section H). The stored runs were made with other builds of `exp1.py` (hashes recorded per run in `sample_config.json`); prompts of the old styles are identical (test in section H).

## B. Items

* The item ids are in `kaggle_upload/blindspot-amend9/ids/<model>__<task>.json` (sha256 in section H), written by `scripts/exploratory/amend9_ids_EXPLORATORY.py` from the stored runs: items unanimous-wrong on terse samples 1-8 (`exp1._selected`) under the **v2 / strict** grader that also have stored CoT samples. For TriviaQA and PopQA the v2+judge selection is a subset of the v2 selection (the judge can only turn a wrong answer into a right one); both are scored (rule C).
* Counts (the Result 1 cells): Qwen2.5: code 95, GSM8K 214, TriviaQA 233 (159 under v2+judge), PopQA 125 (98). Llama: code 15, GSM8K 72, TriviaQA 118 (59), PopQA 151 (118). Code items are those of the 400-item CoT subset.
* The analysis refuses to run if the selection recomputed from the stored terse samples 1-8 differs from the id files, or if an id is missing from a new run.

## C. Graders and definitions (exactly as Result 1)

* **Graders:** strict re-parse of the stored texts for code and GSM8K; **v2 + judge (main)** and **v2 (sensitivity)** for TriviaQA and PopQA, via `exp1._keys_for` of the repository `exp1.py`. The judge is Llama-3.1-8B-Instruct, prompt version v2, vLLM, `exp1.py judge_trivia` in pairs mode on the new runs, with the Result 1 cache (71,445 pairs; sha256 `ac2d82ba...` = `judge_cache_prev.json`) as `--prev_judge_cache`, so only new pairs are judged. The analysis unions old and new caches as in amendment 8 (section C there).
* **Fates:** `exp1._fate` (strict plurality; `low_valid` below the minimum), `exp1._selected`. Control, CoT: stored samples 9-16, 8 samples, minimum 6 valid (as Result 1). **PAD: 8 samples, minimum 6 valid. MORE-TERSE: all 32 samples, minimum 24 valid (75%, the conversion-analysis fraction).**
* **Broken / repaired:** repaired(X) = share majority-correct under arm X minus the same under the control, over the selected items; broken(X) = still-UW share under X minus the same under the control (negative = consensus broken, the sign convention of Result 1). Both in pp.
* **Bootstrap:** 10,000 draws, **seed 0** (`numpy.random.default_rng(0)`), items resampled by `group` (code: program group; other tasks: item) **within the selected items**, one `rng.integers(0, ng, ng)` per task per draw, tasks in the order code, gsm8k, trivia, popqa, models in the order Qwen2.5, Llama; all arms and the control share the resampled items (paired); 95% percentile interval. A draw in which a task has no selected item is dropped from that interval. **This bootstrap is conditional on the selected items** (the stored Result 1 intervals also resample the pool and re-apply the selection; intervals here are therefore somewhat narrower and are not comparable with them).

## D. Hypotheses and decision rules (written before any run)

For each task t and arm X: r_X(t) = repaired(X) on the selected items of t (pp). **Computing** = mean over {code, gsm8k}.

* **H9a (primary).** On the computing tasks of Qwen2.5, CoT repairs more than the same amount of padding output without reasoning: **d_pad = Computing[r_CoT - r_PAD] > 0**, where r_CoT is the stored Result 1 CoT repair on the same items (so d_pad = maj-correct share under CoT minus under PAD, selected items, paired). **Label** (only after all gates of rule E pass, including the length gate and the manual check): **"CoT repair is not explained by extra output tokens"** if the lower bound of the 95% CI of d_pad is > 0; **"padding repairs more than CoT"** if the upper bound is < 0; otherwise **"no difference shown"**. If the length gate fails: **"not evaluable as a length control"**. Any other failed gate, or NaN: NOT EVALUABLE. Descriptive, not causal.
* **H9b (secondary).** MORE-TERSE repair on the computing tasks of Qwen2.5 stays far below CoT repair. Let R_mt = Computing[r_MT] and d_mt = Computing[r_CoT - r_MT]. **H9b is supported iff** (i) the upper bound of the 95% CI of R_mt is <= 30 pp **and** (ii) the lower bound of the 95% CI of d_mt is > 40 pp. Otherwise "not supported" (and which part failed is reported). The thresholds 30 and 40 were fixed here from the Result 1 CoT repairs (+87 and +88 pp) before any new terse sample exists.
* **Llama:** reported with the same statistics for the same arms, **no label** (Llama code has 15 items, below the gate of rule E for a labelled task). Qwen2.5 facts and Llama: descriptive.
* **Facts (both models, v2+judge main and v2):** r_PAD, r_MT, broken, and the same differences are reported per task, **no label, no hypothesis**.
* **No multiplicity correction:** H9a is the single primary statistic; H9b is a separate pre-registered statement with its own rule.

**What each outcome would mean** (written now so that it cannot be adjusted afterwards): H9a labelled + H9b supported -> on these items and tasks the repair under CoT is not produced by producing many tokens, nor by drawing more terse samples. H9a "no difference shown" or reversed -> padding gives an equal or larger repair and the Result 1 interpretation (reasoning content repairs the answer) is not supported for computing without further work. H9b not supported -> more terse samples already repair a substantial share, and the Result 1 repair contains a sampling-depth component. Neither outcome says anything about facts.

## E. Gates and validity (checked before any label is reported)

* **Selected items:** >= 30 per task for a labelled statement (Qwen2.5: 95 / 214 / 233 / 125 pass; Llama code 15 does not, hence rule D).
* **PAD, Qwen2.5 computing tasks:** valid-answer rate >= 90% and truncation rate (share of samples with `finish == "length"`, i.e. hitting 1,024 tokens) <= 5%, over all PAD samples of the analysis set of the task. **MORE-TERSE, Qwen2.5 computing tasks:** valid-answer rate >= 90%. If a gate fails, H9a (respectively H9b) is **NOT EVALUABLE**, the failing gate is reported by name, and no rescue analysis counts as primary (no re-selection, no other threshold, no re-prompting).
* **Length gate (G4).** H9a is **"not evaluable as a length control"** if, on the computing tasks for Qwen2.5, the **median PAD output length is below 50% of the median CoT output length on the same items**. Defined as: for each of the two computing tasks (code, GSM8K) separately, median of `n_tokens` over all 8 PAD samples of the selected items, divided by the median of `n_tokens` over the stored CoT samples 9-16 of the same items; **the gate fails if either task has a ratio below 0.50** (a ratio of exactly 0.50 passes). **PAD and CoT median lengths (with IQR and 95th percentile) are recorded in the results whether the gate passes or fails.** The gate concerns H9a only (H9b does not use PAD).
* **Hidden working in PAD (manual check, rule K, G5).** If **>= 4 of the 20** manually checked Qwen2.5 PAD outputs are labelled "shows working", H9a is **NOT EVALUABLE as a compute-free control**; the counts are reported either way. Until the labels exist the analysis reports H9a as PENDING and gives no label.
* **Recorded in addition to the length gate:** PAD, CoT and MORE-TERSE median [IQR] and 95th percentile of `n_tokens` per task, and the PAD / CoT median ratio; copy compliance (rule K).

## F. Sensitivities (reported, no label)

Finished-only repair (items where neither compared arm is low-valid); v2 grader for facts; per-task d_t = r_CoT - r_PAD and r_CoT - r_MT with CIs; **MORE-TERSE restricted to its first 8 samples** (same size and minimum as the control and PAD) next to the 32-sample version; broken as well as repaired for every arm; Llama.

## G. Exploratory (labelled EXPLORATORY; not frozen)

Repair as a function of PAD output length (item level, above / below the median); the same for CoT; reachability (at least one correct sample out of 8 PAD / 32 MORE-TERSE samples) next to the stored CoT reachability; for facts, whether PAD changes the answer distribution (share of items whose plurality equals the original wrong answer).

## H. Implementation (fixed before any run)

* **PAD sentence (exact):** `Before answering, copy the question out exactly, word for word, three times. Do not explain or work anything out.` It replaces the single instruction sentence of the prompt: `You may show brief work.` (code), `Give the final answer directly, without showing your work.` (GSM8K), `Answer directly from your own knowledge.` (TriviaQA, PopQA; for Qwen2.5 PopQA this is also the starting prompt). Question, system prompt and answer line (`ANSWER: <...>` with the same value description) are unchanged.
* **One deviation from "identical to the terse prompt except one sentence", decided here and flagged:** the **direct** prompt differs from the default prompt in the instruction sentence **and** in the format lead ("Your entire response must be exactly ONE line in this format:" instead of "End your response with a final line in this EXACT format:"). A PAD prompt that kept the one-line lead would forbid the three copies. PAD therefore starts from the **default** prompt: it differs from the default prompt in the instruction sentence only and from the direct prompt in the instruction sentence and the format lead (the test prints both comparisons). For Qwen2.5 PopQA the starting prompt is the default prompt anyway.
* **Derived `exp1.py`:** `amend9_exp1_patch.py` derives `kaggle_upload/blindspot-amend9/exp1.py` from the repository `exp1.py` (sha256 `61fce6a66d963a8e5f6132205e26a90742802dc7b8bd3a5546dba5577ae253c4`) by five exact string edits: the style `pad`, its 1,024-token cap, and the option `--sample_seed` (engine seed of the sampler only; default -1 = old behaviour). The derived file has sha256 `256535a29da56dc407dedb85817f431fa7c53bc5fdfa5a4947c772806cf61683`. `scripts/exploratory/test_amend9_pad_EXPLORATORY.py` (CPU) checks: the diff is exactly these edits; all old styles give identical steps for all seven tasks; every selected id is in the item list rebuilt with the stored `n_steps` and seed 0; `--sample_seed` is accepted. All checks passed on 2026-12-20.
* **Stages per model** (one process per stage; run order: Qwen2.5 first, then Llama): for each task, `sample --prompt_style pad --k 8 --min_valid 6 --sample_seed 9 --ids_file <ids> --out <OUT>/pad` and `sample --prompt_style <selection style> --k 32 --min_valid 24 --sample_seed 9 --ids_file <ids> --out <OUT>/more_terse`; `--n_steps` and `--seed 0` as the stored terse run (code 2000, GSM8K 1319, TriviaQA 2000, PopQA 2000); then `judge_trivia` once for all new TriviaQA / PopQA runs.
* **File hashes** are in `prereg/AMENDMENT_9_compute_control.sha256.txt` and `kaggle_upload/blindspot-amend9/MANIFEST.txt`; the notebook `kaggle/amendment9_compute_control.ipynb` checks every one.

## I. Notebook and GPU time

One notebook, `kaggle/amendment9_compute_control.ipynb`, writes `runs_AMEND9.zip` with the layout `<OUT>/pad/<model>__<task>__pad/`, `<OUT>/more_terse/<model>__<task>__<style>/` (same `samples.jsonl` / `sample_config.json` format as every stored run) and `<OUT>/judge/judge_cache.json`. Estimates (`scripts/exploratory/amend9_ids_EXPLORATORY.py` inputs; throughput = tokens per second of the stored CoT run of the same model and task on 2 x T4, 300 s model load per stage, PAD output length assumed 2 x / 3 x / 4 x the prompt length in tokens plus 30):

| | Qwen2.5-7B | Llama-3.1-8B | judge | total |
|---|---|---|---|---|
| low (2 x) | 1.03 h | 0.91 h | 0.3 h | 2.2 h |
| expected (3 x) | 1.16 h | 0.99 h | 0.3 h | **2.5 h** |
| high (4 x) | 1.29 h | 1.07 h | 0.3 h | 2.7 h |

The expected total fits in 3 hours, so **Llama is included**, after Qwen2.5, under a time guard of 2.9 h: a stage that cannot finish within the guard is not started (Qwen2.5 stages come first, so a shortfall can only remove Llama stages). A missing Llama stage means that cell is not reported; it never changes the Qwen2.5 analysis. The judge needs the HF token (Llama-3.1-8B is gated); the judge estimate (0.3 h) is an assumption, not a measurement.

## J. Analysis script

`scripts/amend9_analysis.py` implements sections B-G and K; **it is written and tested before any new output exists**. Its sha256 is **`7f6e8f69dac97ce389701836b40f5f14fd244718dd361b3983b50cde6e798ef7`**; the synthetic-data test `scripts/exploratory/test_amend9_analysis_SYNTHETIC.py` (sha256 `e9bf375800cb7863274e85c74b6210667d95b9dfe9265fad981e1b175c4cb2a8`; 57 checks, all passed on 2026-12-20, synthetic data only, no stored or new run opened) is recorded in `prereg/AMENDMENT_9_compute_control.sha256.txt` together with the script hash. The script computes: break and repair of CoT, PAD, MORE-TERSE (32 samples and first 8) against the stored control samples 9-16, with the graders, fates and validity minimums of section C (`exp1._keys_for`, `_fate`, `_selected` of the repository `exp1.py`, read-only); 10,000 bootstrap draws, seed 0, item groups resampled within the selected items, one generator per model, one `rng.integers(0, ng, ng)` per task and draw in the order code, gsm8k, trivia, popqa (a test checks that for one task this reproduces `exp1.regress_stats`' draws and interval); the Computing aggregates; every gate of rule E; the H9a and H9b decisions of rule D; lengths and copy compliance; the manual-check count. **It writes its results only to a new file given by `--out` (and a `.md` next to it) and refuses to overwrite.** It refuses to run if this file's sha256 differs from the one recorded in the `.sha256.txt`, if its own sha256 differs from the recorded one, if the id files differ from the selection recomputed from the stored terse samples 1-8, if a run differs from the settings of section A (model, K, temperature, `--seed`, `--sample_seed 9`, token cap, prompt style, `exp1_sha256` of the derived file, number of items), if two runs exist for one (model, task, arm), if an id is missing, or if the manual-check file does not have exactly 20 rows of yes / no. Any change to the script after this amendment is committed needs a new amendment.

## K. Manual check of PAD outputs and copy compliance

* **Automatic copy compliance** (reported): the question key is the statement line (code), or the text after `Problem: ` / `Question: ` up to the blank line (others); the share of PAD samples in which the whitespace-normalised key occurs >= 3 times, 1-2 times, and 0 times, per task.
* **Manual check (pre-registered protocol).** 20 Qwen2.5 PAD outputs, **5 per task**, drawn with `random.Random(0)` from the PAD samples of the selected items that have a valid answer (`python scripts/amend9_analysis.py ... --make-manual-sample <new folder>`, which writes a BLIND sheet and a KEY and refuses to overwrite). The BLIND sheet has the columns `row`, `question_prompt`, `pad_output`, `shows_working` only, in shuffled order; it has no task name, item id, grader, judge, CoT, terse or outcome information. The KEY (row -> task, item id, sample index) is **not opened** until all 20 rows are labelled.
* **Who labels and how:** the check is done **by a human author, without AI assistance** (no model reads, summarises, pre-labels or checks the PAD outputs or the labels, and no AI-written summary of them is consulted), **blind to task** (the labeller works from the BLIND sheet only, opens neither the KEY nor any result of this amendment before finishing, and labels row by row in the given order). The labeller writes `yes` or `no` in `shows_working`, and notes in the results that the labelling was done by a human author without AI assistance.
* **Written rule (fixed now).** An output **"shows working"** if it contains **any intermediate value, step or calculation that is not part of the copied question**. The copies of the question and the final `ANSWER:` line are not working. Otherwise it does not show working (`no`). In doubt the row is labelled `yes` (the rule errs towards declaring working). No other rule is applied; the labeller does not judge whether the working is correct or useful.
* **Consequence:** 4 or more `yes` of 20 -> H9a is NOT EVALUABLE as a compute-free control (rule E, G5); 0-3 `yes` -> the gate passes. The count is reported either way.

## L. Limitations and not decided here

PAD is a **compute-without-reasoning** control, not a proof of one: the model may still compute while copying, which is what the manual check is for; tokens of copied text are not "useful" tokens, and a PAD that makes the model worse (below the control) is possible and would be reported. MORE-TERSE changes the number of samples (32) and the validity minimum (24) relative to the 8-sample control; the 8-sample version is a sensitivity (rule F). Conditioning on selected items makes all intervals conditional on the selection. PopQA of Qwen2.5 uses the default style. The runtime estimates are assumptions (section I). If a gate fails, this plan is not rescued inside this amendment; a new amendment would be needed.
