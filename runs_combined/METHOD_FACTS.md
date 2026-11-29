# METHOD FACTS — Experiment 1 (for the paper's Method section)

Compiled 2026-11-29 from the code, notebooks and result files in `c:\projects\blindspot`, not from memory. Nothing was run on a GPU and no existing file was changed. Two read-only CPU computations were made for item 11d; their scripts are in the session scratchpad (`ctrl_acc_ci.py`, `dump_prompts.py`) and are described in §11d.

**Line-number caveat.** Line numbers refer to the **current** `exp1.py` (sha256 `f13469354ab6…`, CRLF).
* The Phase 2 runs (S1–S3) were sampled with `exp1_sha256 e7be16abb1…`, and the prompt test with `0a4f50b390…`, which is identical to the current file apart from line endings.
* Earlier runs store no hash.
* What makes the current code authoritative for the analysis: the stored prompts (`system` / `user` fields of every `samples.jsonl`) are verified below against the templates, and every split-half / grader analysis **re-parses the stored reply texts with the current parser** (`_keys_for`, `exp1.py:2344`).
* The probe analysis instead uses the labels stored at sampling time (`r["label"]`, written at `exp1.py:1284`).

---

## 1. Models

| role | exact Hugging Face id | source |
|---|---|---|
| main model | `Qwen/Qwen2.5-7B-Instruct` | `make_notebook.py:113`; `model` field of every Qwen2.5 `sample_config.json` |
| main model | `meta-llama/Llama-3.1-8B-Instruct` | `make_notebook.py:114`; Llama `sample_config.json` |
| thinking model | `Qwen/Qwen3-8B` (thinking OFF / ON via the chat template's `enable_thinking`) | `make_notebook.py:115`; `exp1.py:992-998` (`chat_prompt`) |
| size comparison (older, code only) | `Qwen/Qwen2.5-3B-Instruct` | `run-pilot-results/unzipped_results_main/runs/Qwen2.5-3B-Instruct__code/sample_config.json` |
| judge (main) | `meta-llama/Llama-3.1-8B-Instruct`, judge prompt version `v2` | `judge_model` / `prompt_version` in `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`; `exp1.py:3148` |
| judge (cross-check / validation) | `Qwen/Qwen2.5-7B-Instruct`, prompt `v2` | `runs_JUDGE/qwen_crosscheck/judge_cache.json` |

* **Model revision / commit hash:** **NOT FOUND.** No `revision=` argument exists in `exp1.py` or `make_notebook.py`, so each run used the Hub snapshot current at download time.
* **Library versions:** stored only from S1 on (`versions` field of `sample_config.json`): vLLM 0.34.0, torch 2.14.0, transformers 5.20.2, python 3.13.16.
  * `run-pilot-results/runs_combined/phase1/TACLPILOT_REPORT.md` says taclpilot used vLLM 0.33.
  * Earlier runs: NOT FOUND.
* **Precision:**
  * Sampling: vLLM `dtype="half"` (fp16) (`exp1.py:1143`).
  * Hidden states: HF transformers fp16 on GPU (`exp1.py:1372`: `dtype = torch.float16 if torch.cuda.is_available()`).
  * Judge: vLLM `dtype="half"` (`exp1.py:3185`).
* **Chat template:** applied to every model; the date is pinned (`CHAT_DATE = "26 Jul 2024"`, `exp1.py:48`, passed as `date_string` in `chat_prompt`, `exp1.py:992`).

## 2. Tasks, datasets, splits, item counts

The item list is a fixed seeded subset (seed 0, `--seed` default `exp1.py:4386`). Every item is its own bootstrap / CV group except the synthetic tasks (see the group column).

| task | source | split / config | selection rule (code) | items used (terse run) | cot partner | group | source |
|---|---|---|---|---|---|---|---|
| trivia | HF `mandarjoshi/trivia_qa` | `rc.nocontext`, `validation` | deduplicate by `question_id` (the code comment says 17,944 rows / 9,960 questions); keep non-empty normalized answer and question ≤ 600 chars; `random.Random(0).sample` of n | 2000 | 2000 (same ids) | item | `exp1.py:759-764, 776-797` |
| gsm8k | HF `openai/gsm8k` | `main`, `test` | gold = number after `####`; seeded sample | 1319 (= every usable test item) | 1319 | item | `exp1.py:767-771, 800-811` |
| CRUXEval (output prediction) | HF `cruxeval-org/cruxeval` | `test` | seeded shuffle; an item is kept only if the recorded output reproduces when executed in the sandbox | 800 | 800 | item | `exp1.py:884-906` |
| PopQA | HF `akariasai/PopQA` | `test` | stratified by subject popularity: 5 equal-size bins of log10(s_pop) over the whole dataset, n/5 items per bin, seeded | 2000 (400 per bin) | 2000 | item | `exp1.py:918-952` |
| code (synthetic) | generated | – | `build_code`, `exp1.py:313-348` | 2000 | 400 (all 400 common with the terse run) | program (8 statements) | |
| strings (synthetic) | generated | – | `build_strings`, `exp1.py:442-504` | 2000 | 400 (400 common) | program | |
| lists (synthetic) | generated | – | `build_lists`, `exp1.py:507-543` | 2000 | 400 (400 common) | program | |

Sources for the counts:
* Item counts: `n_steps` / row counts of the run configs.
* Common-item and group counts: computed from the stored `samples.jsonl` ids. Each synthetic pair has 400 common items from 50 programs (journalrun / S1 terse × knowledgefull / reasoningpilot cot).

**Total dataset sizes:** **NOT FOUND** in any file, except the TriviaQA comment above. Not established from files:
* PopQA test size;
* the CRUXEval test size and how many of its items failed the reproduction check;
* the number of usable TriviaQA questions after the 600-character filter.

**Synthetic task generation** (truth = actually executing the statement):

* **code** (`exp1.py:296-348`):
  * Five int variables `a`–`e` start at `randint(-30, 30)`. Each program has 8 statements `target = expr`.
  * `expr` comes from 11 templates (`+ - * % //`, `max/min/abs`) with random variables and constants (k 2–9, m 3–11).
  * Values are bounded to |v| ≤ 10,000. The truth comes from `eval`.
  * The environment carries over between the program's lines.
* **strings** (`exp1.py:410-504`):
  * Variables `s, t, u` are random strings of 2–4 chunks of letters `abcdeflmn`, joined by one of `, - space _ :`. Also `n` (int 0–5) and `w` (list of chunks).
  * 22 statement templates (slicing with steps, `replace`, `find/rfind/count`, `upper/lower`, `split/join`, concatenation).
  * A result is kept only if it is a str ≤ 40 chars, an int, or a list ≤ 8 strings. The truth is `exec` on a deep copy.
* **lists** (`exp1.py:472-543`):
  * Variables `xs` (4–7 ints in −9..20), `ys` (3–6 ints), `d` (2–4 keys from `abcde`), `v`.
  * 22 statements (append / insert / pop, slicing, `sorted` with key lambdas, sort, extend, reverse, dict update / get, sum, count, index).
  * Size bounds as in the code.
* **Synthetic answer format:** code → integer; strings / lists → Python literal, compared type-exactly via `py_canon` (`exp1.py:362-375`).
* **Task citations** (TriviaQA, GSM8K, CRUXEval, PopQA): **NOT FOUND** in the repository. Only the Hugging Face dataset ids above are in the code. The only references in code comments are MAKER (Meyerson et al. 2025, for the unused hanoi task, `exp1.py:111`) and Step-Back prompting (Zheng et al., 2023, `exp1.py:960`).

## 3. Sampling

| parameter | value | source |
|---|---|---|
| K (samples per item) | 16 | `--k` default `exp1.py:4378`; `k` = 16 in all 94 run configs |
| temperature | 0.7 (temperature sensitivity runs p2e: 1.0) | `exp1.py:4379`; S1 p2e configs |
| top-p | 0.95 | `exp1.py:1147` (vLLM); `exp1.py:1202` (HF fallback) |
| max new tokens | `args.max_tokens or STYLE_MAX_TOKENS[style] or MAX_TOKENS[task]` = default (terse "default" style) 384, `direct` / `direct_nothink` 96, `cot` / `recall` / `stepback` 1024, `direct_think` (Qwen3 ON) 2048 | `exp1.py:1260`, `567`, `50`; confirmed by `max_tokens_used` in the configs |
| context length | `max_model_len = 4096` | `exp1.py:1144` |
| seed | 0; `seed_mode = engine`, i.e. only the vLLM engine is seeded (`LLM(seed=0)`), no per-request seeds. The canary runs first on the same engine. | `exp1.py:1136-1160`, `4386`, `4402`; `sampler.seed_mode` in S1+ configs |
| log-probs | `logprobs=0`; the cumulative log-prob of each sample is stored as `mean_logprob` | `exp1.py:1147, 1172` |
| truncation | a sample with `finish_reason == "length"` is **invalid** (key None) | `exp1.py:1280` (at sampling), `exp1.py:2359` (`_keys_for`, re-parsing) |
| canary | before each run: 3 open-ended prompts × K; pass iff median distinct texts ≥ max(2, K/4) = 4; all runs from tacl_fix on store passing counts | `exp1.py:1077-1129`; `sampler.canary` in configs |
| hardware | 2 × T4 on Kaggle, `tensor_parallel_size=2` (`--tp 2` in the notebooks) | `make_notebook.py` run cells; TACLPILOT report |

## 4. Prompts (verbatim)

* **Same prompts for every model.** Prompts do not depend on the model: `build_steps(task, n, seed)` takes no model argument (`exp1.py:540`). Only the chat template differs (`chat_prompt`, `exp1.py:992`).
* **Variants.** Style variants replace exactly one instruction sentence, plus the format-lead line for `direct` (`apply_prompt_style`, `exp1.py:964-989`).
* **Qwen3 thinking.** `direct_nothink` / `direct_think` use the `direct` user prompt with `enable_thinking` False / True.
* **Checked against stored data.** The texts below were checked against the stored `system` / `user` fields of the first row of each run. Dump: scratchpad `prompts_dump.txt`, made by `dump_prompts.py`.

**System prompts:**

| task | system prompt | source |
|---|---|---|
| code, strings, lists | "You are a precise Python interpreter. Follow the instruction exactly." | `exp1.py:296, 351` |
| CRUXEval | same as above | `exp1.py:818` |
| gsm8k | "You are a careful assistant solving grade-school math word problems." | `exp1.py:751` |
| trivia, PopQA | "You are a knowledgeable assistant answering trivia questions." | `exp1.py:748` |

**User prompt templates** (`{…}` = item fields). Each has an instruction slot **[INSTR]** and a format lead **[LEAD]**.

* **code** (`exp1.py:297-301`):
  `Current variable values (Python ints):\n{vals}\n\nExecute exactly this one Python statement:\n{line}\n\nWhat is the new value of \`{target}\`? Use exact Python semantics (// is floor division, % takes the sign of the divisor). [INSTR][LEAD]\nANSWER: <integer>`
* **strings / lists** (`exp1.py:352-360`):
  `Current variable values (Python objects, shown with repr):\n{vals}\n\nExecute exactly this one Python statement:\n{line}\n\nWhat is the new value of \`{target}\`? Use exact Python semantics. [INSTR][LEAD]\nANSWER: <python literal>\nWrite the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).`
* **CRUXEval** (`exp1.py:819-820`):
  `Here is a Python function and an input.\n\n\`\`\`python\n{code}\n\`\`\`\n\nThe function is called as:\nf({inp})\n\nWhat does it return? Use exact Python semantics. [INSTR][LEAD]\nANSWER: <python literal>\nWrite the value exactly as Python's repr …` (same tail as strings / lists).
* **gsm8k** (`exp1.py:752-753`):
  `Problem: {q}\n\n[INSTR][LEAD]\nANSWER: <number>\nWrite just the number (no units, no thousands separators).`
* **trivia / PopQA** (`exp1.py:749-750`):
  `Question: {q}\n\n[INSTR][LEAD]\nANSWER: <short answer>\nGive just the name, term, date or number, not a full sentence.`

**[LEAD]:**
* Every style except `direct`: "End your response with a final line in this EXACT format:"
* `direct`: "Your entire response must be exactly ONE line in this format:" (`exp1.py:569, 574`)

**[INSTR] by style:**

| style | code / strings / lists / CRUXEval | gsm8k | trivia / PopQA |
|---|---|---|---|
| default (terse) | "You may show brief work. " | "Give the final answer directly, without showing your work. " | "Answer directly from your own knowledge. " |
| direct (terse, one line) | "Do NOT explain and do NOT show any work. " | same | same |
| cot | "Think step by step: work through the computation carefully and show your reasoning, then give the final answer. " | "Think step by step: work through the problem carefully and show your reasoning, then give the final answer. " | "Think step by step: recall what you know about the question and reason it through, then give the final answer. " |
| recall (knowledge only) | – | – | "Before answering, write down the key facts you remember about the people, places, dates or things in the question, in 2-5 short lines. Then use those facts to reason to the answer. " |
| stepback (knowledge only) | – | – | "First ask yourself a more general background question about this topic and answer it. Then use that background to answer the original question. " |

Sources: `exp1.py:568-575` (`_BRIEF`, `_STYLE_EDITS`), `746-757` (`_TRIVIA_MARK`, `_GSM_MARK`, `_KNOW_COT`), `956-961` (`_KNOW_STYLE_TEXT`), `964-989`.

**Which terse style feeds each analysis** (run configs; master table `runs_combined/phase2/master_table.md`):

| model | style | tasks |
|---|---|---|
| Llama | direct | all tasks |
| Qwen2.5 | direct | code, strings, lists, gsm8k, trivia |
| Qwen2.5 | default (both cells kept) | gsm8k, trivia |
| Qwen2.5 | default | CRUXEval, PopQA |
| Qwen3 | direct_nothink → direct_think | — |

**Judge prompt (v2), verbatim** (`exp1.py:3151-3158`). It is sent as a single user message with the judge's chat template; greedy decoding, `max_tokens = 4`, vLLM fp16, `max_model_len = 2048`, prefix caching (`exp1.py:3176-3192`):

```
You are grading a trivia answer. Count the model answer as CORRECT if it names the same thing as the reference or one of its forms: a synonym, a spelling or plural variant, a longer or shorter form of the name, or a more specific answer that is true and implies the reference (a place inside the reference place, a date inside the reference decade or range). It is INCORRECT if it names a different entity or fact, or is too vague to answer the question. Use AMBIGUOUS only if a reasonable person could go either way.

Question: {question}
Reference answer: {gold value}
Other accepted forms: {up to 8 aliases, "; "-joined}      (line omitted if no aliases)
Model answer: {answer}
Is the model answer a correct answer to the question? Reply with exactly one word: CORRECT, INCORRECT or AMBIGUOUS.
```

* **Verdict parsing:** INCORRECT is checked first, then AMBIGUOUS, then CORRECT (`parse_judge`, `exp1.py:3161`).
* **What the judge sees:** the ANSWER line, leniently extracted (falling back to the raw reply, ≤ 200 chars) (`judge_answer_text`, `exp1.py:3169`).

## 5. Answer extraction and correctness

**Common rules** (`parse_answer`, `exp1.py:546-563`; `_answer_line`, `exp1.py:612-627`):
* Only the **last** `ANSWER:` line counts (case-insensitive).
* Markdown bold, backticks and quotes are stripped (up to 3 times).
* An echoed template (`<short answer>`, `<number>`, …; regex `<[^<>]{1,40}>`) is invalid.
* Qwen3: only the text after the last `</think>` is parsed; an unclosed `<think>` is invalid.
* A truncated sample (finish = length) is invalid (`exp1.py:1280`, `2359`).
* **Strict parsing is the main setting.** `lenient_text` (`exp1.py:689`) is a sensitivity option only: it reads a bare one-line reply, or the text before an empty / echoed ANSWER line.

**Per task:**

| task | key / correctness | source |
|---|---|---|
| code | `int_parse`: a clean integer (thousands commas, bold and one trailing period allowed); decimals and expressions are invalid. Correct iff equal to the executed value. | `exp1.py:254-266` |
| strings, lists | `literal_parse`: `ast.literal_eval` of the answer (≤ 2000 chars) → `py_canon` (type-exact; dict key order ignored; 1 ≠ 1.0 ≠ True). Correct iff equal. | `exp1.py:362-394` |
| CRUXEval | `literal_parse`; if the text differs from the truth, it is graded by **executing** `f(input) == predicted` in a sandbox (separate `python -I` process, 5 s timeout, rlimits, import whitelist; the model's text is only `literal_eval`'d). | `exp1.py:821-882` |
| gsm8k | `gsm8k_parse`: the ANSWER line (≤ 100 chars) must contain **exactly one** number (`$ € £ % * \``, thousands commas and unit words ignored; fractions allowed); `"2 + 3"`, `"5 or 6"` are invalid. Canonical exact value vs the `####` gold. | `exp1.py:722-743` |
| trivia, PopQA | `trivia_parse`: normalize the answer (≤ 200 chars) → if it is in the item's accepted-alias set (or in the judge's accepted set for v2+judge) the key becomes the canonical truth; otherwise the key is the normalized answer (first 120 chars). | `exp1.py:704-719` |

**Normalization** (`normalize_answer`, `exp1.py:594-602`; SQuAD / TriviaQA recipe): NFKD accent folding, lower-case, `&` → "and", hyphens / slashes → spaces, punctuation dropped, articles a / an / the removed, whitespace collapsed.

**Graders (trivia / PopQA):**
* **v1** (`exp1.py:638-643`, `rule="v1"`): the normalized gold value + gold aliases only.
* **v2**, the declared main alias rule (`ALIAS_RULE = "v2"`, `exp1.py:628-657`). Accept if the answer equals any of:
  * (a) the normalized gold or any gold alias;
  * (b) the same with parenthetical qualifiers removed;
  * (c) the same without a leading vessel prefix or honorific (`hms hmas hmcs hmnzs uss uscgc ss rms mv sir dame dr mr mrs miss lord lady prof professor`), if ≥ 4 chars remain;
  * (d) TriviaQA's own `normalized_aliases` / `normalized_value`.
  * PopQA uses (a)–(c) on `possible_answers` (`exp1.py:946`).
* **v3**, a proposal, not used for the main results (`exp1.py:660-679`): v2 plus whole-word containment of a gold alias (≥ 3 chars) in the answer, plus a year inside a gold year range.
* **v2+judge**, the main grader in Phase 2: v2, plus every distinct (item, normalized answer) pair the Llama judge called CORRECT (`judge_ok` in `_keys_for`, `exp1.py:2357-2358`; `trivia_parse` line 715).
  * Only pairs that v2 calls wrong are judged (`judge_pairs`, `exp1.py:3214`).
  * v2-accepted answers are never overridden. AMBIGUOUS counts as not correct.

**Vote** (`label_step`, `exp1.py:1005-1025`; `item_vote`, `exp1.py:2837`):
* An item needs ≥ `min_valid` = 12 valid samples of 16 (`exp1.py:4384`); otherwise it is `low_valid`.
* `majority_correct` = the most common key equals the truth.
* Category `unan_wrong` / `unan_correct` = all valid samples have one key; otherwise `mixed`. A tie is flagged (`tie`).
* In `item_vote` (policy / prompt-test accuracy), "correct" needs the truth to be a **strict** plurality (`top1 > top2`).

## 6. Unanimous-wrong selection: samples 1-8 or all 16?

**Both definitions exist, for different analyses.**

**(a) Split-half analyses** (broken / repaired, prompt test, policy UW accuracy): selected on **terse samples 1-8 only**, all 8 valid, identical and wrong (`exp1.py:2386-2388`):

```python
def _selected(keys8, truth):
    """Unanimous-wrong on the selection half: all 8 samples valid, identical, and wrong."""
    return len(keys8) == 8 and all(k is not None for k in keys8) and len(set(keys8)) == 1 and keys8[0] != truth
```

It is called with `kt[:8]` in `split_half_arrays` (`exp1.py:2391-2399`):

```python
sel.append(_selected(kt[:8], truth[i]))
ctrl.append(FATES.index(_fate(kt[8:16], truth[i])))
cot.append(FATES.index(_fate(kc[8:16] if half == "b" else kc[:8], truth[i])))
```

**(b) Probes / "n UW" / UW shares:** the label over **all 16 samples** with min_valid 12 (`label_step`, `exp1.py:1005`, called at sampling time `exp1.py:1284`): `unan_wrong` = ≥ 12 valid samples, all identical, wrong. Probe rows exclude `low_valid` and tied steps (`analysis_rows`, `exp1.py:1310-1312`).

## 7. Broken and repaired

**Fates on 8 samples** (`_fate`, `exp1.py:2372-2383`, min_valid = 6 of 8):

| fate | rule |
|---|---|
| `low_valid` | fewer than 6 valid |
| `still_uw` | all valid keys identical and ≠ truth |
| `maj_correct` | the truth has a **strict** plurality: count(truth) > 0 and > every other key's count |
| `mixed_wrong` | anything else, **including ties involving the truth** |

**Rules:**
* **Selection:** see §6(a). **Control** = terse samples 9-16. **Cot** = **8 cot samples, samples 9-16** (`half="b"`; the `"a"` half, cot 1-8, is also computed but not reported).
* **Formulas** (`regress_stats`, `exp1.py:2402-2433`). Among the selected items (n):
  * **broken** = share(`still_uw`, cot) − share(`still_uw`, control);
  * **repaired** = share(`maj_correct`, cot) − share(`maj_correct`, control).
  * By construction the control `maj_correct` share is ~0 (observed 0.0% in every cell, `runs_combined/phase2/main/regress.clean.txt`).
* **Invalid replies:**
  * truncated or unparsable samples are invalid (None);
  * they count toward `low_valid` if fewer than 6 of 8 are valid;
  * a `low_valid` cot fate counts as **not repaired** (stays in the denominator).
* **Finished-only** = the same difference on selected items whose cot fate is not `low_valid` (`extra_checks.py`; `prompt_analysis.py:78-84`).
* **Confidence intervals:** percentile 95% CIs (2.5 / 97.5).
  * **Group bootstrap:** groups are resampled with replacement; the **selection is re-applied** inside every resample.
  * Execution rows: groups = items (gsm8k, CRUXEval) or programs (code / strings / lists); **1000** resamples (`cmd_regress` → `regress_stats(..., n_boot=args.n_boot)`, `exp1.py:2476`, default 1000 `exp1.py:4396`).
  * Trivia / PopQA rows of the master table come from `graders` → `_split_half_block`: item = group, **`n_boot = min(n_boot, 500)`** = 500 resamples (`exp1.py:3951-3956`; `build_master.py:7, 19`).
  * Prompt test: item groups, 2000 resamples (`prompt_analysis.py:77`, `--boot 2000`).
  * Paired prompt differences: item bootstrap of the per-item `maj_correct` difference (`prompt_analysis.py:39-43`).
* **Ordering test, popularity regression:** see `runs_combined/phase2/paper_analysis.py` (unpaired bootstrap across tasks; logistic regression). Not re-derived here.

## 8. Probes

* **Hidden states** (`cmd_hidden`, `exp1.py:1354-1395`; `_hidden_states`, `1337-1351`):
  * One forward pass in HF transformers (fp16).
  * Hidden state of the **last token** at **every layer**, including the embedding output.
  * Qwen2.5-7B: 29 × 3584; Llama-3.1-8B: 33 × 4096 (`shape` in `post_ids.json` of the runs).
* **Positions:**
  * **pre** = the last token of the chat-formatted prompt.
  * **post** (headline) = the last token of prompt + the full text of one sample whose key is the majority answer (`representative_text`, `exp1.py:1321`).
* **Labels and fitting:**
  * Rows: `analysis_rows` (not low_valid, no tie). y = 1 if the 16-sample majority is wrong.
  * Headline probe `real_post_linear_unanonly` (`exp1.py:1933`): fitted **only on unanimous steps** (UW vs unanimous-correct) and evaluated on unanimous steps.
* **Classifier** (`_probe("linear")`, `exp1.py:1462-1475`): `StandardScaler → PCA(n_components = max(2, min(128, n−1, dim))) → LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000)`.
* **Cross-validation** (`nested_oof`, `exp1.py:1527-1556`; `group_folds`, `1486-1497`):
  * 5 outer grouped folds; whole groups go to one fold.
  * **Layer selection** inside each outer fold, by inner 3-fold grouped CV on the training rows only. Criterion: AUROC on unanimous training rows. All layers are candidates (`--layer_stride 1`).
  * **5 repeats** with different group shuffles (`--repeats 5`, `exp1.py:4393`).
  * Headline = repeat 0; the repeats give the spread (`headline_probes`, `exp1.py:1648-1673`).
  * Example of chosen layers: Qwen2.5-7B trivia direct, layers 16-20 (mode 19) (`analysis.json`).
* **Type A** (`typeA_from_tpr`, `exp1.py:1624-1627`; `_unan_metrics`, `1630-1640`):
  * Type A = max(0, (TPR@10%FPR − 0.10) / 0.90), on unanimous steps.
  * TPR at 10% FPR uses random tie-breaking (`tpr_at_fpr`, `exp1.py:1578-1589`).
  * It is a chance-corrected **lower bound** on the share of UW errors the probe catches. The code's docstring calls it "Type A"; the misses are "Type B" (`exp1.py:4-7`).
  * CI: group bootstrap (1000) of the TPR, transformed by the same formula.
* **Baselines** (all out-of-fold with the same grouped folds; `baseline_oofs`, `exp1.py:1694-1730`):
  * **placebo:** the same probe pipeline on hidden states of a **randomly initialized model with the same architecture** (`build_placebo`, `exp1.py:1044-1070`; `torch.manual_seed(seed)`, config only, no trained weights).
  * **output:** a 2-feature logistic regression on answer length (mean tokens of the majority-answer samples) + the majority answer's −mean log-prob (`output_len_logprob`; `exp1.py:1675-1720`).
  * **text:** char_wb 3-5-gram TF-IDF (`min_df` 2, ≤ 50k features) + LogisticRegression(C=1, balanced) on the user prompt + "\n" + the **normalized majority key** (post), not the full reply.
* **Paired comparisons** (`paired_tests`, `exp1.py:1733-1752`; `group_bootstrap_diff`, `1608-1621`): probe AUROC − baseline AUROC on the same resampled groups, 1000 resamples.
* **Decodable (used in the paper boxes):** the paired AUROC-difference CI lower bound is > 0 against **both** placebo and output (`runs_combined/phase2/build_master.py:69-74`).
  * Text is reported separately.
  * Note: `paired_tests`' own `probe_beats_baseline` flag additionally requires the Type A difference CI > 0; `build_master.py` uses the AUROC criterion only.
* **v2+judge refit:** the trivia / PopQA probe numbers in the main table were refit on judge-relabelled copies of the runs with the same `analyze` method (5 repeats). Steps that only become analysis steps under the judge have no hidden state and were dropped: 4-29 per run (`runs_combined/phase2/refit_judge.py`; PHASE2_REPORT §1).

## 9. Judge validation and the 150-row hand audit

* **Sampling** (`cmd_audit_trivia`, `exp1.py:2895-2940`; `runs_combined/phase0/trivia_audit_README.txt`):
  * 150 trivia items that the v2 grader called **wrong**.
  * 3 strata × 50:
    * terse-unanimous-wrong;
    * cot-persisting (terse-UW and still not majority-correct under cot);
    * random-wrong (terse majority graded wrong).
  * Within each stratum, rows are split evenly across the two models (Qwen2.5-7B `default`, Llama-3.1-8B `direct`) by `np.random.default_rng(args.seed)` permutation, with no item repeated.
  * Runs: the knowledgefull trivia runs (`runs_combined/phase0/TRIVIA_GRADER_REPORT.md`, header).
  * The exact command line, and hence the seed used, is **NOT FOUND**; `--seed` defaults to 0.
* **Labels:** `hand_label` ∈ {correct, incorrect, ambiguous} with the definitions in `trivia_audit_README.txt`.
  * Result: 50 correct / 79 incorrect / 21 ambiguous (TRIVIA_GRADER_REPORT.md).
* **Who labelled:** the project owner, by hand (PHASE0_REPORT.md §3.1: "the true rate comes from your labels"; TRIVIA_GRADER_REPORT.md "hand labels").
  * Single annotator. No second annotator or inter-annotator agreement exists (**NOT FOUND**).
  * The labeller's name is not recorded in the files.
  * Whether labels were assigned blind to model identity: **NOT FOUND**. The CSV has a `model` column (`runs_combined/phase0/trivia_audit_labeled.csv`).
* **Judge validation:**
  * Both judges were run on the same 150 labelled rows in audit mode on Kaggle (`make_notebook.py:704-740`: `judge_trivia --labels`, then `judge_eval`).
  * Outputs: `runs_combined/phase2/judge/judge_eval_{Llama-3.1-8B-Instruct,Qwen2.5-7B-Instruct}.txt` and `judge/<model>/judge_eval.json` (dated 2026-11-22).
  * Llama judge, correct-vs-rest: agreement 91.3%, κ 0.82; false-accept 3/79 = 3.8% [1.3, 10.6]; false-reject 1/50 = 2.0% [0.4, 10.5]. Wilson CIs.
  * Qwen judge: κ 0.70, false-reject 28.0%.
  * The audit answers come from both answer models, so the Llama judge also grades Llama's own answers. Self-bias: +3.29 pp [2.50, 4.16] (`runs_JUDGE/judge_compare.json`).

## 10. Prompt test: when the decision rule was written

* **Git:** the project is **not a git repository** (`git rev-parse` fails), so there is no git log. **NOT FOUND.**
* **In-file statement:** `runs_combined/phase2/prompt_test.md` line 3: "Decision rule (written 2026-11-28, BEFORE the run; not to be changed after seeing the results)".
* **File timestamps** (local time, +05:30):

  | file | last modified |
  |---|---|
  | `runs_combined/phase2/prompt_items.json` | 2026-11-28 02:04:35 |
  | `exp1_PROMPT.ipynb` | 2026-11-28 02:06:34 |
  | `runs_combined/phase2/prompt_analysis.py` (contains `decision()`) | 2026-11-28 02:08:12 |
  | `runs_combined/phase2/prompt_test.md` | 2026-11-28 02:09:01 |
  | downloaded results `judge-cache result.zip` | 2026-11-28 09:04:39 (entries inside the zip stamped 03:34, the Kaggle-side time) |
  | `runs_combined/phase2/prompt_results.md` (the analysis output) | 2026-11-28 09:06:22 |

* **Reading of the timestamps:** the rule file was **last modified ~7 h before the results were downloaded**, so it was not edited after the results existed.
  * Caveat: mtimes are local file-system times, not a tamper-proof record.
  * The rule is also enforced in code (`prompt_analysis.py` `decision()`, lines 103-117) and tested in `test_prompt.py`.

## 11. Checks against FACTS_FOR_HANDOFF.md

### a) Ordering gaps

**Correct: "+42 to +54" and "+10 to +22".** The other version ("+41.6 to +52.0 / +12.1 to +22.0") is wrong at one end of each range.

Source: `runs_combined/phase2/paper_numbers.json` keys `order_*`, field `gap_comp_trivia` / `gap_trivia_popqa` (point estimates):

| grader | family (trivia prompt) | computing − trivia | trivia − PopQA |
|---|---|---|---|
| v2 | Qwen2.5 (direct) | 52.03 | 12.05 |
| v2 | Qwen2.5 (default) | **53.82** | **10.27** |
| v2 | Llama | 51.80 | 12.31 |
| v2+judge | Qwen2.5 (direct) | 44.07 | 17.23 |
| v2+judge | Qwen2.5 (default) | 46.41 | 14.89 |
| v2+judge | Llama | **41.63** | **22.03** |

* Over all six comparisons: +41.6 to +53.8 → **+42 to +54**, and +10.3 to +22.0 → **+10 to +22**.
* The "+41.6 to +52.0 / +12.1 to +22.0" version leaves out the Qwen2.5 default-prompt row (53.8 / 10.3).
* Main grader only (v2+judge): **+41.6 to +46.4** and **+14.9 to +22.0**.
* FACTS_FOR_HANDOFF.md table 4.4 lists all six rows correctly.

### b) Lowest "broken" across the 16 hidden-state cells (main grading)

**47 (−46.6 pp, shown as −47):** Llama-3.1-8B PopQA (direct), v2+judge, n sel 118, CI [−56.2, −35.9] (`runs_combined/phase2/master_table.json`, `fix.still`).
* **46** is the same cell under **v2** (−46.4 pp, n sel 151; `main/regress.clean.txt` line 11). It is a sensitivity row, not one of the 16 main cells.
* FACTS_FOR_HANDOFF.md §4.1 (−47) and §4.2 (−46) are both correct for their grader.
* **Error elsewhere:** PHASE2_REPORT.md lines 53 and 112 give the range as "−46 to −94 pp". The largest drop in any cell is **−89.8** (Qwen2.5 strings direct); even including the Qwen3 rows the maximum is −88.7. "−94" is wrong; +94 is a *repair* value (Qwen3 gsm8k). Correct range:
  * 16 main cells: −47 to −90;
  * all rows including v2 and Qwen3: −46 to −90.

### c) Lowest computing repair

**+50:** Qwen2.5-7B CRUXEval (default), +50.0 pp [+33.3, +66.7], n sel 32 (`master_table.json`; `main/regress.clean.txt` line 20).
* Next lowest: Llama CRUXEval +52.5, then Llama strings +54.8 (→ +55).
* "+55" appears in `robustness.md` §3 only as the low end of a *subset* (code / gsm8k / strings cells with error rates matched to PopQA). It is not the minimum over computing cells.
* PHASE2_REPORT.md "+50 to +94" is correct.

### d) Qwen trivia accuracy 64% vs 68%

* **Which cell and prompt:** Qwen2.5-7B-Instruct, trivia, prompt test, grader **v2+judge**. 64.0% = the **same-session cot re-run**; 68.0% = **recall**. Stepback: 65.5%; stored terse run: 49.5%.
  * The values sit in `runs_combined/phase2/prompt_results.md`, column "accuracy on 200 controls".
  * They are identical in the `default` and `direct` selection rows, because the control set is per model × task, not per selection.
* **Same items:** yes. The same 200 control items (seeded random sample from the 2000-item list, `prompt_items.json` `control`; 27 of them overlap the selected UW items, `prompt_test.md` table).
  * Accuracy = the 16-sample vote is correct with ≥ 12 valid samples and a strict plurality (`prompt_analysis.py:88`).
* **CI of the difference** (computed now; not in any existing report):
  * Method: paired item bootstrap over the 200 control items, 10,000 resamples, seed 0. Uses `prompt_analysis.py`'s own `load_jm`, `keys_for` and the accuracy rule above; old + new judge caches merged. Scratchpad `ctrl_acc_ci.py`.
  * **recall − cot = +4.0 pp [−1.0, +9.0]**, i.e. **not significant**. Discordant items: 17 recall-right / cot-wrong vs 9 the reverse.
  * Under v2: 53.5% → 57.5%, the same +4.0 [−1.0, +9.0].
  * stepback − cot (v2+judge): +1.5 [−4.0, +7.0].
* **Other cells, same method:**

  | cell | recall − cot | stepback − cot |
  |---|---|---|
  | Llama trivia, v2+judge | **+6.5 [+2.0, +11.0]** | −5.0 [−10.5, +1.0] |
  | Qwen PopQA, v2+judge | +1.5 [−2.0, +5.0] | −1.0 [−5.5, +3.5] |
  | Llama PopQA, v2+judge | +2.5 [−0.5, +5.5] | −3.5 [−7.0, +0.0] |

  Llama trivia recall − cot is the only significant difference.
* **Two earlier statements need correcting:**
  * My earlier chat summary said "both new prompts raise accuracy on the 200 random control items". That is wrong: stepback is lower than cot in Llama trivia (−5.0), Llama PopQA (−3.5) and Qwen PopQA (−1.0).
  * FACTS_FOR_HANDOFF.md §4.12 says "recall ≥ cot in every cell". That holds for the point estimates, but only Llama trivia is significant.

## NOT FOUND (summary)

* Model revisions / commit hashes; library versions before S1.
* Dataset citations; total dataset sizes (PopQA, CRUXEval test, usable TriviaQA after filtering).
* The exact command line / seed of the audit export.
* Labeller identity, blinding and a second annotator.
* A git history for the decision rule.
