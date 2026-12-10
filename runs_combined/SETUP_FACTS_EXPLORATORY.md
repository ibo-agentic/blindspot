# Setup facts for the paper (EXPLORATORY: read-only check, 2026-12-10)

Read-only. Nothing frozen was changed and nothing was recomputed into the repo. Every answer gives file + line. `exp1.py` = the repo's current `exp1.py` (sha256 61fce6a6…). The Qwen3 amendment 8 runs used the copy `kaggle_upload/blindspot-qwen3/exp1.py` (sha256 c88ace49…), which differs only by adding the `cot_nothink` style.

## FLAGS (contradictions with the handover, or likely misreadings)

1. **TRIVIA / POPQA SPLIT-HALF CIS (Result 1 v2 / v2+JUDGE ROWS) USE 500 ITEM-LEVEL BOOTSTRAP DRAWS, NOT 1000.**
   * FACTS_FOR_HANDOFF.md:185 says split-half CIs are "a group bootstrap … 1000 resamples by default". That holds for the execution cells only.
   * The trivia / PopQA rows come from `_split_half_block`: `regress_stats(..., np.arange(len(ids)), n_boot=min(n_boot, 500))` (`exp1.py:4417-4422`).
   * The unit is the same in practice, because every trivia / PopQA item is its own group (`exp1.py:802`, `:953`).
2. **"≥ 12 VALID SAMPLES" DOES NOT APPLY TO SELECTION, BREAK OR REPAIR.**
   * Selection needs all **8 of 8** terse samples 1–8 valid.
   * Every split-half fate needs **≥ 6 of 8** valid.
   * ≥ 12 of 16 applies only to the n UW / probe labels (`label_step`) and to amendment 7 / 8 "converted".
   * The handover (FACTS §3) states this correctly. Any paper sentence saying "≥ 12 valid samples" for selection or repair would be wrong. Details in item 3.
3. **"STILL UNANIMOUS-WRONG" DOES NOT REQUIRE THE SAME WRONG ANSWER THAT WAS SELECTED.**
   * Any single shared wrong answer counts (item 2).
   * The handover's wording ("all valid samples identical and wrong") is consistent. A paper sentence like "kept the same wrong answer" would be wrong.
4. **2WIKI H2 "COMPUTING" IS THE MEAN OF GSM8K AND CRUXEVAL ONLY, NOT THE 5-TASK MACRO OF THE ORDERING TEST.**
   * Registered as such: DECISION_RULES_AMENDMENT_5.md:70; `mixed_analysis.py:42`, `:207`.
   * Its pooled computing +70.5 (RESULTS_MIXED.md:32) is therefore not the ordering-test computing value: Qwen2.5 +70.5 and Llama +68.8, pooled 69.6 (FACTS §4.4).
   * FACTS_FOR_HANDOFF_v3.md §9.3 and DATA_CHECK item 7 list "computing +70.5" without this qualifier.
5. **TOP-P 0.95 IS NOT STORED IN ANY RUN CONFIG.**
   * Checked: 98 `sample_config.json` files, none has `top_p`.
   * It is hard-coded in `exp1.py:1595` (vLLM) and `:1650` (HF). It is documented, not recorded per run.

---

## 1. Sample counts in the outcomes (Result 1)

**CoT fate uses 8 samples (CoT samples 9–16), not 16. The control uses terse samples 9–16 (8).** `exp1.py:2841-2848`:

```python
def split_half_arrays(keys_t, keys_c, truth, ids, half="b"):
    """Per common item: selected?, control fate (terse samples 9-16), cot fate (cot samples 9-16 if half='b', else 1-8)."""
    ...
        sel.append(_selected(kt[:8], truth[i]))                                     # selection: terse 1-8
        ctrl.append(FATES.index(_fate(kt[8:16], truth[i])))                          # control:   terse 9-16
        cot.append(FATES.index(_fate(kc[8:16] if half == "b" else kc[:8], truth[i])))   # cot:  9-16 (headline)
```

Where each pipeline uses it:
* **Execution cells:** `cmd_regress` runs both halves, `for half in ("b", "a")` (`exp1.py:2924-2926`). It stores `"headline_cot_9_16": res["b"], "replicate_cot_1_8": res["a"]` (`exp1.py:2930`). The master table uses the headline (c9–c16).
* **Trivia / PopQA (graders) path:** `half="b"` only (`exp1.py:4421`).
* **Amendments 5, 6 and 8:** `split_half_arrays(..., "b")` (`mixed_analysis.py:108`, `lcb_analysis.py:100`, `conversion_analysis.py:50`). Amendment 8 calls it through `conversion_analysis.build_cell`, at `qwen3_think_vs_cot_analysis.py:60`.

Broken and repaired are computed over the selected items in `regress_stats` (`exp1.py:2857-2864`) and in `conversion_analysis.py:85-96`:
* **Repaired** = share(cot fate = maj_correct) − share(control fate = maj_correct).
* **Broken** = share(control still_uw) − share(cot still_uw).

**Both arms use 8 samples, so the requested c1–c8 recomputation was not needed and not run.** A c1–c8 replicate already exists for the execution cells (`replicate_cot_1_8` in `runs_combined/phase2/main/regression_control.json`).

**Exception (not Result 1):** amendment 7 "reachable" and "converted" use **all stored CoT samples** (16), and so do amendment 8's exploratory conversion and bins (`conversion_analysis.py:44-45, 53-56`).

## 2. "Still unanimous-wrong": any shared wrong answer

`exp1.py:2822-2832`:
```python
def _fate(keys, truth, min_valid=6):
    valid = [k for k in keys if k is not None]
    if len(valid) < min_valid:
        return "low_valid"
    c = Counter(valid)
    if len(c) == 1 and valid[0] != truth:
        return "still_uw"
    nt = c.get(truth, 0)
    if nt > 0 and all(nt > v for k, v in c.items() if k != truth):
        return "maj_correct"
    return "mixed_wrong"
```
`still_uw` requires all valid samples to share **one** wrong key (`len(c) == 1 and valid[0] != truth`). The selected wrong answer from t1–t8 is **not** passed to `_fate`, so a different shared wrong answer also counts as "still unanimous-wrong". Selection (`_selected`, `exp1.py:2836-2838`) only requires t1–t8 to be identical and wrong.

## 3. Valid-sample rules

* **What makes a sample invalid** (key = None):
  * the token cap was hit (`finish == "length"`, `exp1.py:2808`);
  * no parsable final `ANSWER:` line;
  * an echoed placeholder such as `<short answer>` (`_answer_line` / `_is_placeholder`, `exp1.py:615-633`).

| quantity | rule | file + line |
|---|---|---|
| **Selection** | all **8 of 8** terse samples 1–8 valid, identical and wrong | `exp1.py:2836-2838` |
| **Control fate** (t9–t16) and **CoT fate** (c9–c16), used by **break** and **repair** | **≥ 6 of 8** valid, else `low_valid` | `exp1.py:2822-2824` (`min_valid=6`) |
| **n UW** (master table "n UW", probes) | **≥ 12 of 16** valid (`label_step`, `--min_valid` 12) | `exp1.py:1453-1459`, `:5009` |
| **Converted** (amendment 7; amendment 8 exploratory) | ≥ ceil(0.75 · n stored CoT samples) = **12 of 16** valid, then strict plurality | `conversion_analysis.py:23, 54, 56` |
| **Reachable** | ≥ 1 correct among all stored CoT samples; **no minimum** | `conversion_analysis.py:55` |
| **Unanimous-wrong selection of A5 / A6 / A8** | same `_selected` (8 of 8) | `mixed_analysis.py:108`, `lcb_analysis.py:100`, `conversion_analysis.py:50` |

What happens with too few valid samples:
* **Fewer than 8 valid in t1–t8:** the item is not selected.
* **Fewer than 6 of 8 valid in the control or CoT half:** fate `low_valid`, which is neither `still_uw` nor `maj_correct`.
  * It therefore counts as **broken** (it leaves the still-UW share) and as **not repaired**. This is stated in DECISION_RULES_AMENDMENT_7.md:62.
  * The "finished-only" sensitivity rows drop items whose CoT fate is `low_valid` (FACTS §3).
* **Fewer than 12 of 16:** the item is `low_valid` for n UW / probes (excluded) and **not converted** for amendment 7.

## 4. Sampling settings

**Checked in all 98 stored `sample_config.json` under `run-pilot-results/` and `runs_combined/`** (summary in `%TEMP%\bs_check\configs.txt`).
* **K = 16 and T = 0.7 in every run** of Qwen2.5-7B, Llama-3.1-8B and Qwen3-8B. This includes every Qwen3 arm: `direct_nothink`, `direct_think` and `cot_nothink`, both in the pilot and in the full runs.
* **Only exception:** the Qwen2.5 temperature-sensitivity runs `unzipped_S1/runs_S1/p2e/*` use T = 1.0. They are not in Result 1.
* Seed 0 and `seed_mode` engine where stored (FACTS §2).

**Top-p 0.95:** hard-coded for every model and style:
* vLLM: `kw = dict(n=k, temperature=temp, top_p=0.95, max_tokens=max_tok, logprobs=0)` at `exp1.py:1595`;
* HF: `exp1.py:1650`.

**Other sampling parameters:**
* **Not set:** top_k, min_p and repetition penalty (vLLM defaults). Explicit `SamplingParams` are built, so the model's `generation_config` defaults are not applied. That includes Qwen3's recommended thinking settings (T 0.6, top-k 20); they were **not** used.
* `max_model_len` = 4096 (`exp1.py:1592`).
* CLI defaults: `--k` 16 (`exp1.py:5003`), `--temperature` 0.7 (`:5004`).

**Max-token caps per style** (`STYLE_MAX_TOKENS`, `exp1.py:575`; the configs' `max_tokens_used` agrees):

| style | cap | runs |
|---|---:|---|
| `direct` | 96 | all terse direct runs (Qwen2.5, Llama, LCB, 2Wiki, mixedhop) |
| `direct_nothink` | 96 | Qwen3 terse |
| `default` (task default) | **384** | Qwen2.5 default runs (trivia, gsm8k, code, CRUXEval, PopQA); `MAX_TOKENS` at `exp1.py:52` |
| `cot`, `recall`, `stepback` | 1024 | Qwen2.5 / Llama CoT and the prompt test |
| `direct_think` | 2048 | Qwen3 thinking ON (thinking + answer share the cap) |
| `cot_nothink` | 2048 | Qwen3 CoT arm (amendment 8) |

## 5. Tasks: source, split, items run, selected

Selected = `_selected` under the main grader:
* strict for GSM8K, CRUXEval and LCB;
* v2+judge for TriviaQA, PopQA and 2Wiki.

| task | source / split / subtask | item pick | items run, terse | items run, CoT / arm | selected per model | sources |
|---|---|---|---|---|---|---|
| **GSM8K** | `openai/gsm8k`, `main`, **test** | all 1,319 (`_pick`, seed 0) | 1,319 (Llama direct; Qwen2.5 default and direct; Qwen3 nothink) | CoT 1,319 (Llama, Qwen2.5); Qwen3 think 1,319; Qwen3 `cot_nothink` 555 (A8: selected + controls) | Llama 72; Qwen2.5 default 146 / direct 214; Qwen3 419 | `exp1.py:775-777, 808-818`; configs; MT:9–12; RESULTS_QWEN3_THINK_VS_COT.md:15, 24 |
| **CRUXEval** | `cruxeval-org/cruxeval`, **test**; **CRUXEval-O = output prediction** (given f and an input, predict the return value; graded by executing `f(input) == pred` in a sandbox) | seeded order, item kept only if the recorded output reproduces; 800 | 800 (Llama direct, Qwen2.5 default) | CoT 800 | Llama 59; Qwen2.5 32 | `exp1.py:889-918` (comment at 889); configs `unzipped_S2/runs_S2/p2c`; MT:7–8 |
| **LiveCodeBench** | `livecodebench/execution-v2` at commit ff6ea0e2…, `data/test-00000-of-00001.parquet`: the **code-execution scenario (output prediction)**; all 479 items pinned in `lcb_pool.json` | all 479 | 479 (Qwen2.5 direct only) | CoT 246 (selected + controls) | Qwen2.5 **88**. **Llama not run in full:** pilot 1 of 100 selected, below the 30 gate | `lcb_build_pool.py:1-14`; `exp1.py:1324-1347`; RESULTS_LCB.md:3, 9; DECISION_RULES_AMENDMENT_6.md:14 |
| **TriviaQA** | `mandarjoshi/trivia_qa`, `rc.nocontext`, **validation**, de-duplicated to unique questions (9,960); question ≤ 600 characters | `_pick` 2,000, seed 0 | 2,000 (Llama direct; Qwen2.5 default and direct; Qwen3 nothink) | CoT 2,000 (Llama, Qwen2.5); Qwen3 think 2,000 stored, A8 analysis on the 508 staged ids; `cot_nothink` 508 | Llama 59; Qwen2.5 default 108 / direct 159; Qwen3 213 | `exp1.py:767-805`; MT:21–27; RESULTS_QWEN3_THINK_VS_COT.md:24 |
| **PopQA** | `akariasai/PopQA`, **test**; stratified into 5 equal-size bins of log10(subject popularity), 400 per bin | 2,000, seed 0 | 2,000 (Llama direct; Qwen2.5 default; Qwen3 nothink, A8) | CoT 2,000 (Llama, Qwen2.5); Qwen3 think and `cot_nothink` 459 | Llama 118; Qwen2.5 98; Qwen3 242 | `exp1.py:926-958`; MT:15–18; RESULTS_QWEN3_THINK_VS_COT.md:24 |
| **2WikiMultihopQA** | official release `data_ids_april7.zip` (Alab-NII), **dev**, types **compositional + inference** only; pool `mixed_pool.json` | whole pool, 6,778 | 6,778 per model (direct) | CoT Qwen2.5 992, Llama 400 (staged: v2-strict UW on t1–t8 + 200 controls); single-hop `mixedhop` Qwen2.5 1,642, Llama 414 | Qwen2.5 670; Llama 166 (H1-tagged 592 / 147) | `mixed_build_pool.py:1-10`; DECISION_RULES_AMENDMENT_5.md:31, 35; configs `unzipped_MIXED/runs_MIXED`; RESULTS_MIXED.md:18–33 |

**Computing tasks code / strings / lists:** generated, seed 0. Terse 2,000 items each; CoT 400 items. The split-half uses only the 400 shared items (`exp1.py:2919`), which is why Llama code has 54 UW but 15 selected.

## 6. Qwen2.5 TriviaQA "default" vs "direct"

Both styles use the same system prompt ("You are a knowledgeable assistant answering trivia questions.", `exp1.py:756`) and the same question. They are paired with the same CoT run. Only the instruction sentence and the format lead-in differ (`apply_prompt_style`, `exp1.py:1416-1419`), plus the token cap.

**default** (`TRIVIA_USER`, `exp1.py:754-760`; cap 384):
```
Question: <question>

Answer directly from your own knowledge. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
```
**direct** (cap 96):
```
Question: <question>

Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
```
**cot** (shared partner; cap 1024):
```
Question: <question>

Think step by step: recall what you know about the question and reason it through, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
```
So `default` permits text before the answer line; `direct` forbids it and asks for a single line.

## 7. Bootstrap per frozen analysis

All are percentile 95% intervals.

| analysis | resampling unit | draws | seed | file + line |
|---|---|---:|---:|---|
| **Result 1, execution cells** (master table) | group: one generated **program** for code / strings / lists (all 8 statements of a program); the item for GSM8K and CRUXEval. The selection is re-applied in every draw. | 1000 | 0 | `exp1.py:2852-2875` (`regress_stats`), `:2922-2926`; `--n_boot` default `:5021` |
| **Result 1, TriviaQA / PopQA rows** (v1 / v2 / v2+judge) | **item** (`np.arange`) | **500** | 0 | `exp1.py:4417-4422` |
| **Result 1, Qwen3 trivia** (think OFF → ON) | group = item | 1000 | 0 | `runs_combined/phase2/extra_checks.py:40-43` |
| **Ordering test** (computing > trivia > PopQA) | group within each task, tasks independent | 2000 | 1 | `runs_combined/phase2/paper_analysis.py:18, 163-185, 173` |
| **Amendment 7** (reachability / conversion) | group within each cell | 2000 | 1 | `conversion_analysis.py:6, 23, 106-108, 369-370` |
| **Amendment 8** (H8) | group within each task; one resample per task and draw, **shared by both arms** (paired) | 2000 | 1 | `qwen3_think_vs_cot_analysis.py:7, 37, 304-306` |
| **A8 judge audit** | hand-label rows per arm + items + Monte Carlo flips | 2000 | 1 (sample drawn with seed 20261210) | `qwen3_trivia_audit.py:26-27, 181-186` |
| **2Wiki H1 / H2** (amendment 5) | **item** (`g = np.arange`), per model; H2 tasks independent | 2000 | 0 | `mixed_analysis.py:39, 131, 152-154, 158-160, 195-197` |
| **2Wiki judge audit** | labelled rows within each of the 4 strata (stratified) | 2000 | 0 (sample seed 20261202) | `mixed_audit.py:23, 119`; `score_mixed_blind_audit.py:37-42` |
| **LiveCodeBench H3** (amendment 6) | LCB **problem** (`question_id`; several items per problem) and trivia items, independently; selection re-applied | 2000 | 0 | `lcb_analysis.py:11, 31, 108-125, 142-144`; group set at `exp1.py:1343` |

## 8. Grader v2 vs v1

v1 accepts an answer only if its normalised form equals the normalised gold value or one of the dataset's gold aliases. v2 also accepts:
* the same forms with parenthetical qualifiers removed;
* TriviaQA's own `normalized_aliases`;
* forms without a leading vessel prefix or honorific (HMS, USS, Sir, Dr, …), if at least 4 characters remain.

`exp1.py:636-662`:
```python
def trivia_alias_set(value, aliases, norm_aliases=(), rule="v2"):
    if rule == "v1":
        return sorted({normalize_answer(a) for a in [value, *aliases]} - {""})
    forms = set()
    for raw in [value, *aliases]:
        for r in (raw, _PAREN_RE.sub("", raw)):          # "Apple (computers)" -> "apple"
            forms.add(normalize_answer(r))
    forms |= {normalize_answer(a) for a in norm_aliases}  # TriviaQA normalized_aliases
    for f in list(forms):
        w = f.split()
        if len(w) > 1 and w[0] in ALIAS_PREFIXES and len(" ".join(w[1:])) >= 4:   # HMS Endurance -> endurance
            forms.add(" ".join(w[1:]))
    return sorted(forms - {""})
```
Both use the same normalisation, `normalize_answer` (`exp1.py:602-609`): SQuAD recipe plus accent folding, `&` → "and", and separator handling.

For PopQA the aliases are the dataset's `possible_answers` (`exp1.py:953`). The graders pipeline computes v1 for TriviaQA only (`exp1.py:4524`).

## 9. Judge validation

`runs_combined/phase2/judge/judge_eval_Llama-3.1-8B-Instruct.txt:1-6`:
* **n = 150** rows with a hand label and a judge verdict.
* **κ = 0.82** (correct vs rest; 91.3% agreement); 3-class κ 0.70.
* **False accepts 3/79 = 3.8% [1.3, 10.6]**, defined as judge "correct" | hand "incorrect".
* False rejects 1/50 = 2.0%.
* Confusion: hand-ambiguous rows (21) → judge correct 9 / incorrect 12.
* **Confirmed.**

**Task:** TriviaQA only, from the knowledgefull runs (`runs_combined/phase0/TRIVIA_GRADER_REPORT.md:3-4`).
* The rows are answers that the v2 grader marked **wrong**.
* They come from three strata of 50: terse unanimous-wrong, CoT-persisting, random wrong (TRIVIA_GRADER_REPORT.md §1, lines 8-12).
* So the validation measures the judge on v2-rejected answers only.

**Who labelled:**
* The hand labels are in `trivia_audit.csv` (project root), copied to `runs_combined/phase0/trivia_audit_labeled.csv`: 50 correct / 79 incorrect / 21 ambiguous.
* The report addresses the labeller as the project owner: "the 79 answers **you** labelled incorrect" (TRIVIA_GRADER_REPORT.md:40).
* No second labeller is recorded.

**Answers judged:** 75 Llama-3.1-8B-Instruct answers and 75 Qwen2.5-7B-Instruct answers (judge_eval lines 8 and 13).
* Per answer model: κ 0.81 / 0.76; FA 2/27 = 7.4% (Llama answers), 1/52 = 1.9% (Qwen2.5 answers).
* **Judge:** Llama-3.1-8B-Instruct, prompt v2, so Llama judges its own answers in half of the rows.
* The Qwen2.5-7B judge was validated alongside but not used: κ 0.70, FA 1/79, false rejects 14/50 (`judge_eval_Qwen2.5-7B-Instruct.txt`; FACTS §5).
