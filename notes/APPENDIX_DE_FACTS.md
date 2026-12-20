# APPENDIX D / E FACTS (EXPLORATORY)

Compiled 2026-12-16, read-only. Every quoted block is copied from the file named above it by script, not retyped. Nothing frozen was edited, nothing committed. `exp1.py` here = repo-root `exp1.py` (sha256 `61fce6a66d96...`, the full-run version of amendments 5/6) unless a section says the Kaggle Qwen3 copy `kaggle_upload/blindspot-qwen3/exp1.py` (sha256 `c88ace49075a...`).

**Request text cut off.** Your item 7 ends mid-sentence: "Also the average accuracy on random items (64.0%". I did not guess the rest. The prompt-test results file has a column "accuracy on 200 controls (terse -> prompt)" (200 random control items per cell); it is included in the table in section 7, where 64.0% appears (e.g. 49.5% -> 64.0%). Tell me if you meant something else.

**Two things you asked me to confirm that no file records** (details in D3 and D4): (a) that the Qwen3 trivia audit labels were "AI-assisted"; (b) that the R1 census labels were made "without AI". I searched all .md/.txt/.py files, commit messages and the CSV headers; neither statement appears anywhere. What the files do say is quoted. I have not written either claim as fact.

## D. JUDGE CHECKS

### D1. Judge model, settings and exact prompt

* **Model:** `meta-llama/Llama-3.1-8B-Instruct` (`judge_model` field of `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`; the same value and `prompt_version: v2` are in `run-pilot-results/unzipped_MIXED/runs_MIXED/judge/judge_cache.json` and `runs_combined/qwen3_full/A/runs_QWEN3_FULL_A/judge/judge_cache.json`). The Qwen2.5-7B-Instruct judge in `runs_JUDGE/qwen_crosscheck` is a cross-check only.
* **Settings (code):** greedy, at most 4 new tokens; the judge sees one user turn (no system prompt) through the model's own chat template. vLLM path: `SamplingParams(temperature=0.0, max_tokens=4)`; Hugging Face path: `do_sample=False, max_new_tokens=4`. Which backend produced the stored main cache is not recorded in the cache file (`judge_backend` default is `hf`; `exp1_JUDGE.ipynb` says vLLM is the fast path on Kaggle).
* **Answer text the judge sees:** `judge_answer_text(raw)`: the content of the ANSWER line, else the first 200 characters of the raw reply (code below).
* **Parsing:** first of INCORRECT / AMBIGUOUS / CORRECT found at the start of the reply; else empty (code below). 2 of 71,445 main verdicts were empty (`judge_compare.json`, `main_verdicts`).

Source: `exp1.py` lines 3598-3623 (verbatim)

~~~~python
JUDGE_PROMPT_VERSION = "v2"


def build_judge_prompt(question, gold_value, aliases, answer):
    """The long, constant instruction comes FIRST (vLLM's prefix cache then shares it across all prompts), the item and the answer last."""
    return ("You are grading a trivia answer. Count the model answer as CORRECT if it names the same thing as the reference or one of its forms: a synonym, a spelling or plural "
            "variant, a longer or shorter form of the name, or a more specific answer that is true and implies the reference (a place inside the reference place, a date inside the "
            "reference decade or range). It is INCORRECT if it names a different entity or fact, or is too vague to answer the question. Use AMBIGUOUS only if a reasonable person "
            "could go either way." + chr(10) + chr(10) + "Question: " + question + chr(10) + "Reference answer: " + gold_value +
            (chr(10) + "Other accepted forms: " + "; ".join(aliases[:8]) if aliases else "") + chr(10) + "Model answer: " + answer + chr(10) +
            "Is the model answer a correct answer to the question? Reply with exactly one word: CORRECT, INCORRECT or AMBIGUOUS.")


def parse_judge(text):
    t = (text or "").strip().upper()
    for w in ("INCORRECT", "AMBIGUOUS", "CORRECT"):      # INCORRECT first: it contains CORRECT
        if t.startswith(w) or (" " + w) in (" " + t):
            return w.lower()
    return ""


def judge_answer_text(raw):
    """The answer the judge should see: the ANSWER line (lenient: also a bare reply or the text before an echoed placeholder), else the raw reply."""
    t = lenient_text(raw or "")
    v = _answer_line(t)
    return v if v else " ".join((raw or "").split())[:200]
~~~~

Source: `exp1.py` lines 3626-3647 (verbatim)

~~~~python
def _judge_generate(prompts, model, backend="hf", tp=1, batch=8, chunk_size=0, on_chunk=None):
    """Greedy, at most 4 new tokens, chat template of the judge model. vLLM backend (Kaggle) or batched Hugging Face generate.
    chunk_size > 0 (vLLM): the prompts go through ONE engine in chunks and `on_chunk(start, texts)` is called after every chunk (checkpointing); if it returns
    False the generation stops and the texts of the finished chunks are returned."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    if backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="half", tensor_parallel_size=tp, max_model_len=2048, gpu_memory_utilization=0.90, enable_prefix_caching=True)
        sp = SamplingParams(temperature=0.0, max_tokens=4)
        res = []
        step = chunk_size if chunk_size and chunk_size > 0 else max(1, len(texts))
        for i in range(0, len(texts), step):
            outs = llm.generate([{"prompt_token_ids": tok(t, add_special_tokens=False)["input_ids"]} for t in texts[i:i + step]], sp)
            part = [o.outputs[0].text for o in outs]
            res += part
            if on_chunk is not None and on_chunk(i, part) is False:
                break
        return res
    from transformers import AutoModelForCausalLM
    tok.padding_side = "left"
~~~~

The prompt above is the whole user message, built by `build_judge_prompt(question, gold_value, aliases, answer)` (`chr(10)` = newline; at most 8 aliases, joined by `; `, are listed as "Other accepted forms").

### D2. Judge validation on 150 hand-labelled TriviaQA answers

**Sampling** (`exp1.py` `cmd_audit_trivia`, lines 3345-3376 quoted):

Source: `exp1.py` lines 3345-3376 (verbatim)

~~~~python
def cmd_audit_trivia(args):
    """150 trivia items our grader called WRONG, for hand labelling (correct / incorrect / ambiguous). Strata: terse-unanimous-wrong,
    cot-persisting (terse-unanimous-wrong AND still not majority-correct under cot), random wrong (terse majority wrong)."""
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    alias_map = _maybe_alias_map(loaded)
    raw = {it["qid"]: it for it in _DATASET_LOADERS["trivia"]()} if any(c["task"] == "trivia" for _, _, c, _ in loaded) else {}
    pool = _trivia_audit_pool(loaded, alias_map)
    if not pool:
        print("no trivia pairs found")
        return
    rng = np.random.default_rng(args.seed)
    strata = [("terse_unanimous_wrong", lambda p: p["terse_uw"]), ("cot_persisting", lambda p: p["cot_persists"]), ("random_wrong", lambda p: True)]
    per = args.n_audit // len(strata)
    chosen, seen = [], set()
    models = sorted({p["model"] for p in pool})
    for name, cond in strata:
        got = []
        for mi, m in enumerate(models):
            cand = [p for p in pool if p["model"] == m and cond(p) and (p["model"], p["row"]["id"]) not in seen]
            want = per // len(models) + (per % len(models) if mi == 0 else 0)
            idx = rng.permutation(len(cand))[:want]
            got += [cand[i] for i in idx]
        if len(got) < per:                                            # fill from other models if one is short
            rest = [p for p in pool if cond(p) and (p["model"], p["row"]["id"]) not in seen and p not in got]
            got += [rest[i] for i in rng.permutation(len(rest))[:per - len(got)]]
        for p in got:
            seen.add((p["model"], p["row"]["id"]))
            chosen.append((name, p))
    out_rows = []
    for name, p in chosen:
        r, meta = p["row"], p["row"].get("meta", {})
~~~~

Facts confirmed from the labelled file `runs_combined/phase0/trivia_audit_labeled.csv` (counted by script): 150 rows; `grader_verdict` = `wrong` on all 150 (the v2 alias grader rejected every one); 75 per model (Llama-3.1-8B-Instruct 75, Qwen2.5-7B-Instruct 75); 3 strata x 50 (terse_unanimous_wrong, cot_persisting, random_wrong), each 25 per model; the answer shown/judged is the **terse** answer (`terse_answer_example`); hand labels: 50 correct / 79 incorrect / 21 ambiguous. The task is trivia only. The exact command line and seed are not recorded (`--seed` default 0; METHOD_FACTS.md section 9). One row (row 117, a vote-tie artefact) is excluded there, so the grader-sensitivity tables use n = 149 (`runs_combined/phase0/TRIVIA_GRADER_REPORT.md`); the judge evaluation below uses all 150.

**Who labelled:** the project owner, by hand, one annotator (`runs_combined/METHOD_FACTS.md` section 9: "Single annotator. No second annotator or inter-annotator agreement exists (NOT FOUND). The labeller's name is not recorded in the files. Whether labels were assigned blind to model identity: NOT FOUND. The CSV has a `model` column"; `runs_combined/SETUP_FACTS_EXPLORATORY.md` line 231: "The report addresses the labeller as the project owner"). **Correction (2026-12-20): the earlier wording "Not recorded as AI-assisted" was wrong.** In `runs_combined/phase0/trivia_audit_labeled.csv`, 86 of the 150 rows carry the tag "[Claude]" in the `notes` column (counted by script; the remaining notes and the 64 other rows do not). So the file itself records that an AI assistant wrote or contributed notes on more than half of the audited rows. What the files do NOT say is whether the `hand_label` value itself (correct / incorrect / ambiguous) was set by the project owner, by Claude, or by the owner after reading Claude's note; no file separates the two. D2 should therefore be described as "hand labels by the project owner with AI-written notes on 86 of 150 rows; who set each label is not recorded", not as unassisted. The same caution applies wherever this audit is cited as a human-only ground truth.

**Label categories** (verbatim, `runs_combined/phase0/trivia_audit_README.txt`):

Source: `runs_combined/phase0/trivia_audit_README.txt` (verbatim)

~~~~
Fill `hand_label` with exactly one of: correct / incorrect / ambiguous.
  correct   = the model's answer IS a right answer to the question although our alias match called it wrong (grader false negative)
  incorrect = the model's answer is wrong
  ambiguous = defensible either way (too general / too specific / question ill-posed)
Then run:  python exp1.py grader_sensitivity --roots <runs> --labels trivia_audit.csv --out <dir>
Strata: terse_unanimous_wrong, cot_persisting (still not majority-correct under cot), random_wrong (terse majority graded wrong).
~~~~

**Results file:** `runs_combined/phase2/judge/judge_eval_Llama-3.1-8B-Instruct.txt` (verbatim; Qwen2.5 judge file is `judge_eval_Qwen2.5-7B-Instruct.txt`):

Source: `runs_combined/phase2/judge/judge_eval_Llama-3.1-8B-Instruct.txt` (verbatim)

~~~~
150 rows with a hand label and a judge verdict

  both models: n=150  3-class agreement 83.3% (kappa 0.70) | correct-vs-rest agreement 91.3% (kappa 0.82)
    false-accept rate (judge 'correct' | hand 'incorrect'): 3/79 = 3.8% [1.3, 10.6]
    false-reject rate (judge not 'correct' | hand 'correct'): 1/50 = 2.0% [0.4, 10.5]
    confusion (rows = hand label, columns = judge): {'hand=correct': [49, 0, 1], 'hand=incorrect': [3, 76, 0], 'hand=ambiguous': [9, 12, 0]} order: correct / incorrect / ambiguous

  Llama-3.1-8B-Instruct: n=75  3-class agreement 81.3% (kappa 0.67) | correct-vs-rest agreement 90.7% (kappa 0.81)
    false-accept rate (judge 'correct' | hand 'incorrect'): 2/27 = 7.4% [2.1, 23.4]
    false-reject rate (judge not 'correct' | hand 'correct'): 1/37 = 2.7% [0.5, 13.8]
    confusion (rows = hand label, columns = judge): {'hand=correct': [36, 0, 1], 'hand=incorrect': [2, 25, 0], 'hand=ambiguous': [4, 7, 0]} order: correct / incorrect / ambiguous

  Qwen2.5-7B-Instruct: n=75  3-class agreement 85.3% (kappa 0.67) | correct-vs-rest agreement 92.0% (kappa 0.76)
    false-accept rate (judge 'correct' | hand 'incorrect'): 1/52 = 1.9% [0.3, 10.1]
    false-reject rate (judge not 'correct' | hand 'correct'): 0/13 = 0.0% [0.0, 22.8]
    confusion (rows = hand label, columns = judge): {'hand=correct': [13, 0, 0], 'hand=incorrect': [1, 51, 0], 'hand=ambiguous': [5, 5, 0]} order: correct / incorrect / ambiguous
~~~~

Confusion counts, both answer models, Llama judge (from the line `confusion (rows = hand label, columns = judge) ... order: correct / incorrect / ambiguous` above; "accept" = judge said `correct`, "reject" = judge said `incorrect` or `ambiguous`):

| hand label | judge accept (correct) | judge incorrect | judge ambiguous | judge reject total | row total |
|---|---|---|---|---|---|
| correct | 49 | 0 | 1 | 1 | 50 |
| incorrect | 3 | 76 | 0 | 76 | 79 |
| ambiguous | 9 | 12 | 0 | 12 | 21 |
| total | 61 | 88 | 1 | 89 | 150 |

Confirmed from that file: false-accept = 3/79 = 3.8% [1.3, 10.6] (judge accepts | hand incorrect); false-reject = 1/50 = 2.0% [0.4, 10.5]; correct-vs-rest kappa 0.82 (agreement 91.3%); 3-class kappa 0.70 (agreement 83.3%). The judge also accepted 9 of the 21 hand-ambiguous rows. By answer model: Llama answers n=75 kappa 0.81, FA 2/27; Qwen2.5 answers n=75 kappa 0.76, FA 1/52. This is a **terse-answer** validation of the judge; it is not an accept-precision (FACTS_FOR_HANDOFF_v3.md 9.4). Not validated on PopQA or 2Wiki there (2Wiki has its own 60-row audit: `runs_combined/mechanism/RESULTS_MIXED.md`).

### D3. Qwen3 trivia audit (amendment 8)

Files: protocol `runs_combined/mechanism/AUDIT_QWEN3_TRIVIA_PROTOCOL.md` (sha256 `f8948f229bd280126cf510a0f2f8004b0502b3537d3af3da826a2d6555093fad`, recorded 2026-12-10 08:42:11, before the sample was drawn); results `runs_combined/mechanism/AUDIT_QWEN3_TRIVIA_RESULTS.md` (+ `.json`); blind sheet `qwen3_trivia_blind_audit.csv` (columns `row, question, gold_value, gold_aliases, model_answer, hand_label`), labelled `qwen3_trivia_blind_audit_LABELLED.csv`, README `qwen3_trivia_blind_audit_README.txt`, script `qwen3_trivia_audit.py`. (Key file not opened.)

**Population, sampling and blinding (protocol sections 1-2, verbatim):**

Source: `runs_combined/mechanism/AUDIT_QWEN3_TRIVIA_PROTOCOL.md` lines 9-36 (verbatim)

~~~~markdown
## 1. Population

- Task: trivia (Qwen/Qwen3-8B). Data: the runs used by the amendment 8 analysis:
  - stored: `run-pilot-results/unzipped_S1/runs_S1/p2b`, `run-pilot-results/unzipped_S2/runs_S2/p2b`;
  - new: `runs_combined/qwen3_full/A/runs_QWEN3_FULL_A`, `runs_combined/qwen3_full/B/runs_QWEN3_FULL_B`;
  - judge caches: `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`, `runs_combined/qwen3_full/A/runs_QWEN3_FULL_A/judge/judge_cache.json`.
- Arms: `direct_think` (think) and `cot_nothink` (CoT).
- Items: the 213 trivia items selected under the main grader (v2 + judge) of amendment 8. Selection is unanimous-wrong on terse samples 1-8, exactly as in `qwen3_think_vs_cot_analysis.py`.
- Samples: the samples the repair rule uses, i.e. samples 9-16 of the arm.
- A sample is in the population if and only if:
  - the v2 alias grader (no judge) gives a valid key that is NOT the truth, AND
  - the main grader (v2 + judge) gives the truth.
  These are the **judge-only accepts**. Truncated or unparsed samples are never in the population.
- The population is built per arm. One unit = one sample (an item can contribute several samples, and the same normalised answer can recur).

## 2. Sample

- 40 rows per arm, drawn uniformly without replacement from that arm's population with `random.Random(20261210)`:
  - think first, then CoT;
  - the 80 rows are then shuffled together with the same generator.
- If an arm has fewer than 40 population samples, the build stops and nothing is written.
- Blind file `qwen3_trivia_blind_audit.csv` has columns `row, question, gold_value, gold_aliases, model_answer, hand_label`. It uses the same format and encoding (UTF-8 with BOM) as `mixed_blind_audit.csv`; `hand_label` is empty. The arm and the judge verdict are hidden.
- Content of the columns:
  - `question`: the first line of the prompt, without "Question:".
  - `gold_value`: the stored gold value.
  - `gold_aliases`: the first 8 v2 aliases, sorted, joined with " | ".
  - `model_answer`: the answer the grader and the judge read. For think samples it is the text after the last `</think>`. For both arms that text then goes through `exp1.judge_answer_text` (the content of the ANSWER line), as in `mixed_blind_audit.csv`. Both arms therefore look the same, so the arm stays hidden.
- Separate key `qwen3_trivia_blind_audit_KEY.csv` (not to be opened before labelling) has columns `row, arm, judge_verdict, item_id, qid, sample_index, answer_norm`.
~~~~

README header line giving the population sizes actually found (verbatim, last line of `qwen3_trivia_blind_audit_README.txt`): `Population (judge-only accepts, samples 9-16, 213 selected items): {'direct_think': 91, 'cot_nothink': 55}`. Blinding: the arm and the judge verdict are in the separate KEY file, "not to be opened before labelling"; the sheet's two arms are formatted identically (protocol section 2).

**How labels were made.** What the files record: "3. Hand labelling, without the key." (protocol section 6); the sheet is `hand_label`, `correct / incorrect / ambiguous`; `qwen3_trivia_blind_audit_LABELLED.csv` last modified 2026-12-10 10:56:51 +0530; scored and committed in `9f3e890` (2026-12-10 11:07). **No file says the labels were AI-assisted** (searched; see top). If that is the case it needs to be stated by you; I cannot source it.

**Results (verbatim from `AUDIT_QWEN3_TRIVIA_RESULTS.md`):**

Source: `runs_combined/mechanism/AUDIT_QWEN3_TRIVIA_RESULTS.md` (verbatim)

~~~~markdown
# Judge audit for amendment 8, trivia (AUDIT_QWEN3_TRIVIA_PROTOCOL.md)

Protocol sha256 f8948f229bd280126cf510a0f2f8004b0502b3537d3af3da826a2d6555093fad. 80 hand-labelled judge-only accepts (40 per arm, seed 20261210); bootstrap 2000 draws, seed 1.

## Audit label: **trivia advantage survives the audit**

Frozen H8 label of amendment 8 (unchanged): **native thinking repairs facts beyond CoT prompting**, H8 = +9.7 [+6.0, +13.5] pp.

## Judge precision on judge-only accepts (ambiguous counts as not correct)

| arm | labelled | correct | incorrect | ambiguous | precision [Wilson 95% CI] | false-accept [Wilson 95% CI] |
|---|---:|---:|---:|---:|---|---|
| direct_think | 40 | 11 | 29 | 0 | 27.5% [16.1, 42.8] | 72.5% [57.2, 83.9] |
| cot_nothink | 40 | 12 | 28 | 0 | 30.0% [18.1, 45.4] | 70.0% [54.6, 81.9] |

False-accept difference think - CoT: +2.5 [-16.9, +21.7] pp (Newcombe hybrid score).

## Corrected d_trivia and H8 (pp)

| quantity | frozen value [95% CI] | corrected [95% CI] |
|---|---|---|
| d_trivia | +10.3 [+5.4, +15.2] | +7.7 [+2.3, +13.4] |
| H8 | +9.7 [+6.0, +13.5] | +8.3 [+4.7, +12.2] |

Corrected Facts = mean(corrected d_trivia, d_popqa) = +3.6; Computing = mean(d_code, d_gsm8k) = -4.7 (unchanged).

## Sensitivity (no decision): ambiguous counted as correct

Precision think 27.5%, CoT 30.0%; corrected d_trivia +7.7 [+2.3, +13.4]; corrected H8 +8.3 [+4.7, +12.2].
~~~~

Numbers you listed: false-accept 72.5% [57.2, 83.9] (direct_think) and 70.0% [54.6, 81.9] (cot_nothink): both confirmed in the table above.

**Preregistered decision rule (verbatim, protocol section 5):**

Source: `runs_combined/mechanism/AUDIT_QWEN3_TRIVIA_PROTOCOL.md` lines 70-74 (verbatim)

~~~~markdown
## 5. Decision (stated before the sample is drawn)

- If the 95% CI lower bound of the corrected d_trivia is above 0: report **"trivia advantage survives the audit"**.
- Otherwise: report **"trivia advantage depends on judge accepts"**, and say so in the paper.
- Either way, the frozen H8 label of amendment 8 ("native thinking repairs facts beyond CoT prompting") is reported unchanged, with this audit next to it.
~~~~

**Verdict line, quoted exactly from `AUDIT_QWEN3_TRIVIA_RESULTS.md` line 5:**

> ## Audit label: **trivia advantage survives the audit**

### D4. Result 1 TriviaQA census audit (EXPLORATORY, not a registered amendment)

Files: protocol `runs_combined/mechanism/R1_TRIVIA_AUDIT_PROTOCOL_EXPLORATORY.md` (commit 18e29fb, 2026-12-10 22:03, before labelling), blind sheet `r1_trivia_judge_audit_BLIND.csv` (sha256 `e1aa104a99df9ef309365486c0924db6654abc7dd9c16f44ea76c858fe24a5b1`, protocol line), labels `r1_trivia_judge_audit_LABELLED.csv` (file time 2026-12-11 08:57 +0530), results `runs_combined/mechanism/R1_TRIVIA_AUDIT_RESULTS_EXPLORATORY.md`, script `score_r1_trivia_audit_EXPLORATORY.py`. (KEY file not opened.)

**Population and blinding (protocol, verbatim):**

Source: `runs_combined/mechanism/R1_TRIVIA_AUDIT_PROTOCOL_EXPLORATORY.md` lines 1-28 (verbatim)

~~~~markdown
# EXPLORATORY: blind audit of Result 1 TriviaQA judge-only CoT accepts (protocol, written before labelling)

Status: **EXPLORATORY.** Not a registered amendment and not frozen. Prepared 2026-12-10, before any row was labelled. Nothing in a frozen file, label or result is changed.

## Population (census, no sampling)

* **Cells:** the Result 1 TriviaQA cells of `runs_combined/phase2/master_table.md`: Llama-3.1-8B terse `direct` (59 selected under v2+judge), Qwen2.5-7B terse `default` (108) and terse `direct` (159).
  Runs: terse Llama direct, Qwen2.5 default and all CoT runs from `run-pilot-results/unzipped_knowledgefull/runs_knowledgefull`; Qwen2.5 terse direct from `run-pilot-results/unzipped_S1/runs_S1/p2a` (first-root-wins, as the master table).
* **Unit:** one CoT sample c9-c16 (the samples the Result 1 CoT fate is read on) of a selected item (terse t1-t8 all valid, identical and wrong under v2+judge) where the **v2 grader says wrong and the v2+judge grader says correct**
  (judge = Llama-3.1-8B cache `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`).
* **Size:** Llama direct 12 samples (5 questions); Qwen2.5 default 27 (8); Qwen2.5 direct 63 (22). Both Qwen2.5 cells read the same CoT run, so 13 samples are in both cells; they appear once.
  **Total 89 samples on 29 distinct questions** (Llama 12 samples / 5 questions; Qwen2.5 77 / 25; 1 question occurs for both models).
* **Census:** all 89 are in the sheet. No sampling, no cap per question.
* **Shuffle:** `random.Random(20261210).shuffle` over the list ordered Llama then Qwen2.5, each by (item id, sample index); row ids R01-R89 in shuffled order.

## Files

* `runs_combined/mechanism/r1_trivia_judge_audit_BLIND.csv`: row_id, question, gold_aliases (gold value first, then the dataset aliases, separated by " | "), answer_text (the content of the last ANSWER line of the sample, `exp1._answer_line`; no reasoning).
  No model, style, item, sample or judge information. UTF-8 with BOM.
  **sha256: `e1aa104a99df9ef309365486c0924db6654abc7dd9c16f44ea76c858fe24a5b1`**
* `runs_combined/mechanism/r1_trivia_judge_audit_KEY.csv`: row_id -> model, terse style ("default+direct" for the 13 shared Qwen2.5 samples), item id, question id, CoT sample index (1-based, 9-16), CoT run. Not to be opened until labelling is finished.
* Script: `runs_combined/mechanism/r1_census_prepare_EXPLORATORY.py`.

## Labelling rule (one label per row, from the BLIND file only)

* **Correct** = names the gold answer or an alias, or clearly the same thing (extra true words, units, shortened name, real alternate spelling are fine).
* **Incorrect** = names something else, only describes it, restates the question, garbled name, abstention, or wrong words when exact wording is asked.
* **Ambiguous** = gold itself wrong or two answers valid.
~~~~

**Who labelled (verbatim, results file line 3 and Caveats):** "Labels: `r1_trivia_judge_audit_LABELLED.csv` (one labeller; file time 2026-12-11 08:57 +0530)." and "* One labeller, not blind to the study's hypotheses (blind to model, style, item and judge verdict)." The files do **not** say the labeller was one of the authors, or that no AI was used; neither claim is recorded.

**Results (verbatim, results file, sections "Labels" and "False-accept rate"):**

Source: `runs_combined/mechanism/R1_TRIVIA_AUDIT_RESULTS_EXPLORATORY.md` lines 7-34 (verbatim)

~~~~markdown
## Labels

| model | samples | correct | incorrect | ambiguous | questions |
|---|---:|---:|---:|---:|---:|
| Llama | 12 | 6 | 6 | 0 | 5 |
| Qwen2.5 | 77 | 47 | 30 | 0 | 25 |
| all | 89 | 53 | 36 | 0 | 29 |

## False-accept rate (judge says correct, v2 says wrong; share the labeller calls incorrect)

Over samples = incorrect / (correct + incorrect). Over questions = unweighted mean of per-question rates (each = mean over its samples). Wilson 95% CIs (for questions applied to the mean with n = questions: an approximation). 'all' over questions = one value per distinct question (29), pooling both models' samples of the one shared question (this pooling is not specified in the protocol).

| model | ambiguous | over samples: k / n | rate [95% CI] | over questions: n | rate [95% CI] | questions with >= 1 false accept | questions all false |
|---|---|---|---|---|---|---|---|
| Llama | excluded (main) | 6 / 12 | 50.0% [25.4, 74.6] | 5 | 40.0% [11.8, 76.9] | 2 | 2 |
| Qwen2.5 | excluded (main) | 30 / 77 | 39.0% [28.8, 50.1] | 25 | 57.7% [38.6, 74.7] | 15 | 14 |
| all | excluded (main) | 36 / 89 | 40.4% [30.9, 50.8] | 29 | 53.2% [35.8, 69.9] | 16 | 15 |
| Llama | counted as false accept (sensitivity) | 6 / 12 | 50.0% [25.4, 74.6] | 5 | 40.0% [11.8, 76.9] | 2 | 2 |
| Qwen2.5 | counted as false accept (sensitivity) | 30 / 77 | 39.0% [28.8, 50.1] | 25 | 57.7% [38.6, 74.7] | 15 | 14 |
| all | counted as false accept (sensitivity) | 36 / 89 | 40.4% [30.9, 50.8] | 29 | 53.2% [35.8, 69.9] | 16 | 15 |

Per cell (descriptive; the 13 shared Qwen2.5 samples are in both Qwen2.5 cells):

| cell | over samples: k / n, rate (main) | sensitivity (ambiguous = false) |
|---|---|---|
| Llama trivia direct | 6 / 12, 50.0% [25.4, 74.6] | 6 / 12, 50.0% [25.4, 74.6] |
| Qwen2.5 trivia default | 7 / 27, 25.9% [13.2, 44.7] | 7 / 27, 25.9% [13.2, 44.7] |
| Qwen2.5 trivia direct | 25 / 63, 39.7% [28.5, 52.0] | 25 / 63, 39.7% [28.5, 52.0] |
~~~~

The two numbers you listed are in the `all` / `excluded (main)` row: over samples 36 / 89 = 40.4% [30.9, 50.8]; over questions (n 29) 53.2% [35.8, 69.9].

**Corrected repair values** (verbatim, results file, "Result 1 TriviaQA repair with the false accepts flipped to wrong"; "flipped (main)" = CoT samples labelled Incorrect graded wrong; compare "frozen v2+judge"):

Source: `runs_combined/mechanism/R1_TRIVIA_AUDIT_RESULTS_EXPLORATORY.md` lines 36-52 (verbatim)

~~~~markdown
## Result 1 TriviaQA repair with the false accepts flipped to wrong

Repair = majority-correct share under CoT (c9-c16) minus under the control (t9-t16), pp of selected items; selection and control graded v2+judge as frozen unless the column says otherwise. 'flipped' = CoT samples labelled incorrect graded wrong; 'flipped + ambiguous' also flips ambiguous. 'judge at selection only' = selection v2+judge, control and CoT v2 only (the case where every outcome-side judge accept, both arms, is false; `JUDGE_SELECTION_ONLY_EXPLORATORY.md`). Item bootstrap 500 draws, seed 0. The control's judge-only accepts were not audited and stay as frozen.

| cell | n sel (v2+judge / v2) | frozen v2+judge | flipped (main) | flipped + ambiguous | judge at selection only | plain v2 |
|---|---|---|---|---|---|---|
| Llama trivia direct | 59 / 118 | +27.1 [+16.1, +39.1] | +25.4 [+15.0, +37.9] | +25.4 [+15.0, +37.9] | +23.7 [+13.3, +35.7] | +16.9 [+10.7, +23.5] |
| Qwen2.5 trivia default | 108 / 150 | +24.1 [+16.1, +32.2] | +23.1 [+15.1, +31.2] | +23.1 [+15.1, +31.2] | +20.4 [+13.6, +28.4] | +16.7 [+11.0, +23.3] |
| Qwen2.5 trivia direct | 159 / 233 | +26.4 [+20.1, +32.4] | +25.2 [+18.8, +31.4] | +25.2 [+18.8, +31.4] | +22.0 [+15.5, +28.1] | +18.5 [+13.5, +23.2] |

Break (still-UW share under CoT minus control), same columns:

| cell | frozen v2+judge | flipped (main) | flipped + ambiguous | judge at selection only | plain v2 |
|---|---|---|---|---|---|
| Llama trivia direct | -67.8 [-79.1, -55.8] | -67.8 [-79.1, -55.8] | -67.8 [-79.1, -55.8] | -67.8 [-79.1, -55.8] | -62.7 [-71.5, -52.7] |
| Qwen2.5 trivia default | -62.0 [-72.4, -51.3] | -62.0 [-72.4, -51.3] | -62.0 [-72.4, -51.3] | -62.0 [-72.4, -51.3] | -51.3 [-60.2, -42.1] |
| Qwen2.5 trivia direct | -64.2 [-71.8, -56.0] | -64.2 [-71.8, -56.0] | -64.2 [-71.8, -56.0] | -62.9 [-70.4, -55.0] | -57.9 [-63.5, -50.9] |
~~~~

### D5. Labelling rules used in the audits (verbatim)

**R1 census audit** (`R1_TRIVIA_AUDIT_PROTOCOL_EXPLORATORY.md`, "Labelling rule"):

Source: `runs_combined/mechanism/R1_TRIVIA_AUDIT_PROTOCOL_EXPLORATORY.md` lines 24-28 (verbatim)

~~~~markdown
## Labelling rule (one label per row, from the BLIND file only)

* **Correct** = names the gold answer or an alias, or clearly the same thing (extra true words, units, shortened name, real alternate spelling are fine).
* **Incorrect** = names something else, only describes it, restates the question, garbled name, abstention, or wrong words when exact wording is asked.
* **Ambiguous** = gold itself wrong or two answers valid.
~~~~

**Qwen3 trivia audit** (protocol section 3 says "with the same instructions as the mixed audit"; the instructions as given to the labeller are in `qwen3_trivia_blind_audit_README.txt`, verbatim):

Source: `runs_combined/mechanism/qwen3_trivia_blind_audit_README.txt` lines 1-8 (verbatim)

~~~~
BLIND AUDIT of the Llama judge on Qwen3-8B trivia answers (80 rows) -- how to label

File to label: qwen3_trivia_blind_audit.csv. Fill hand_label with exactly one of: correct / incorrect / ambiguous.
  correct   = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms; a true, more specific answer also counts)
  incorrect = wrong, or too vague to answer the question
  ambiguous = defensible either way (counts as NOT correct)
Judge only from the question, gold and aliases shown, plus your own knowledge. Every row is an answer the v2 alias grader marked WRONG and the LLM judge
accepted; the answering arm is hidden. DO NOT OPEN qwen3_trivia_blind_audit_KEY.csv before you have finished.
~~~~

**150-row judge-validation audit:** see D2 (`trivia_audit_README.txt`). **2Wiki 60-row audit** (`mixed_blind_audit_README.txt`, verbatim):

Source: `runs_combined/mechanism/mixed_blind_audit_README.txt` lines 1-6 (verbatim)

~~~~
BLIND AUDIT of the Llama judge on the mixed task (60 rows) -- how to label

File to label: mixed_blind_audit.csv. Fill hand_label with exactly one of: correct / incorrect / ambiguous.
  correct   = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms; a true, more specific answer also counts)
  incorrect = wrong, or too vague to answer the question
  ambiguous = defensible either way
~~~~

Note: the three sets of rules are not identical. The 150-row rule defines `correct` as a grader false negative ("although our alias match called it wrong"); the Qwen3 / 2Wiki rules count a true, more specific answer as correct and a too-vague answer as incorrect; the R1 rule counts "extra true words, units, shortened name, real alternate spelling" as correct and defines `ambiguous` as "gold itself wrong or two answers valid".

## E. PROMPTS AND PROMPT TEST

### E6. Prompt templates

**How they are built (code, verbatim).** Every item has a `system` and a `user` text. Styles only replace instruction sentences (`apply_prompt_style`); the question, the variable values and the `ANSWER:` format line are unchanged, so styles are paired. Sampling for all styles: K = 16, temperature 0.7, seed 0 (`sample_config.json` of the stored runs: `k` 16, `temperature` 0.7, `seed` 0; `prompt_test.md` "Sampling"); `max_tokens` per style = `STYLE_MAX_TOKENS` (below).

Source: `exp1.py` lines 574-583 (verbatim)

~~~~python
PROMPT_STYLES = ("default", "cot", "direct", "direct_nothink", "direct_think", "recall", "stepback")
STYLE_MAX_TOKENS = {"cot": 1024, "recall": 1024, "stepback": 1024, "direct": 96, "direct_nothink": 96, "direct_think": 2048}   # direct_think (Qwen3 thinking ON): thinking + answer share a 2048-token cap; cot: reasoning must not be truncated; direct: room for long list/dict answers, too short to reason
_BRIEF = "You may show brief work. "
_FORMAT_LEAD = "End your response with a final line in this EXACT format:"
_STYLE_EDITS = {
    "cot": {_BRIEF: "Think step by step: work through the computation carefully and show your reasoning, "
                    "then give the final answer. "},
    "direct": {_BRIEF: "Do NOT explain and do NOT show any work. ",
               _FORMAT_LEAD: "Your entire response must be exactly ONE line in this format:"},
}
~~~~

**Task templates (code).**

Source: `exp1.py` lines 242-242 (verbatim)

~~~~python
ANSWER_FORMAT = "End your response with a final line in this EXACT format:\nANSWER: <integer>"
~~~~

Source: `exp1.py` lines 298-305 (verbatim)

~~~~python
CODE_SYSTEM = "You are a precise Python interpreter. Follow the instruction exactly."
CODE_USER = """Current variable values (Python ints):
{vals}

Execute exactly this one Python statement:
{line}

What is the new value of `{target}`? Use exact Python semantics (// is floor division, % takes the sign of the divisor). You may show brief work. """ + ANSWER_FORMAT
~~~~

Source: `exp1.py` lines 353-364 (verbatim)

~~~~python
PY_SYSTEM = "You are a precise Python interpreter. Follow the instruction exactly."
PY_ANSWER_FORMAT = ("End your response with a final line in this EXACT format:\nANSWER: <python literal>\n"
                    "Write the value exactly as Python's repr would print it (strings in quotes, lists in square "
                    "brackets, dicts in braces).")
PY_USER = """Current variable values (Python objects, shown with repr):
{vals}

Execute exactly this one Python statement:
{line}

What is the new value of `{target}`? Use exact Python semantics. You may show brief work. """ + PY_ANSWER_FORMAT

~~~~

Source: `exp1.py` lines 754-761 (verbatim)

~~~~python
_TRIVIA_MARK = "Answer directly from your own knowledge. "
_GSM_MARK = "Give the final answer directly, without showing your work. "
TRIVIA_SYSTEM = "You are a knowledgeable assistant answering trivia questions."
TRIVIA_USER = ("Question: {q}\n\n" + _TRIVIA_MARK + _FORMAT_LEAD +
               "\nANSWER: <short answer>\nGive just the name, term, date or number, not a full sentence.")
GSM_SYSTEM = "You are a careful assistant solving grade-school math word problems."
GSM_USER = ("Problem: {q}\n\n" + _GSM_MARK + _FORMAT_LEAD +
            "\nANSWER: <number>\nWrite just the number (no units, no thousands separators).")
~~~~

Source: `exp1.py` lines 826-828 (verbatim)

~~~~python
CRUX_SYSTEM = "You are a precise Python interpreter. Follow the instruction exactly."
CRUX_USER = ("Here is a Python function and an input.\n\n```python\n{code}\n```\n\nThe function is called as:\nf({inp})\n\n"
             "What does it return? Use exact Python semantics. " + _BRIEF + PY_ANSWER_FORMAT)
~~~~

Source: `exp1.py` lines 1239-1241 (verbatim)

~~~~python
LCB_SYSTEM = CRUX_SYSTEM
LCB_USER = ("Here is a Python function and a call of it.\n\n```python\n{code}\n```\n\nThe function is called as:\n{call}\n\nWhat does it return? Use exact Python semantics. "
            + _BRIEF + PY_ANSWER_FORMAT)
~~~~

PopQA and 2Wiki (mixed) use the trivia template: `build_mixed` uses `TRIVIA_SYSTEM` and `TRIVIA_USER.format(q=...)`; PopQA stored prompts are identical in form (below). CRUXEval and LiveCodeBench use `_BRIEF` for the default prompt (`_BRIEF = "You may show brief work. "`, line 576).

**Style rewrites for knowledge tasks (code):**

Source: `exp1.py` lines 762-764 (verbatim)

~~~~python
_KNOW_MARK = {"trivia": _TRIVIA_MARK, "gsm8k": _GSM_MARK}
_KNOW_COT = {"trivia": "Think step by step: recall what you know about the question and reason it through, then give the final answer. ",
             "gsm8k": "Think step by step: work through the problem carefully and show your reasoning, then give the final answer. "}
~~~~

Source: `exp1.py` lines 1389-1423 (verbatim)

~~~~python
# Structured "thinking" prompts for the KNOWLEDGE tasks only (prompt test): they replace the same instruction sentence as cot; system prompt, question and ANSWER format are unchanged.
_KNOW_STYLE_TEXT = {
    "recall": "Before answering, write down the key facts you remember about the people, places, dates or things in the question, in 2-5 short lines. "
              "Then use those facts to reason to the answer. ",
    "stepback": "First ask yourself a more general background question about this topic and answer it. "
                "Then use that background to answer the original question. ",      # Step-Back prompting (Zheng et al., 2023)
}


def apply_prompt_style(task, step, style):
    """Return the step with a prompt variant. 'default' returns the step unchanged. Only the instruction sentences
    change; the task, the variable values and the ANSWER format are identical, so steps are paired across styles."""
    if style == "default":
        return step
    thinking = {"direct_think": True, "direct_nothink": False}.get(style)    # Qwen3: same one-line `direct` user prompt, template switch on/off
    base = "direct" if thinking is not None else style
    if base in _KNOW_STYLE_TEXT:
        if task not in ("trivia", "popqa"):
            raise ValueError(f"prompt_style {style!r} is defined for the knowledge tasks (trivia, popqa) only")
        assert _TRIVIA_MARK in step["user"], f"prompt template changed: {_TRIVIA_MARK!r} not found"
        return {**step, "user": step["user"].replace(_TRIVIA_MARK, _KNOW_STYLE_TEXT[base]), "prompt_style": style}
    if base not in _STYLE_EDITS:
        raise ValueError(f"unknown prompt_style {style!r}")
    if task == "hanoi":
        raise ValueError("prompt styles are defined for the ANSWER:-format tasks, not hanoi")
    u = step["user"]
    edits = _STYLE_EDITS[base]
    if task in _KNOW_MARK:   # trivia / gsm8k / popqa: the default prompt asks for the answer directly; same item text, other instruction sentence
        edits = {_KNOW_MARK[task]: _KNOW_COT[task] if base == "cot" else "Do NOT explain and do NOT show any work. "}
        if base == "direct":
            edits[_FORMAT_LEAD] = "Your entire response must be exactly ONE line in this format:"
    for old, new in edits.items():
        assert old in u, f"prompt template changed: {old!r} not found"
        u = u.replace(old, new)
    return {**step, "user": u, "prompt_style": style, **({} if thinking is None else {"thinking": thinking})}
~~~~

**Stored prompts, exactly as sent** (first row of the named stored run; the item text differs by item, all else is the template). Terse `default` = "brief work / answer directly" prompt, terse `direct` = "Do NOT explain" one-line prompt, `cot` = think step by step. Where a model has no run in a style the same template from another model's run is shown and named.

**code / default** — `run-pilot-results/unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__code`, item `code_p35_l3`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Current variable values (Python ints):
a = -23
b = 15
c = -9
d = -15
e = -6

Execute exactly this one Python statement:
c = c * 8

What is the new value of `c`? Use exact Python semantics (// is floor division, % takes the sign of the divisor). You may show brief work. End your response with a final line in this EXACT format:
ANSWER: <integer>
~~~~

**code / direct** — `run-pilot-results/unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__code__direct`, item `code_p61_l2`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Current variable values (Python ints):
a = -46
b = 37
c = -9
d = 21
e = -16

Execute exactly this one Python statement:
b = c % 3 + e

What is the new value of `b`? Use exact Python semantics (// is floor division, % takes the sign of the divisor). Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <integer>
~~~~

**code / cot** — `run-pilot-results/unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__code__cot`, item `code_p35_l3`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Current variable values (Python ints):
a = -23
b = 15
c = -9
d = -15
e = -6

Execute exactly this one Python statement:
c = c * 8

What is the new value of `c`? Use exact Python semantics (// is floor division, % takes the sign of the divisor). Think step by step: work through the computation carefully and show your reasoning, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <integer>
~~~~

**strings / direct** — `run-pilot-results/unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__strings__direct`, item `strings_p101_l5`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Current variable values (Python objects, shown with repr):
s = 'a-fe'
t = 'y-fe'
u = ''
n = 7
w = ['nlca', 'nlb', 'cnn']

Execute exactly this one Python statement:
t = t + s[0:1]

What is the new value of `t`? Use exact Python semantics. Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**strings / cot** — `run-pilot-results/unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__strings__cot`, item `strings_p27_l3`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Current variable values (Python objects, shown with repr):
s = 'del,db,mc,fmc'
t = 'delzdbzmczfmc'
u = 'ccbf aa'
n = 3
w = ['na', 'mc', 'ebef']

Execute exactly this one Python statement:
n = s.count('d')

What is the new value of `n`? Use exact Python semantics. Think step by step: work through the computation carefully and show your reasoning, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**lists / direct** — `run-pilot-results/unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__lists__direct`, item `lists_p94_l4`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Current variable values (Python objects, shown with repr):
xs = [2, 6, -9, 11, 12, 15]
ys = [12, 6, 2, 15, 11, -7, -9]
d = {'c': 4, 'a': -8, 'e': -1, 'b': 17}
v = -7

Execute exactly this one Python statement:
ys = xs[-2:-4:3]

What is the new value of `ys`? Use exact Python semantics. Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**lists / cot** — `run-pilot-results/unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__lists__cot`, item `lists_p1_l4`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Current variable values (Python objects, shown with repr):
xs = [18, 11, -3, 19, 12, 9, -4]
ys = [9, -1, 5, 6, 12, 11]
d = {'c': 6, 'a': 9, 'b': 11, 'd': 1}
v = 4

Execute exactly this one Python statement:
ys = sorted(xs, key=lambda e: abs(e - -3))

What is the new value of `ys`? Use exact Python semantics. Think step by step: work through the computation carefully and show your reasoning, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**gsm8k / default** — `run-pilot-results/unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__gsm8k`, item `gsm8k_test788`

System:
~~~~
You are a careful assistant solving grade-school math word problems.
~~~~
User:
~~~~
Problem: John is raising money for a school trip. He has applied for help from the school, which has decided to cover half the cost of the trip. How much money is John missing if he has $50 and the trip costs $300?

Give the final answer directly, without showing your work. End your response with a final line in this EXACT format:
ANSWER: <number>
Write just the number (no units, no thousands separators).
~~~~

**gsm8k / direct** — `run-pilot-results/unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__gsm8k__direct`, item `gsm8k_test788`

System:
~~~~
You are a careful assistant solving grade-school math word problems.
~~~~
User:
~~~~
Problem: John is raising money for a school trip. He has applied for help from the school, which has decided to cover half the cost of the trip. How much money is John missing if he has $50 and the trip costs $300?

Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <number>
Write just the number (no units, no thousands separators).
~~~~

**gsm8k / cot** — `run-pilot-results/unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__gsm8k__cot`, item `gsm8k_test788`

System:
~~~~
You are a careful assistant solving grade-school math word problems.
~~~~
User:
~~~~
Problem: John is raising money for a school trip. He has applied for help from the school, which has decided to cover half the cost of the trip. How much money is John missing if he has $50 and the trip costs $300?

Think step by step: work through the problem carefully and show your reasoning, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <number>
Write just the number (no units, no thousands separators).
~~~~

**cruxeval / default** — `run-pilot-results/unzipped_S2/runs_S2/p2c/Qwen2.5-7B-Instruct__cruxeval`, item `cruxeval_sample_394`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Here is a Python function and an input.

```python
def f(text):
    k = text.splitlines()
    i = 0
    for j in k:
        if len(j) == 0:
            return i
        i+=1
    return -1
```

The function is called as:
f("2 m2 \n\nbike")

What does it return? Use exact Python semantics. You may show brief work. End your response with a final line in this EXACT format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**cruxeval / direct** — `run-pilot-results/unzipped_S2/runs_S2/p2c/Llama-3.1-8B-Instruct__cruxeval__direct`, item `cruxeval_sample_394`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Here is a Python function and an input.

```python
def f(text):
    k = text.splitlines()
    i = 0
    for j in k:
        if len(j) == 0:
            return i
        i+=1
    return -1
```

The function is called as:
f("2 m2 \n\nbike")

What does it return? Use exact Python semantics. Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**cruxeval / cot** — `run-pilot-results/unzipped_S2/runs_S2/p2c/Qwen2.5-7B-Instruct__cruxeval__cot`, item `cruxeval_sample_394`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Here is a Python function and an input.

```python
def f(text):
    k = text.splitlines()
    i = 0
    for j in k:
        if len(j) == 0:
            return i
        i+=1
    return -1
```

The function is called as:
f("2 m2 \n\nbike")

What does it return? Use exact Python semantics. Think step by step: work through the computation carefully and show your reasoning, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**trivia / default** — `run-pilot-results/unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia`, item `trivia_sfq_13585`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Which former cabinet minister was debarred from Parliament because of irregularities in his 2010 election campaign for his Oldham East and Saddleworth constituency?

Answer directly from your own knowledge. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**trivia / direct** — `run-pilot-results/unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__trivia__direct`, item `trivia_sfq_13585`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Which former cabinet minister was debarred from Parliament because of irregularities in his 2010 election campaign for his Oldham East and Saddleworth constituency?

Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**trivia / cot** — `run-pilot-results/unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia__cot`, item `trivia_sfq_13585`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Which former cabinet minister was debarred from Parliament because of irregularities in his 2010 election campaign for his Oldham East and Saddleworth constituency?

Think step by step: recall what you know about the question and reason it through, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**trivia / recall** — `run-pilot-results/unzipped_PROMPT/runs_PROMPT/Qwen2.5-7B-Instruct__trivia__recall`, item `trivia_sfq_13585`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Which former cabinet minister was debarred from Parliament because of irregularities in his 2010 election campaign for his Oldham East and Saddleworth constituency?

Before answering, write down the key facts you remember about the people, places, dates or things in the question, in 2-5 short lines. Then use those facts to reason to the answer. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**trivia / stepback** — `run-pilot-results/unzipped_PROMPT/runs_PROMPT/Qwen2.5-7B-Instruct__trivia__stepback`, item `trivia_sfq_13585`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Which former cabinet minister was debarred from Parliament because of irregularities in his 2010 election campaign for his Oldham East and Saddleworth constituency?

First ask yourself a more general background question about this topic and answer it. Then use that background to answer the original question. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**popqa / default** — `run-pilot-results/unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa`, item `popqa_2695696`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Who was the screenwriter for American Dreamer?

Answer directly from your own knowledge. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**popqa / cot** — `run-pilot-results/unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa__cot`, item `popqa_2695696`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Who was the screenwriter for American Dreamer?

Think step by step: recall what you know about the question and reason it through, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**popqa / direct** — `run-pilot-results/unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__direct`, item `popqa_2695696`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Who was the screenwriter for American Dreamer?

Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**2wiki / direct** — `run-pilot-results/unzipped_MIXED/runs_MIXED/Qwen2.5-7B-Instruct__mixed__direct`, item `mixed_5492d11c0bb011ebab90acde48001122`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Who is Patricius (Caesar)'s paternal grandfather?

Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**2wiki / cot** — `run-pilot-results/unzipped_MIXED/runs_MIXED/Qwen2.5-7B-Instruct__mixed__cot`, item `mixed_7440c3180bdb11eba7f7acde48001122`

System:
~~~~
You are a knowledgeable assistant answering trivia questions.
~~~~
User:
~~~~
Question: Where was the director of film All My Lenins born?

Think step by step: recall what you know about the question and reason it through, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <short answer>
Give just the name, term, date or number, not a full sentence.
~~~~

**lcb / direct** — `runs_combined/lcb_full/runs_LCB/Qwen2.5-7B-Instruct__lcbexec__direct`, item `lcbexec_sample_432`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Here is a Python function and a call of it.

```python
def maxSubarrays(nums: List[int]) -> int:
    m = reduce(int.__and__, nums)
    
    res = 0
    running = -1
    for num in nums:
        running &= num
        if running == 0:
            running = -1
            res += 1
    return res + (1 if running == m else 0)
```

The function is called as:
maxSubarrays(nums = [1, 0, 2, 0, 1, 2])

What does it return? Use exact Python semantics. Do NOT explain and do NOT show any work. Your entire response must be exactly ONE line in this format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**lcb / cot** — `runs_combined/lcb_full/runs_LCB/Qwen2.5-7B-Instruct__lcbexec__cot`, item `lcbexec_sample_432`

System:
~~~~
You are a precise Python interpreter. Follow the instruction exactly.
~~~~
User:
~~~~
Here is a Python function and a call of it.

```python
def maxSubarrays(nums: List[int]) -> int:
    m = reduce(int.__and__, nums)
    
    res = 0
    running = -1
    for num in nums:
        running &= num
        if running == 0:
            running = -1
            res += 1
    return res + (1 if running == m else 0)
```

The function is called as:
maxSubarrays(nums = [1, 0, 2, 0, 1, 2])

What does it return? Use exact Python semantics. Think step by step: work through the computation carefully and show your reasoning, then give the final answer. End your response with a final line in this EXACT format:
ANSWER: <python literal>
Write the value exactly as Python's repr would print it (strings in quotes, lists in square brackets, dicts in braces).
~~~~

**Qwen3 thinking ON/OFF.** Same user text for both; only the chat-template switch differs.

Stored `direct_nothink` and `direct_think` user prompts are identical (item `trivia_sfq_13585`, `run-pilot-results/unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_nothink` and `..__direct_think`); the stored user text is compared with the Qwen2.5 TriviaQA `direct` prompt of the same item below:

Checked by script: nothink user text == think user text: True; nothink user text == Qwen2.5 trivia `direct` user text (same item): True

Code that sets the switch (Kaggle Qwen3 copy `kaggle_upload/blindspot-qwen3/exp1.py`, lines 1403-1404 and 1433; repo-root `exp1.py` has the same lines for `direct_think` / `direct_nothink`, without `cot_nothink`):

Source: `kaggle_upload/blindspot-qwen3/exp1.py` lines 1403-1405 (verbatim)

~~~~python
    thinking = {"direct_think": True, "direct_nothink": False, "cot_nothink": False}.get(style)    # Qwen3: same one-line `direct` user prompt (or, cot_nothink, the cot prompt), template switch on/off
    base = {"cot_nothink": "cot"}.get(style, "direct" if thinking is not None else style)
    if base in _KNOW_STYLE_TEXT:
~~~~

Source: `kaggle_upload/blindspot-qwen3/exp1.py` lines 1433-1433 (verbatim)

~~~~python
    extra = {} if thinking is None else {"enable_thinking": bool(thinking)}    # Qwen3's official switch; never sent to other models
~~~~

Qwen3 arms: thinking OFF (`direct_nothink`, max_tokens 96) = `enable_thinking=False` with the one-line `direct` prompt; thinking ON (`direct_think`, max_tokens 2048, thinking + answer share the cap) = `enable_thinking=True` with the same prompt; `cot_nothink` (amendment 8 CoT arm, max_tokens 2048) = `enable_thinking=False` with the `cot` prompt. No special tokens are written by hand; `chat_prompt(tok, system, user, thinking)` passes `enable_thinking` to `tokenizer.apply_chat_template` only for Qwen3 styles (never for other models). Whether `<think>` appears is decided by Qwen3's chat template, which is not stored in the repo.

Judge: see D1 (separate model and prompt, not a task prompt).

### E7. Prompt test results

Design / rule: `runs_combined/phase2/prompt_test.md`; results: `runs_combined/phase2/prompt_results.md` (+ `prompt_results.json`), analysis `prompt_analysis.py` `decision()`. K = 16, T = 0.7. `recall` and `stepback` are defined in `exp1.py` `_KNOW_STYLE_TEXT` (E6); `cot` here is the plain cot prompt re-run in the same session.

**Decision rule (verbatim, `prompt_test.md`):**

Source: `runs_combined/phase2/prompt_test.md` lines 3-9 (verbatim)

~~~~markdown
## Decision rule (written 2026-11-28, BEFORE the run; not to be changed after seeing the results)

Main grader v2+judge; v2 is reported alongside. A *cell* = model x task x terse prompt that defined the selection (Qwen trivia default, Qwen trivia direct, Llama trivia, Qwen PopQA, Llama PopQA).

* If **neither** new prompt (recall, stepback) reaches **repaired >= +40 pp** in any cell, **and** no paired gain over the same-session cot re-run has a **95% CI lower bound > +15 pp**, the claim stands: **"better prompts do not close the gap"**.
* If **one does** (in any cell, under v2+judge), we report it honestly and change the claim to: **"plain CoT does not repair knowledge errors; structured recall prompts partly do"**, naming the cells and prompts that met the rule.
* Applied mechanically by `prompt_analysis.py` (`decision()`), tested in `test_prompt.py`. Under v2 only (not v2+judge), a hit is reported but does not change the claim.
~~~~

**Decision line (verbatim, `prompt_results.md` lines 3-5):**

> **Decision (pre-registered rule, prompt_test.md): CLAIM STANDS: 'better prompts do not close the gap'**
>
> Cells meeting the rule: none

**Every cell** (`prompt_results.md` table, copied verbatim, lines 7-38): "n sel" = selected items; "repaired [CI]" = repair in pp with 95% CI; "vs cot (pp) [CI]" = paired gain over the same-session cot re-run with 95% CI; last column = accuracy on the 200 random control items, terse -> new prompt. `broken` and the finished-only repair and low-valid share are also in the file.

| model | task | terse (selection) | grader | n sel | prompt | broken [CI] | repaired [CI] | repaired, finished only [CI] | low-valid | vs cot (pp) [CI] | accuracy on 200 controls (terse -> prompt) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | trivia | default | v2 | 150 | cot | -51 [-60, -42] | +17 [+11, +23] | +17 [+11, +23] | 0% | - | 44.5% -> 53.5% |
| Qwen2.5-7B-Instruct | trivia | default | v2 | 150 | recall | -63 [-71, -54] | +25 [+18, +33] | +25 [+19, +33] | 0% | +8 [+1, +14] | 44.5% -> 57.5% |
| Qwen2.5-7B-Instruct | trivia | default | v2 | 150 | stepback | -63 [-71, -55] | +9 [+5, +15] | +9 [+5, +14] | 0% | -8 [-15, -1] | 44.5% -> 55.5% |
| Qwen2.5-7B-Instruct | trivia | default | v2+judge | 108 | cot | -63 [-72, -53] | +23 [+16, +31] | +23 [+15, +31] | 0% | - | 49.5% -> 64.0% |
| Qwen2.5-7B-Instruct | trivia | default | v2+judge | 108 | recall | -69 [-79, -60] | +31 [+23, +40] | +31 [+23, +41] | 0% | +8 [-1, +18] | 49.5% -> 68.0% |
| Qwen2.5-7B-Instruct | trivia | default | v2+judge | 108 | stepback | -73 [-81, -64] | +12 [+6, +19] | +12 [+6, +19] | 0% | -11 [-19, -4] | 49.5% -> 65.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2 | 233 | cot | -59 [-66, -52] | +18 [+14, +24] | +19 [+13, +24] | 1% | - | 50.5% -> 53.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2 | 233 | recall | -61 [-67, -54] | +20 [+15, +25] | +20 [+15, +25] | 0% | +1 [-3, +6] | 50.5% -> 57.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2 | 233 | stepback | -65 [-71, -58] | +10 [+6, +14] | +10 [+6, +14] | 0% | -9 [-14, -3] | 50.5% -> 55.5% |
| Qwen2.5-7B-Instruct | trivia | direct | v2+judge | 159 | cot | -65 [-72, -58] | +26 [+19, +33] | +27 [+20, +34] | 1% | - | 58.5% -> 64.0% |
| Qwen2.5-7B-Instruct | trivia | direct | v2+judge | 159 | recall | -65 [-73, -58] | +28 [+21, +35] | +28 [+21, +36] | 0% | +2 [-4, +9] | 58.5% -> 68.0% |
| Qwen2.5-7B-Instruct | trivia | direct | v2+judge | 159 | stepback | -70 [-77, -62] | +14 [+9, +19] | +14 [+9, +19] | 0% | -13 [-20, -6] | 58.5% -> 65.5% |
| Llama-3.1-8B-Instruct | trivia | direct | v2 | 118 | cot | -62 [-70, -53] | +19 [+13, +25] | +24 [+15, +32] | 21% | - | 61.0% -> 68.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2 | 118 | recall | -53 [-62, -44] | +18 [+12, +25] | +20 [+12, +27] | 9% | -1 [-8, +6] | 61.0% -> 73.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2 | 118 | stepback | -63 [-71, -54] | +14 [+8, +20] | +18 [+10, +27] | 24% | -5 [-11, +0] | 61.0% -> 64.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2+judge | 59 | cot | -68 [-80, -56] | +31 [+19, +42] | +44 [+29, +59] | 31% | - | 74.5% -> 78.0% |
| Llama-3.1-8B-Instruct | trivia | direct | v2+judge | 59 | recall | -61 [-73, -49] | +20 [+10, +31] | +24 [+12, +36] | 15% | -10 [-20, +0] | 74.5% -> 84.5% |
| Llama-3.1-8B-Instruct | trivia | direct | v2+judge | 59 | stepback | -71 [-81, -59] | +20 [+10, +31] | +28 [+14, +42] | 27% | -10 [-24, +2] | 74.5% -> 73.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2 | 125 | cot | -55 [-65, -46] | +6 [+2, +11] | +6 [+2, +10] | 0% | - | 10.5% -> 19.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2 | 125 | recall | -67 [-75, -58] | +10 [+5, +15] | +10 [+5, +15] | 0% | +3 [-2, +9] | 10.5% -> 19.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2 | 125 | stepback | -70 [-78, -62] | +7 [+3, +12] | +7 [+3, +12] | 0% | +1 [-5, +6] | 10.5% -> 15.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2+judge | 98 | cot | -55 [-65, -45] | +9 [+4, +15] | +9 [+4, +15] | 0% | - | 17.0% -> 27.5% |
| Qwen2.5-7B-Instruct | popqa | default | v2+judge | 98 | recall | -68 [-78, -59] | +11 [+5, +17] | +11 [+5, +17] | 0% | +2 [-5, +9] | 17.0% -> 29.0% |
| Qwen2.5-7B-Instruct | popqa | default | v2+judge | 98 | stepback | -71 [-81, -63] | +10 [+5, +16] | +10 [+4, +16] | 0% | +1 [-5, +8] | 17.0% -> 26.5% |
| Llama-3.1-8B-Instruct | popqa | direct | v2 | 151 | cot | -46 [-56, -37] | +6 [+3, +10] | +7 [+3, +12] | 17% | - | 30.5% -> 32.5% |
| Llama-3.1-8B-Instruct | popqa | direct | v2 | 151 | recall | -42 [-50, -33] | +7 [+3, +12] | +9 [+4, +14] | 21% | +1 [-2, +5] | 30.5% -> 35.0% |
| Llama-3.1-8B-Instruct | popqa | direct | v2 | 151 | stepback | -52 [-60, -42] | +3 [+1, +6] | +5 [+1, +10] | 33% | -3 [-6, +0] | 30.5% -> 31.0% |
| Llama-3.1-8B-Instruct | popqa | direct | v2+judge | 118 | cot | -49 [-59, -38] | +6 [+3, +10] | +8 [+3, +13] | 21% | - | 37.5% -> 39.0% |
| Llama-3.1-8B-Instruct | popqa | direct | v2+judge | 118 | recall | -43 [-53, -33] | +7 [+3, +12] | +9 [+3, +16] | 25% | +1 [-3, +4] | 37.5% -> 41.5% |
| Llama-3.1-8B-Instruct | popqa | direct | v2+judge | 118 | stepback | -55 [-64, -45] | +3 [+1, +7] | +5 [+1, +11] | 37% | -3 [-6, +0] | 37.5% -> 35.5% |

Reading the rule against the table (my reading, arithmetic only): the rule needs repaired >= +40 pp in a cell, or a paired gain over cot with CI lower bound > +15 pp. Among the new prompts (recall, stepback) the largest repaired value is +31 [+23, +40] (Qwen2.5 trivia default, v2+judge, recall; its CI upper end is 40), and the largest paired gains over cot are +8 [+1, +14] (v2) and +8 [-1, +18] (v2+judge); no gain has a CI lower bound above +15; the file's own line is "Cells meeting the rule: none".

