# DECISION RULES, AMENDMENT 8 (DRAFT, NOT FROZEN): Qwen3-8B, native thinking vs CoT prompting

Status: **DRAFT.** Nothing here is frozen. The primary hypothesis, the decision rules, the gates and the pilot thresholds are left as TODO and will be decided with the advisor before freezing
(freeze = `.sha256.txt`, as for amendments 1-7). No Qwen3 repair, reachability, conversion, bin or lock-in number has been computed for this amendment.

## 1. What is already known (stored runs; quoted exactly from `runs_combined/phase2/master_table.md`)

Qwen3-8B, thinking OFF (`direct_nothink`, selection) vs thinking ON (`direct_think`), same prompt, same items. Columns: n sel, consensus broken [95% CI], repaired [95% CI].

| model | task | grader | n sel | consensus broken [CI] | repaired [CI] |
|---|---|---|---|---|---|
| Qwen3-8B | code (direct_nothink) | strict | 230 | -89pp [-93, -85] | +90pp [+87, +94] |
| Qwen3-8B | gsm8k (direct_nothink) | strict | 419 | -87pp [-90, -84] | +94pp [+91, +96] |
| Qwen3-8B | trivia (direct_nothink) | v2+judge (main) | 213 | -70pp [-77, -63] | +36pp [+30, +43] |
| Qwen3-8B | trivia (direct_nothink) | v2 (sensitivity) | 342 | -63pp [-68, -58] | +27pp [+22, +32] |

(Source rows: master_table.md lines 6, 12, 27, 28.)

**NOT computed for Qwen3-8B** (and therefore unknown): anything involving the CoT-prompting arm (`cot_nothink`); conversion, reachability, bins and lock-in (amendment 7 measures) for any Qwen3 arm;
any Qwen3 result for PopQA or CRUXEval. The stored runs have no Qwen3 run with the CoT prompt and thinking off, and none for PopQA / CRUXEval.

## 2. Design (fixed by the request; not a hypothesis)

Three arms, same item ids, on Qwen3-8B (`Qwen/Qwen3-8B`):

| arm | prompt | `enable_thinking` | exp1 style | max new tokens |
|---|---|---|---|---|
| terse (selection + fresh control) | one-line terse prompt | off | `direct_nothink` | 96 |
| native thinking | same one-line terse prompt | on | `direct_think` | 2048 |
| CoT prompting | the CoT prompt used for Qwen2.5 / Llama | off | `cot_nothink` (NEW, see section 5) | 2048 |

- Tasks: code, gsm8k, trivia (stored terse and think runs reused) plus popqa and cruxeval (new runs: terse, think, CoT). Strings and lists are skipped.
- All arms: K = 16, temperature 0.7, top-p 0.95, seed 0 (engine seed mode), the same item ids.
- Graders as in the main paper: strict for the computing tasks (code, gsm8k, cruxeval), v2 + judge for trivia and popqa (v2 only as the sensitivity row, as before).
- Selection and repair rules as in the main paper: selected = terse samples 1-8 all valid, identical and wrong; repaired = majority-correct share on samples 9-16 of the arm minus the same on terse samples 9-16 (control); consensus broken = drop in the still-unanimous-wrong share.
- Staging, as for the Qwen2.5 cot runs: terse on all items; the native-think and CoT arms are run on the selected items plus 200 random control items per task (seeded, `stage_ids`). For code, gsm8k and trivia the stored think runs
  (all items) are used only for the selected items and for the same 200 controls; no think rerun is needed for them. Think runs for popqa and cruxeval are new. The CoT arm is new for all five tasks.

## 3. Placeholders (to be decided with the advisor; deliberately not filled in)

- **Primary hypothesis:** TODO
- **Decision rules (labels, direction of each comparison, what counts as "thinking = CoT prompting" / "thinking beyond CoT prompting"):** TODO
- **Estimands, pooling and CIs (e.g. per task vs pooled; amendment 7 style bootstrap?):** TODO
- **Gates (validity, truncation, reasoning check of the CoT and think arms, minimum selected items per cell):** TODO
- **Pilot thresholds (what valid rate / truncation / reasoning-share from the pilot allows the full run):** TODO
- **Handling of truncated think replies (unclosed think block = invalid in exp1) and of the CoT arm's possible thinking-like verbosity:** TODO

## 4. Pilot (validity only; `exp1_QWEN3_PILOT.ipynb`, dataset `kaggle_upload/blindspot-qwen3/`)

40 PopQA and 40 CRUXEval items with the three arms, plus 40 TriviaQA items already in the stored Qwen3 runs with the CoT arm only; K = 16; T4 x2.
Item ids: the first 40 ids (stored row order) of the stored full runs, taken without looking at correctness. The pilot reports ONLY valid rate, truncation rate, median tokens, share of replies with at least 40 tokens
before the answer, share of answer-only replies; it prints and keeps no accuracy, selection, repair or label (the category-count line of `exp1.py` is filtered; `samples.jsonl` is deleted after the validity numbers are written).
Pilot results are not reused in the full run. Thresholds: TODO (section 3).

## 5. Implementation note

`cot_nothink` is a new exp1 prompt style: the ordinary `cot` prompt with the Qwen3 template switch `enable_thinking=False` and a **2048-token** cap. (The existing `cot` style on Qwen3 would leave the template default, thinking on.)

**Token cap (decided):** the Qwen3 CoT arm uses 2048 new tokens, the same as the native-think arm, whereas the Qwen2.5 / Llama `cot` runs used 1024. Reason: the arms should differ only in the prompt and the thinking switch, so a cap
cannot truncate one arm more than the other (stored Qwen3 think replies reach the 2048 cap in 0.8-2.5% of samples). The cap is therefore NOT identical to the Qwen2.5 / Llama CoT runs; truncation of the Qwen3 CoT arm is reported in the pilot.

**Which exp1.py (decided):** the full run uses the derived `kaggle_upload/blindspot-qwen3/exp1.py` (recorded by sha256 in its MANIFEST). It is NOT merged into the repository's `exp1.py`, which stays unmodified, so the hashes pinned by the earlier tests
and notebooks remain valid. `qwen3_exp1_patch.py` derives the dataset file from the repository's `exp1.py` by exactly three edits; `test_qwen3_pilot.py` checks that all old styles and tasks give identical steps.

**Comparison with the code that produced the stored Qwen3 runs** (exp1.py sha256 `e7be16abb16f...`, found at `run-pilot-results/unzipped_S1/exp1.py` and `unzipped_S2/exp1.py`, the hash stored in the S1/S2 `sample_config.json`):
the derived file is not identical to that version (the repository file has grown by later additions), but for `direct_nothink` / `direct_think` every relevant piece is the same: prompt text (`_STYLE_EDITS`, `_KNOW_MARK`, `_KNOW_COT`, prompt markers, the item builders for
code / trivia / gsm8k / popqa / cruxeval, `_pick`), `apply_prompt_style` for these two styles, the chat-template call (same `enable_thinking` True / False, same `date_string`; the new system-role fallback only triggers if a template rejects a system message, which Qwen3 does not),
the sampler (`_sample_vllm`, `_sample_hf`: top-p 0.95 hard-coded, canary), the argparse defaults (K 16, T 0.7, min_valid 12, seed 0, seed mode engine), the token caps (96 / 2048), and the answer parser (`parse_answer` keeps only the text after the last `</think>`; an unclosed think block is invalid; truncated samples get key None).
Re-building the item lists with the derived file reproduces the stored rows exactly (id, system, user, truth, prompt style, thinking switch) for all items of the stored runs: code 800, gsm8k 1319, trivia 2000, for both styles.
Differences found, none affecting how the samples are produced or parsed: (a) `--ids_file` filtering and two extra fields in `sample_config.json` (`system_in_user`, pool hashes); (b) `parse_answer` has two extra branches for the tasks mixed / lcbexec; (c) `trivia_parse` has one extra accepted-answer condition
(`n[:120] in meta["judge_ok"]`), which only matters when the item metadata carries judge decisions (the stored runs' items had none at sampling time; it matters for grading trivia/popqa with the judge, which the amendment must settle); (d) more tasks and prompt styles (recall, stepback) in the tables.

## 6. GPU time (estimate from stored Qwen3 token lengths and seconds per item; `runs_combined/mechanism/qwen3_gpu_estimate.py`)

Stored Qwen3 think: 241 / 325 / 411 tokens per sample (code / trivia / gsm8k), 1.3-2.0 ms per generated token per item-sample on T4 x2 (upper figure used); no-think about 7 tokens, 0.36-0.63 s per item.
Assumptions (no stored Qwen3 data): CoT-arm tokens = stored Qwen2.5 cot tokens x 1.5; PopQA think = TriviaQA think (325); CRUXEval think = 600; selected items PopQA 120 and CRUXEval 60 (Qwen2.5 / Llama order of magnitude).

- **Pilot: about 1.2 h** (0.59 h sampling + 7 runs x 5 min start-up, 5 min is a conservative figure; measured start-up was about 100 s).
- **Full run: about 7.9 h** (7.1 h sampling + 9 runs x 5 min): terse PopQA / CRUXEval 0.4 h; think PopQA 0.9 h, CRUXEval 1.4 h; CoT arm: code 1.1 h, gsm8k 1.5 h, trivia 0.3 h, popqa 0.25 h, cruxeval 1.2 h. Uses the main-grader trivia selection (213); the v2 selection (342) would add about 0.2 h. Split over two Kaggle sessions.
