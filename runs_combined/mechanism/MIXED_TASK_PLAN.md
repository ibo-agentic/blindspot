# Plan: a "mixed" task (recall facts AND combine them), not run

Written 2026-12-02, **revised the same day with the owner's decisions** (sections 0, 2.4-2.7 and 4; section 7 lists what was implemented). **Nothing was run on a GPU, nothing was committed, no frozen file was changed.**
* **What was done:** dataset metadata (HF API, GitHub LICENSE / README), the dev files of three candidate datasets (about 160 MB, saved in the session scratchpad, not in the repo), and the stored timings and results of this repo. All numbers below were computed from those.
* **Written for:** the project owner, who will review and then freeze (or edit) `DECISION_RULES_AMENDMENT_5.md`.
* **Companion draft:** `DECISION_RULES_AMENDMENT_5.md` (draft, **not frozen**, no `.sha256.txt` written). The amendment is the authority; where this plan differs, the amendment wins.

## 0. Summary and recommendation

* **Dataset:** 2WikiMultihopQA, dev split (12,576 questions), **open-answer types only**: *compositional* (5,236) + *inference* (1,549) = **6,785 usable items**. Sample 2,000 with seed 0.
* **Why not the comparison types as the main set:** all 5,791 comparison / bridge-comparison questions are two-option choices ("Which film came out first, A or B?") or yes/no. With two options "unanimous" is trivial and a cot answer is right by luck about half the time, which would inflate "repaired". They are dropped entirely (decision 1).
* **Yes/no share:** 10.3% of the whole dev set (1,295 of 12,576), **0% in the recommended open-answer pool**.
* **Grader:** the existing v2 alias grader plus the Llama-3.1-8B judge fit entity answers. **Dates (12.8% of compositional answers) need a small new date normalizer**, because the dataset has no aliases for dates.
* **Known / unknown split:** 2Wiki stores the two single-hop facts of every item (`evidences`), so each item can be tagged by whether the model knows hop 1 and hop 2 alone. Templates are needed for only 16 hop-1 and 20 hop-2 relations.
* **Cost:** about **1.6-3.3 GPU hours (central 2.3 h), one Kaggle session** (staged run, as for the third family), plus an optional 30-minute pilot to measure the selection rate first. Details in section 3.
* **Code:** `exp1.py` needs a small patch (about 25 lines name `popqa` as a knowledge task), so a new `exp1.py` hash and a new notebook. A wrapper cannot avoid this (section 2.6).

**Decisions applied (2026-12-02):**
1. Task = 2WikiMultihopQA dev, compositional + inference only; the comparison types are dropped entirely (no side stratum).
2. **H1 (primary), within-task:** among selected unanimous-wrong mixed items, repaired is higher when both single-hop facts are known than when at least one is not (known = strict plurality of 16 terse samples of the single-hop question; asked only for selected items). Underpowered if a group has fewer than 20 items pooled.
3. **H2 (secondary):** trivia < mixed < computing, each model against its **own** stored trivia (**v2+judge, `direct` cell**) and its own computing mean; unpaired bootstrap as in the ordering test; SUPPORTS / PARTIAL / FAILS in the style of H1. If the judge gate (decision 4) makes v2 the mixed main grader, trivia graded v2 is used on both sides and the v2+judge reference becomes the sensitivity row.
4. **Judge gate:** blind audit of 60 mixed rows (30 judge-correct, 30 judge-incorrect, both models, seeded, key separate); weighted false-accept above 10% makes v2 the main grader for this task and v2+judge the sensitivity row.
5. The amendment-4 reasoning check and the at-least-30-selected-per-model gate are reused.
6. **Pilot:** 100 items per model, terse + cot, reporting only valid %, unanimous-wrong rate and the reasoning check; never broken or repaired. The full-run N is fixed in the amendment after the pilot, before freezing.

## 1. Candidate datasets (closed-book use)

Computed on the dev / validation splits. "Choice-type" means the answer is yes/no or one of the two entities named in the question.

| | **2WikiMultihopQA** (recommended) | HotpotQA | MuSiQue (answerable) |
|---|---|---|---|
| HF dataset id | `framolfese/2WikiMultihopQA` (parquet, no aliases); official release files incl. `id_aliases.json` are mirrored at `kamelliao/2wikimultihopqa` | `hotpotqa/hotpot_qa` (config `distractor`, split `validation`) | `dgslibisey/MuSiQue` (`musique_ans_v1.0_dev.jsonl`) |
| Licence | GitHub repo `Alab-NII/2wikimultihop`: **Apache-2.0** (LICENSE file read). The paper is CC BY 4.0. No separate data licence found; neither HF repackage has a licence tag. **Confirm before the paper cites it.** | **CC BY-SA 4.0** (HF tag) | **CC BY 4.0** (GitHub README); HF page has no tag |
| Dev size | 12,576 (the HF card text says 12,981 but its metadata and the file say 12,576, matching the paper) | 7,405 (all "hard") | 2,417 (2-hop 1,252, 3-hop 760, 4-hop 405) |
| Gold answer | one string per item | one string per item | one string plus `answer_aliases` |
| **Aliases** | In the official release only: `answer_id` plus `id_aliases.json` (203,297 entities). Items with an id and at least one extra alias: compositional 3,608 of 5,236 (69%), inference 748 of 1,549 (48%). Dates have **no id and no alias**. | **None** | Present for 680 of 2,417 (28%), mean 0.45 per item |
| Answer types | comparison 3,040 (yes/no 28.5%, named option 71.5%); bridge-comparison 2,751 (yes/no 15.6%, named option 84.4%); **compositional 5,236 (entity 87.1%, date 12.8%)**; **inference 1,549 (entity 100%)** | bridge 5,918 (entity 89.6%, year 8.6%, number 1.9%); comparison 1,487 (yes/no 30.8%, named option 41.2%, other 28%) | free-form spans; no yes/no; 87.8% have at most 4 words |
| **Yes/no share** | 10.3% overall (949 yes, 346 no); **0%** in compositional + inference. **Choice-type: 5,791 of 12,576 (46.0%)** | 6.2% overall (458 of 7,405, all comparison; 233 no, 225 yes); the comparison type is 72% choice-type | 0% |
| Short answers (at most 4 words) | compositional 97.1%, inference 75.2% | bridge 90.4%, comparison 94.3% | 87.8% (2-hop only: 1,111 of 1,252 pass a 4-word cut) |
| Time-dependent gold | none in the open types (4 strong-flag hits among 5,236 compositional; the weak "who is" flag fires on kinship questions, which are static) | bridge: 134 strong + 138 weak flags of 5,918 (4.6% strong); a filter is needed | not checked |
| Sub-questions with answers | **Yes**: `evidences` = the two (or four) fact triples, with entity ids | **No**: only supporting sentence ids | **Yes**: `question_decomposition`, but 2-4 hops |
| Usable pool for 2,000 items | **6,785** (enough; no identical question text appears twice) | bridge 5,918 (enough, but see below) | 1,111 two-hop short answers: **too few** for 2,000 |
| Fit with our grader (v2 + Llama judge) | Entities: yes (gold + aliases + judge). Dates: **needs a normalizer** (formats like "3 August 979" vs "August 3, 979"). | Judge does all the work (no aliases, so v2 is exact match only). Many questions depend on the Wikipedia context ("the pilot and author of ..."), so closed-book gold is noisier. | Many golds are phrases ("consisting largely of World War I veterans") that a judge cannot grade reliably. |
| Role | **Primary** | Fallback or sensitivity (its comparison type as a labelled two-option stratum) | Optional replication on 2-hop vs 3-hop depth; not enough items for the main design |

* **Considered by name only, not downloaded or verified:** StrategyQA (yes/no only, so excluded), Bamboogle (small), Mintaka.
* **Provenance note:** I used the `kamelliao` mirror for the id and alias files. It is not the official source, so before the run the files should be re-fetched from the official GitHub release and pinned by sha256. The sha256 of the mirror files I read: `dev.json` `79f77ae1…` (57.6 MB), `id_aliases.json` `f08ffcb6…` (17.5 MB).
* **Gold quality caveats (2Wiki):** titles are auto-capitalised oddly ("6Th Earl Of Sandwich"), many titles carry disambiguators ("(Film)"), and some titles are shared by several films or people. A blind audit (section 2.4) measures how much this matters.

### Question types in the recommended pool

* **compositional (5,236):** e.g. "Where was the director of film Love In The Ring born?". The two hops are different relations. 133 distinct relation chains; the 10 most common cover 51% (director → place of birth is 788 items).
* **inference (1,549):** e.g. "Who is the paternal grandfather of Eleanor De Bohun?". Genealogy chains (father → father, mother → spouse, ...). These are long-tail entities, so they are close to a PopQA-style knowledge task. They stay in the pool but are reported as their own row.
* **Hop-1 relations:** 16 distinct (father 2,260, director 2,036, spouse 867, mother 696, performer 426, composer 262, ...). **Hop-2 relations:** 20 distinct; the top 10 cover 92.1%, the top 15 cover 99.3%.

## 2. Design (reuse of `exp1.py`)

### 2.1 Items

* **Task name:** `mixed`.
* **Pool:** compositional + inference dev items with a non-empty answer and a question of at most 600 characters (6,785).
* **Draw:** 2,000 items, `random.Random(0).sample`, as `_pick` does. This keeps the natural mix (about 77% compositional, 23% inference). The item list is written once to `mixed_items.json` and its sha256 recorded.
* **Item record:** same shape as trivia: `id` `mixed_<_id>`, `truth` = normalised gold, `meta` with `qid`, `value`, `aliases_norm`, `alias_rule`, plus `type`, `hop1_relation`, `hop2_relation`, `answer_kind` (entity / date).
* **Gold aliases:** the gold string, `id_aliases[answer_id]` aliases and demonyms, passed through `trivia_alias_set` (rule v2).

### 2.2 Prompts and sampling (everything as the stored trivia / PopQA runs)

* **Prompts:** `TRIVIA_SYSTEM` and `TRIVIA_USER` unchanged.
* **Terse:** style `direct` (one line, no explanation, 96 token cap).
* **Cot:** style `cot` with **the same sentence trivia and PopQA use** ("Think step by step: recall what you know about the question and reason it through, then give the final answer."), so the instruction is identical across the three knowledge tasks. 1024 token cap.
* **Sampling:** K = 16, T = 0.7, top-p 0.95, seed 0, `seed_mode engine`, canary on.
* **Models:** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, vLLM fp16 on 2 × T4, as before.
* **Terse cell:** `direct` for both models. (The trivia reference below also uses the `direct` cells.)

### 2.3 Staged run (the third-family option B)

1. Terse `direct` on all 2,000 items, K = 16.
2. `exp1.py stage_ids`: items unanimous-wrong on terse samples 1-8 under **v2 strict** (a superset of the v2+judge selection) plus 200 controls drawn with seed 0.
3. Cot K = 16 on those items (`--ids_file`).
4. Sub-question runs (section 2.5) on the same staged items.
5. Llama-3.1-8B judge (prompt v2) on the new wrong (item, answer) pairs.
6. CPU analysis: the same split-half definitions as the master table (select on terse 1-8; fate on terse 9-16 as control and on cot 9-16; repaired = cot effect on the majority-correct fate).

### 2.4 Grading

* **Entities:** v2 alias match, then the judge for answers v2 calls wrong (`mixed:<id>` key in the judge cache).
* **Dates (new, deterministic, in a new file, tested offline):** parse day / month / year from both gold and answer. Accept when the year matches and every part the gold gives (month, day) matches. A year-only gold accepts any answer with that year. Month names and orderings ("3 August 979", "August 3, 979", "979-08-03") are all handled.
* **Judge:** unchanged prompt and model. The measured self-bias on trivia (+3.3 pp [2.5, 4.2]) applies to the Llama rows, so a **v2-only sensitivity row** is always reported.
* **Blind audit before interpretation:** 60 rows (30 judge-correct + 30 judge-incorrect, 15 + 15 per model, seeded, key file separate), labelled by hand without the key (`mixed_audit.py make` / `score`). Weighted false-accept above 10% makes v2 the main grader.

### 2.5 Known vs not known (the basis of H1)

* **Single-hop questions** are built from `evidences` with fixed templates (no LLM writing): hop 1 "Who directed the film X?" (gold = the bridge entity, aliases from `evidences_id`); hop 2 "Where was Y born?" with **Y = the gold bridge entity**, so hop 2 is tested alone. 16 hop-1 and 20 hop-2 relations. Names with an unbalanced quote are cleaned (`clean_subject`).
* **Run:** terse `direct`, K = 16, T = 0.7, task `mixedhop`, **only for the selected items** (the v2-strict superset; no controls): about 200-800 single-hop questions per model.
* **Known:** the hop's gold is the strict-plurality answer of its 16 samples (`exp1._fate`, at least 12 valid samples, fate `maj_correct`). Item: both known / not both known.
* **Untagged:** items whose hop-1 subject is not the entity the question names (273 of 2,000, 13.7%) are excluded from H1 and counted; the relations with several true answers (child, sibling, has part, educated at, award received, employer, spouse) are flagged and reported separately.
* **Template check:** `exp1.py` ships the 16 + 20 templates; 20 random items with both questions were printed for review (section 7).

### 2.6 Code changes (implemented, see section 7)

* **`exp1.py` patch, about 25 lines.** `popqa` is named as a knowledge task in about 25 places: `--task` choices, `build_steps`, `parse_answer`, `_KNOW_MARK` / `_KNOW_COT`, `apply_prompt_style`, `_knowledge_key`, `_keys_for`, the judge pair collection (`judge_trivia`), `grader_sensitivity`, the report / table task orders. The tuples are hard-coded, so a wrapper module cannot add a task without editing `exp1.py`.
* **Consequence:** `exp1.py` gets a new sha256 and a new notebook embeds it. The old notebooks keep their pinned hashes (`notebook_exp1_hashes.json`); this is the same path amendment 4 took. Tests must show the existing tasks' outputs are byte-identical before and after the patch.
* **New files:** `mixed_data.py` (loader from the pinned official files, alias lookup, date normalizer, sub-question templates), `test_mixed.py`, `runs_combined/mechanism/mixed_analysis.py` (gaps and outcome; its sha256 recorded **before** any run, like `ANALYSIS_SCRIPTS.sha256.txt`), `exp1_MIXED.ipynb` (via `make_notebook.py` with `NB_ONLY`), and `mixed_items.json` plus its hash.
* **Not touched:** `DECISION_RULES.md` and amendments 1-4, `third_family_analysis.py`, `recognition_analysis.py`, the old notebooks.

### 2.7 Two-option types

Dropped entirely (decision 1): no side stratum, no chance-floor analysis.

## 3. GPU time and Kaggle sessions (estimate, from stored timings)

* **Source:** `sampling_seconds`, `startup_s` (66 s) and `n_steps` in the stored `sample_config.json` files; s/item = (sampling seconds − 66) / items, K = 16, 2 × T4.
* **Judge throughput has never been measured in this project** (no stored timing), so the judge figures are assumptions.

### Stored seconds per item

| run | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| trivia terse (2,000 items) | 0.29-0.32 | 0.30 |
| PopQA terse (2,000) | 0.31 | 0.48 |
| trivia cot (2,000) | 0.72 | 4.06 |
| PopQA cot (2,000) | 0.87 | 3.45 |
| gsm8k cot (1,319) | 2.39 | 4.86 |
| CRUXEval cot (800) | 5.16 | 9.56 |

* **Assumptions for the mixed task:**
  * terse 0.3-0.5 s/item (questions are a bit longer than trivia);
  * cot between the knowledge tasks and gsm8k: Qwen 1.0-2.4 s/item, Llama 4.1-6.0 s/item (CRUXEval's 9.6 as a worst case).

### Items to run

* **Terse:** 2,000 per model.
* **Cot items** = selected + 200 controls − expected overlap (about 10% of the selected). The selection rate on this task is **unknown**. The stored knowledge tasks select 3-8% of 2,000 items after the judge, and multi-hop questions are harder, so three scenarios:

| selected per model | cot items per model |
|---|---|
| 100 (5%) | about 290 |
| 200 (10%, central) | about 380 |
| 400 (20%) | about 560 |

### Time per model (minutes, one T4 pair)

| step | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| model download and load | 5 | 5 |
| terse, 2,000 items | 11-17 | 11-22 |
| cot, central 380 items (range 290-560) | 7-16 (5-23) | 26-39 (20-56; worst case 90) |
| single-hop runs, 200-800 items | 2-5 | 2-5 |
| 3 engine starts (about 70-95 s each) | 4 | 4 |
| **model total** | **31-50** | **50-78** (worst about 130) |

* **Judge** (Llama-3.1-8B): about 10-20k new pairs for both models (unanimous-wrong items need 1 terse pair plus up to 16 later answers; sub-question wrong answers add the most).
  * At the earlier planning figure of 0.07 s/pair: 12-23 min.
  * If it is three times slower (0.2 s/pair): 33-67 min.
  * Plus about 5 min load. **Budget 1 h.**
* **Total GPU: about 1.6-3.3 h** (central about 2.3 h: Qwen 40 min + Llama 64 min + judge 35 min), worst case about 4.2 h. This fits **one Kaggle session** (the notebooks' guard is 11 h). The session quota itself I have not checked.
* **Optional pilot (recommended, about 30 min, 1 short session):** 300 items, terse K = 16 and cot for both models, to measure the selection rate, the cot length (amendment 4 check) and the grader on real outputs. If the selection rate is below about 3% (fewer than 60 items), the design needs more items before the full run.
* **Option A (full cot on all 2,000):** adds about 33-80 min (Qwen) and 2.3-3.3 h (Llama; 5.3 h worst case). Total about 5-8 h, one or two sessions. It gives full-set cot accuracy, which the rule does not need. Not recommended unless quota is free.

### Power (pooled over the two models; normal approximation)

Per-model SE of "repaired" is taken as sqrt(p(1−p)/n) × 1.1; the reference SEs come from the stored CIs (trivia 3.3 pp pooled, computing 2.8 pp pooled).

| selected per model | SE of mixed (pooled) | smallest gap with CI lower bound > 0 (mixed − trivia / computing − mixed) |
|---|---|---|
| 60 | 4.8-5.0 pp | 11-12 pp / 11 pp |
| 100 | 3.7-3.9 pp | 10 pp / 9 pp |
| 150 | 3.0-3.2 pp | 9 pp / 8 pp |
| 200 | 2.6-2.7 pp | 8 pp / 8 pp |

* **Reading:** with at least 100 selected items per model, a mixed result more than about 10 pp above trivia and about 9 pp below computing can be called "between". The stored values are trivia +26.5 and computing +70.8, a 44 pp window, so the design has room. A result inside 10 pp of either end can only be "partial".

## 4. Hypotheses and reference values (details in `DECISION_RULES_AMENDMENT_5.md`)

* **H1 (primary):** within the selected UW items, D = repaired(both single-hop facts known) − repaired(not both known) is above 0. SUPPORTS: pooled D > 0, CI lower bound > 0, D > 0 in each model. PARTIAL: pooled D > 0 with a CI lower bound ≤ 0 or one model reversed. FAILS: pooled D ≤ 0. UNDERPOWERED if either group has fewer than 20 items pooled.
* **H2 (secondary):** trivia < mixed < computing, each model against its own stored runs; same SUPPORTS / PARTIAL / FAILS wording on the two gaps. Orientation values (`master_table.md`, v2+judge trivia, strict computing): trivia +26 (Qwen) / +27 (Llama); computing mean +69 / +72.5 pp.
* **Why H1 is primary:** it compares groups inside one task, format held fixed, so the answer format (entity vs number) cannot explain the difference; H2 compares different tasks and formats.
* **Power for H1:** with 100 selected items per model about 14% are untagged and the rest split into two groups; the amendment requires 20 items per group pooled and fixes N after the pilot so that this is plausible.

## 5. Risks

* **Selection rate unknown.** The pilot measures it. Too few selected items makes every outcome "partial" or "underpowered".
* **Mixed is not pure.** Many items fail because a single hop is unknown, which looks like PopQA. The known / unknown tag separates the two; it is the basis of the primary hypothesis H1.
* **Cross-task comparison.** The reference tasks use other items and earlier runs, as in the PopQA vs trivia comparisons. Item difficulty differs between tasks; the rule compares repair rates among selected items, as for the third family.
* **Two-option questions** are dropped entirely (section 0).
* **Contamination.** 2Wiki dev has been public since 2020; both models may have seen it. The same holds for TriviaQA and PopQA.
* **Date grading** is new code; it needs the offline tests and the audit rows to include dates.
* **Gold noise** (Wikidata and Wikipedia titles). The blind audit covers it; v2-only is the sensitivity row.
* **Llama judge** grading Llama answers (self-bias measured on trivia only).
* **Licence** of the 2Wiki data still to confirm.

## 6. What is not verified

* The mirror files equal the official release (I did not compare them; re-fetch and pin).
* Hop templates cover the relation names, but I have not checked that every generated sub-question reads naturally.
* Qwen / Llama behaviour on this task (selection rate, cot length): unknown until the pilot.
* Judge throughput and Kaggle quota.
* Disk: the dev files I downloaded (about 160 MB) sit in the session scratchpad (`...\scratchpad\mixed\`); they can be deleted any time and are not in the repo.

## 7. Implementation (done 2026-12-02, no GPU)

* **Official data:** `data_ids_april7.zip` (sha256 `95df2bf5…`) fetched from the official repository's link; `dev.json` and `id_aliases.json` are byte-identical to the mirror files. Licence: Apache-2.0 repository, no separate data licence stated (see the amendment).
* **Pool:** `runs_combined/mechanism/mixed_build_pool.py` -> `kaggle_upload/blindspot-mixed/mixed_pool.json` (6,778 items: 5,229 compositional, 1,549 inference; 671 with a date answer; 7 date golds with a 1-2 digit year dropped).
* **`exp1.py`:** tasks `mixed` and `mixedhop`, the date normaliser (`parse_date_parts`, `date_accepts`), the 16 + 20 templates (`sub_question`), `KNOWLEDGE_TASKS`, `stage_ids --hop_ids_out`, `judge_trivia --restrict_ids`. No other task changes.
* **Analysis:** `mixed_analysis.py` (pilot, gates, H1, H2), `mixed_audit.py` (make / score of the 60-row blind audit).
* **Tests:** `test_mixed.py`, `test_mixed_analysis.py`, `test_mixed_notebooks.py`.
* **Notebooks:** `exp1_MIXED_PILOT.ipynb`, `exp1_MIXED.ipynb` (refuses to run until amendment 5 is frozen and N is set).

## 8. Combined GPU estimate with LiveCodeBench code execution (added 2026-12-02, estimate only, nothing run)

* **What was added:** hypothesis H3 (LiveCodeBench code execution repairs above each model's own stored trivia; gap test) on LiveCodeBench `execution-v2` (479 items, 92 LeetCode problems), in the separate draft **`DECISION_RULES_AMENDMENT_6.md`** (not amendment 5). Scoping, licence, item counts, grader fit and the cost derivation are in **`LCB_EXEC_SCOPING.md`**. Same method and the same stored timings as section 3.
* **Warning that affects the cost-benefit:** the set has **only 9 hard items**; amendment 6 therefore reports hard as counts only and uses difficulty only as an exploratory easy-vs-medium split (`LCB_EXEC_SCOPING.md` section 2). The gap test of H3 does not need the hard stratum.

| part | GPU hours, range | central |
|---|---|---|
| Mixed task, full run (section 3: both models + judge) | 1.6-3.3 | 2.3 |
| Mixed task, optional pilot (section 3) | 0.5 | 0.5 |
| LiveCodeBench execution (Qwen2.5-7B 36-68 min + Llama-3.1-8B 54-106 min; terse all 479 items, cot on selected + 200 controls, K = 16; no judge) | 1.5-2.9 | 2.0 |
| **Combined, with the mixed pilot** | **3.6-6.7** | **4.8** |
| Worst cases added (mixed 4.2 h incl. Llama cot at 90 min and slow judge, LiveCodeBench 2.9 h, pilot 0.5 h) | 7.6 | |

* **Sessions:** the three jobs are separate notebooks, so they run as separate Kaggle sessions (pilot about 0.5 h, mixed about 2.3 h, LiveCodeBench about 2.0 h); each is far below the notebooks' 11 h guard. Chained in one session they would still fit under 11 h even in the worst case (7.6 h), but the three notebooks are not designed to chain. **Kaggle's weekly GPU quota was not checked.**
* **Not verified:** the 1.0-1.5 length factor for LiveCodeBench code against CRUXEval timings, the LiveCodeBench selection rate, judge throughput, quota.
* **Order suggested by cost and information:** (1) sandbox verification of the 479 items on CPU (free); (2) mixed pilot; (3) decide `FULL_RUN_N` and freeze; (4) mixed full run; (5) LiveCodeBench after amendment 6 is frozen; no LiveCodeBench code exists yet.
