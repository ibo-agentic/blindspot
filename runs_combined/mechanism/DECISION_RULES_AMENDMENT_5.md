# DECISION RULES: amendment 5 (the "mixed" task) — **FROZEN**

Drafted 2026-12-02, completed with the owner's decisions of 2026-12-05 and **frozen on 2026-12-05, after the pilot and before any full-run result**.
* **Status:** binding. The pilot was run (valid %, selection rate and reasoning check only; no broken, repaired or cot fate was computed). No full-run output exists at the time of freezing.
* **Freezing record:** the sha256 and time of this file are in `DECISION_RULES_AMENDMENT_5.sha256.txt`, and the sha256 of `mixed_analysis.py` and `mixed_audit.py` in `ANALYSIS_SCRIPTS.sha256.txt`, both recorded **before** the first full-run notebook is started. `exp1_MIXED.ipynb` refuses to run unless the hash matches.
* **Unchanged:** `DECISION_RULES.md` and amendments 1-4.
* **Plan, dataset comparison, cost:** `MIXED_TASK_PLAN.md`; pilot results and sizing: `RESULTS_MIXED_PILOT.md`.

FULL_RUN_N: 6778

`FULL_RUN_N` = 6,778 is the **whole compositional + inference pool**. The 100 pilot items are included, since no broken or repaired value was computed in the pilot.

## Code versions

* **Pilot:** `exp1.py` sha256 `455d3982cfddfa1a21940c58f4aded0ade3a182027ac78d6597986cd1910c492`.
* **Full run:** `exp1.py` sha256 `61fce6a66d963a8e5f6132205e26a90742802dc7b8bd3a5546dba5577ae253c4`. This file also contains the LiveCodeBench task `lcbexec` of the draft amendment 6. **The mixed-task code is byte-identical between the two** (42 functions and constants compared, and the file equals the pilot version plus the LiveCodeBench block and four small hooks; `test_lcb.py`, `exp1_pilot_to_lcb.diff`).
* **Item pool (both):** `mixed_pool.json` sha256 `a9d4e01adbdcf46203397d27b486075c4703e4e59d425dbb931e585d6f8be119`.

## Hypotheses

### H1 (primary): within-task, format held fixed

Among the selected unanimous-wrong (UW) mixed items, **repaired is higher when BOTH single-hop facts are "known" than when at least one is "not known"**. The task, the prompts and the cot instruction are the same for both groups, so the comparison does not depend on the answer format.

### H2 (secondary): the ordering trivia < mixed < computing

Each model's repaired(mixed) lies between **its own** stored repaired(trivia) and its own stored repaired(computing mean).

## Data

* **Task `mixed`:** 2WikiMultihopQA **dev** split, types **compositional and inference only** (6,778 items after 7 date golds with a 1-2 digit year were dropped). **The comparison and bridge-comparison types are dropped entirely** (5,791 items), also as a side stratum.
* **Source (official release, not a mirror):** `data_ids_april7.zip` from the dataset link of the official repository `Alab-NII/2wikimultihop` (sha256 `95df2bf56fdabe034e27aebc580e02264232203cf52552f9efe8a919e5529eef`). Members used: `dev.json` sha256 `79f77ae104088ea8e25b1a65dbece768d45771194663bc5660ec9a98070dadf5`, `id_aliases.json` sha256 `f08ffcb6c2cefca9bdbe86b4248d6ad7a7743762d3f7264c14ff0bae85726fb6`. These are byte-identical to the Hugging Face mirror files read earlier.
* **Frozen item pool:** `mixed_pool.json` (built by `runs_combined/mechanism/mixed_build_pool.py`, which refuses inputs with other hashes); its sha256 is recorded in the dataset manifest and in every `sample_config.json`. The run item list is the `_pick` draw (seed 0) of N items from it: with N = 6,778 that is the whole pool: 5,229 compositional and 1,549 inference items (671 with a date answer).
* **Licence:** the official repository is **Apache-2.0** (LICENSE file, copyright 2020 Xanh Ho; GitHub reports `apache-2.0`). The data zip contains no licence file and the README gives **no separate data licence**; the paper is CC BY 4.0. The questions derive from Wikipedia and Wikidata. **So: the data is released with the Apache-2.0 repository, and no separate data licence is stated; the paper must say this and not claim more.**
* **Models and runs:** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct; terse `direct` and `cot` (the trivia / PopQA cot sentence, unchanged), K = 16, T = 0.7, top-p 0.95, seed 0, `seed_mode engine`, as the stored runs. Staging as the third family: terse on all N items; cot on the items unanimous-wrong on terse samples 1-8 under **v2 strict** (a superset of the v2+judge selection) plus 200 seeded controls.

## Grader and the judge gate

* **Entities:** v2 alias set (gold + `id_aliases` aliases and demonyms) and, for answers v2 calls wrong, the Llama-3.1-8B judge (prompt v2). **Dates** (gold of the hop-2 relations date of birth / date of death / inception): `date_accepts` accepts an answer iff it contains one date with the gold's year and every part the gold states (month, day); a less precise answer is rejected; a year-only gold accepts any date of that year.
* **Blind audit (60 rows):** 30 rows the judge called correct and 30 it called incorrect, 15 + 15 for each answering model, drawn with a fixed seed (`mixed_audit.py make`, seed 20261202) from the (item, answer) pairs that v2 calls wrong; the key file is separate. Labelled by hand without the key; ambiguous counts as not correct.
* **Rule:** the **weighted false-accept rate** = P(judge correct | hand not correct), with the strata weighted to their population sizes (`mixed_audit.py score`). **If it is above 10%, v2 is the main grader for this task and v2+judge is the sensitivity row**; otherwise v2+judge is main and v2 the sensitivity row. The choice applies to the mixed items **and** the single-hop questions. **H2's stored trivia reference is each model's own v2+judge, `direct`-cell value** (decision of 2026-12-02); only if the gate makes v2 the main grader is H2 evaluated with trivia graded v2 as well (the same grader on both sides, the stored v2 trivia values), with the v2+judge reference as the sensitivity row. Until the audit exists the analysis marks v2+judge as provisional.

## Gates (no verdict if G1 fails; the numbers are still reported)

* **G1, reasoning check (amendment 4), per model, on the mixed cot run:** median cot reply at least 40 tokens **and** at least 50% of replies with at least 40 tokens before the ANSWER line. Failing G1 for either model: **NOT INTERPRETED** (H1 and H2).
* **G3, power (decided 2026-12-05):** at least 30 selected items per model, counted under the main grader.
  * **One model has fewer than 30:** H1 and H2 are evaluated on **the other model only**, the outcome is labelled **"single-model"**, and it is **capped at PARTIAL (never SUPPORTS)**. FAILS stays FAILS, and H1's own group rule below still applies (UNDERPOWERED if a group has fewer than 20 items in that one model).
  * **Both models have fewer than 30:** the outcome is **UNDERPOWERED**. The numbers are still reported.
* **Primary grading stays strict, as registered** (a reply without a parsable `ANSWER:` line is invalid). Valid terse % and valid cot % are printed beside every Llama number.

## H1: definitions and outcomes

* **Selected items:** unanimous-wrong on terse samples 1-8 under the main grader. **The single-hop questions are asked only for unanimous-wrong items** (no controls, no other items): in practice for the v2-strict unanimous-wrong set, which is a superset of the v2+judge selection because the judge runs afterwards; the analysis keeps the items selected under the main grader.
* **Single-hop questions (task `mixedhop`):** built from the item's two fact triples with fixed templates (16 hop-1 and 20 hop-2 relations, `exp1.MIXED_HOP1_TEMPLATES` / `MIXED_HOP2_TEMPLATES`). Hop 1 asks the first fact; **hop 2 asks the second fact about the gold bridge entity**, so each fact is tested alone. Terse `direct`, K = 16, same sampling settings.
* **Known:** the hop's gold is the **strict-plurality answer of its 16 terse samples** under the paper's fate rule (`exp1._fate`, minimum 12 valid samples: fate `maj_correct`; a hop with fewer than 12 valid samples is not known). **Both known** = both hops known. **Not both known** = at least one hop not known.
* **Untagged (excluded and counted):** items whose first-fact subject is not the entity named in the question (`template_ok` false: 939 of the 6,778 items) and items without both single-hop runs.
* **Repaired (as the master table):** among the items of a group, the share whose cot fate (samples 9-16) is majority-correct minus the share whose terse control fate (samples 9-16) is, per model.
* **Difference D** = repaired(both known) − repaired(not both known), per model; **pooled D** = the mean of the two models' D. **CI:** item bootstrap per model with the selection re-applied in every draw (single-hop-tagged items resampled, the main-grader selection mask applied), 2,000 draws, seed 0, percentile.
* **Outcomes** (after the gates; the group counts are always reported):

| outcome | condition |
|---|---|
| **UNDERPOWERED** | fewer than 20 items **pooled** in either group (both known / not both known). Replaces the other outcomes; the numbers are still reported |
| **FAILS** | pooled D ≤ 0 |
| **SUPPORTS** | pooled D > 0, **the 95% CI lower bound > 0**, and D > 0 in each model |
| **PARTIAL** | pooled D > 0 but the CI lower bound ≤ 0, or one model's D ≤ 0 (reversed) |

## H2: definitions and outcomes

* **Reference values (stored runs, not re-run):** per model, its **own** stored trivia (**v2+judge**, terse **`direct` cell**; the v2-graded value is used only in the case named in the judge gate above) and its **own** computing mean (gsm8k `direct` and CRUXEval, strict; CRUXEval `direct` for Llama and `default` for Qwen, the only Qwen terse CRUXEval run). For orientation, the v2+judge values of `master_table.md`: trivia +26 (Qwen) / +27 (Llama), computing +69 / +72.5 pp.
* **Gaps:** G_T = repaired(mixed) − repaired(trivia); G_C = repaired(computing) − repaired(mixed); **pooled** = the mean over the two models of the per-model gaps. **CI:** unpaired item bootstrap per task and model as the ordering test of `paper_analysis.py` (items resampled independently in each task), 2,000 draws, seed 0, percentile.
* **Outcomes** (same wording as the earlier draft):

| outcome | condition |
|---|---|
| **FAILS** | pooled G_T ≤ 0 (mixed behaves like knowledge) or pooled G_C ≤ 0 (mixed behaves like computing) |
| **SUPPORTS** | both pooled gaps > 0, **both CI lower bounds > 0**, and trivia < mixed < computing in each model |
| **PARTIAL** | both pooled gaps > 0 but a CI lower bound ≤ 0, or one model breaks the order |

## Pre-specified sensitivity rows and exploratory rows (decided 2026-12-05)

* **Finished-only repaired, H1 and H2 (pre-specified sensitivity).** Same definition as the main paper (`extra_checks.py`): the **selected items whose cot fate is not `low_valid`**, with the **control on the same items**. For H2 it is applied to the mixed items and to the stored trivia and computing arrays alike. The same gates apply (including the single-model rule, with the models decided by the main analysis). It does not change the primary verdict.
* **The other grader** (v2 or v2+judge, per the judge gate) is the second sensitivity row.
* **Lenient parsing (exploratory, no outcome label).** The stored replies are re-read with lenient parsing (a bare one-line answer is accepted) for the control and cot fates and for the single-hop "known" tags. **The selection is not changed**: it stays the registered strict selection, because lenient-selected items have no cot run. A lenient *selection* would need an `exp1.py` change (`stage_ids`) and is **left out**. Answers that only lenient parsing finds were not sent to the judge, so they are graded by the v2 alias match.

## Pilot (fixed now)

* **Size:** 100 items per model (the first 100 of the seed-0 list of 2,000), terse `direct` and `cot`, K = 16.
* **Reported, and nothing else:** valid % (terse, cot); the share of items unanimous-wrong on terse samples 1-8 (strict / v2 grader, no judge, so an upper bound of the final selection rate); the amendment-4 reasoning check on the cot replies.
* **Never computed in the pilot:** broken, repaired, or any fate under cot. A test checks the pilot report has no such field.
* **Pilot record:** `exp1.py` sha256 `455d3982cfddfa1a21940c58f4aded0ade3a182027ac78d6597986cd1910c492` (293,991 bytes), `mixed_pool.json` sha256 `a9d4e01adbdcf46203397d27b486075c4703e4e59d425dbb931e585d6f8be119`, notebook `exp1_MIXED_PILOT.ipynb` sha256 `fb4e16bd4273cc8f80700d0f456fd6fa1f7ce7b32fbaa0bc6a11eedb93d71198`. The inputs are kept in `kaggle_upload/blindspot-mixed-pilot/` (never regenerated).
* **Pilot results (2026-12-05):** valid terse / cot: Qwen 100.0% / 99.5%, Llama 75.3% / 67.5%; unanimous-wrong on terse samples 1-8 (strict / v2, no judge): Qwen 7 of 100, Llama 2 of 100; reasoning check passed for both.
* **Sizing:** the target of 120 expected selected items per model at the 95% lower bound of the selection rate cannot be reached within the pool for Llama, so the whole pool is run (`FULL_RUN_N` above). Llama may end below 30 selected items; the G3 rule above says what happens then.

## Reported alongside (not used for the outcomes)

* Computed by `mixed_analysis.py`: per-model repaired, G_T, G_C and D; the finished-only and other-grader rows; valid %; the lenient exploratory row.
* **Not computed by the frozen script** (descriptive only, to be computed separately after the run and labelled as such): consensus broken, the breakdowns in the next line, and the per-relation counts of known hops. The untagged counts are produced by the script.
* By item type (compositional / inference), by answer kind (entity / date), by single-hop group (both known / exactly one known / neither known), and H1 excluding items whose hop relations have several true answers (`MIXED_MULTIVALUED`).
* The count of untagged items, and the per-relation counts of known hops.

## Open items

None. Any later change is a new amendment.
