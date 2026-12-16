# Human-only relabelling of two trivia audits (protocol, written before any labelling)

Status: written BEFORE the relabelling files exist and before any row is labelled. Nothing is committed. It changes no frozen file, no preregistered result and no existing
labels file. All outputs of this protocol are EXPLORATORY.

## 1. Purpose

Relabel, by one author, by hand, with no AI tool and no web lookup, two audits whose original labels had AI assistance (as stated by the project owner; for audit (a) the
file also records it: its `notes` column has entries starting "[Claude]"; for audit (b) no file records it):

- (a) the 150-row TriviaQA judge validation: `runs_combined/phase0/trivia_audit_labeled.csv`;
- (b) the 80-row Qwen3 trivia audit: `runs_combined/mechanism/qwen3_trivia_blind_audit_LABELLED.csv` (protocol `AUDIT_QWEN3_TRIVIA_PROTOCOL.md`).

## 2. What the labeller sees

Only these five fields per row: `row_id`, `question`, `gold_value`, `gold_aliases`, `model_answer`. No model, stratum, arm, old label, notes or judge verdict.

- (a) `validation_BLIND.csv`, row ids V001-V150. `question` = `question`, `gold_value` = `gold_value`, `gold_aliases` = `gold_aliases_raw` (not shortened), `model_answer` =
  `terse_answer_example` (the terse answer text of the original sheet).
- (b) `qwen3_BLIND.csv`, row ids Q01-Q80. The five fields are the original fields of `qwen3_trivia_blind_audit.csv` (`question, gold_value, gold_aliases, model_answer`), unchanged.
- Both files: UTF-8 with BOM, a sixth column `hand_label`, empty.
- Mapping row_id -> original row number only: `validation_KEY.csv`, `qwen3_KEY.csv` (columns `row_id, orig_row`; (a) orig_row = 1-based position of the data row in
  `trivia_audit_labeled.csv`; (b) orig_row = the `row` column of the original sheet). Not to be opened before labelling is finished.

## 3. Labelling conditions

One author. By hand, from the question, the gold, the aliases and the author's own knowledge only. No AI tool of any kind, no web lookup, no book or other lookup done with
the help of a tool. The old labels files, the old KEY files, the judge files and the notes of the old audits are not opened before labelling is finished. Labels are entered
with `relabel_human_only/label.html` (offline) and downloaded as `validation_LABELLED_HUMAN.csv` and `qwen3_LABELLED_HUMAN.csv` into `relabel_human_only/`.
No label is changed after the score script has been run for the first time on real labels.

## 4. Labelling rules (copied verbatim from the two README files by script)

For (a), from `runs_combined/phase0/trivia_audit_README.txt` (lines 1-4; the lines that give the run command and the strata names are not copied):

```
Fill `hand_label` with exactly one of: correct / incorrect / ambiguous.
  correct   = the model's answer IS a right answer to the question although our alias match called it wrong (grader false negative)
  incorrect = the model's answer is wrong
  ambiguous = defensible either way (too general / too specific / question ill-posed)
```

For (b), from `runs_combined/mechanism/qwen3_trivia_blind_audit_README.txt` (lines 3-8 of that file, starting at "Fill hand_label"; the first words of line 3, which name the file
to label, and the last two lines, which name the scoring command and the protocol, are not copied):

```
Fill hand_label with exactly one of: correct / incorrect / ambiguous.
  correct   = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms; a true, more specific answer also counts)
  incorrect = wrong, or too vague to answer the question
  ambiguous = defensible either way (counts as NOT correct)
Judge only from the question, gold and aliases shown, plus your own knowledge. Every row is an answer the v2 alias grader marked WRONG and the LLM judge
accepted; the answering arm is hidden. DO NOT OPEN qwen3_trivia_blind_audit_KEY.csv before you have finished.
```

## 5. Shuffle

`rng = random.Random(20261216)`, one generator for both audits, in this order:

1. `perm_v = list(range(1, 151)); rng.shuffle(perm_v)`: row id V{n:03d} (n = 1..150) shows original row `perm_v[n-1]` of (a).
2. `perm_q = list(range(1, 81)); rng.shuffle(perm_q)` (same generator, continued): row id Q{n:02d} (n = 1..80) shows original row `perm_q[n-1]` of (b).

The BLIND files are written in row-id order. The score script recomputes both permutations and refuses to run if a KEY file or a BLIND file does not match them and the original files.

## 6. Analysis (fixed now)

Script: `relabel_human_only/score_relabel_human_only.py`, written and tested on fake labels only before any real label exists. It changes only the labels; everything else is the existing code.

(a) 150-row judge validation. Judge verdicts = the stored Llama-3.1-8B-Instruct verdicts, column `llm_judge` of `run-pilot-results/unzipped_S1/judge/Llama-3.1-8B-Instruct_audit_judged.csv`
(same 150 rows in the same order as `trivia_audit_labeled.csv`; the script checks item id, model, question, gold and answer row by row). The new labels replace `hand_label`; the table is
computed with the unchanged `exp1.cmd_judge_eval`: agreement and Cohen's kappa for 3 classes and correct-vs-rest, false-accept rate (judge correct | hand incorrect) and false-reject
rate (judge not correct | hand correct) with Wilson 95% CIs, the confusion table, all overall and per answering model. The same function on the old labels gives the old numbers.
Also reported: Cohen's kappa between old and new labels (3-class and correct-vs-rest), the 3x3 old-by-new table, and the number of rows whose label changed.

(b) 80-row Qwen3 audit. The new labels replace the old labels, the arm of each row comes from the original `qwen3_trivia_blind_audit_KEY.csv` through the original row number (opened by the script
only at scoring time, after labelling). The result is computed with the existing scoring code of `AUDIT_QWEN3_TRIVIA_PROTOCOL.md` (`qwen3_trivia_audit.py`, imported unchanged, its protocol sha256
check included): per-arm judge precision and false-accept with Wilson 95% CIs, Newcombe difference, the corrected d_trivia and corrected H8 with the bootstrap of the protocol (2000 draws, seed 1),
the decision rule of the protocol, and the sensitivity with ambiguous counted as correct. The result with the original labels is read from `AUDIT_QWEN3_TRIVIA_RESULTS.json` and printed next to it.
Also reported: Cohen's kappa between old and new labels (3-class and correct-vs-rest), the 3x3 old-by-new table, and the number of rows whose label changed.

## 7. Reporting rule

- (a): the human-only labels give the main validation numbers; the old AI-assisted numbers are reported beside them.
- (b): the preregistered result with the original labels stays reported as preregistered; the human-only relabel is reported next to it as a check.
- Nothing else changes: no frozen file, selection, threshold or decision rule is altered by the relabel.

## 8. Order

1. This protocol and its sha256 (`notes/RELABEL_PROTOCOL_HUMAN_ONLY.sha256.txt`).
2. The files of `relabel_human_only/` (BLIND, KEY, label.html, score script); score script tested on fake labels only.
3. Hand labelling with `label.html`, without opening any KEY, old labels file or judge file.
4. The sha256 of the two LABELLED_HUMAN.csv files is recorded before scoring.
5. Scoring with the score script, once, on the real labels.
