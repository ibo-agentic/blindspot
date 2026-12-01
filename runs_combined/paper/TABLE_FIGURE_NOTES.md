# Paper tables and figure: sources and rebuild

All four outputs are built by one script from existing result files only (CPU; no GPU run, no result file changed):

```
python runs_combined/paper/make_paper_outputs.py
```

It writes these files into `runs_combined/paper/`:
* `table1_main.tex`, `table1_v2_appendix.tex`
* `fig_repair_ladder.pdf`; `fig_repair_ladder.png` is only a preview
* `table_recognition.tex`

The numbers are copied from the files below, not recomputed. The only exception is the recognition table, which applies the frozen analysis functions to the stored scores.

## Table 1 (`table1_main.tex`) and its appendix version (`table1_v2_appendix.tex`)

**Rows.** One per master-table cell with a split-half result, 20 per version:
* 16 hidden-state cells;
* 3 Qwen3-8B rows (thinking off → on);
* Qwen2.5-7B Code (default).

| row set | `grader` field used |
|---|---|
| main version, TriviaQA / PopQA | `v2+judge (main)` |
| appendix version, TriviaQA / PopQA | `v2 (sensitivity)` |
| computing rows (both versions) | `strict` |

**Source of every column:**

| column | source file | field / rule |
|---|---|---|
| n sel. | `runs_combined/phase2/master_table.json` | `fix.n` (items unanimous-wrong on terse samples 1-8) |
| Broken [95% CI] | same | `fix.still` = [effect, CI low, CI high] on "still unanimous-wrong", × 100, rounded |
| Repaired [95% CI] | same | `fix.maj` = the same on "majority correct" |
| AUROC | same | `dec.auroc[0]` (headline probe `real_post_linear_unanonly`; v2+judge refit for TriviaQA / PopQA main rows) |
| Decodable, strict | same | the 95% CI lower bound of `dec.d.placebo.auroc_diff_ci`, `dec.d.output.auroc_diff_ci` **and** `dec.d.text.auroc_diff_ci` all > 0 |
| Decodable, lenient | same | placebo and output lower bounds > 0 (the master-table rule, `runs_combined/phase2/build_master.py:72`) |
| "--" | same | no `dec` entry = no hidden states (Qwen3 rows, Qwen2.5 Code default) |

`master_table.json` was built by `runs_combined/phase2/build_master.py` from these inputs:
* `main/regression_control.json` (computing rows: `exp1.py regress`, 1000 group-bootstrap draws);
* `graders_v2/trivia_graders.json` (TriviaQA / PopQA rows: `exp1.py graders`, 500 item-bootstrap draws);
* `extra_checks.json` (Qwen3 TriviaQA);
* the `analysis.json` files (AUROC and paired differences: 1000 paired group-bootstrap draws).

**Reproduction.** The v2+judge values of the TriviaQA / PopQA rows reproduce exactly from the raw samples with the current `exp1.py`: `runs_combined/checks/v2judge_repro.md`, 114 of 114 values.

**Footnotes:**

| mark | meaning | source |
|---|---|---|
| a | the two Qwen2.5-7B GSM8K rows share one cot run | `runs_combined/checks/PAIRING_AND_AUDIT_CHECK.md` table 1.2 |
| b | the two Qwen2.5-7B TriviaQA rows share one cot run | same |
| c | synthetic tasks (Code, Strings, Lists; Qwen2.5 and Llama rows) use the 400 items = 50 programs shared by the terse and cot runs; not set on Qwen3 Code, which uses all 800 items of its runs (247 programs) | same file |
| d | 21 unanimous-wrong items in the Qwen2.5 CRUXEval probe | `master_table.json` `dec.n_uw` |
| e | 15 selected items for Llama Code | `fix.n` |

**Decodable rules (strict vs lenient):** the cell-by-cell comparison is in `runs_combined/DECODABLE_CHECK.md`. Strict here uses the AUROC difference against text, i.e. "Rule B-auc" there. Under it, the two PopQA cells move to "no"; Qwen2.5 CRUXEval stays "yes".

## Figure (`fig_repair_ladder.pdf`)

* **Format:** vector PDF, 3.30 in wide (one ACL column), no raster content; smallest text 6.3 pt.
* **Data:** one dot per Table-1 main row (20 dots). Dot = `fix.maj[0]` × 100; whisker = `fix.maj[1..2]` × 100 (95% CI), from `runs_combined/phase2/master_table.json`; TriviaQA / PopQA under v2+judge.
* **Groups:** computing (Code, Strings, Lists, GSM8K, CRUXEval), TriviaQA, PopQA.
* **Model encoding:**

  | model | colour | marker |
  |---|---|---|
  | Qwen2.5-7B | blue `#0072B2` | filled circle |
  | Llama-3.1-8B | vermillion `#D55E00` | filled square |
  | Qwen3-8B | blue `#0072B2` (Qwen family) | open circle |

  The pair was validated with the dataviz palette validator: all checks pass, worst colour-vision-deficiency ΔE 21.9, normal-vision ΔE 31.2. The marker shape is a second encoding, so identity is never colour alone.
* **Reference lines:** a dashed line at 0 only; no cutoff lines, no box labels.
* **Suggested caption text** (the axis label is short on purpose): "Repaired = majority-correct share of the selected unanimous-wrong items under chain-of-thought (samples 9-16) minus the same share under the terse control (samples 9-16), in percentage points, with 95% bootstrap CIs."

## Recognition table (`table_recognition.tex`, exploratory)

* **Source:** the downloaded scores `run-pilot-results/unzipped_RECOG/runs_RECOG/<model>/recognition_scores.jsonl` and the item file `runs_combined/mechanism/recognition_items.json`.
* **Computation:** the frozen functions of `runs_combined/mechanism/recognition_analysis.py` (sha256 `e10f17e0…`, unchanged), imported:
  * win = gold mean log-prob per token > foil's (tie = 0.5);
  * pooled over blocks;
  * 95% CI = `boot_rate` (items resampled within each set × model block, 10,000 draws, seed 0).
* **Rows:**

  | row | sets / tasks |
  |---|---|
  | always correct | both tasks pooled (n 400 per model) |
  | TriviaQA / PopQA repaired | selected items, repaired |
  | TriviaQA / PopQA unrepaired | selected items, not repaired |

* **Cross-checks:** the same numbers appear in `runs_combined/mechanism/RESULTS_RECOG.md` (per model and pooled) and `RESULTS_RECOG_EXPLORATORY.md`.
* **Caption:** marks the table as exploratory. The pre-registered decision (INCONCLUSIVE) and the amendment-3 line are in `RESULTS_RECOG.md`.
