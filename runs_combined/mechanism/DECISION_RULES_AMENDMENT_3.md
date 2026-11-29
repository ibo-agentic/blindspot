# DECISION RULES: amendment 3 (interpretation rule for foil difficulty)

Written 2026-11-29, **before any GPU run** of the recognition test.
* **No earlier rule is changed:** `DECISION_RULES.md` (sha256 `66c61c9419fe27ea…`), `DECISION_RULES_AMENDMENT_1.md` (`08272bbabfd9eeb7…`) and `DECISION_RULES_AMENDMENT_2.md` (`53adb79934e2a05e…`) are unchanged.
* The decision of DECISION_RULES.md section 1 is still computed and printed exactly as before.
* This amendment only **adds an interpretation rule**. Its own sha256 and time are in `DECISION_RULES_AMENDMENT_3.sha256.txt`.

## Added interpretation rule (as decided)

"If the foil-difficulty check shows the always-correct gold-vs-foil win rate on trivia exceeds PopQA by more than 10 pp with a 95% CI above 0, the trivia-based decision is reported as confounded by foil difficulty, and the within-PopQA contrast (unrepaired vs always-correct, identical foil construction) is reported as the main recognition evidence."

## Operational definitions

* **Foil-difficulty check:** the reported-only check (a) of amendment 1.
  * D = win rate(always-correct, trivia) − win rate(always-correct, PopQA), gold vs foil, pooled over both models.
  * 95% CI: percentile item bootstrap within each set × model block, 10,000 draws, seed 0 (`recognition_analysis.py`, `reported_checks`).
* **Condition:** D > 0.10 (point estimate) **and** CI lower bound > 0.
* **If the condition holds,** an extra verdict line is printed after the unchanged decision. It says that:
  * the trivia-based decision is **confounded by foil difficulty**;
  * the **main recognition evidence** is the within-PopQA contrast: win rate(PopQA unrepaired) − win rate(PopQA always-correct), with its 95% CI (check (b) of amendment 1), printed on the same line.
* **If the condition does not hold,** the extra line says that no foil-difficulty confound was found and that the decision of section 1 stands as the main result.
* **Sanity:** if the sanity check of section 1 fails (NOT INTERPRETED), the extra line is still printed, for information.

## Why

* The section-1 decision compares PopQA-unrepaired with trivia-repaired, which use different foil constructions (PopQA: same property; trivia: most similar question of the same answer type, amendments 1 and 2).
* The examples written before the run (`foil_examples.txt`, `foil_examples_v2.txt`) show that trivia foils may still be easier. If they are, the trivia side of the gap is inflated.
* The within-PopQA contrast uses one and the same foil construction for both groups, so it is not affected by this confound.

## Files affected

* `recognition_analysis.py`: `amendment3()` and the extra verdict line; the decision code is unchanged.
* `test_mechanism.py`
* `ANALYSIS_SCRIPTS.sha256.txt`
* `exp1_RECOG.ipynb` (regenerated alone; it prints this amendment's hash too)
