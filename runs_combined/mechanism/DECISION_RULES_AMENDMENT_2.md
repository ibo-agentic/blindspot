# DECISION RULES: amendment 2 (trivia foils of the same answer type)

Written 2026-11-29, **before any GPU run** of the recognition test.
* `DECISION_RULES.md` (sha256 `66c61c9419fe27ea…`) and `DECISION_RULES_AMENDMENT_1.md` (sha256 `08272bbabfd9eeb7…`) are **unchanged**.
* This amendment's own sha256 and time are in `DECISION_RULES_AMENDMENT_2.sha256.txt`.

## What changed

1. **Answer type of every gold.** Every trivia and PopQA gold of the item lists is tagged with an answer type (`make_recognition_items.py`, `tag_types`).
   * **Tagger:** spaCy 3.8.18 with `en_core_web_sm` 3.8.0 NER, run on the gold string. All-uppercase golds (common in TriviaQA) are title-cased first.
   * **Mapping from NER labels:**

     | type | NER labels |
     |---|---|
     | PERSON | PERSON |
     | GPE/LOC | GPE, LOC |
     | ORG | ORG |
     | DATE | DATE |
     | CARDINAL/QUANTITY | CARDINAL, QUANTITY |
     | NORP | NORP |
     | WORK_OF_ART | WORK_OF_ART |
     | EVENT | EVENT |

     If several entities are found, the one covering the most characters wins. Other NER labels (TIME, MONEY, PERCENT, ORDINAL, FAC, PRODUCT, LANGUAGE, LAW) are not mapped.
   * **Fallback** when no mapped entity is found:
     * a year / decade / century (regex) → DATE;
     * digits or number words only → CARDINAL/QUANTITY;
     * otherwise **other**.
2. **Trivia foil.**
   * **Rule:** the gold of the most similar other trivia question (TF-IDF cosine on the question text, as in amendment 1) among items with the **same answer type** and a normalized gold that is not an accepted form of this item's gold and not the model's wrong answer.
   * **What it replaces:** amendment 1's numeric / text kind. The type `other` is a type like any other: an `other` gold gets an `other` foil.
3. **PopQA foils are unchanged:** byte-identical candidates and foil item ids, checked for all 616 PopQA items.
4. **Decision and thresholds are unchanged.** `recognition_analysis.py` gains a reported-only table, the gold-vs-foil win rate by answer type per task (sanity set and selected items). It is not part of the decision.

## Why

* Amendment 1 picked foils from similar questions, but the most similar question often asks for a different kind of answer (`foil_examples.txt`):
  * BICYCLE vs "Fruit";
  * Australia vs "Matthew Pinsent";
  * 1958 vs "Six".
* A foil of a different type is easy to reject, so trivia foils stayed easier than PopQA foils, whose foils share the property. Requiring the same answer type makes the trivia foils more comparable to the PopQA ones.

## Result of the change (measured before any run; `foil_amend2_report.txt`, `foil_examples_v2.txt`)

* **Trivia foils changed vs amendment 1:** 414 of 669 (61.9%). All 669 trivia foils now share the gold's answer type.
* **Trivia answer types** over the 611 distinct items:

  | type | items | share |
  |---|---|---|
  | other | 228 | 37% |
  | PERSON | 151 | 25% |
  | GPE/LOC | 111 | 18% |
  | ORG | 61 | 10% |
  | CARDINAL/QUANTITY | 27 | 4% |
  | DATE | 25 | 4% |
  | NORP | 6 | 1% |
  | EVENT | 1 | 0% |
  | WORK_OF_ART | 1 | 0% |

  Sources: NER 380, regex 3. **Fallback to `other`: 228 (37.3%).**
* **PopQA types** (tagged; foils not affected): PERSON 37%, other 30%, GPE/LOC 24%, ORG 7%, NORP 2%, WORK_OF_ART 0%.

## Known limitations (visible in `foil_examples_v2.txt`)

* **NER on an isolated answer string is noisy.** Examples:
  * TRUMPET tagged GPE/LOC;
  * "The Mystery of Edwin Drood" tagged PERSON;
  * ART NOUVEAU tagged PERSON;
  * 'CHALLENGER' tagged ORG.
* **The `other` type is broad:** 37% of trivia golds fall back to it, so "same type" is weak for those items (e.g. Chili Pepper vs "Staines").
* **Effect:** the reported-only foil-difficulty check (amendment 1) and the per-type table measure how far the trivia and PopQA foils still differ. Neither changes the decision.

## Files affected

* `make_recognition_items.py` → `recognition_items.json`, `foil_examples_v2.txt`. `foil_examples.txt` is kept as the amendment-1 record.
* `compare_foils_amend2.py` → `foil_amend2_report.txt`
* `recognition_analysis.py` (reported-only per-type table) and `test_mechanism.py`
* `ANALYSIS_SCRIPTS.sha256.txt`
* `exp1_RECOG.ipynb` (regenerated alone)
