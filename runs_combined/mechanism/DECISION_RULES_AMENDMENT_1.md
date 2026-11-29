# DECISION RULES: amendment 1 (recognition test foils)

Written 2026-11-29, **before any GPU run** of the recognition test.
* `DECISION_RULES.md` is **unchanged**: sha256 `66c61c9419fe27ea803c5f857bbf558c1220973c866effcff9a2842fae48f6af`, still matching `DECISION_RULES.sha256.txt`.
* This amendment's own sha256 and modification time are recorded in `DECISION_RULES_AMENDMENT_1.sha256.txt`.

## What changed

1. **Trivia foil.**
   * **Before** (DECISION_RULES.md, operational definitions): a random other trivia item of the same numeric / text kind.
   * **Now:** the gold of the **most similar other trivia question**. The candidate must:
     * be another item in the same item list;
     * have a normalized gold that is not an accepted form of this item's gold (normalized gold value and v2 aliases);
     * have a normalized gold that differs from the model's own wrong answer;
     * be of the same numeric / text kind.
   * **Similarity:** TF-IDF cosine on the question text (the `Question:` line).
     * `sklearn` `TfidfVectorizer(stop_words="english")`, otherwise default settings.
     * Fitted on the questions of the 2000-item trivia list of the run (the same list for both models).
     * Cosine = dot product of the L2-normalized rows. The most similar valid candidate is taken; ties are broken by item id.
   * **Code:** `make_recognition_items.py` (`trivia_neighbours`, `foil_for`).
2. **PopQA foil: unchanged** (a random item with the same property, seed 0). The new code consumes the same random draws as before, so **every PopQA foil is identical** to the pre-amendment `recognition_items.json` (616 of 616 checked). Golds, wrong answers and prompts are identical for all 1,285 items; only the 669 trivia foils changed.
3. **Two reported-only checks added** (in `recognition_analysis.py`, `reported_checks`). They are **not** part of the decision; the decision rule and its thresholds are unchanged.
   * **(a) Foil difficulty:** the gold-vs-foil win rate on the always-correct (sanity) set, per task (trivia, PopQA), each with a 95% item-bootstrap CI, and the difference trivia − PopQA with its CI.
   * **(b) Within PopQA:** the gold-vs-foil win rate of the unrepaired selected items vs the always-correct items, and the difference with its CI.

## Why

* **The problem:** the trivia foils were easier than the PopQA foils. A random trivia gold is usually unrelated to the question (any entity of any type), so the gold beats it trivially. A PopQA foil has the same property (e.g. another director, another city of birth) and is a plausible answer.
* **The consequence:** the decision compares PopQA-unrepaired with trivia-repaired. Unequal foil difficulty would inflate the trivia win rate and bias the gap toward "supports missing knowledge".
* **The fix:** a foil drawn from a similar trivia question makes the two tasks' foils more comparable. Check (a) measures how far they still differ.

## Known limitation (visible in `foil_examples.txt`, written before any run)

* The most similar question by TF-IDF does not always ask for the same type of answer. Examples:
  * "Derailleur systems … what type of device?" BICYCLE vs foil "Fruit";
  * "only country in the southern hemisphere …" Australia vs foil "Matthew Pinsent";
  * 1958 vs "Six" (both numeric).
* Similarities are mostly 0.15-0.35. The trivia foils may therefore still be easier than the PopQA foils. Check (a) reports this; it does not change the decision.

## Files affected

* `make_recognition_items.py` → `recognition_items.json`, `foil_examples.txt`
* `recognition_analysis.py` (reported-only checks)
* `test_mechanism.py`
* `exp1_RECOG.ipynb` (regenerated alone, with `NB_ONLY=exp1_RECOG.ipynb`)
