UNREPAIRED-ANSWER AUDIT (100 rows: 50 trivia, 50 PopQA) -- how to label

File to label: unrepaired_audit.csv. Every row is an item that one model, under its terse prompt, answered unanimously wrong on
samples 1-8 (v2+judge grader) and that the same model's chain-of-thought did NOT repair (cot samples 9-16 do not give the gold a
strict majority). Columns: question, gold (+ accepted aliases), final_cot_answer (the answer line of the cot majority answer),
cot_reply (one full cot reply that ends in that majority answer). Which model wrote it is hidden.

Fill failure_type with exactly ONE of these six values:
  gold_outdated_or_wrong     the model's answer is correct today, or the dataset's gold answer is wrong (a gold/dataset problem,
                             not a model failure)
  grader_miss                the final answer is a correct form of the gold that the grader and the judge did not accept
  gold_mentioned_not_chosen  the gold (or an accepted form) appears in the reply, but the reply picks something else
  refusal_or_unsure          the reply says it does not know / cannot determine / refuses, or gives no usable answer
  confident_wrong_fact       the reply reasons to a specific wrong entity / fact and states it without hedging
  other                      anything else (write a word in a notes column if you add one)

WHEN TWO (OR MORE) APPLY, the one HIGHER in this precedence order wins:
  1. gold_outdated_or_wrong   (if the gold itself is outdated or wrong, the row is not a model failure, whatever else applies)
  2. grader_miss              (a correct answer is never a model failure, even if the reply also hedges or names other candidates)
  3. gold_mentioned_not_chosen (wins over hedging and over a confident wrong answer: the point is that the gold was available)
  4. refusal_or_unsure
  5. confident_wrong_fact
  6. other
Examples: the reply mentions the gold, then confidently picks another name -> gold_mentioned_not_chosen. The reply hedges and gives a
correct paraphrase of the gold -> grader_miss. The model names the current office-holder and the gold is a former one ->
gold_outdated_or_wrong.
(Changed 2026-11-29: the sixth type was added, and this explicit order replaces the earlier "first in the list" rule, under which
confident_wrong_fact would have hidden gold_mentioned_not_chosen. The CSV rows were not changed.)

DO NOT OPEN unrepaired_audit_KEY.csv before you have finished (it has the model, cell, cot statistics and the automatic
gold-in-reasoning flag, which would bias you).

Made by gold_presence.py (seed 20261129): 25 unrepaired selected items per model (Llama-3.1-8B, Qwen2.5-7B) and task (trivia, PopQA);
Qwen2.5 trivia items are drawn from the union of its default- and direct-prompt selections (they share one cot run), one row per item.
