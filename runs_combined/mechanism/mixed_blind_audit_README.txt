BLIND AUDIT of the Llama judge on the mixed task (60 rows) -- how to label

File to label: mixed_blind_audit.csv. Fill hand_label with exactly one of: correct / incorrect / ambiguous.
  correct   = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms; a true, more specific answer also counts)
  incorrect = wrong, or too vague to answer the question
  ambiguous = defensible either way
Judge only from the question, gold and aliases shown, plus your own knowledge. Every row is an answer the v2 alias grader marked WRONG. Half were accepted by the
LLM judge, half rejected; the answering model is hidden. DO NOT OPEN mixed_blind_audit_KEY.csv or the strata file before you have finished.

When done: python runs_combined/mechanism/mixed_audit.py score --labels mixed_blind_audit.csv --key mixed_blind_audit_KEY.csv --strata mixed_blind_audit_strata.json
Seed 20261202. Rule: weighted false-accept > 10% -> v2 is the main grader for the mixed task, v2+judge the sensitivity row.
