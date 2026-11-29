BLIND PopQA AUDIT (100 rows) -- how to label

File to label: popqa_blind_audit.csv. Fill hand_label with exactly one of:
  correct    = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms;
               a true, more specific answer that implies the gold also counts)
  incorrect  = the model answer is wrong, or too vague to answer the question
  ambiguous  = defensible either way (question ill-posed, gold questionable, answer partly right)
Judge only from the question, gold and aliases shown, plus your own knowledge (looking things up is fine). Do not edit any other column.

Every row is an answer the v2 alias grader marked WRONG. Half of the rows were accepted by the LLM judge and half rejected,
and they come from two answer models; which is which is hidden. The rows are shuffled.

DO NOT OPEN popqa_blind_audit_KEY.csv (or popqa_blind_audit_strata.json) before you have finished labelling.

When done:  python runs_combined/checks/score_popqa_blind_audit.py
(reweights the 4 strata to their population sizes; reports judge precision, false-accept / false-reject rates and kappa with
stratified-bootstrap 95% CIs, overall and per answer model; ambiguous counted as not correct, plus a sensitivity with ambiguous = correct).

Made by make_popqa_blind_audit.py (seed 20261129); population and sampling described in its docstring.
