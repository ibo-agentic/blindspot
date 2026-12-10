BLIND AUDIT of the Llama judge on Qwen3-8B trivia answers (80 rows) -- how to label

File to label: qwen3_trivia_blind_audit.csv. Fill hand_label with exactly one of: correct / incorrect / ambiguous.
  correct   = the model answer IS a right answer to the question (same entity / fact as the gold or one of its forms; a true, more specific answer also counts)
  incorrect = wrong, or too vague to answer the question
  ambiguous = defensible either way (counts as NOT correct)
Judge only from the question, gold and aliases shown, plus your own knowledge. Every row is an answer the v2 alias grader marked WRONG and the LLM judge
accepted; the answering arm is hidden. DO NOT OPEN qwen3_trivia_blind_audit_KEY.csv before you have finished.

When done: py -3.14 runs_combined/mechanism/qwen3_trivia_audit.py score
Protocol: AUDIT_QWEN3_TRIVIA_PROTOCOL.md. Seed 20261210. Population (judge-only accepts, samples 9-16, 213 selected items): {'direct_think': 91, 'cot_nothink': 55}.
