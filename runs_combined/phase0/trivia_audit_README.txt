Fill `hand_label` with exactly one of: correct / incorrect / ambiguous.
  correct   = the model's answer IS a right answer to the question although our alias match called it wrong (grader false negative)
  incorrect = the model's answer is wrong
  ambiguous = defensible either way (too general / too specific / question ill-posed)
Then run:  python exp1.py grader_sensitivity --roots <runs> --labels trivia_audit.csv --out <dir>
Strata: terse_unanimous_wrong, cot_persisting (still not majority-correct under cot), random_wrong (terse majority graded wrong).
