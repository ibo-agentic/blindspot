Unsealed 2026-12-05 after audit; Part A applies.
# SEALED: 2Wiki mixed task, full-run results

**Do not read before the blind audit (`mixed_blind_audit.csv`) is labelled.** This file contains the H1 / H2 verdicts, repaired values and differences.
After labelling, run `py -3.14 runs_combined/mechanism/score_mixed_blind_audit.py`; the primary grader it names selects which part below is the result.

Produced 2026-12-05 by the frozen `mixed_analysis.py`, run twice on the same data:

* **Part A** applies if the audit makes **v2+judge** primary (run without an audit file; the script's text calls this provisional).
* **Part B** applies if the audit makes **v2** primary. It was run with a **placeholder** audit file (`weighted_false_accept = 1.0`) only to make v2 the main grader. The "100.0%" in its G2 line is that placeholder, **not an audit result**.

Each part holds both graders' raw rows; the verdicts, finished-only and lenient rows follow that part's main grader.


---

# Part A: v2+judge as main grader

# Mixed task: results (amendment 5)

* **H1 (primary): SUPPORTS** (Llama valid: terse 78.6%, cot 75.4%)
* **H2 (secondary): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)** (Llama valid: terse 78.6%, cot 75.4%)
* Main grader: **v2+judge** (no audit result given: the main grader is v2+judge PROVISIONALLY), strict parsing; the other grader is a sensitivity row.
* Models evaluated: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct (both-models). (Llama valid: terse 78.6%, cot 75.4%)

## Valid samples (strict parsing)
* Qwen2.5-7B-Instruct: terse 100.0%, cot 99.4%
* Llama-3.1-8B-Instruct: terse 78.6%, cot 75.4%

## Gates
* G1 reasoning check (amendment 4): PASS
  * Qwen2.5-7B-Instruct: {'n_replies': 15872, 'median_tokens': 70.0, 'share_ge40_before_answer': 0.7956, 'share_answer_only': 0.0, 'pass': True}
  * Llama-3.1-8B-Instruct: {'n_replies': 6400, 'median_tokens': 138.0, 'share_ge40_before_answer': 0.9977, 'share_answer_only': 0.0, 'pass': True} (Llama valid: terse 78.6%, cot 75.4%)
* G3 selected items per model (>= 30 needed): Qwen2.5-7B-Instruct 670; Llama-3.1-8B-Instruct 166 (Llama valid: terse 78.6%, cot 75.4%)

## Grader v2 (sensitivity); raw rule outcomes before the gates
* selected per model: Qwen2.5-7B-Instruct 821; Llama-3.1-8B-Instruct 207 (Llama valid: terse 78.6%, cot 75.4%)
* H1 (grader v2): SUPPORTS
  * difference both-known minus not-both-known: pooled +21.0 pp [+5.7, +38.0] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 35, 'not_both_known': 870, 'untagged_selected': 123, 'selected': 1028} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 14, 'not_both_known': 709, 'untagged_selected': 98, 'selected': 821}; repaired both known +21.4, not both known +4.1, D +17.3 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 21, 'not_both_known': 161, 'untagged_selected': 25, 'selected': 207}; repaired both known +33.3, not both known +8.7, D +24.6 pp (Llama valid: terse 78.6%, cot 75.4%)
* H2 (grader v2): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
  * pooled repaired: trivia +17.7, mixed +8.9, computing +70.5 pp (Llama valid: terse 78.6%, cot 75.4%)
  * G_T = mixed - trivia: -8.8 pp [-13.4, -4.1]; G_C = computing - mixed: +61.6 pp [+55.9, +67.8] (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: trivia +18.5, mixed +5.2, computing +68.9; order BROKEN
  * Llama-3.1-8B-Instruct: trivia +16.9, mixed +12.6, computing +72.1; order BROKEN (Llama valid: terse 78.6%, cot 75.4%)

## Grader v2+judge (MAIN); raw rule outcomes before the gates
* selected per model: Qwen2.5-7B-Instruct 670; Llama-3.1-8B-Instruct 166 (Llama valid: terse 78.6%, cot 75.4%)
* H1 (grader v2+judge): SUPPORTS
  * difference both-known minus not-both-known: pooled +27.0 pp [+13.8, +40.7] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 53, 'not_both_known': 686, 'untagged_selected': 97, 'selected': 836} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 28, 'not_both_known': 564, 'untagged_selected': 78, 'selected': 670}; repaired both known +35.7, not both known +11.0, D +24.7 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 25, 'not_both_known': 122, 'untagged_selected': 19, 'selected': 166}; repaired both known +40.0, not both known +10.7, D +29.3 pp (Llama valid: terse 78.6%, cot 75.4%)
* H2 (grader v2+judge): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
  * pooled repaired: trivia +26.8, mixed +15.2, computing +70.5 pp (Llama valid: terse 78.6%, cot 75.4%)
  * G_T = mixed - trivia: -11.6 pp [-18.9, -4.2]; G_C = computing - mixed: +55.4 pp [+49.1, +62.0] (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: trivia +26.4, mixed +12.8, computing +68.9; order BROKEN
  * Llama-3.1-8B-Instruct: trivia +27.1, mixed +17.5, computing +72.1; order BROKEN (Llama valid: terse 78.6%, cot 75.4%)

## Sensitivity: finished-only repaired (selected items whose cot fate is not low_valid; control on the same items)
* selected per model: Qwen2.5-7B-Instruct 669; Llama-3.1-8B-Instruct 129 (Llama valid: terse 78.6%, cot 75.4%)
* H1 verdict after the gates: SUPPORTS
* H2 verdict after the gates: FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
* H1 (finished-only, raw): SUPPORTS
  * difference both-known minus not-both-known: pooled +28.2 pp [+14.1, +42.4] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 50, 'not_both_known': 658, 'untagged_selected': 90, 'selected': 798} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 28, 'not_both_known': 563, 'untagged_selected': 78, 'selected': 669}; repaired both known +35.7, not both known +11.0, D +24.7 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 22, 'not_both_known': 95, 'untagged_selected': 12, 'selected': 129}; repaired both known +45.5, not both known +13.7, D +31.8 pp (Llama valid: terse 78.6%, cot 75.4%)
* H2 (finished-only, raw): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
  * pooled repaired: trivia +31.2, mixed +17.7, computing +70.7 pp (Llama valid: terse 78.6%, cot 75.4%)
  * G_T = mixed - trivia: -13.6 pp [-22.2, -5.0]; G_C = computing - mixed: +53.1 pp [+46.6, +59.9] (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: trivia +26.9, mixed +12.9, computing +68.9; order BROKEN
  * Llama-3.1-8B-Instruct: trivia +35.6, mixed +22.5, computing +72.6; order BROKEN (Llama valid: terse 78.6%, cot 75.4%)

## Exploratory: lenient parsing of the stored replies (no outcome; selection unchanged)
* Qwen2.5-7B-Instruct: lenient valid terse 100.0%, cot 99.9%; repaired +12.8 pp (Llama valid: terse 78.6%, cot 75.4%)
* Llama-3.1-8B-Instruct: lenient valid terse 99.8%, cot 75.8%; repaired +17.5 pp (Llama valid: terse 78.6%, cot 75.4%)
  * difference both-known minus not-both-known: pooled +26.2 pp [+13.4, +39.7] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 57, 'not_both_known': 682, 'untagged_selected': 97, 'selected': 836} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 28, 'not_both_known': 564, 'untagged_selected': 78, 'selected': 670}; repaired both known +35.7, not both known +11.0, D +24.7 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 29, 'not_both_known': 118, 'untagged_selected': 19, 'selected': 166}; repaired both known +37.9, not both known +10.2, D +27.8 pp (Llama valid: terse 78.6%, cot 75.4%)

## Items
* Qwen2.5-7B-Instruct: {'n_terse': 6778, 'n_cot': 992, 'untagged_template': 98, 'pool_sha256': 'a9d4e01adbdcf46203397d27b486075c4703e4e59d425dbb931e585d6f8be119', 'system_in_user': False}
* Llama-3.1-8B-Instruct: {'n_terse': 6778, 'n_cot': 400, 'untagged_template': 25, 'pool_sha256': 'a9d4e01adbdcf46203397d27b486075c4703e4e59d425dbb931e585d6f8be119', 'system_in_user': False} (Llama valid: terse 78.6%, cot 75.4%)


---

# Part B: v2 as main grader (placeholder audit value)

# Mixed task: results (amendment 5)

* **H1 (primary): SUPPORTS** (Llama valid: terse 78.6%, cot 75.4%)
* **H2 (secondary): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)** (Llama valid: terse 78.6%, cot 75.4%)
* Main grader: **v2** (weighted false-accept 100.0% > 10%: main grader v2), strict parsing; the other grader is a sensitivity row.
* Models evaluated: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct (both-models). (Llama valid: terse 78.6%, cot 75.4%)

## Valid samples (strict parsing)
* Qwen2.5-7B-Instruct: terse 100.0%, cot 99.4%
* Llama-3.1-8B-Instruct: terse 78.6%, cot 75.4%

## Gates
* G1 reasoning check (amendment 4): PASS
  * Qwen2.5-7B-Instruct: {'n_replies': 15872, 'median_tokens': 70.0, 'share_ge40_before_answer': 0.7956, 'share_answer_only': 0.0, 'pass': True}
  * Llama-3.1-8B-Instruct: {'n_replies': 6400, 'median_tokens': 138.0, 'share_ge40_before_answer': 0.9977, 'share_answer_only': 0.0, 'pass': True} (Llama valid: terse 78.6%, cot 75.4%)
* G3 selected items per model (>= 30 needed): Qwen2.5-7B-Instruct 821; Llama-3.1-8B-Instruct 207 (Llama valid: terse 78.6%, cot 75.4%)

## Grader v2 (MAIN); raw rule outcomes before the gates
* selected per model: Qwen2.5-7B-Instruct 821; Llama-3.1-8B-Instruct 207 (Llama valid: terse 78.6%, cot 75.4%)
* H1 (grader v2): SUPPORTS
  * difference both-known minus not-both-known: pooled +21.0 pp [+5.7, +38.0] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 35, 'not_both_known': 870, 'untagged_selected': 123, 'selected': 1028} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 14, 'not_both_known': 709, 'untagged_selected': 98, 'selected': 821}; repaired both known +21.4, not both known +4.1, D +17.3 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 21, 'not_both_known': 161, 'untagged_selected': 25, 'selected': 207}; repaired both known +33.3, not both known +8.7, D +24.6 pp (Llama valid: terse 78.6%, cot 75.4%)
* H2 (grader v2): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
  * pooled repaired: trivia +17.7, mixed +8.9, computing +70.5 pp (Llama valid: terse 78.6%, cot 75.4%)
  * G_T = mixed - trivia: -8.8 pp [-13.4, -4.1]; G_C = computing - mixed: +61.6 pp [+55.9, +67.8] (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: trivia +18.5, mixed +5.2, computing +68.9; order BROKEN
  * Llama-3.1-8B-Instruct: trivia +16.9, mixed +12.6, computing +72.1; order BROKEN (Llama valid: terse 78.6%, cot 75.4%)

## Grader v2+judge (sensitivity); raw rule outcomes before the gates
* selected per model: Qwen2.5-7B-Instruct 670; Llama-3.1-8B-Instruct 166 (Llama valid: terse 78.6%, cot 75.4%)
* H1 (grader v2+judge): SUPPORTS
  * difference both-known minus not-both-known: pooled +27.0 pp [+13.8, +40.7] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 53, 'not_both_known': 686, 'untagged_selected': 97, 'selected': 836} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 28, 'not_both_known': 564, 'untagged_selected': 78, 'selected': 670}; repaired both known +35.7, not both known +11.0, D +24.7 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 25, 'not_both_known': 122, 'untagged_selected': 19, 'selected': 166}; repaired both known +40.0, not both known +10.7, D +29.3 pp (Llama valid: terse 78.6%, cot 75.4%)
* H2 (grader v2+judge): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
  * pooled repaired: trivia +26.8, mixed +15.2, computing +70.5 pp (Llama valid: terse 78.6%, cot 75.4%)
  * G_T = mixed - trivia: -11.6 pp [-18.9, -4.2]; G_C = computing - mixed: +55.4 pp [+49.1, +62.0] (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: trivia +26.4, mixed +12.8, computing +68.9; order BROKEN
  * Llama-3.1-8B-Instruct: trivia +27.1, mixed +17.5, computing +72.1; order BROKEN (Llama valid: terse 78.6%, cot 75.4%)

## Sensitivity: finished-only repaired (selected items whose cot fate is not low_valid; control on the same items)
* selected per model: Qwen2.5-7B-Instruct 820; Llama-3.1-8B-Instruct 161 (Llama valid: terse 78.6%, cot 75.4%)
* H1 verdict after the gates: SUPPORTS
* H2 verdict after the gates: FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
* H1 (finished-only, raw): SUPPORTS
  * difference both-known minus not-both-known: pooled +23.7 pp [+7.4, +42.2] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 31, 'not_both_known': 835, 'untagged_selected': 115, 'selected': 981} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 14, 'not_both_known': 708, 'untagged_selected': 98, 'selected': 820}; repaired both known +21.4, not both known +4.1, D +17.3 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 17, 'not_both_known': 127, 'untagged_selected': 17, 'selected': 161}; repaired both known +41.2, not both known +11.0, D +30.2 pp (Llama valid: terse 78.6%, cot 75.4%)
* H2 (finished-only, raw): FAILS-low (G_T <= 0: mixed is no more repairable than trivia, i.e. it behaves like knowledge)
  * pooled repaired: trivia +19.4, mixed +10.7, computing +70.7 pp (Llama valid: terse 78.6%, cot 75.4%)
  * G_T = mixed - trivia: -8.8 pp [-14.2, -3.3]; G_C = computing - mixed: +60.0 pp [+54.1, +66.4] (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: trivia +18.7, mixed +5.2, computing +68.9; order BROKEN
  * Llama-3.1-8B-Instruct: trivia +20.2, mixed +16.1, computing +72.6; order BROKEN (Llama valid: terse 78.6%, cot 75.4%)

## Exploratory: lenient parsing of the stored replies (no outcome; selection unchanged)
* Qwen2.5-7B-Instruct: lenient valid terse 100.0%, cot 99.9%; repaired +5.2 pp (Llama valid: terse 78.6%, cot 75.4%)
* Llama-3.1-8B-Instruct: lenient valid terse 99.8%, cot 75.8%; repaired +12.6 pp (Llama valid: terse 78.6%, cot 75.4%)
  * difference both-known minus not-both-known: pooled +23.6 pp [+9.4, +39.9] (Llama valid: terse 78.6%, cot 75.4%)
  * counts pooled: {'both_known': 41, 'not_both_known': 864, 'untagged_selected': 123, 'selected': 1028} (Llama valid: terse 78.6%, cot 75.4%)
  * Qwen2.5-7B-Instruct: {'both_known': 14, 'not_both_known': 709, 'untagged_selected': 98, 'selected': 821}; repaired both known +21.4, not both known +4.1, D +17.3 pp (Llama valid: terse 78.6%, cot 75.4%)
  * Llama-3.1-8B-Instruct: {'both_known': 27, 'not_both_known': 155, 'untagged_selected': 25, 'selected': 207}; repaired both known +37.0, not both known +7.1, D +29.9 pp (Llama valid: terse 78.6%, cot 75.4%)

## Items
* Qwen2.5-7B-Instruct: {'n_terse': 6778, 'n_cot': 992, 'untagged_template': 98, 'pool_sha256': 'a9d4e01adbdcf46203397d27b486075c4703e4e59d425dbb931e585d6f8be119', 'system_in_user': False}
* Llama-3.1-8B-Instruct: {'n_terse': 6778, 'n_cot': 400, 'untagged_template': 25, 'pool_sha256': 'a9d4e01adbdcf46203397d27b486075c4703e4e59d425dbb931e585d6f8be119', 'system_in_user': False} (Llama valid: terse 78.6%, cot 75.4%)
