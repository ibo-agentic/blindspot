# BlindSpot: Handover for a New Planning Chat

*Written 29 Nov 2026. Read this first, then use `FACTS_FOR_HANDOFF.md` for any exact number.*

---

## 0. How to use this file (for the new assistant)

- **This file** = the story, the framing, the decisions, the plan and how we work.
- **`FACTS_FOR_HANDOFF.md`** (on the user's laptop at `C:\projects\blindspot\runs_combined\FACTS_FOR_HANDOFF.md`, attached in the new chat) = every number with its source file. Claude Code checked it against the real files on 28 Nov 2026.
- **Rule:** never quote a number from memory. If it isn't in FACTS, ask the user to have Claude Code look it up.
- Background and earlier history (killed ideas, early results): project doc `claude/research-direction-log.md`. A plain-language explainer: `claude/blindspot-explained-easy.md`.

---

## 1. Status in one look

| Part | Status |
|---|---|
| Experiments | ✅ **All done.** No more GPU runs planned. |
| Robustness checks | ✅ Done (thresholds, non-completion, confounds, prompt test, K, temperature) |
| Pre-registered prompt test | ✅ Done. Verdict: **claim stands** |
| Section 3 (Results) draft | ✅ First draft in a Claude Doc: https://claude.ai/artifact/4bYv5RA4RZjCSuirAWUz7R |
| Intro, Method, Related work, Limits, Abstract | ⏳ **Next** |
| Target | **ACL 2027 via ARR, deadline 4 Jan 2027** (backup: TMLR) |

---

## 2. The story (what the paper says)

### One sentence
When an LLM gives the **same wrong answer in all 16 samples** (a *unanimous error*, which voting and self-consistency cannot see), chain-of-thought **breaks that wrong consensus on every task**, but it **repairs it (makes the right answer the majority) only for computational errors, not for missing knowledge**.

### The problem
Voting, self-consistency and disagreement-based uncertainty (semantic entropy) only help when samples disagree. Unanimous errors look maximally confident, so these methods are blind to them (the "1 − β ceiling", Chen 2026). We ask: **does thinking fix them, and when?**

### The key distinction
- **Broken** = the unanimous wrong answer falls apart.
- **Repaired** = the correct answer becomes the majority.

These are different. Prior work usually counts any change as a "fix". We show thinking almost always breaks the consensus but often doesn't repair it.

### The main findings (headline numbers; exact CIs in FACTS §4)
1. **Breaks everywhere:** "still unanimous-wrong" drops by **46 to 90 pp** in every cell, measured against fresh terse samples (the split-half control).
2. **Repair ladder:**
   - computing (code, strings, lists, GSM8K, CRUXEval): **+50 to +92 pp**
   - well-known facts (TriviaQA): **+24 to +27 pp** with the judge, +17 to +18 with v2
   - long-tail facts (PopQA): **+5 to +9 pp**

   The order holds in all 6 comparisons, both model families and both graders: computing − trivia ≈ +42 to +54 pp, trivia − PopQA ≈ +10 to +22 pp, all CIs above 0. The ordering test uses **no cutoff**.
3. **Better prompts don't close the gap (pre-registered):** recall prompts and Step-Back prompts were tested against a same-session cot. Best repair +31 pp; best lower CI of a gain over cot +1 pp. Step-Back is significantly *worse* on Qwen trivia. **A useful twist:** these prompts *raise average accuracy* (Qwen trivia 64% → 68%) but do not repair the confident errors, so average scores hide this.
4. **Same model, thinking on/off (Qwen3-8B):** code +90, GSM8K +94, trivia +36 (judge). The unanimous-wrong rate drops from about 26–29% to about 0–2% on code and math.
5. **Repair rises with fame (supporting evidence):** within PopQA, the odds of repair rise about **2.5× per 10× popularity** (judge; p = 0.003). Weaker under v2, and only 15 repaired items.
6. **Secondary, weak:** probe decodability and repair can come apart. GSM8K errors are barely decodable yet best repaired; Qwen trivia errors are decodable beyond the question text yet barely repaired. The across-cell correlation is about 0 (ρ ≈ −0.10, CI −0.62 to +0.55) and **depends on GSM8K** (drop it and ρ = +0.62). So it is **not** a main claim.
7. **Practical (simulation, secondary):** a policy of "think only on computing tasks" keeps **89–95%** of the always-think accuracy gain and saves **5–38%** of GPU time (FACTS §4.13).

### Interpretation (how we explain it)
Thinking can help a model **recall or compute** something it already has. It cannot **create a fact it never learned**. That's why repair goes computing > well-known facts > rare facts.

---

## 3. Framing decisions (already agreed; don't undo without reason)

- **A findings / analysis paper, not a new method.** The value is a careful answer to a practical question.
- **The ladder, not boxes.** SLIP / UNCOMPUTED / UNKNOWN are kept only as **descriptive labels**:
  - SLIP = decodable + repaired (code, strings, lists)
  - UNCOMPUTED = not decodable + repaired (GSM8K)
  - UNKNOWN = decodable + not repaired (PopQA)

  Trivia sits in between and moves with the grader. **Say openly that the taxonomy and the +40 / +20 cutoffs were set after Phase 2.** The threshold sensitivity check shows at most 1 cell changes box.
- **Main grader for trivia / PopQA = v2 + LLM judge** (Llama-3.1-8B, validated: kappa 0.82, false-accept 3.8%, self-bias +3.3 pp). v2 results go in the appendix as sensitivity rows.
- **The main fixability metric = "repaired"**, not "broken".
- **Only the prompt-test rule was pre-registered**; everything else is reported as exploratory but robust.
- **Wording rules (don't overclaim):**
  - Don't say the model "often admits it doesn't know". Only 6–13% of Llama's unfinished replies contain give-up phrases.
  - Don't say "decodability doesn't predict repair" as a law. Say "no detectable association; two clear dissociations".
  - On PopQA, the probe only matches the text-only baseline, so **don't claim the model internally "senses" PopQA errors**.
  - Qwen3 is still the Qwen family, so say **2 model families + a same-model thinking switch**, not 3 families.
- **Possible ACL theme hook:** the ACL 2027 special theme is "Homogenization and Knowledge Collapse in LLMs". Unanimous wrong answers are homogenized outputs, and the knowledge gap is the part thinking can't fix.

### Title ideas
- (working) *Slip, Uncomputed, or Unknown? What Thinking Does to Confident LLM Mistakes*
- (alternative, closer to the ladder framing) *Thinking Breaks Consensus but Repairs Only Computation: Chain-of-Thought and Unanimous LLM Errors*

---

## 4. Novelty (what's new vs prior work)

| Prior work | What it misses / what we add |
|---|---|
| Self-consistency / voting (Wang et al., 2022) | Blind to unanimous errors. We study exactly those. |
| Semantic entropy (Farquhar et al., 2024) | Zero disagreement looks safe. Same blind spot. |
| The 1 − β ceiling (Chen 2026, 2606.27288) | Shows the limit exists. We test whether thinking passes it, and when. |
| Error probes (e.g. Wang 2026, 2607.11414; Tan 2025, 2505.17656) | Usually stop at detection. We show detection ≠ repair, using placebo, text and output baselines. |
| Adaptive / "think when needed" (AdaCoT 2505.11896, Thinkless 2505.13379, Lewis-Lim 2025 2510.21007, Lu 2025 2505.15154, Sun 2026 2605.09252) | Optimise accuracy per token. They don't explain which kinds of errors thinking can fix. |
| Folk wisdom "CoT helps math more than facts" | We measure it on the hardest case (unanimous errors), with a regression-to-the-mean control, as a graded ladder linked to fact popularity, robust to better prompts. |

**Our five novelty points:**
1. a focus on the voting blind spot
2. break vs repair
3. the repair ladder plus the popularity link
4. better prompts raise average accuracy but don't repair confident errors
5. careful measurement: split-half control, three probe baselines, hand audit plus a validated judge, a same-model thinking switch

The citations in the table come from earlier literature rounds; **verify each one before putting it in the paper.**

---

## 5. Likely reviewer questions and our answers

| Question | Answer (see FACTS) |
|---|---|
| "Is it just your CoT prompt?" | Recall and Step-Back tested, pre-registered rule, claim stands (§4.12). The Qwen3 native thinking switch shows the same pattern (§4.3). |
| "Your cutoffs were chosen after seeing data." | 9 cutoff pairs, at most 1 cell changes; the ordering test uses no cutoff (§4.7, §4.4). |
| "Low knowledge repair = unfinished Llama outputs?" | Most unfinished replies stop on their own, not at the cap (64% / 87%); finished-only repair is still lower than computing (trivia +36, PopQA +7); Qwen low-valid ≤ 2% (§4.9). |
| "Computing vs knowledge differ in format and difficulty." | After controlling for error rate, the knowledge term is still about −48 pp (CI touches 0, only 5 knowledge cells); PopQA vs code have similar error rates but very different repair; popularity varies *within* PopQA (§4.8, §4.5). |
| "Is it only your toy tasks?" | GSM8K and CRUXEval are real benchmarks and behave the same; three of our computing tasks are synthetic, so state this. |
| "Grader noise?" | Hand audit of 150 rows (v2 misses about 1 in 3 "wrong" trivia answers); validated judge (kappa 0.82); self-bias check; v2 vs judge side by side (§5). |
| "Depends on K / temperature?" | The ordering is the same at K = 4 / 8 / 16 (§4.11). At T = 1.0 the UW share halves; computing repair is unchanged; trivia repair is lower but on only 19 items (§4.10). |
| "Only small models / 2 families." | True. State it as a limit. |
| "Regression to the mean?" | The split-half control: select on samples 1–8, compare against fresh terse 9–16 (§3 definitions). |

**Limits to state openly:**
- only 7–8B models, 2 families
- CRUXEval has few UW (21 / 40)
- Llama code has only 15 selected items
- T = 1.0 trivia rests on 19 items
- the decodability claim is weak
- probe coverage is strict-only
- Qwen vs Llama often use different terse prompt styles
- English entity QA only
- the taxonomy was set post hoc
- benchmark evidence only; the policy result is a simulation

---

## 6. Paper outline (ARR long paper, 8 pages + appendix)

1. **Introduction:** the voting blind spot, the question, break vs repair, the ladder, the prompt test, a short practical takeaway. Possible link to the ACL theme.
2. **Related work:** self-consistency and uncertainty; error probes and "knows more than it shows"; adaptive thinking; CoT for knowledge vs reasoning.
3. **Setup and method:** models, tasks, K = 16, T = 0.7, terse vs cot prompts, unanimous-wrong selection, the split-half control, broken / repaired, probes and baselines, grading (v2, judge validation).
4. **Results:**
   - 4.1 breaks everywhere
   - 4.2 the repair ladder (Figure: the repair ladder; Table 1: master table)
   - 4.3 popularity
   - 4.4 better prompts don't close the gap
   - 4.5 Qwen3 thinking on/off
   - 4.6 secondary: decodability vs repair (Figure: the scatter)
5. **Robustness:** graders, thresholds, non-completion, K, temperature, the confound regression.
6. **Practical implications:** the policy simulation; "think for computing, retrieve for facts"; "unanimous ≠ correct".
7. **Limitations.**
8. **Conclusion.**

**Appendix:** v2 tables, the hand audit and judge validation, full prompt-test table, run inventory, per-bin PopQA, secondary analyses (concentration, abstention, killer test, equal-power check).

**Figures already made:** `runs_combined/phase2/figures/decodability_vs_repair_main.{pdf,png}` (main) and `_v2` (appendix). The repair-ladder chart exists in the Section 3 Claude Doc and should be re-made as a PDF by Claude Code for the paper.

---

## 7. Writing status

- **Section 3 draft** (Claude Doc, link above) has:
  - 3.1 breaks everywhere
  - 3.2 the repair ladder (with chart, cutoff check, confound check)
  - 3.3 popularity
  - 3.4 secondary: decodability
  - 3.5 Qwen3
  - 3.6 better prompts
  - a checklist of numbers to re-check
- **To update in it:** align every number with FACTS §4. For example, Qwen3 trivia: use the v2+judge row (+36) and give v2 (+27) as the sensitivity value.
- **Not written yet:** Abstract, Introduction, Related work, Method, Robustness section, Practical implications, Limitations, Conclusion, Appendix.

---

## 8. Venue plan

- **First choice: ACL 2027 via ARR.** Submission deadline **4 Jan 2027**; conference in Kyoto, 17–22 Aug 2027. The likely outcome is **Findings**; Main is possible with sharp writing.
- **Check early:** the new ARR rule that **each submission must name one qualified person as its designated service contributor** (reviewer, AC, etc.). The user is an undergraduate, so a co-author may need to fill this role. The user plans **several ARR submissions** this cycle (BlindSpot plus other papers), so confirm the rule for each one.
- **Backup: TMLR.** It accepts if the claims are supported by evidence. A rejected ARR paper can go to TMLR.
- **TACL** is possible (Q1, higher bar). Don't submit to TACL and ARR at the same time.

---

## 9. Suggested timeline to 4 Jan 2027

| Week | Goal |
|---|---|
| 30 Nov – 6 Dec | Intro + Method + Related work (verify every citation) |
| 7 – 13 Dec | Results polished from FACTS; paper-quality figures and Table 1 (Claude Code) |
| 14 – 20 Dec | Robustness, Practical implications, Limitations, Appendix, Abstract |
| 21 – 27 Dec | Co-author review; trim to 8 pages; ACL Responsible NLP checklist; anonymize |
| 28 Dec – 3 Jan | Final read, anonymized code/data link, submit early (not on the last day) |

---

## 10. How we work

- **People and tools:**
  - **The user** decides and runs things.
  - **The planning chat** (the new assistant) guides and writes text.
  - **Claude Code** (on the user's laptop in `C:\projects\blindspot`) does all code, analysis, tables and figures.
  - **Kaggle** (T4 × 2, about 30 GPU h/week; a co-author's account was also used) runs GPU jobs. **No more GPU work is planned.**
- **User preferences:**
  - Casual, **direct, easy simple words**. The user is a newer researcher, so explain jargon.
  - Prompts meant for Claude Code go in a **copy-ready code block**.
  - **The user makes all git commits and pushes.** Claude / Claude Code must **never** be added as co-author, contributor or attribution.
  - Keep helping with the next step. Don't sign off with "good night", "sleep" or "do it tomorrow".
  - Don't bring the user's separate ISEC paper into BlindSpot discussions.
  - Be honest about weak spots. The user values knowing what a reviewer would attack.
- **Working pattern that worked well:**
  - Ask Claude Code to report numbers and file paths, and to **not commit**.
  - Check anything surprising before building on it.
  - Write decision rules **before** running a test.

---

## 11. Open items (from FACTS §8, plus notes)

- **The "size check" bug** that FACTS couldn't find: it was the **S2 notebook's dataset-check cell**, which used the first segment's item count (1319, from GSM8K) for CRUXEval (800 items). It was fixed in `make_notebook.py` / the notebook cell, not in `exp1.py`, so it isn't in the reports. Claude Code can add it to FACTS §7.1.
- **Not computed or incomplete:**
  - per-bin PopQA decodability
  - manual error-type coding (`error_taxonomy.csv`)
  - the killer test for Llama PopQA, Qwen code default and Qwen strings direct
  - router results
  - a CI for the computing-only Spearman
  - the 2048-token Llama re-run (decided: skip)
- **Unverified in FACTS:** the per-cell cot pairing and the 83-item code set at T = 1.0. Have Claude Code trace both before the camera-ready.
- **Don't mix** `runs_combined/headline.csv` (older default-prompt runs) with the Phase 2 master table.
- **Stray file** `style_comparison.csv` in the project root: the user can delete it.

---

## 12. First message to paste into the new chat

> I'm continuing my BlindSpot paper (unanimous LLM errors: chain-of-thought breaks wrong consensus everywhere but repairs only computational errors). All experiments are done. Attached: `blindspot-handover.md` (story, framing, decisions, plan) and `FACTS_FOR_HANDOFF.md` (every verified number). The target is ARR for ACL 2027, deadline 4 Jan 2027. The Section 3 results draft is at https://claude.ai/artifact/4bYv5RA4RZjCSuirAWUz7R. Please read both files, then help me write the Introduction and Method next. Use easy words and give any prompts for Claude Code in code blocks.
