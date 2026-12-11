# EXPLORATORY: LiveCodeBench break and repaired CI (Qwen2.5-7B-Instruct, amendment 6 cell)

Not a registered quantity (amendment 6 registers repaired and the H3 gap only). No frozen file changed. Script: `runs_combined/mechanism/lcb_break_EXPLORATORY.py` (reuses the frozen `lcb_analysis.py` read-only). Runs: `runs_combined\lcb_full\runs_LCB` (terse `direct`, `cot`).

Split-half as amendment 6 / the master table: selected = unanimous-wrong on terse samples 1-8 (strict, execution); control = terse samples 9-16; CoT = cot samples 9-16; fates `exp1._fate` (>= 6 of 8 valid). Break = still-UW share (CoT) minus still-UW share (control), negative = consensus broke. Repaired = maj-correct share (CoT) minus (control).

Bootstrap: 88 LiveCodeBench problems (`question_id`) resampled with replacement, selection re-applied, 2000 draws, fresh generator seed 0, percentile 95%. The frozen H3 CI interleaved trivia draws in the same generator, so these draws differ from the H3 draws.

Check: repaired reproduces `RESULTS_LCB.md:13` (+51.1 pp, 88 selected): **yes** (+51.1364 pp).

| cell | n selected | still-UW CoT % | still-UW control % | break pp [95% CI] | maj-correct CoT % | maj-correct control % | repaired pp [95% CI] |
|---|---:|---:|---:|---|---:|---:|---|
| Qwen2.5-7B-Instruct LiveCodeBench (direct -> cot) | 88 | 1.1% | 70.5% | -69.3 [-79.6, -57.6] | 51.1% | 0.0% | +51.1 [+39.2, +62.3] |
