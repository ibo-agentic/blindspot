# EXPLORATORY: judge at selection only (a bound on how much of the v2+judge effect comes from the judge's CoT / control accepts)

Nothing here changes a frozen file, label or result. Zero GPU. Recomputed from the stored replies.

**Variants** (all: select on terse t1-t8 unanimous-wrong; control = terse t9-t16; CoT = c9-c16; fates `exp1._fate`, exp1.py:2822-2832; `split_half_arrays`, exp1.py:2841-2848):
* **frozen v2+judge**: selection, control and CoT all graded v2 + judge-accepted answers (as printed in the frozen tables).
* **judge at selection only**: selection (t1-t8) graded v2+judge; control (t9-t16) and CoT (c9-c16) graded **v2 only**. The selected items are exactly those of the frozen v2+judge row; only their outcomes lose the judge's accepts, on both arms.
* **plain v2**: everything graded v2 (no judge).

**Break** = still-UW share under CoT minus under control (negative = consensus broke). **Repair** = majority-correct share under CoT minus under control. Both in pp of selected items.

**Runs and graders:** TriviaQA / PopQA = the Result 1 cells of `runs_combined/phase2/master_table.md` (first-root-wins over `runs_combined/phase2/roots.txt`), judge = Llama-3.1-8B cache `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`; Qwen3 cells use each run's stored v2 aliases as the master table does. 2Wiki = `run-pilot-results/unzipped_MIXED/runs_MIXED` (amendment 5), judge cache `runs_MIXED/judge/judge_cache.json`; its CoT run covers only the staged items (v2-strict unanimous-wrong on t1-t8 plus controls), which contain every v2+judge-selected item.

**95% CIs:** percentile item bootstrap, selection re-applied in each draw (`exp1.regress_stats`, exp1.py:2852-2875). TriviaQA / PopQA: item, 500 draws, seed 0, as the frozen graders path (`_split_half_block`, exp1.py:4417-4422). 2Wiki: item, 2000 draws, seed 0, the amendment-5 unit and draws (`mixed_analysis.py:39`); the frozen 2Wiki report gives repaired per hypothesis, so these per-model break / repair CIs are new (EXPLORATORY).

| cell | n sel (v2+judge / v2) | break: frozen v2+judge | break: judge at selection only | break: plain v2 | repair: frozen v2+judge | repair: judge at selection only | repair: plain v2 |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct trivia (direct -> cot) | 59 / 118 | -67.8 [-79.1, -55.8] | -67.8 [-79.1, -55.8] | -62.7 [-71.5, -52.7] | +27.1 [+16.1, +39.1] | +23.7 [+13.3, +35.7] | +16.9 [+10.7, +23.5] |
| Qwen2.5-7B-Instruct trivia (default -> cot) | 108 / 150 | -62.0 [-72.4, -51.3] | -62.0 [-72.4, -51.3] | -51.3 [-60.2, -42.1] | +24.1 [+16.1, +32.2] | +20.4 [+13.6, +28.4] | +16.7 [+11.0, +23.3] |
| Qwen2.5-7B-Instruct trivia (direct -> cot) | 159 / 233 | -64.2 [-71.8, -56.0] | -62.9 [-70.4, -55.0] | -57.9 [-63.5, -50.9] | +26.4 [+20.1, +32.4] | +22.0 [+15.5, +28.1] | +18.5 [+13.5, +23.2] |
| Qwen3-8B trivia (direct_nothink -> direct_think) | 213 / 342 | -70.0 [-75.9, -63.2] | -70.0 [-75.9, -63.2] | -63.2 [-68.6, -57.7] | +35.7 [+29.1, +42.5] | +29.1 [+23.2, +35.4] | +26.9 [+22.2, +31.5] |
| Llama-3.1-8B-Instruct popqa (direct -> cot) | 118 / 151 | -46.6 [-56.2, -35.9] | -46.6 [-56.2, -35.9] | -46.4 [-55.4, -37.1] | +5.1 [+1.6, +9.9] | +4.2 [+0.8, +8.4] | +4.6 [+1.5, +8.2] |
| Qwen2.5-7B-Instruct popqa (default -> cot) | 98 / 125 | -54.1 [-65.4, -42.5] | -54.1 [-65.4, -42.5] | -53.6 [-63.3, -43.4] | +9.2 [+3.1, +15.3] | +6.1 [+1.9, +11.2] | +6.4 [+2.5, +11.1] |
| Qwen2.5-7B-Instruct 2Wiki (direct -> cot) | 670 / 821 | -69.0 [-72.5, -65.5] | -69.0 [-72.5, -65.5] | -66.3 [-69.7, -63.0] | +12.8 [+10.5, +15.4] | +5.8 [+4.1, +7.6] | +5.2 [+3.7, +6.8] |
| Llama-3.1-8B-Instruct 2Wiki (direct -> cot) | 166 / 207 | -51.8 [-60.0, -43.4] | -51.2 [-59.3, -42.9] | -50.2 [-57.3, -42.9] | +17.5 [+11.7, +23.6] | +12.0 [+7.2, +17.0] | +12.6 [+8.2, +17.1] |

**Reading:** frozen minus 'judge at selection only' = the part of the frozen v2+judge row that comes from the judge accepting control / CoT answers of the selected items; 'judge at selection only' minus plain v2 = the part that comes from WHICH items are selected (plus their different n). The 'judge at selection only' row is what the v2+judge row would be if every judge-only accept on the outcome samples (t9-t16 and c9-c16 of selected items) were a false accept; it is not a CI bound.
