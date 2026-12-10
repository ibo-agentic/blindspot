# EXPLORATORY: invalid-driven breaks in Result 1 (description only)

Nothing here changes a frozen file, label or result. Zero GPU. Same cells, runs and graders as the master table (`runs_combined/phase2/master_table.md`; first-root-wins run choice of `exp1.cmd_regress`, exp1.py:2899-2902; trivia / PopQA keys as `exp1 graders`, v2 aliases + Llama judge cache `run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json`). Point estimates only (no bootstrap).

**Definitions** (`exp1._fate`, exp1.py:2822-2832; `split_half_arrays`, exp1.py:2841-2848):
* A fate is `low_valid` when fewer than 6 of the 8 samples are valid (no parsable ANSWER line, echoed placeholder, or token cap hit). `low_valid` is not `still_uw`, so a CoT half that is `low_valid` counts toward 'broken' although no consensus was observed to break.
* **CoT low-valid** = selected items whose CoT fate (c9-c16) is `low_valid`; **of which control still-UW** = those whose control (t9-t16) is still unanimous-wrong, i.e. items that count as broken ONLY through invalidity.
* **Control low-valid** = selected items whose control fate (t9-t16) is `low_valid` (these lower the control's still-UW share, i.e. they work AGAINST the break).
* **Break** = share still-UW under CoT minus share still-UW under the control, among selected items (negative = consensus broke), as printed in the master table. 'without low-valid' recomputes it on the selected items where neither half is `low_valid`; 'without CoT low-valid' drops only items whose CoT half is `low_valid`.

| cell | grader | n sel | CoT low-valid n (pp) | of which control still-UW n (pp) | control low-valid n (pp) | break (as printed) | break, without CoT low-valid (n) | break, without any low-valid (n) |
|---|---|---:|---|---|---|---:|---|---|
| Llama-3.1-8B-Instruct code (direct -> cot) | strict | 15 | 1 (6.7) | 0 (0.0) | 0 (0.0) | -80.0 | -85.7 (14) | -85.7 (14) |
| Qwen2.5-7B-Instruct code (default -> cot) | strict | 27 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -74.1 | -74.1 (27) | -74.1 (27) |
| Qwen2.5-7B-Instruct code (direct -> cot) | strict | 95 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -84.2 | -84.2 (95) | -84.2 (95) |
| Qwen3-8B code (direct_nothink -> direct_think) | strict | 230 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -88.7 | -88.7 (230) | -88.7 (230) |
| Llama-3.1-8B-Instruct strings (direct -> cot) | strict | 31 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -61.3 | -61.3 (31) | -61.3 (31) |
| Qwen2.5-7B-Instruct strings (direct -> cot) | strict | 49 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -89.8 | -89.8 (49) | -89.8 (49) |
| Llama-3.1-8B-Instruct lists (direct -> cot) | strict | 34 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -73.5 | -73.5 (34) | -73.5 (34) |
| Qwen2.5-7B-Instruct lists (direct -> cot) | strict | 63 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -87.3 | -87.3 (63) | -87.3 (63) |
| Llama-3.1-8B-Instruct cruxeval (direct -> cot) | strict | 59 | 1 (1.7) | 1 (1.7) | 0 (0.0) | -64.4 | -63.8 (58) | -63.8 (58) |
| Qwen2.5-7B-Instruct cruxeval (default -> cot) | strict | 32 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -59.4 | -59.4 (32) | -59.4 (32) |
| Llama-3.1-8B-Instruct gsm8k (direct -> cot) | strict | 72 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -79.2 | -79.2 (72) | -79.2 (72) |
| Qwen2.5-7B-Instruct gsm8k (default -> cot) | strict | 146 | 0 (0.0) | 0 (0.0) | 1 (0.7) | -77.4 | -77.4 (146) | -77.9 (145) |
| Qwen2.5-7B-Instruct gsm8k (direct -> cot) | strict | 214 | 0 (0.0) | 0 (0.0) | 0 (0.0) | -78.5 | -78.5 (214) | -78.5 (214) |
| Qwen3-8B gsm8k (direct_nothink -> direct_think) | strict | 419 | 7 (1.7) | 7 (1.7) | 0 (0.0) | -87.1 | -86.9 (412) | -86.9 (412) |
| Llama-3.1-8B-Instruct trivia (direct -> cot) | v2+judge | 59 | 14 (23.7) | 12 (20.3) | 0 (0.0) | -67.8 | -62.2 (45) | -62.2 (45) |
| Llama-3.1-8B-Instruct trivia (direct -> cot) | v2 | 118 | 19 (16.1) | 17 (14.4) | 0 (0.0) | -62.7 | -57.6 (99) | -57.6 (99) |
| Qwen2.5-7B-Instruct trivia (default -> cot) | v2+judge | 108 | 1 (0.9) | 1 (0.9) | 2 (1.9) | -62.0 | -61.7 (107) | -62.9 (105) |
| Qwen2.5-7B-Instruct trivia (default -> cot) | v2 | 150 | 1 (0.7) | 1 (0.7) | 3 (2.0) | -51.3 | -51.0 (149) | -52.7 (146) |
| Qwen2.5-7B-Instruct trivia (direct -> cot) | v2+judge | 159 | 3 (1.9) | 1 (0.6) | 0 (0.0) | -64.2 | -64.7 (156) | -64.7 (156) |
| Qwen2.5-7B-Instruct trivia (direct -> cot) | v2 | 233 | 3 (1.3) | 1 (0.4) | 0 (0.0) | -57.9 | -58.3 (230) | -58.3 (230) |
| Qwen3-8B trivia (direct_nothink -> direct_think) | v2 | 342 | 2 (0.6) | 2 (0.6) | 0 (0.0) | -63.2 | -62.9 (340) | -62.9 (340) |
| Qwen3-8B trivia (direct_nothink -> direct_think) | v2+judge | 213 | 2 (0.9) | 2 (0.9) | 0 (0.0) | -70.0 | -69.7 (211) | -69.7 (211) |
| Llama-3.1-8B-Instruct popqa (direct -> cot) | v2+judge | 118 | 29 (24.6) | 18 (15.3) | 0 (0.0) | -46.6 | -41.6 (89) | -41.6 (89) |
| Llama-3.1-8B-Instruct popqa (direct -> cot) | v2 | 151 | 32 (21.2) | 21 (13.9) | 0 (0.0) | -46.4 | -41.2 (119) | -41.2 (119) |
| Qwen2.5-7B-Instruct popqa (default -> cot) | v2+judge | 98 | 0 (0.0) | 0 (0.0) | 1 (1.0) | -54.1 | -54.1 (98) | -54.6 (97) |
| Qwen2.5-7B-Instruct popqa (default -> cot) | v2 | 125 | 0 (0.0) | 0 (0.0) | 1 (0.8) | -53.6 | -53.6 (125) | -54.0 (124) |
