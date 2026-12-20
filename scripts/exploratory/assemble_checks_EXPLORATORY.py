"""EXPLORATORY. Writes notes/REVIEW_TABLES_AND_CHECKS_EXPLORATORY.md: lock-in trace (1), tables for the paper (3a-d) and the draft-sentence checks (4). argv[1] = scratch folder."""
import json, os, re, sys
SP = sys.argv[1]
PROJ = r"C:\projects\blindspot"
cells = json.load(open(os.path.join(SP, "cells.json"), encoding="utf-8"))
lock = json.load(open(os.path.join(SP, "lock.json")))
L = []; add = L.append
f1 = lambda x: f"{x:+.1f}"
pc = lambda x: f"{100 * x:.1f}"
ci = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"
add("# Lock-in trace, tables for the paper, and checks of draft sentences (EXPLORATORY)\n")
add("Everything here is exploratory and read-only: the numbers come from `notes/REVIEW_ANALYSES_EXPLORATORY.md` (10,000 draws, seed 0) and `scripts/exploratory/lockin_EXPLORATORY.py`. Nothing in the paper, the results files or the frozen scripts was changed.\n")
# ---------------- 1
add("""## 1. The lock-in number

### Where the numbers come from
Search of every .md / .py / .tex / .txt / .json file in the repo and of the git history for the numbers and the word "lock". All five numbers come from **one place**: `runs_combined/mechanism/RESULTS_CONVERSION_BINS_EXPLORATORY.md`, produced by `runs_combined/mechanism/conversion_bins_exploratory.py` (added in commit `452dbad`, 2026-12-09, "Amendment 7 result and exploratory bin analysis"; labelled EXPLORATORY, not part of amendment 7).

| number | file and line | what it is |
|---|---|---|
| 10.6 [5.0, 23.8] | `RESULTS_CONVERSION_BINS_EXPLORATORY.md` line 56 (and 115) | computing, lock-in, bin "1-2 correct samples" |
| 50.0 [25.0, 62.5] | same file, line 58 | TriviaQA, same bin |
| -39.4 [-51.3, -8.7] | same file, line 67 (and 144) | "lock-in gap (negative = the wrong answer persists LESS on computing)", bin 1-2 = **computing minus TriviaQA** |
| the same, in prose | `runs_combined/DATA_CHECK_2026-12-10.md` line 58; `runs_combined/FACTS_FOR_HANDOFF_v3.md` line 716 (commit `ee2030a`) | copies of the lines above |

(The "39.4" at lines 117 and 144 of that file in other cells is an unrelated CI end, 13.8 [3.8, 39.4], Qwen2.5 computing.)

**Definition used there** (script docstring, lines 4-5; function `add_counts`): per selected item (unanimous-wrong on terse samples 1-8), lock-in = (number of the 16 stored CoT samples equal to the ORIGINAL wrong answer = terse sample 1) / 16; an unparseable sample is not a match. The item is in bin "1-2" if 1 or 2 of its 16 CoT samples are correct. The reported lock-in of a cell is the **median over the items in the bin**, pooled like amendment 7 (each model once; computing = macro-average of the cell medians of its five tasks; mean of the two models), bootstrap 2,000 draws, seed 1, resampling by group within each cell. Grader: v2+judge for TriviaQA, strict for computing. The pooled TriviaQA value therefore is the mean of Qwen2.5's median (56.2) and Llama's median (43.8); the computing value is a mean of ten cell medians, each over 1-10 items (items per cell in bin 1-2: Qwen2.5 code 1, strings 3, lists 8, GSM8K 5, CRUXEval 1; Llama code 1, strings 6, lists 3, GSM8K 1, CRUXEval 10).

### Recomputation (`scripts/exploratory/lockin_EXPLORATORY.py`)
Among SELECTED items that are reachable with exactly 1 or 2 correct of the 16 CoT samples: share of the 16 CoT samples equal to the originally selected wrong answer. n items = 39 (computing, 10 cells), 39 (TriviaQA), 24 (PopQA) under v2+judge; 39 / 56 / 21 under v2. Difference = **TriviaQA minus computing**.
""")
def row(tag, g, key, agg, st):
    r = lock[g][key]; y = r[agg][st]; gp = y["gap_trivia_minus_computing"]
    return f"| {tag} | {g} | {agg.replace('_', ' ')} | {st} | {pc(y['computing'])} | {pc(y['trivia'])} | {pc(y['popqa'])} | **{100*gp[0]:+.1f}** [{100*gp[1]:+.1f}, {100*gp[2]:+.1f}] |"
add("| bootstrap | grader | pooling | statistic over items | computing % | TriviaQA % | PopQA % | TriviaQA minus computing, pp [95% CI] |\n|---|---|---|---|---|---|---|---|")
for g in ("v2+judge", "v2"):
    for key, tag in (("paper_replication_2000_seed1", "2,000 draws, seed 1 (paper settings)"), ("tenk_seed0", "10,000 draws, seed 0")):
        for agg in ("cell_macro", "item_pooled"):
            for st in ("median", "mean"):
                add(row(tag, g, key, agg, st))
add("""
Pooling: *cell macro* = the paper's method (statistic per cell, computing = macro-average of its 5 tasks, mean of the two models). *item pooled* = every selected 1-2-correct item counted once within its domain, no cell averaging.

**Which version matches the paper: the row "2,000 draws, seed 1 / v2+judge / cell macro / median".** It reproduces 10.6, 50.0 and the gap of 39.4 exactly, and the CI [8.7, 51.3] exactly (the paper prints it as [-51.3, -8.7] because it subtracts the other way round). No other version matches: the mean over items gives 16.4 vs 45.0 (gap 28.5); item pooling gives a median gap of 43.8 and a mean gap of 28.2; v2 gives 56.2 and a gap of 45.6.

Points to fix in the sentence:
* **Sign.** The sentence says "TriviaQA ... compared with computing ... a difference of -39.4". The file defines -39.4 as computing minus TriviaQA. TriviaQA minus computing is **+39.4 pp [+8.7, +51.3]** (10,000 draws, seed 0: [+9.1, +52.0]; frozen script at 10,000 draws, seed 1: [+9.4, +51.8]).
* **It is a median of per-item medians**, not a share of samples for the average item. The mean over items is 45.0% (TriviaQA) vs 16.4% (computing), gap +28.5 [+13.5, +42.6] at 10,000 draws.
* **n.** The computing value rests on 39 items spread over 10 cells with 1-10 items each, TriviaQA on 39 items (Qwen2.5 28, Llama 11), so the CI is wide and the point depends on the pooling (median vs mean differ by 11 pp for the gap).
""")
# ---------------- 3
FA = {(o["label"]): o for o in cells["FA"]}
def lab_ok(l): return not l.startswith("Qwen3")
add("## 3. Tables\n\n### (a) Harm side (analysis A): unanimous-correct items lost under CoT vs fresh control\nLost = not (>= 6 valid and the correct answer is the strict plurality) on samples 9-16. Difference = CoT minus control, pp, with the 95% CI (10,000 draws, seed 0). Net per 100 pool items = repaired unanimous-wrong items minus lost unanimous-correct items, CoT minus control, per 100 items in the pool. Facts: v2 and v2+judge.\n")
add("| cell | grader | n unanimous-correct | lost, CoT % | lost, control % | CoT minus control, pp [CI] | net per 100 items [CI] |\n|---|---|---|---|---|---|---|")
for o in cells["FA"]:
    if not lab_ok(o["label"]): continue
    g = "v2+judge" if "[v2+judge]" in o["label"] else ("v2" if "[v2]" in o["label"] else "strict")
    nm = re.sub(r" \[v2(\+judge)?\]", "", o["label"])
    add(f"| {nm} | {g} | {o['n_uc']} | {pc(o['lost_cot'])} | {pc(o['lost_ctrl'])} | {f1(o['lost_diff']*100)} {ci([100*o['lost_diff_ci'][0], 100*o['lost_diff_ci'][1]])} | {f1(o['net100'])} {ci(o['net100_ci'])} |")
# (b)
add("\n### (b) Analysis C: default prompt (no reasoning) vs fresh direct control, with CoT on the same items\nQwen2.5, items selected under the DIRECT style. \"Style minus control\" is the change of the share (default-style samples 9-16 minus direct control samples 9-16): **still-unanimous-wrong** (negative = broken) and **majority-correct** (positive = repaired). The default prompt is the unchanged template, which says \"You may show brief work.\"; the direct prompt says \"Do NOT explain and do NOT show any work.\" (`exp1.py` lines 576-583).\n")
rows = [l for l in open(os.path.join(SP, "frag_C.md"), encoding="utf-8").read().split("\n")[2:] if l.startswith("|")]
neg = lambda s: re.sub(r"\+?(-?[0-9.]+) \[\+?(-?[0-9.]+), \+?(-?[0-9.]+)\]", lambda m: f"{-float(m.group(1)):+.1f} [{-float(m.group(3)):+.1f}, {-float(m.group(2)):+.1f}]", s)
add("| task [grader] | items | n selected (all / with default samples) | default minus control: still-UW, pp [CI] | default minus control: maj-correct, pp [CI] | median [IQR] tokens direct -> default | CoT minus control: still-UW, pp [CI] | CoT minus control: maj-correct, pp [CI] | CoT median [IQR] tokens |\n|---|---|---|---|---|---|---|---|---|")
for l in rows:
    c = [x.strip() for x in l.strip("|").split("|")]
    if c[1] == "-" or c[1].startswith("not run") or "MISSING" in c[-1] and c[1] == "-":
        add(f"| {c[0]} | - | - | - | - | - | - | - | {c[-1]} |"); continue
    if c[1] != "same items as CoT":
        continue
    add(f"| {c[0]} | {c[1]} | {c[2]} | {neg(c[4])} | {c[5]} | {c[6]} | {neg(c[7])} | {c[8]} | {c[9]} |")
add("\nNot run: Qwen2.5 PopQA (no direct-style run exists; the main PopQA cell is default), CRUXEval (no direct run), strings and lists (no default run). Code: the default run covers the 400-item subset, so only 95 of 432 selected items have default samples. For code the default prompt alone repairs 82%.\n")
# (c)
add("### (c) Analysis K: split of the CoT break gain for every Llama and Qwen2.5 fact cell, pp\nBreak gain = control still-UW minus CoT still-UW. (a) = part that is low-valid (< 6 of 8 valid samples); (b) = part with >= 6 valid samples that are no longer one shared wrong answer. a + b = total. [95% CI]. \"Low-valid share\" is the share of selected items that are low-valid, control -> CoT.\n")
add("| cell | grader | n | total | (a) low-valid | (b) real disagreement | (a) as share of total | low-valid share control -> CoT |\n|---|---|---|---|---|---|---|---|")
for o in cells["FK"]:
    if o["label"].startswith("Qwen3") or not re.search(r"trivia|popqa", o["label"]): continue
    g = "v2+judge" if "[v2+judge]" in o["label"] else "v2"
    nm = re.sub(r" \[v2(\+judge)?\]", "", o["label"])
    add(f"| {nm} | {g} | {o['n']} | {100*o['total']:.1f} [{o['total_ci'][0]*100:.1f}, {o['total_ci'][1]*100:.1f}] | {100*o['a']:+.1f} {ci([100*o['a_ci'][0], 100*o['a_ci'][1]])} | {100*o['b']:+.1f} {ci([100*o['b_ci'][0], 100*o['b_ci'][1]])} | {100*o['a']/o['total']:.0f}% | {pc(o['ctrl_low'])}% -> {pc(o['cot_low'])}% |")
# (d)
add("\n### (d) Analysis I: output length for every Result 1 cell, computing cells included\nSelected items, samples 9-16. Median [IQR] output tokens; cap = 1,024 (2,048 for Qwen3 thinking); \"at the cap\" = finish reason length.\n")
add("| cell | grader | n selected | fresh terse: median [IQR] | CoT / thinking: median [IQR] | CoT samples at the cap |\n|---|---|---|---|---|---|")
for o in cells["FI"]:
    g = "v2+judge" if "[v2+judge]" in o["label"] else ("v2" if "[v2]" in o["label"] else "strict")
    nm = re.sub(r" \[v2(\+judge)?\]", "", o["label"])
    add(f"| {nm} | {g} | {o['n_sel']} | {o['terse_med']:.0f} [{o['terse_q'][0]:.0f}, {o['terse_q'][1]:.0f}] | {o['cot_med']:.0f} [{o['cot_q'][0]:.0f}, {o['cot_q'][1]:.0f}] | {o['cap_n']} / {o['n_cot_samples']} ({100*o['cap_share']:.1f}%) |")
add(open(os.path.join(SP, "part4.md"), encoding="utf-8").read())
open(os.path.join(PROJ, "notes", "REVIEW_TABLES_AND_CHECKS_EXPLORATORY.md"), "w", encoding="utf-8").write("\n".join(L))
print(len(L))
