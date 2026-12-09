"""Builds the two Kaggle notebooks from exp1.py (so they always embed the current script).
   exp1_part1_gpu.ipynb : sample + hidden + placebo (GPU T4 x2); modes: smoke / quickpilot / main
   exp1_part2_cpu.ipynb : analyze + report (CPU only; also runs on a laptop)
Usage: python make_notebook.py"""
import json

src = open("exp1.py", encoding="utf-8").read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def save(name, cells):
    import os as _o
    only = [x.strip() for x in _o.environ.get("NB_ONLY", "").split(",") if x.strip()]
    if only and name not in only:            # NB_ONLY=a.ipynb,b.ipynb: write only these notebooks (the others keep the exp1.py they were run with)
        print("skipped (NB_ONLY):", name)
        return
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(name, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", name, "with", len(cells), "cells")


# ===========================================================================
# PART 1 (GPU)
# ===========================================================================

P1_INTRO = """
# Experiment 1, Part 1 (GPU): collect the data

**What this part does.** For each run (model, task, prompt style), it asks 16 answers per step, finds the steps where all 16 answers agree
but are wrong (*unanimous errors*), and (optionally) records the model's hidden states, also for a random-weight *placebo* copy of the model.
**No analysis happens here.** Everything is saved under `/kaggle/working/<out>`.

**Modes** (set `MODE` in the config cell):
1. `smoke`: tiny and fast, checks the whole pipeline incl. your HF token, the Llama template and the two prompt variants. Run this first.
2. `quickpilot`: 400 steps, sample only: Qwen-7B and Llama-3.1-8B on strings/lists (+ Llama on code). *(already done)*
3. `fullrun`: **Qwen-7B on strings, then lists**, 2000 steps, K=16, sample + hidden + placebo. This is the data for Part 2.
4. `reasoningpilot`: **does verbosity explain the consensus errors?** 400 steps, K=16, sample only.
   * Qwen-7B on code with the **default** prompt (400 steps; the baseline that pairs with the cot code run), then
   * Qwen-7B on code, strings, lists with a **chain-of-thought** prompt (`cot`: "think step by step, then give ANSWER:", token cap 1024).
   * Llama-3.1-8B on code, strings, lists with a **direct** prompt (`direct`: "no explanation, only the ANSWER: line", token cap 96: room for long list/dict answers, too short to reason).
   The original prompts are untouched; the variant is saved as `prompt_style` in `sample_config.json` and in the run-folder name
   (`..._code__cot`). The last cells print, per run: unanimous-wrong share, vote accuracy, mean answer tokens and GPU seconds.
5. `main`: the earlier main run (Qwen 3B + 7B code, 2000 steps). *(already done)*
6. `journalrun`: **second model family** for the probe analysis: **Llama-3.1-8B, `direct` prompt** (cap 96) on strings, lists, code;
   2000 steps, K=16, sample + hidden + placebo.
7. `knowledgepilot`: **when does chain-of-thought fix unanimous errors?** 400 fixed, seeded items per task, K=16, sample only.
   * `trivia` (TriviaQA validation, `rc.nocontext`, graded by normalized alias match) = errors of *knowledge*; `gsm8k` (test split, numeric final answer,
     exact match) = errors of *executing a procedure*. Both load with the `datasets` library, so **Internet must be ON**.
   * Styles: `default` (answer directly, one `ANSWER:` line), `cot` (think step by step first, cap 1024), `direct` (Llama only: exactly one line, cap 96).
     The **same items** are used in every style, so the last cells show, for each item that was unanimous-wrong under `default`, what happened under `cot`.
   * Qwen-7B: trivia + gsm8k x (default, cot). Llama-8B: trivia + gsm8k x (default, cot, direct).
8. `knowledgefull`: **the full knowledge-vs-execution data.** Qwen-7B and Llama-8B on trivia and gsm8k; the **terse** style (Qwen `default`, Llama `direct`)
   with sample + hidden + placebo (for the probe analysis), and `cot` **sample only on the same items**, so every item is paired. trivia: seeded 2000 of the
   9960 unique TriviaQA validation questions; gsm8k: **all 1319** test problems (the test split has no more; train items are deliberately not used).
   **Last in the list:** Llama-8B `cot` on code, strings, lists (400 items, the same steps as the earlier pilots, sample only) to fill the missing Llama execution cot cell.
   Internet must be ON (datasets). Expect **two sessions** (see the estimate): the loop will not start a run that cannot finish inside the time budget.

9. `taclpilot`: **Phase 1 of the TACL plan**, sample only, 150 items per run, K=16.
   * Qwen2.5-7B with the `direct` prompt on trivia, gsm8k, code.
   * **Qwen3-8B thinking OFF and ON** on trivia, gsm8k, code: the same one-line `direct` user prompt, only the chat template's official `enable_thinking`
     switch differs (styles `direct_nothink` cap 96, `direct_think` cap **2048 tokens including the thinking**); the final `ANSWER:` line is read after the
     `</think>` block (an unclosed thinking block = truncated = invalid).
   * New task **cruxeval** (CRUXEval-O: predict the output of a function; graded by executing `f(input) == predicted` in a sandbox: separate process, timeout, no
     file/network access, imports whitelisted; the model's text is only `literal_eval`'ed) and new task **popqa** (alias match against `possible_answers`;
     popularity `s_pop` kept in the meta; 30 items from each of 5 popularity bins). Both for Qwen2.5-7B (default + cot) and Llama-8B (direct + cot).
   Internet must be ON (datasets). Qwen3 needs a recent vLLM (the install cell takes the latest).

10. **Phase 2** (priority 2a-2e; see the estimate and the session plan below). `phase2a` (Qwen2.5-7B `direct` on trivia / gsm8k / code / strings / lists, the same item lists as before,
    S+H+P), `phase2b_trivia` / `phase2b_gsm8k` / `phase2b_code` (Qwen3-8B thinking OFF vs ON, sample only; item counts in `P2B`; `phase2b_hidden` = optional hidden states for
    thinking-OFF), `phase2c` (CRUXEval, all 800 items), `phase2d` (PopQA, 2000 items stratified by popularity), `phase2e` (temperature 1.0, 400 items, Qwen2.5-7B direct + cot).
    Runs on smaller item sets use `--pool_steps`: they are the FIRST n items of the earlier lists, so they are nested in (paired with) the earlier runs.

**Llama is gated.** Add a Kaggle secret named `HF_TOKEN` (Add-ons -> Secrets; a *read* token from huggingface.co/settings/tokens), attach it
to this notebook, and accept the Llama licenses on their Hugging Face pages with the same account.

**Settings:** GPU **T4 x2**, Internet **ON**. The loop skips finished stages, so after a 12-hour timeout just re-run. To use the results in
Part 2 (or to compare locally), click **Save Version -> Save & Run All (Commit)** so the output folder becomes this notebook's output.
"""

P1_INSTALL = '''
# Install vLLM. vLLM pins its own torch; if that breaks torch/CUDA we fall back to the (slow) HF backend.
import subprocess, sys
print("torch before:", subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                                      capture_output=True, text=True).stdout.strip())
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
chk = subprocess.run([sys.executable, "-c",
                      "import torch, vllm; assert torch.cuda.is_available(); print(torch.__version__, vllm.__version__, torch.cuda.device_count(), 'GPUs')"],
                     capture_output=True, text=True)
if chk.returncode == 0:
    BACKEND = "vllm"
    print("OK: vLLM usable ->", chk.stdout.strip())
else:
    BACKEND = "hf"
    print("!" * 70)
    print("vLLM install/import FAILED or broke torch/CUDA; falling back to BACKEND='hf'.")
    print("HF sampling is MUCH slower (many hours at 400+ steps). Use tiny N_STEPS and small models only.")
    print(chk.stderr[-1500:])
    print("!" * 70)
'''

P1_WRITE = "%%writefile /kaggle/working/exp1.py\n" + src

P1_CONFIG = '''
# Config. ONE backend for all models in a run (log-prob baselines are not comparable otherwise).
import math, os
MODE = "smoke"          # "smoke" first; Phase 2: "S1" (~10.4 h) | "S2" (~9.7 h) | "S3" (~3.3 h), see below; or any single preset (phase2b_gsm8k, phase2c, ...)
Q05, Q3, Q7 = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"
L3, L8 = "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"
QW3 = "Qwen/Qwen3-8B"      # thinking OFF / ON via the chat template's official enable_thinking switch (styles direct_nothink / direct_think)
ALL = ("sample", "hidden", "placebo")
D = "default"           # run = (model, task, prompt_style); styles: default (original prompt) | cot | direct
# ---- Phase 2 sizing, re-fitted to the MEASURED taclpilot numbers. P2B = items of the Qwen3 thinking comparison (nested in the earlier item lists) ----
P2B = {"trivia": 2000, "gsm8k": 1319, "code": 800}
POOL = {"trivia": 2000, "gsm8k": 1319, "code": 2000, "strings": 2000, "lists": 2000}   # the earlier item lists; smaller runs take their FIRST n items (nested, paired)
S_THINK = {"trivia": 8.6, "gsm8k": 12.1, "code": 5.0}                                    # MEASURED in taclpilot: GPU s per item, Qwen3-8B thinking ON (mean 311 / 397 / 244 tokens x 16 samples at 520-770 tok/s)


def _est(items, sec_item, hidden_s=0.0, placebo_s=0.0):
    """Guard estimate in hours for one run: 100 s vLLM start-up (measured in taclpilot) + items x measured s/item + hidden + placebo seconds, +10% margin."""
    return round(1.1 * (100 + items * sec_item + hidden_s + placebo_s) / 3600, 2)


PRESETS = {
    # tiny: tests the whole pipeline incl. the HF token, the Llama template and both prompt variants
    "smoke": dict(runs=[(Q05, "strings", D), (Q05, "lists", D), (Q05, "code", "cot"), (Q05, "code", "direct"), (L3, "strings", D)],
                  n_steps=20, k=4, stages=ALL, out="/kaggle/working/runs_smoke"),
    # DONE: which combos give >= ~5% unanimous-wrong? (sample only)
    "quickpilot": dict(runs=[(Q7, "strings", D), (Q7, "lists", D), (L8, "strings", D), (L8, "lists", D), (L8, "code", D)],
                       n_steps=400, k=16, stages=("sample",), out="/kaggle/working/runs_pilot"),
    # THE MAIN DATA for Part 2: strings first. sample + hidden + placebo.
    "fullrun": dict(runs=[(Q7, "strings", D), (Q7, "lists", D)], n_steps=2000, k=16, stages=ALL,
                    out="/kaggle/working/runs_full"),
    # reasoning control (sample only). Same 400 steps / seed as the default-prompt pilot, so steps are PAIRED across styles.
    "reasoningpilot": dict(runs=[(Q7, "code", D), (Q7, "strings", "cot"), (Q7, "lists", "cot"), (Q7, "code", "cot"),
                                 (L8, "strings", "direct"), (L8, "lists", "direct"), (L8, "code", "direct")],
                           n_steps=400, k=16, stages=("sample",), out="/kaggle/working/runs_reasoning"),
    # JOURNAL RUN (a): second model family. Llama-3.1-8B, terse "direct" prompt (cap 96), strings + lists + code,
    # 2000 steps, K=16, sample + hidden + placebo (hidden states + placebo = the probe analysis in Part 2).
    "journalrun": dict(runs=[(L8, "strings", "direct"), (L8, "lists", "direct"), (L8, "code", "direct")],
                       n_steps=2000, k=16, stages=ALL, out="/kaggle/working/runs_journal"),
    # KNOWLEDGE PILOT: when does chain-of-thought fix unanimous errors? trivia (knowledge/recall) vs gsm8k (execution of a procedure),
    # 400 fixed seeded items per task, the SAME items under every prompt style (paired). Sample only.
    # Order: Qwen first (default + cot per task), then Llama (default + cot + direct per task).
    "knowledgepilot": dict(runs=[(Q7, "trivia", D), (Q7, "trivia", "cot"), (Q7, "gsm8k", D), (Q7, "gsm8k", "cot"),
                                 (L8, "trivia", D), (L8, "trivia", "cot"), (L8, "trivia", "direct"),
                                 (L8, "gsm8k", D), (L8, "gsm8k", "cot"), (L8, "gsm8k", "direct")],
                           n_steps=400, k=16, stages=("sample",), out="/kaggle/working/runs_knowledge"),
    # KNOWLEDGE FULL: Qwen-7B and Llama-8B on trivia + gsm8k. TERSE style (Qwen default, Llama direct) = sample + hidden + placebo (the probe data);
    # cot = sample only, on the SAME items (same seed and item count per task), so every item is paired.
    # gsm8k has only 1319 test items, so it uses ALL of them (seeded permutation); trivia uses a seeded subset of 2000 of the 9960 unique questions.
    # Terse runs first (they are the probe data), then the cot runs.
    # Last: Llama-8B cot on code / strings / lists (400 items, the SAME steps as the earlier pilots, sample only) to fill the missing Llama execution cot cell.
    "knowledgefull": dict(runs=[(Q7, "trivia", D), (Q7, "gsm8k", D), (L8, "trivia", "direct"), (L8, "gsm8k", "direct"),
                                (Q7, "trivia", "cot"), (Q7, "gsm8k", "cot"), (L8, "trivia", "cot"), (L8, "gsm8k", "cot"),
                                (L8, "code", "cot"), (L8, "strings", "cot"), (L8, "lists", "cot")],
                          n_steps=2000, n_steps_by_task={"gsm8k": 1319, "code": 400, "strings": 400, "lists": 400}, k=16, stages=ALL,
                          run_stages={(Q7, "trivia", "cot"): ("sample",), (Q7, "gsm8k", "cot"): ("sample",),
                                      (L8, "trivia", "cot"): ("sample",), (L8, "gsm8k", "cot"): ("sample",),
                                      (L8, "code", "cot"): ("sample",), (L8, "strings", "cot"): ("sample",), (L8, "lists", "cot"): ("sample",)},
                          # estimated hours per run (all its stages): the loop does not START a run that cannot finish inside TIME_BUDGET_H
                          est_hours={(Q7, "trivia", D): 0.75, (Q7, "gsm8k", D): 0.35, (L8, "trivia", "direct"): 0.55, (L8, "gsm8k", "direct"): 0.35,
                                     (Q7, "trivia", "cot"): 0.5, (Q7, "gsm8k", "cot"): 1.0, (L8, "trivia", "cot"): 2.5, (L8, "gsm8k", "cot"): 2.1,
                                     (L8, "code", "cot"): 0.8, (L8, "strings", "cot"): 0.9, (L8, "lists", "cot"): 1.1},
                          out="/kaggle/working/runs_knowledgefull"),
    # TACL PILOT (sample only, 150 items per run, K=16): Phase 1.
    #  * Qwen2.5-7B `direct` on trivia / gsm8k / code;  * Qwen3-8B thinking OFF (`direct_nothink`) and ON (`direct_think`, cap 2048 tokens incl. the thinking)
    #    on trivia / gsm8k / code, same one-line `direct` user prompt, the final ANSWER line is parsed AFTER the </think> block;
    #  * two NEW tasks: cruxeval (CRUXEval-O, graded by executing `f(input) == predicted` in a sandbox) and popqa (alias match, stratified by popularity),
    #    for Qwen2.5-7B (default + cot) and Llama-8B (direct + cot).  Longest runs (thinking ON) are last.
    "taclpilot": dict(runs=[(Q7, "trivia", "direct"), (Q7, "gsm8k", "direct"), (Q7, "code", "direct"),
                            (Q7, "cruxeval", D), (Q7, "cruxeval", "cot"), (Q7, "popqa", D), (Q7, "popqa", "cot"),
                            (L8, "cruxeval", "direct"), (L8, "cruxeval", "cot"), (L8, "popqa", "direct"), (L8, "popqa", "cot"),
                            (QW3, "trivia", "direct_nothink"), (QW3, "gsm8k", "direct_nothink"), (QW3, "code", "direct_nothink"),
                            (QW3, "trivia", "direct_think"), (QW3, "gsm8k", "direct_think"), (QW3, "code", "direct_think")],
                      n_steps=150, k=16, stages=("sample",),
                      est_hours={(Q7, "trivia", "direct"): 0.06, (Q7, "gsm8k", "direct"): 0.06, (Q7, "code", "direct"): 0.07,
                                 (Q7, "cruxeval", D): 0.1, (Q7, "cruxeval", "cot"): 0.25, (Q7, "popqa", D): 0.06, (Q7, "popqa", "cot"): 0.1,
                                 (L8, "cruxeval", "direct"): 0.07, (L8, "cruxeval", "cot"): 0.3, (L8, "popqa", "direct"): 0.06, (L8, "popqa", "cot"): 0.3,
                                 (QW3, "trivia", "direct_nothink"): 0.06, (QW3, "gsm8k", "direct_nothink"): 0.06, (QW3, "code", "direct_nothink"): 0.06,
                                 (QW3, "trivia", "direct_think"): 0.9, (QW3, "gsm8k", "direct_think"): 1.6, (QW3, "code", "direct_think"): 1.5},
                      out="/kaggle/working/runs_tacl"),
    # ---------------- PHASE 2 (priority order 2a, 2b, 2c, 2d, 2e) ----------------
    # 2a: Qwen2.5-7B with the terse `direct` prompt (same style as Llama; removes the prompt-style confound), the SAME item lists as the earlier runs. S + H + P.
    "phase2a": dict(runs=[(Q7, "trivia", "direct"), (Q7, "gsm8k", "direct"), (Q7, "code", "direct"), (Q7, "strings", "direct"), (Q7, "lists", "direct")],
                    n_steps=2000, n_steps_by_task={"gsm8k": 1319}, k=16, stages=ALL, out="/kaggle/working/runs_p2a",
                    est_hours={(Q7, "trivia", "direct"): _est(2000, 0.15, 364, 495), (Q7, "gsm8k", "direct"): _est(1319, 0.12, 284, 420),
                               (Q7, "code", "direct"): _est(2000, 0.25, 587, 695), (Q7, "strings", "direct"): _est(2000, 0.50, 656, 789),
                               (Q7, "lists", "direct"): _est(2000, 0.35, 721, 864)}),
    # 2b: Qwen3-8B thinking OFF vs ON (same weights). Sample only. ON is capped at 2048 tokens. One preset per task. Sizes P2B = the recommendation after taclpilot (full 2a trivia list, all 1319 gsm8k, 800 code).
    #     Items are the FIRST P2B[task] of the earlier item lists, so they are nested in (paired with) the 2a / earlier Qwen2.5 runs.
    **{f"phase2b_{t}": dict(runs=[(QW3, t, "direct_nothink"), (QW3, t, "direct_think")], n_steps=P2B[t], n_steps_by_task={t: P2B[t]}, pool_by_task={t: POOL[t]},
                            k=16, stages=("sample",), out="/kaggle/working/runs_p2b",
                            est_hours={(QW3, t, "direct_nothink"): _est(P2B[t], 0.15), (QW3, t, "direct_think"): _est(P2B[t], S_THINK[t])}) for t in ("trivia", "gsm8k", "code")},
    # 2b (optional, if time allows): hidden states for thinking-OFF only. Needs the phase2b sample folders (copy them into /kaggle/working/runs_p2b first).
    "phase2b_hidden": dict(runs=[(QW3, "trivia", "direct_nothink"), (QW3, "gsm8k", "direct_nothink"), (QW3, "code", "direct_nothink")], n_steps=1000,
                           n_steps_by_task=dict(P2B), pool_by_task={t: POOL[t] for t in P2B}, k=16, stages=("hidden",), out="/kaggle/working/runs_p2b",
                           est_hours={(QW3, t, "direct_nothink"): round(1.1 * (100 + 0.3 * P2B[t]) / 3600, 2) for t in P2B}),
    # 2c: CRUXEval, all 800 items. Terse: S + H + P, cot: sample only. Qwen2.5-7B (default + cot), Llama-8B (direct + cot).
    "phase2c": dict(runs=[(Q7, "cruxeval", D), (Q7, "cruxeval", "cot"), (L8, "cruxeval", "direct"), (L8, "cruxeval", "cot")], n_steps=800, k=16, stages=ALL,
                    run_stages={(Q7, "cruxeval", "cot"): ("sample",), (L8, "cruxeval", "cot"): ("sample",)}, out="/kaggle/working/runs_p2c",
                    est_hours={(Q7, "cruxeval", D): _est(800, 1.44, 340, 450), (Q7, "cruxeval", "cot"): _est(800, 5.2),
                               (L8, "cruxeval", "direct"): _est(800, 0.5, 380, 490), (L8, "cruxeval", "cot"): _est(800, 9.4)}),
    # 2d: PopQA, 2000 items stratified by popularity (s_pop kept in the meta). Same models / styles as 2c.
    "phase2d": dict(runs=[(Q7, "popqa", D), (Q7, "popqa", "cot"), (L8, "popqa", "direct"), (L8, "popqa", "cot")], n_steps=2000, k=16, stages=ALL,
                    run_stages={(Q7, "popqa", "cot"): ("sample",), (L8, "popqa", "cot"): ("sample",)}, out="/kaggle/working/runs_p2d",
                    est_hours={(Q7, "popqa", D): _est(2000, 0.09, 360, 495), (Q7, "popqa", "cot"): _est(2000, 0.66),
                               (L8, "popqa", "direct"): _est(2000, 0.12, 403, 547), (L8, "popqa", "cot"): _est(2000, 3.4)}),
    # 2e: temperature check, T = 1.0 (the earlier runs used 0.7), 400 items (the FIRST 400 of the earlier lists: paired with 2a), Qwen2.5-7B terse (direct) + cot. Sample only.
    "phase2e": dict(runs=[(Q7, t, st) for t in ("trivia", "gsm8k", "code") for st in ("direct", "cot")], n_steps=400, pool_by_task={t: POOL[t] for t in ("trivia", "gsm8k", "code")},
                    k=16, stages=("sample",), temperature=1.0, out="/kaggle/working/runs_p2e",
                    est_hours={(Q7, "trivia", "direct"): _est(400, 0.15), (Q7, "gsm8k", "direct"): _est(400, 0.12), (Q7, "code", "direct"): _est(400, 0.25),
                               (Q7, "trivia", "cot"): _est(400, 0.72), (Q7, "gsm8k", "cot"): _est(400, 2.4), (Q7, "code", "cot"): _est(400, 2.6)}),
    # TACLPILOT FIX: the four runs that were missing from the taclpilot download (Qwen2.5 trivia / code `direct`, Qwen3 gsm8k / code thinking OFF).
    # Same seeds and the SAME 150 items as taclpilot (n_steps=150, no pool), separate output folder.
    "taclpilot_fix": dict(runs=[(Q7, "trivia", "direct"), (Q7, "code", "direct"), (QW3, "gsm8k", "direct_nothink"), (QW3, "code", "direct_nothink")],
                          n_steps=150, k=16, stages=("sample",), out="/kaggle/working/runs_tacl_fix",
                          est_hours={(Q7, "trivia", "direct"): _est(150, 0.15), (Q7, "code", "direct"): _est(150, 0.25),
                                     (QW3, "gsm8k", "direct_nothink"): _est(150, 0.15), (QW3, "code", "direct_nothink"): _est(150, 0.15)}),
    # DONE: the earlier main run
    "main": dict(runs=[(Q3, "code", D), (Q7, "code", D)], n_steps=2000, k=16, stages=ALL, out="/kaggle/working/runs"),
}
# COMBINED MODES (one Kaggle session = several presets, each with its own output folder, items, temperature and estimates).
#   The three Phase 2 sessions can run AT THE SAME TIME on different Kaggle accounts; each writes ONLY to /kaggle/working/runs_<MODE>/<p2a|p2b|p2c|p2d|p2e>/ (no clashes when merged):
#   "S1" = phase2a + phase2b_trivia + phase2b_code + phase2e   (guard estimate ~10.4 h incl. 10% margins; the loop will not start a run that cannot finish in the session)
#   "S2" = phase2b_gsm8k + phase2c                              (~9.7 h)      "S3" = phase2d (~3.3 h)
PRESETS["S1"] = dict(segments=["phase2a", "phase2b_trivia", "phase2b_code", "phase2e"])
PRESETS["S2"] = dict(segments=["phase2b_gsm8k", "phase2c"])
PRESETS["S3"] = dict(segments=["phase2d"])
SEGMENTS = [{**PRESETS[n], "name": n, "out": f"/kaggle/working/runs_{MODE}/" + os.path.basename(PRESETS[n]["out"]).replace("runs_", "")}
            for n in PRESETS[MODE]["segments"]] if "segments" in PRESETS[MODE] else None
if SEGMENTS:
    PRESETS[MODE] = {**SEGMENTS[0], "runs": [r for sg in SEGMENTS for r in sg["runs"]]}     # the first segment fills the plain config variables below
OUTS = list(dict.fromkeys(sg["out"] for sg in SEGMENTS)) if SEGMENTS else [PRESETS[MODE]["out"]]
cfg = PRESETS[MODE]
RUNS, N_STEPS, K, STAGES, OUT = cfg["runs"], cfg["n_steps"], cfg["k"], cfg["stages"], cfg["out"]
RUN_STAGES = cfg.get("run_stages", {})      # per-run override of STAGES, keyed by (model, task, style)
N_STEPS_BY_TASK = cfg.get("n_steps_by_task", {})   # per-task override of N_STEPS (gsm8k has only 1319 test items)
EST_HOURS = cfg.get("est_hours", {})               # optional per-run time estimates (hours) for the session guard
POOL_BY_TASK = cfg.get("pool_by_task", {})         # per-task item-list size: the run uses the FIRST n_steps items of that list
TEMPERATURE = cfg.get("temperature")              # sampling temperature override (default 0.7)
SEED_MODE = cfg.get("seed_mode")                  # None = engine seed only (all data so far); "request" = own seed per prompt, independent of the canary
MIN_VALID = math.ceil(0.75 * K)     # 12 of 16 in the real run
TIME_BUDGET_H = 11.0                # stop cleanly before Kaggle's 12h limit; just re-run to resume
# Earlier default-prompt results to compare against (folders that contain run folders), e.g. the quick pilot's output.
# Not needed locally: run `python exp1.py compare --roots <folder1> <folder2>` on your laptop instead.
COMPARE_ROOTS = []
# BACKEND = "hf"                    # uncomment to force the HF backend
import hashlib
try:
    print("exp1.py sha256:", hashlib.sha256(open("/kaggle/working/exp1.py", "rb").read()).hexdigest(), "(saved in every sample_config.json; must be identical in S1, S2 and S3)")
except OSError:
    pass
print(dict(MODE=MODE, N_STEPS=N_STEPS, K=K, MIN_VALID=MIN_VALID, STAGES=STAGES, OUT=OUT, BACKEND=BACKEND))
for sg in (SEGMENTS or [dict(name="", runs=RUNS, run_stages=RUN_STAGES, stages=STAGES, n_steps_by_task=N_STEPS_BY_TASK, n_steps=N_STEPS, est_hours=EST_HOURS)]):
    if sg["name"]:
        print(f"segment {sg['name']}: out {sg['out']}, T={sg.get('temperature') or 0.7}, ~{sum(sg.get('est_hours', {}).values()):.2f} h")
    for r in sg["runs"]:
        print("  run:", r, sg.get("run_stages", {}).get(r, sg["stages"]), sg.get("n_steps_by_task", {}).get(r[1], sg["n_steps"]), "items", f"~{sg.get('est_hours', {})[r]} h" if r in sg.get("est_hours", {}) else "")
if SEGMENTS:
    print(f"TOTAL guard estimate for {MODE}: ~{sum(sum(sg.get('est_hours', {}).values()) for sg in SEGMENTS):.2f} h (budget {TIME_BUDGET_H} h; the judge cell at the end adds ~0.3 h)")
'''

P1_TOKEN = '''
# Hugging Face token for the gated Llama models: read from the Kaggle secret HF_TOKEN. Never printed.
def _get_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")

GATED = sorted({r[0] for r in RUNS if r[0].startswith("meta-llama/")})
if GATED:
    _tok = _get_hf_token()
    if not _tok:
        raise RuntimeError(
            "HF_TOKEN is missing but this run needs gated models: " + ", ".join(GATED) + ".\\n"
            "Fix: Add-ons -> Secrets -> Add secret named HF_TOKEN (a READ token from huggingface.co/settings/tokens), "
            "turn on 'Attached' for this notebook, accept the Llama license(s) on the model page(s) with the same account, "
            "then re-run this cell. (Or remove the meta-llama runs from the config.)")
    os.environ["HF_TOKEN"] = _tok       # inherited by the python subprocesses below
    del _tok
    print("HF_TOKEN found; gated models:", GATED)
else:
    print("No gated models in this run; HF_TOKEN not needed.")
'''

P1_DATA_CHECK = '''
# The knowledge tasks load public datasets (Internet ON). Fail early and loudly, and show one prompt per task and style.
# Checked PER SEGMENT with that segment's own item count and pool size (a combined MODE such as S2 mixes tasks of different sizes: gsm8k 1319, cruxeval 800, ...).
KNOWLEDGE_TASKS = ("trivia", "gsm8k", "cruxeval", "popqa")
if any(r[1] in KNOWLEDGE_TASKS for r in RUNS):
    import re
    sys.path.insert(0, "/kaggle/working")
    import exp1
    _segs = globals().get("SEGMENTS") or [dict(name="", runs=RUNS, n_steps=N_STEPS, n_steps_by_task=N_STEPS_BY_TASK, pool_by_task=POOL_BY_TASK)]
    _shown = set()
    for sg in _segs:
        for t in sorted({r[1] for r in sg["runs"] if r[1] in KNOWLEDGE_TASKS}):
            n = sg.get("n_steps_by_task", {}).get(t, sg["n_steps"])          # the run's own item count ...
            pool = sg.get("pool_by_task", {}).get(t, n)                      # ... taken from the FIRST n items of this item list
            try:
                st = exp1.build_steps(t, pool, 0)[:n]
            except Exception as e:
                if re.search(r"only \\d+ .*asked for|has only \\d+ items", str(e)):
                    raise SystemExit(f"SIZE problem, not a network problem: segment '{sg.get('name') or MODE}' needs {n} {t} items (item list of {pool}), but {e}. "
                                     f"Fix n_steps / pool_by_task of this preset (the dataset has fewer items than asked for).")
                raise SystemExit(f"Could not load the {t} dataset ({type(e).__name__}: {e}). Is Internet ON for this notebook?")
            print(f"{sg.get('name') or MODE}: {t}: {len(st)} items (list of {pool}), first id {st[0]['id']}, truth {st[0]['truth']!r}")
            if t in _shown:
                continue
            _shown.add(t)
            for style in ("default", "cot"):
                print(f"--- {t} / {style} ---")
                print(exp1.apply_prompt_style(t, st[0], style)["user"])
'''
P1_PLACEBO_CHECK = '''
# (Optional, recommended before `fullrun`) placebo load test for every model > 4B in the run. Cheap: needs only the model CONFIG
# (no weight download). Builds the random-init model in CPU RAM, splits it over both T4s, runs one 900-token forward pass.
import subprocess, sys
for m in sorted({r[0] for r in RUNS if r[0] not in (Q05, Q3, L3)}):
    r = subprocess.run([sys.executable, "/kaggle/working/exp1.py", "placebo_check", "--model", m], capture_output=True, text=True)
    print((r.stdout + r.stderr)[-1500:])
    print("PLACEBO CHECK", m, "->", "OK" if r.returncode == 0 else "FAILED: put this model in SKIP_PLACEBO in the run-loop cell")
'''

P1_EST = """
### GPU time estimates (T4 x2), separately

**`journalrun` (Llama-8B `direct`, 2000 steps, sample + hidden + placebo): about 2.4 h central, range 2.0-3.0 h**
Sampling = 66 s start-up + per-step time x 2000; per-step times from the 400-step reasoning pilot (Llama `direct`: strings 0.81 s, lists 0.47 s, code 0.24 s).

| run | sample | hidden | placebo | total |
|---|---|---|---|---|
| Llama-8B strings, `direct` | 66 + 0.81 x 2000 = 1676 s | ~755 s | ~910 s | **~52 min** |
| Llama-8B lists, `direct` | 66 + 0.47 x 2000 = 996 s | ~830 s | ~995 s | **~47 min** |
| Llama-8B code, `direct` | 66 + 0.24 x 2000 = 541 s | ~675 s | ~800 s | **~34 min** |
| | | | | **~2.2 h + 16 GB Llama download (~10 min) = ~2.4 h** |

Hidden / placebo are the Qwen-7B timings (587-721 s / 695-864 s) x 1.15 (8.0B vs 7.6B parameters).

**`knowledgepilot` (400 items, K=16, sample only): about 2.8 h central, range 1.8-4.5 h** (the least certain estimate: no measurement exists for these prompts)
Throughput measured so far: about 425 tokens/s for 23-token answers and 750-800 tokens/s for 150-300-token answers (T4 x2, tp=2); every run adds ~66 s start-up.

| run | assumed mean answer | per run |
|---|---|---|
| Qwen-7B trivia, `default` | ~12 tokens (short names) | ~5 min |
| Qwen-7B trivia, `cot` | ~150 tokens | ~18 min |
| Qwen-7B gsm8k, `default` | 10-30 tokens if it obeys "no work"; ~250 if it reasons anyway | ~8 min (5-25) |
| Qwen-7B gsm8k, `cot` | ~280 tokens (like Qwen lists `cot`: 289 tokens = 29 min) | ~30 min |
| Llama-8B trivia, `default` / `direct` | ~15 / ~8 tokens | ~6 / ~5 min |
| Llama-8B trivia, `cot` | ~170 tokens | ~25 min |
| Llama-8B gsm8k, `default` / `direct` | ~20 / ~8 tokens (default 5-40 min if it reasons) | ~8 / ~5 min |
| Llama-8B gsm8k, `cot` | ~300 tokens at ~750 tok/s | ~43 min |
| **Total** | Qwen ~61 min + Llama ~92 min = 2.5 h, + model downloads (Qwen 5 min, Llama 10 min) | **~2.8 h** |

The low end (1.8 h) is terse answers everywhere; the high end (4.5 h) is a default prompt that still triggers long reasoning and `cot` answers of 400+ tokens.
Mean tokens, truncation and `sampling_seconds` are saved per run and printed by the last cells.

**`knowledgefull`: about 10 h central, range 7.5-13 h, so plan TWO sessions** (the first ~8-9 h, the rest in a second short session; the loop is resumable)
Per-item times from the knowledge pilot (400 items; its sampling seconds minus the 66 s start-up, divided by 400), scaled to 2000 trivia / 1319 gsm8k items.

| run | stages | sample | hidden | placebo | total |
|---|---|---|---|---|---|
| Qwen-7B trivia, `default` | S H P | 66 + 0.79 x 2000 = 1640 s | ~450 s | ~560 s | **~45 min** |
| Qwen-7B gsm8k, `default` | S H P | 66 + 0.33 x 1319 = 500 s | ~300 s | ~390 s | **~20 min** |
| Llama-8B trivia, `direct` | S H P | 66 + 0.33 x 2000 = 730 s | ~520 s | ~650 s | **~32 min** |
| Llama-8B gsm8k, `direct` | S H P | 66 + 0.31 x 1319 = 475 s | ~340 s | ~430 s | **~21 min** |
| Qwen-7B trivia, `cot` | S | 66 + 0.80 x 2000 = 1670 s (Qwen answers only ~49 tokens) | | | **~28 min** |
| Qwen-7B gsm8k, `cot` | S | 66 + 2.48 x 1319 = 3340 s | | | **~56 min** |
| Llama-8B trivia, `cot` | S | 66 + 4.06 x 2000 = 8190 s | | | **~2.3 h** |
| Llama-8B gsm8k, `cot` | S | 66 + 5.17 x 1319 = 6890 s | | | **~1.9 h** |
| Llama-8B code, `cot` (400 items) | S | 260 tokens x 6400 samples at ~750 tok/s = 2220 s + 66 s | | | **~38 min** |
| Llama-8B strings, `cot` (400 items) | S | 290 tokens x 6400 / 750 = 2475 s + 66 s | | | **~42 min** |
| Llama-8B lists, `cot` (400 items) | S | 375 tokens x 6400 / 750 = 3200 s + 66 s | | | **~54 min** |
| | | | | | **sampling 8.7 h + hidden/placebo 1.0 h + downloads (Qwen 5 + Llama 10 min) = ~10 h** |

The three Llama execution-`cot` runs are an estimate of Llama being ~1.3x more verbose than Qwen's measured `cot` (197 / 220 / 289 tokens on code / strings / lists) at Llama's
measured ~750 tokens/s; they add **about 2.2 h** (range 1.5-3.2 h) and are last in the list. Hidden / placebo are scaled from the Llama journalrun timings
(521-719 s / 657-865 s for 2000 steps with longer prompts); trivia and gsm8k prompts are shorter. The two big Llama `cot` runs (trivia, gsm8k) are 42% of the total.
Each run has an hour estimate in the preset; **the loop will not start a run that would run past the session limit**, it prints which one is waiting, and you just run the cell
again in a new session (finished runs are skipped). TIME_BUDGET_H = 11 h.

### `taclpilot` (Phase 1): about 4.4 GPU hours central, range 3.2-5.7 h (sample only, 150 items per run; each run adds ~66 s vLLM start-up)

Per-item times are the measured ones from the earlier runs (sampling seconds minus 66 s start-up, divided by the items); thinking-ON times are derived from a token estimate.

| runs | assumption (per item) | per run | subtotal |
|---|---|---|---|
| Qwen2.5-7B `direct` x trivia / gsm8k / code | 0.29 / 0.28 / 0.45 s (trivia, gsm8k default; code between Llama `direct` 0.24 and Qwen default 1.0) | 110 / 107 / 134 s | **6 min** |
| Qwen2.5-7B cruxeval default / cot | ~1.2 s (like code default 1.0) / ~3.5 s (like strings cot 3.1) | 246 / 591 s | **14 min** |
| Qwen2.5-7B popqa default / cot | 0.30 s (like trivia) / 0.80 s (Qwen trivia cot, 51 tokens) | 111 / 186 s | **5 min** |
| Llama-8B cruxeval direct / cot | 0.35 s / ~4.5 s (Llama code cot 3.7, strings cot 5.8) | 118 / 741 s | **14 min** |
| Llama-8B popqa direct / cot | 0.33 s / 4.06 s (measured Llama trivia cot) | 116 / 675 s | **13 min** |
| Qwen3-8B thinking OFF x trivia / gsm8k / code | ~0.4 s (terse, like `direct`) | 126 s each | **6 min** |
| Qwen3-8B thinking ON x trivia | ~700 tokens x 16 samples / 750 tok/s = **14.9 s/item** | 2306 s | 38 min |
| Qwen3-8B thinking ON x gsm8k | ~1300 tokens = **27.7 s/item** | 4226 s | 70 min |
| Qwen3-8B thinking ON x code | ~1200 tokens = **25.6 s/item** | 3906 s | 65 min |
| model downloads (Qwen2.5-7B, Llama-8B, Qwen3-8B, ~16 GB each) | ~10 min each | | **0.5 h** |
| **Total** | thinking ON is 2.9 h of it | | **~4.4 h** |

The thinking-ON rows are the uncertain ones (no measurement exists): mean thinking length +-35% gives 1.9-3.9 h for the three runs; cap 2048 truncates the longest.
The loop will not start a run that cannot finish inside the session limit (per-run estimates are in the preset), and it is resumable.

**Cost of the full Phase 2 runs, per 1000 items (measured per-item times of the earlier runs; multiply by the items of each Phase 2 run).**
The saved Phase 2 plan (2a-2e) was not available to me, so these are unit costs, not a total:

| quantity | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| terse sample, trivia / gsm8k | 0.29 / 0.28 s -> **5 min** each | 0.33 / 0.29 s -> **5 min** each |
| terse sample, code / strings / lists (execution) | 1.0 / 1.0 / 0.75 s -> 17 / 17 / 13 min | 0.24 / 0.8 / 0.47 s -> 4 / 13 / 8 min |
| cot sample, trivia / gsm8k | 0.8 / 2.5 s -> 13 min / **0.7 h** | 4.1 / 4.9 s -> **1.1 h / 1.4 h** |
| cot sample, code / strings / lists | 2.6 / 3.1 / 4.2 s -> 0.7 / 0.9 / 1.2 h | 3.7 / 5.8 / 7.9 s -> 1.0 / 1.6 / 2.2 h |
| hidden states, trivia / gsm8k / code | 0.18 / 0.22 / 0.29 s -> 3 / 4 / 5 min | 0.20 / 0.28 / 0.26 s -> 3 / 5 / 4 min |
| placebo hidden states, trivia / gsm8k | 0.25 / 0.32 s -> 4 / 5 min | 0.27 / 0.38 s -> 5 / 6 min |
| **Qwen3-8B thinking ON** (estimated), trivia / gsm8k / code | **4.1 / 7.7 / 7.1 h** per 1000 items (14.9 / 27.7 / 25.6 s) | |

Thinking ON is by far the most expensive style: 1000 items cost about 4-8 GPU hours per task, i.e. 15-40x a Qwen2.5 cot run. Probe-analysis CPU time is separate (about 30-65 min per run).

### `taclpilot_fix`: about 0.3 GPU hours (16-20 min)

Four runs of 150 items each, sample only: Qwen2.5-7B trivia `direct` and code `direct` (~2.5 + ~2.9 min of vLLM start-up and generation), Qwen3-8B gsm8k and code thinking OFF (~2.5 min each),
plus two model downloads of ~16 GB (Qwen2.5-7B ~4 min, Qwen3-8B ~4 min) in a fresh session. The runs are ordered by model so each model is downloaded once.

### Phase 2 presets: GPU time, RE-COMPUTED from the measured `taclpilot` numbers (central, T4 x2; the per-run guard adds 10%)

**taclpilot measured 2.76 h in total** (estimate was 4.4 h). Measured facts used below: vLLM start-up is ~100 s per run (not 66 s; the first run of each model also contains its download);
**Qwen3-8B thinking ON** is much shorter than assumed: mean **311 / 397 / 244 tokens** per sample on trivia / gsm8k / code (median 186 / 287 / 235; 1.0% / 2.6% / 0.0% of samples hit the 2048 cap),
which at 520-770 tok/s is **8.6 / 12.1 / 5.0 s per item** (the estimate was 14.9 / 27.7 / 25.6). Other measured s/item: Qwen2.5 gsm8k direct 0.12, cruxeval default 1.44 / cot 5.2, popqa default 0.09 / cot 0.66;
Llama popqa direct 0.12 / cot 3.4, cruxeval cot 9.4.

| preset | content | central |
|---|---|---|
| `phase2a` | Qwen2.5-7B direct, 5 tasks, S+H+P (sample 0.9 h, hidden 0.7 h, placebo 0.9 h) | **2.5 h** |
| `phase2b_trivia` | Qwen3-8B off + on, **2000** items (the full 2a trivia list) | **4.9 h** |
| `phase2b_gsm8k` | Qwen3-8B off + on, **1319** items (all of them) | **4.5 h** |
| `phase2b_code` | Qwen3-8B off + on, **800** items (first 800 of the 2000-item list) | **1.2 h** |
| `phase2b_hidden` (optional) | hidden states, thinking OFF | 0.4 h (not in totals) |
| `phase2c` | CRUXEval 800: Qwen default S+H+P + cot, Llama direct S+H+P + cot | **4.3 h** (Llama cot alone 2.1 h) |
| `phase2d` | PopQA 2000: same models / styles | **3.0 h** |
| `phase2e` | T = 1.0, 400 items x 3 tasks, Qwen2.5-7B direct + cot | **0.9 h** |
| **Phase 2 total** (with the recommended P2B) | | **21.3 h**; with the taclpilot actually used (2.8 h) and ~1 h of downloads: **~25 h** (range ~22-28.5 h at +-30% on the thinking runs) |

With the originally planned `P2B = {trivia: 1000, gsm8k: 1000, code: 400}` the 2b runs cost only 6.6 h (total ~21 h), so the budget allows larger 2b samples; the recommended sizes
make the thinking-ON items nested-complete with 2a (all 2000 trivia items, all 1319 gsm8k items). 2e stays in.

**Session plan (<= 11 h each, 3 sessions, priority order):** S1 `phase2a` + `phase2b_trivia` + `phase2b_code` + `phase2e` = 9.5 h | S2 `phase2b_gsm8k` + `phase2c` = 8.8 h | S3 `phase2d` = 3.0 h
(S3 has room for the optional `phase2b_hidden`). The loop will not start a run that cannot finish inside the session and the notebook is resumable.

### Earlier presets (all done): GPU time estimates, for reference

**Measured:** Qwen-7B code 2000 steps (tp=2): `sample` 1274 s (about 66 s start-up + 0.60 s/step), `hidden` 587 s, `placebo` 695 s.
Quick pilot, 400 steps: Qwen-7B strings 427 s, lists 315 s (answers of 23-35 tokens, about 0.75-1.0 s/step);
Llama-8B code 888 s, strings 1535 s, lists 1767 s (answers of 112-214 tokens, about 750-870 generated tokens/s).

**`fullrun`** (2000 steps, sample + hidden + placebo; strings first)

| run | sample | hidden | placebo | total |
|---|---|---|---|---|
| Qwen-7B strings | (427-66) x5 + 66 = 1870 s = 31 min | ~10 min | ~12 min | **~53 min** |
| Qwen-7B lists | (315-66) x5 + 66 = 1310 s = 22 min | ~10 min | ~12 min | **~44 min** |
| **Total** | | | | **~1.6 h** (+ model download, 5-10 min) |

Hidden / placebo are scaled from the Qwen-7B code run (similar prompt length); the 7B placebo is dominated by random-init in CPU RAM.

**`reasoningpilot`** (400 steps, K=16, sample only)

| run | assumption | per run |
|---|---|---|
| Qwen-7B x 3 tasks, **cot** (cap 1024) | mean answer 150-400 tokens (central 250) = 1.0-2.6 M generated tokens at ~800 tok/s | **20-53 min each, central ~34** |
| Llama-8B x 3 tasks, **direct** (cap 96) | answers of 10-40 tokens, behaves like Qwen's short answers | **5-9 min each** |
| Qwen-7B code, **default** prompt (paired baseline) | measured earlier: 400 steps = 308 s | **~5 min** |
| **Total** | Qwen cot 1.0-2.7 h (central 1.7 h) + Llama 0.25-0.45 h + 5 min | **about 1.4-3.3 h, central ~2.2 h** (+ downloads 10-20 min) |

If the cot answers turn out as long as Llama's default (mean ~200 tokens), expect the central figure. The mean tokens and `sampling_seconds` of every run
are saved, and the last cell prints them. Together, `fullrun` + `reasoningpilot` are about **3.9 GPU hours (central)** of your remaining budget.
"""

P1_LOOP = '''
# Run loop: each stage is its own `python` process (frees GPU memory). A stage is skipped if its done-marker exists,
# so the notebook is resumable. Done-markers are the files each stage writes LAST.
import re, json, time, subprocess, sys
sys.path.insert(0, "/kaggle/working")
from exp1 import model_size
EXP1 = "/kaggle/working/exp1.py"
SKIP_PLACEBO = []        # model names whose placebo you want to skip (e.g. if the placebo check above failed)
T_START = time.time()
DETERMINISTIC_EXIT = 3          # exp1.py exits with this code for errors that retrying cannot fix
failures = []
timing, status, TIMING_PATH, STATUS_PATH = {}, {}, "", ""
# A combined MODE (e.g. "S1") is a list of SEGMENTS (= the presets it is made of), each with its own output folder, items, temperature, stages and estimates.
# A normal MODE is one segment built from the config variables.
SEGS = globals().get("SEGMENTS") or [dict(name="", runs=RUNS, out=OUT, n_steps=N_STEPS, k=K, stages=STAGES, run_stages=RUN_STAGES, n_steps_by_task=N_STEPS_BY_TASK,
                                          est_hours=EST_HOURS, pool_by_task=POOL_BY_TASK, temperature=TEMPERATURE, seed_mode=SEED_MODE)]


def use_segment(seg):
    """Make the config variables (and timing.json / status.json) those of one segment."""
    g = globals()
    g.update(RUNS=seg["runs"], OUT=seg["out"], N_STEPS=seg["n_steps"], K=seg.get("k", g.get("K", 16)), STAGES=seg["stages"], RUN_STAGES=seg.get("run_stages", {}),
             N_STEPS_BY_TASK=seg.get("n_steps_by_task", {}), EST_HOURS=seg.get("est_hours", {}), POOL_BY_TASK=seg.get("pool_by_task", {}),
             TEMPERATURE=seg.get("temperature"), SEED_MODE=seg.get("seed_mode"))
    os.makedirs(seg["out"], exist_ok=True)
    g["TIMING_PATH"], g["STATUS_PATH"] = os.path.join(seg["out"], "timing.json"), os.path.join(seg["out"], "status.json")
    g["timing"] = json.load(open(g["TIMING_PATH"])) if os.path.exists(g["TIMING_PATH"]) else {}
    g["status"] = json.load(open(g["STATUS_PATH"])) if os.path.exists(g["STATUS_PATH"]) else {}


def save_to_disk():
    """Everything a finished run wrote is flushed to disk before the next run starts (markers are written atomically, last), so a timeout loses at most the run in progress."""
    try:
        os.sync()
    except Exception:
        pass


def wait_gpu_free(max_s=120, limit_mib=1500):
    """Wait until the previous stage has released the GPUs: starting vLLM on a still-occupied GPU is a classic way for a run to fail."""
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            used = [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                   capture_output=True, text=True).stdout.split()]
        except Exception:
            return
        if not used or max(used) < limit_mib:
            return
        time.sleep(5)
    print(f"  (GPU memory still occupied after {max_s} s; continuing)", flush=True)


def run(label, *args):
    cmd = [sys.executable, EXP1, *args]
    print(f"\\n$ {label}\\n  {' '.join(cmd)}", flush=True)   # the HF token is in the environment, never on the command line
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print("  " + line.rstrip(), flush=True)
    p.wait()
    timing[label] = round(time.time() - t0, 1)
    json.dump(timing, open(TIMING_PATH, "w"), indent=1)
    if p.returncode != 0:
        print(f"!! FAILED ({p.returncode}): {label}", flush=True)
    return p.returncode


def run_stage(label, marker, *args, retries=1):
    """A stage counts as done only if the process exits 0 AND its done-marker file exists. Every outcome goes to status.json, so a missing run can never go unnoticed.
    Retried ONCE (after the GPUs are free again) only for crashes that may be transient (non-zero exit code, e.g. GPU memory still occupied).
    NOT retried: exit code 3 = deterministic error (bad configuration, canary failure, too few items: the same input fails again) and exit code 0 without a
    done-marker (the same input gives the same result)."""
    for attempt in range(retries + 1):
        wait_gpu_free()
        code = run(label, *args)
        if code == 0 and os.path.exists(marker):
            status[label] = "ok"
            json.dump(status, open(STATUS_PATH, "w"), indent=1)
            return True
        if code == 0:
            status[label] = "NO OUTPUT (exit code 0 but the done-marker is missing; not retried)"
        elif code == DETERMINISTIC_EXIT:
            status[label] = "FAILED (deterministic error, exit code 3; not retried)"
        else:
            status[label] = f"FAILED (exit code {code})"
        json.dump(status, open(STATUS_PATH, "w"), indent=1)
        retry = code not in (0, DETERMINISTIC_EXIT) and attempt < retries
        print(f"!! {label}: {status[label]}" + (" - retrying once" if retry else ""), flush=True)
        if not retry:
            break
    failures.append(label)
    return False


def rdir(model, task, style):
    return os.path.join(OUT, f"{model.split('/')[-1]}__{task}" + ("" if style == "default" else f"__{style}"))


out_of_time = False
for seg in SEGS:
    if out_of_time:
        break
    use_segment(seg)
    if seg["name"]:
        print(f"\\n######## segment {seg['name']} ({len(RUNS)} runs, out {OUT}) ########", flush=True)
    for model, task, style in RUNS:
        if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
            out_of_time = True
            break
        est_h = EST_HOURS.get((model, task, style), 0)
        if est_h and (time.time() - T_START) / 3600 + est_h > TIME_BUDGET_H + 0.5 and not os.path.exists(os.path.join(rdir(model, task, style), "sample_config.json")):
            print(f"SKIP for now: {model.split('/')[-1]}/{task}/{style} needs ~{est_h} h and would not finish inside this session; run this cell again in a new session.")
            out_of_time = True
            continue
        d, sz = rdir(model, task, style), (model_size(model) or 0)
        stages = RUN_STAGES.get((model, task, style), STAGES)
        tp = 2 if sz > 4 else 1                                       # 7B / 8B fp16 needs both T4s
        common = ["--model", model, "--task", task, "--out", OUT, "--prompt_style", style]
        tag = f"{model.split('/')[-1]}/{task}" + ("" if style == "default" else f"/{style}")
        if "sample" in stages and not os.path.exists(os.path.join(d, "sample_config.json")):
            if not run_stage(f"sample {tag}", os.path.join(d, "sample_config.json"), "sample", *common, "--n_steps", str(N_STEPS_BY_TASK.get(task, N_STEPS)), "--k", str(K),
                       "--min_valid", str(MIN_VALID), "--backend", BACKEND, "--tp", str(tp),
                       *(["--pool_steps", str(POOL_BY_TASK[task])] if task in POOL_BY_TASK else []),
                       *(["--temperature", str(TEMPERATURE)] if TEMPERATURE else []),
                       *(["--seed_mode", SEED_MODE] if SEED_MODE else [])):
                continue
        if "hidden" in stages and os.path.exists(os.path.join(d, "sample_config.json")) \\
                and not os.path.exists(os.path.join(d, "hidden_ids.json")):
            if not run_stage(f"hidden {tag}", os.path.join(d, "hidden_ids.json"), "hidden", *common):
                continue
        # placebo for every size: >3.5B is split over both GPUs (device map). A failed placebo does not stop the rest.
        if "placebo" in stages and model not in SKIP_PLACEBO and os.path.exists(os.path.join(d, "sample_config.json")) \\
                and not os.path.exists(os.path.join(d, "placebo_post_ids.json")):
            run_stage(f"placebo {tag}", os.path.join(d, "placebo_post_ids.json"), "hidden", *common, "--placebo")
        save_to_disk()
        print(f"  [{(time.time() - T_START) / 3600:.2f} h elapsed] {os.path.basename(rdir(model, task, style))}: stages saved", flush=True)
print("\\n" + ("STOPPED: time budget reached; re-run this cell to resume." if out_of_time else "Part 1 run loop finished."))
if failures:
    print("FAILED stages (re-run to retry; fix the cause first):", failures)
print()
print("RUN SUMMARY (S = sample, H = hidden, P = placebo done; X = expected but MISSING; - = not planned):")
missing = []
for seg in SEGS:
    use_segment(seg)
    if seg["name"]:
        print(f"  -- {seg['name']} ({OUT})")
    for model, task, style in RUNS:
        d = rdir(model, task, style)
        stages = RUN_STAGES.get((model, task, style), STAGES)
        marks = ""
        for st, mk in (("sample", "sample_config.json"), ("hidden", "hidden_ids.json"), ("placebo", "placebo_post_ids.json")):
            if st in stages:
                have = os.path.exists(os.path.join(d, mk))
                marks += st[0].upper() if have else "X"
                if not have:
                    missing.append((model.split("/")[-1], task, style, st) + ((seg["name"],) if seg["name"] else ()))
            else:
                marks += "-"
        print(f"  {os.path.basename(d):52s} {marks}")
if missing:
    print("MISSING:", missing)
    print("Put exactly these runs into a *_fix preset (same seeds, same items) and run it again.")
else:
    print("All planned stages are present.")
use_segment(SEGS[0])                        # later cells: OUT / RUNS refer to the first segment; OUTS lists all output folders
'''

P1_LOOK = '''
# Early look / go-no-go (no hidden states needed). Goal for a full run: >= ~5% of steps unanimous-wrong.
# Kill rule: a full run needs >= 30 unanimous-wrong steps in total, i.e. >= 1.5% of 2000 steps (borderline); 5% gives ~100.
import glob
from collections import Counter
print(f"{'run':40s} {'steps':>5s} {'unan_w':>6s} {'%unan_w':>7s} {'@2000':>6s} {'mixed':>5s} {'lowval%':>7s} {'sample_acc':>10s} "
      f"{'vote_acc':>8s} {'mean_tok':>8s} {'trunc%':>6s} {'gpu_s':>6s}  verdict    stages")
for p in sorted(q for o in OUTS for q in glob.glob(os.path.join(o, "*", "samples.jsonl"))):
    d = os.path.dirname(p)
    rows = [json.loads(l) for l in open(p)]
    cfgp = os.path.join(d, "sample_config.json")
    scfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    c = Counter(r["label"]["category"] for r in rows)
    n = len(rows)
    S = [x for r in rows for x in r["samples"]]
    use = [r for r in rows if r["label"]["category"] != "low_valid"]
    sacc = sum(r["label"]["frac_correct"] for r in use) / max(1, len(use))
    vacc = sum(1 for r in use if r["label"]["majority_correct"]) / max(1, len(use))
    pct = 100 * c["unan_wrong"] / max(1, n)
    verdict = "GO" if pct >= 5 else ("borderline" if pct >= 1.5 else "NO")
    done = "".join(["S" if os.path.exists(cfgp) else "-",
                    "H" if os.path.exists(os.path.join(d, "hidden_ids.json")) else "-",
                    "P" if os.path.exists(os.path.join(d, "placebo_post_ids.json")) else "-"])
    print(f"{os.path.basename(d):40s} {n:5d} {c['unan_wrong']:6d} {pct:6.1f}% {pct * 20:6.0f} {c['mixed']:5d} {100 * c['low_valid'] / max(1, n):6.1f}% "
          f"{sacc:10.2f} {vacc:8.2f} {sum(x['n_tokens'] for x in S) / max(1, len(S)):8.0f} "
          f"{100 * sum(1 for x in S if x['finish'] == 'length') / max(1, len(S)):5.1f}% {scfg.get('sampling_seconds', float('nan')):6.0f}  {verdict:10s} {done}")
    if c["low_valid"] / max(1, n) > 0.3:
        print(f"   WARNING: {c['low_valid'] / n:.0%} of steps dropped as low_valid (truncated / unparsable answers).")
    if n < 100:
        print(f"   NOTE: only {n} steps: percentages are very rough (smoke run?).")
print("\\nverdict: GO >= 5% unanimous-wrong | borderline 1.5-5% | NO < 1.5%.  trunc% = samples cut off by the token cap (counted invalid).")
print("\\nmeasured wall time per stage (seconds):")
for k, v in timing.items():
    print(f"  {k:50s} {v:8.0f}")
print("\\nNext: Save Version (Save & Run All) so the output folder becomes this notebook's output.")
'''

P1_COMPARE = '''
# Cost vs consensus errors across prompt styles (reads samples.jsonl only). With COMPARE_ROOTS pointing at earlier default-prompt
# runs on the SAME steps (same seed / n_steps), the PAIRED section shows what happens to each default unanimous-wrong step.
# compare: strict AND lenient labelling. regress: split-half (regression-to-the-mean) control for the cot effect.
# concentration: do wrong answers concentrate or disperse under cot? (all three read samples.jsonl only)
for _o in OUTS:                       # one analysis per output folder (a combined MODE has several; same-named runs of different folders must not be mixed)
    for cmd in ("compare", "regress", "concentration"):
        r = subprocess.run([sys.executable, "/kaggle/working/exp1.py", cmd, "--roots", _o, *COMPARE_ROOTS, "--out", _o],
                           capture_output=True, text=True)
        print(f"##### {cmd} ({_o})\\n", r.stdout[-9000:], r.stderr[-1500:])
'''

P1_JUDGE = '''
# LLM-judge grader for trivia, validated on the 150 hand-labelled audit rows. RUNS AUTOMATICALLY at the end of any MODE when the audit CSV exists (nothing else to switch on).
#   * AUDIT_CSV = path of the hand-labelled CSV (add it to the notebook as a Kaggle dataset). Leave "" to auto-find /kaggle/input/**/trivia_audit*.csv.
#   * JUDGE_MODELS = the judge models to validate (default: both, ~5-8 min each incl. start-up). Set JUDGE_MODELS = [] to switch the cell off.
#   * It judges ONLY the audit rows. Judging all wrong (item, answer) pairs of the trivia runs is a separate, manual step: set PAIRS_RUNS + JUDGE_PAIRS_MODEL.
# Outputs: /kaggle/working/judge/<model>_audit_judged.csv (hand_label + llm_judge) and /kaggle/working/judge/<model>/judge_eval.json (+ the printed table).
import glob, os, shutil, subprocess, sys, time
AUDIT_CSV = ""
JUDGE_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]
PAIRS_RUNS = ""            # manual, optional: folder with the trivia run folders to judge ALL their distinct wrong answers; "" = skip
JUDGE_PAIRS_MODEL = ""     # the judge model for PAIRS_RUNS
JUDGE_LATEST_START_H = 11.4   # do not start a judge later than this many hours after the run loop started (Kaggle stops at 12 h)
EXP1 = "/kaggle/working/exp1.py"
_audit = AUDIT_CSV or next(iter(sorted(glob.glob("/kaggle/input/**/trivia_audit*.csv", recursive=True))), "")
_hours = lambda: (time.time() - T_START) / 3600 if "T_START" in globals() else 0.0
if not (JUDGE_MODELS and _audit and os.path.isfile(_audit)):
    print(f"JUDGE CELL SKIPPED: audit CSV '{_audit or AUDIT_CSV}' " + ("not found" if JUDGE_MODELS else "(JUDGE_MODELS is empty)") + ". Add the labelled CSV as a dataset and/or set AUDIT_CSV.")
else:
    print(f"judge cell: audit rows from {_audit}; judges {JUDGE_MODELS}")
    if "wait_gpu_free" in globals():
        wait_gpu_free()
    if any(m.startswith("meta-llama/") for m in JUDGE_MODELS + [JUDGE_PAIRS_MODEL]):
        _t = _get_hf_token() if "_get_hf_token" in globals() else os.environ.get("HF_TOKEN")
        if _t:
            os.environ["HF_TOKEN"] = _t
    os.makedirs("/kaggle/working/judge", exist_ok=True)
    for jm in JUDGE_MODELS:
        if _hours() > JUDGE_LATEST_START_H:
            print(f"skipping judge {jm}: {_hours():.1f} h elapsed (> {JUDGE_LATEST_START_H} h); run this cell alone in the next session")
            continue
        tag = jm.split("/")[-1]
        dst = f"/kaggle/working/judge/{tag}_audit.csv"
        shutil.copy(_audit, dst)
        p = subprocess.run([sys.executable, EXP1, "judge_trivia", "--labels", dst, "--model", jm, "--judge_backend", "vllm", "--tp", "2"])
        if p.returncode != 0:
            print(f"!! judge {jm} failed (exit {p.returncode}); continuing")
            continue
        r = subprocess.run([sys.executable, EXP1, "judge_eval", "--labels", dst.replace(".csv", "_judged.csv"), "--out", f"/kaggle/working/judge/{tag}"], capture_output=True, text=True)
        print(f"#### judge {jm} on the hand labels")
        print(r.stdout[-3000:], r.stderr[-800:])
    if PAIRS_RUNS and JUDGE_PAIRS_MODEL:
        subprocess.run([sys.executable, EXP1, "judge_trivia", "--roots", PAIRS_RUNS, "--model", JUDGE_PAIRS_MODEL, "--judge_backend", "vllm", "--tp", "2",
                        "--out", "/kaggle/working/judge/pairs"])
'''

def p1_cells(mode=None, judge=True, intro=None):
    """The Part 1 cells. mode: the MODE string is fixed in the config cell (nobody edits cell 7); judge=False sets JUDGE_MODELS = [] (judge cell OFF)."""
    cfg_src = P1_CONFIG.replace('MODE = "smoke"  ', f'MODE = "{mode}"  ', 1) if mode else P1_CONFIG
    assert not mode or f'MODE = "{mode}"' in cfg_src
    judge_src = P1_JUDGE if judge else P1_JUDGE.replace('JUDGE_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]', 'JUDGE_MODELS = []', 1)
    assert judge or "JUDGE_MODELS = []" in judge_src
    return [
        md(intro or P1_INTRO), md("## 1. Install"), code(P1_INSTALL),
        md("## 2. Write the experiment script (self-contained)"), code(P1_WRITE),
        md("## 3. Config (choose MODE) and Hugging Face token"), code(cfg_src), code(P1_TOKEN),
        md("## 3b. Dataset check (knowledge tasks)"), code(P1_DATA_CHECK),
        md("## 4. (Optional) placebo load test for the big models"), code(P1_PLACEBO_CHECK), md(P1_EST),
        md("## 5. Run (resumable)"), code(P1_LOOP),
        md("## 6. Early look: unanimous-wrong share, accuracy, answer length, GPU seconds"), code(P1_LOOK),
        md("## 7. Prompt-style comparison (cost vs consensus errors)"), code(P1_COMPARE),
        md("## 8. LLM-judge grader for trivia (S1 only: validation on the hand labels)" if judge else "## 8. LLM-judge cell (OFF in this session: it runs in S1 only)"), code(judge_src),
    ]


SESSION_INTRO = {
    "S1": ("S1", "phase2a (Qwen2.5-7B `direct`, 5 tasks, sample + hidden + placebo) + phase2b_trivia + phase2b_code (Qwen3-8B thinking OFF / ON) + phase2e (T = 1.0)", "~10.4 h", True,
           "Output: `/kaggle/working/runs_S1/` (p2a, p2b, p2e) and `/kaggle/working/judge/`. Needs Internet ON and the labelled audit CSV as a dataset (the judge cell runs at the end)."),
    "S2": ("S2", "phase2b_gsm8k (Qwen3-8B thinking OFF / ON, all 1319 items) + phase2c (CRUXEval, all 800 items: Qwen2.5-7B default + cot, Llama-3.1-8B direct + cot)", "~9.7 h", False,
           "Output: `/kaggle/working/runs_S2/` (p2b, p2c). Needs Internet ON and the HF_TOKEN secret (Llama-3.1-8B licence accepted)."),
    "S3": ("S3", "phase2d (PopQA, 2000 items stratified by popularity: Qwen2.5-7B default + cot, Llama-3.1-8B direct + cot)", "~3.3 h", False,
           "Output: `/kaggle/working/runs_S3/` (p2d). Needs Internet ON and the HF_TOKEN secret (Llama-3.1-8B licence accepted)."),
}


def session_intro(k):
    name, what, est, judge, note = SESSION_INTRO[k]
    return (f"# Experiment 1, Phase 2, session {name} (GPU T4 x2)\n\n**MODE is already set to `{name}`: do not edit anything.** Contents: {what}. Guard estimate {est} (budget 11 h; "
            f"the loop does not start a run that cannot finish in the session; the notebook is resumable, just run it again). {note}\n\n"
            "Sessions S1, S2 and S3 run the SAME `exp1.py` (its SHA-256 is printed in the config cell and saved in every `sample_config.json`), the same seeds and the same item lists; "
            "each writes only to its own `runs_<session>` folder.\n\n---\n\n" + P1_INTRO)


save("exp1_part1_gpu.ipynb", p1_cells())
for _k in ("S1", "S2", "S3"):
    save(f"exp1_{_k}.ipynb", p1_cells(mode=_k, judge=SESSION_INTRO[_k][3], intro=session_intro(_k)))



# ===========================================================================
# PART 2 (CPU)
# ===========================================================================

P2_INTRO = """
# Experiment 1, Part 2 (CPU only): analysis and plot

**The idea, in simple English.** A model answers one step of a task 16 times. Usually the answers disagree and majority voting fixes
most mistakes. Sometimes **all 16 answers are the same and wrong** (a *unanimous error*); voting cannot catch those. We train a small
linear probe on the model's hidden states and ask whether it still flags those wrong answers.

* Flagged by the probe -> **Type A** ("knows but does not say").
* Missed -> **Type B** (relative to *this* model and *this* kind of probe).

**How to read `type_a_vs_size.png`.**
* One column per task. x-axis: model size (billions of parameters, log scale). **Marker shape = model family** (circle / square).
* Bottom row: **Type A share, corrected for chance.** **0 = no better than guessing, 1 = catches every unanimous error.**
  It is a *lower bound* (even a perfect probe misses a few at the 10% false-alarm rate, and Type B rows blur the training labels).
* Top row: AUROC on the unanimous steps (0.5 = guessing).
* Thick blue line = headline probe (trained on unanimous steps only); whiskers = its 95% group-bootstrap interval (all other intervals are in `report.csv`).
* Dashed lines use **no hidden states**: placebo (random-weight model), text-only, and the output-only baseline
  (answer length + log-prob combined). **The probe must beat these.** The summary table has `beats_output_baseline`, `beats_placebo`
  and `beats_text` columns: paired bootstrap tests (same resampled groups) of the headline probe against each baseline.
* A run with fewer than 30 unanimous-wrong steps is **noisy**; the notebook warns.

**Memory:** hidden states are read from disk one layer at a time (float16 memmap), so even 5000-step 8B runs fit in a few GB of RAM.

**This notebook needs no GPU and no torch.** It reads the Part 1 output files. On Kaggle (CPU notebook): add the Part 1 notebook's
**output** as input data. On a laptop: put the `runs` folder next to the notebook and set `RUNS_IN = "./runs"`.
"""

P2_INSTALL = '''
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy", "scipy", "scikit-learn", "matplotlib", "pandas", "joblib"],
                   capture_output=True, text=True)
print("deps ok" if r.returncode == 0 else r.stderr[-1500:])
'''

P2_WRITE = "%%writefile exp1.py\n" + src

P2_CONFIG = '''
# Config. RUNS_IN = where Part 1 saved its files; OUT = writable working copy (Kaggle inputs are read-only).
import os, glob, json, math, re, shutil, subprocess, sys, time
RUNS_IN = "/kaggle/input" if os.path.isdir("/kaggle/input") else "./runs"   # laptop: set e.g. r"C:\\projects\\blindspot\\runs"
OUT = "/kaggle/working/runs_analysis" if os.path.isdir("/kaggle/working") else "./runs_analysis"
REPEATS, BOOT = 5, 1        # repeated grouped CV, bootstrap CIs. Faster: REPEATS=1, BOOT=0
N_JOBS = min(os.cpu_count() or 1, 6)   # each worker copies a layer slice (7B: ~25-100 MB); 20 workers ran a 24 GB laptop out of RAM
LAYER_STRIDE = 1            # 2 = inner layer selection tries every 2nd layer (about 2x faster)
EXP1 = os.path.abspath("exp1.py")
print(dict(RUNS_IN=RUNS_IN, OUT=OUT, N_JOBS=N_JOBS))
'''

P2_COPY = '''
# Find Part 1 runs (anything with a sample_config.json = finished sampling) and copy them into the writable OUT.
found = sorted(glob.glob(os.path.join(RUNS_IN, "**", "sample_config.json"), recursive=True))
found = [os.path.dirname(p) for p in found if "runs_smoke" not in p]   # smoke runs are never analysed
print(f"found {len(found)} run folders under {RUNS_IN}")
os.makedirs(OUT, exist_ok=True)
runs = []
for src_dir in found:
    dst = os.path.join(OUT, os.path.basename(src_dir))
    if not os.path.exists(os.path.join(dst, "sample_config.json")):
        shutil.copytree(src_dir, dst, dirs_exist_ok=True)
    cfg = json.load(open(os.path.join(dst, "sample_config.json")))
    ready = os.path.exists(os.path.join(dst, "hidden_ids.json"))
    has_placebo = os.path.exists(os.path.join(dst, "placebo_post_ids.json"))
    print(f"  {os.path.basename(dst):44s} model={cfg['model']} style={cfg.get('prompt_style', 'default')}  hidden={'yes' if ready else 'MISSING'}  placebo={'yes' if has_placebo else 'no'}")
    if ready:
        runs.append((dst, cfg))
if not runs:
    print("!! No complete runs found. Check RUNS_IN / that Part 1's output was added as input data.")
'''

P2_LOOP = '''
# Analyze each run (resumable: skipped if analysis.json exists). Each run is its own process.
timing = {}
failures = []
for dst, cfg in runs:
    name = os.path.basename(dst)
    if os.path.exists(os.path.join(dst, "analysis.json")):
        if "paired_vs_placebo" not in json.load(open(os.path.join(dst, "analysis.json"))):
            # analysed before the paired tests / saved out-of-fold scores existed: cheap re-score (same seeds, reproduces the numbers)
            cmd = [sys.executable, EXP1, "rescore", "--model", cfg["model"], "--task", cfg["task"], "--out", OUT,
                   "--prompt_style", cfg.get("prompt_style", "default"), "--boot", str(BOOT), "--n_jobs", str(N_JOBS),
                   "--layer_stride", str(LAYER_STRIDE)]
            print("\\n$ (rescore)", " ".join(cmd), flush=True)
            subprocess.run(cmd)
        else:
            print("skip (done):", name)
        continue
    cmd = [sys.executable, EXP1, "analyze", "--model", cfg["model"], "--task", cfg["task"], "--out", OUT,
           "--min_valid", str(cfg.get("min_valid", 12)), "--prompt_style", cfg.get("prompt_style", "default"),
           "--repeats", str(REPEATS), "--boot", str(BOOT),
           "--n_jobs", str(N_JOBS), "--layer_stride", str(LAYER_STRIDE)]
    print("\\n$", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print("  " + line.rstrip(), flush=True)
    p.wait()
    timing[name] = round(time.time() - t0)
    if p.returncode != 0:
        failures.append(name)
        print("!! FAILED:", name)
print("\\nanalysis wall time (s):", timing)
if failures:
    print("FAILED:", failures)
'''

P2_KILL = '''
# Kill-rule check: fewer than 30 unanimous-wrong steps => the probe result is noisy.
print(f"{'run':36s} {'n_steps':>7s} {'unan_wrong':>10s} {'unan_corr':>9s} {'low_valid':>9s}")
for p in sorted(glob.glob(os.path.join(OUT, "*", "analysis.json"))):
    a = json.load(open(p))
    print(f"{os.path.basename(os.path.dirname(p)):36s} {a['n_analysis']:7d} {a['n_unan_wrong']:10d} {a['n_unan_correct']:9d} {a['low_valid_frac']:9.2f}")
    if a["n_unan_wrong"] < 30:
        print(f"   WARNING: only {a['n_unan_wrong']} unanimous-wrong steps (< 30). Result is NOISY; do not read the Type A share (kill rule).")
    if a["low_valid_frac"] > 0.3:
        print(f"   WARNING: {a['low_valid_frac']:.0%} of steps dropped as low_valid.")
    if a.get("logprob_rows_missing"):
        print(f"   WARNING: log-prob missing for {a['logprob_rows_missing']} steps; log-prob and combined baselines skipped.")
    if not any(pr["probe"].startswith("placebo_") for pr in a.get("probes", [])):
        print("   NOTE: no placebo results for this run (placebo hidden states missing).")
'''

P2_REPORT = '''
r = subprocess.run([sys.executable, EXP1, "report", "--out", OUT], capture_output=True, text=True)
print(r.stdout[-8000:], r.stderr[-2000:])
'''

P2_ROUTER = '''
# "Think only when flagged": accuracy vs GPU cost of routing steps from the terse (default-prompt) answer to the cot answer.
# Needs, for the same steps: a default-prompt run with hidden states (analysed above) and a cot run (sample only), both under OUT.
r = subprocess.run([sys.executable, EXP1, "router", "--roots", OUT, "--out", OUT], capture_output=True, text=True)
print(r.stdout[-9000:], r.stderr[-2000:])
from IPython.display import Image, display
if os.path.exists(os.path.join(OUT, "router_curves.png")):
    display(Image(filename=os.path.join(OUT, "router_curves.png")))
'''

P2_STYLES = '''
# Knowledge-vs-execution analyses (terse style vs cot, same items). CPU only. `killer` needs the terse run's oof_scores.npz (written by analyze above):
# among terse-unanimous-wrong items, does the out-of-fold probe score predict "cot will NOT fix it"? (placebo / text / output controls included)
for cmd in ("compare", "regress", "concentration", "killer"):
    r = subprocess.run([sys.executable, EXP1, cmd, "--roots", OUT, "--out", OUT], capture_output=True, text=True)
    print(f"##### {cmd}\\n", r.stdout[-12000:], r.stderr[-1500:])
'''

P2_SHOW = '''
from IPython.display import Image, display
import pandas as pd
for f in ("type_a_vs_size.png", "layer_curves.png"):
    p = os.path.join(OUT, f)
    if os.path.exists(p):
        display(Image(filename=p))
hp = os.path.join(OUT, "headline.csv")
if os.path.exists(hp):
    pd.set_option("display.width", 300, "display.max_columns", 40)
    print("Summary (typeA = chance-corrected Type A share, 95% CI; 0 = chance; lower bound). beats_output_baseline = paired bootstrap vs output len+logprob:")
    display(pd.read_csv(hp))
'''

P2_EST = """
**Rough CPU time for `analyze`.** Measured on a 20-core laptop with the full settings (5 repeats, bootstrap on): **Qwen2.5-3B 38 min** (20 workers),
**Qwen2.5-7B 73 min** (6 workers), at ~2000 steps. Expect about the same per 3B-8B run; 3 repeats and `LAYER_STRIDE = 2` cut it by roughly half.
"""

save("exp1_part2_cpu.ipynb", [
    md(P2_INTRO), md("## 1. Install (CPU libraries only)"), code(P2_INSTALL),
    md("## 2. Write the script"), code(P2_WRITE),
    md("## 3. Config and load Part 1 files"), code(P2_CONFIG), code(P2_COPY), md(P2_EST),
    md("## 4. Analyze (resumable)"), code(P2_LOOP),
    md("## 5. Kill-rule check"), code(P2_KILL),
    md("## 6. Report"), code(P2_REPORT), code(P2_SHOW),
    md("## 7. (Optional, minor) Router: think only when flagged. Needs a default-prompt run with hidden states AND a cot run on the same items"), code(P2_ROUTER),
    md("## 8. Prompt styles: strict vs lenient table, split-half control for regression to the mean, error concentration, and the killer test (does the probe predict that cot will NOT fix an error?)"), code(P2_STYLES),
])

# ===========================================================================
# JUDGE notebook (GPU): LLM-judge every wrong (item, answer) pair of the trivia and PopQA runs. No sampling.
# ===========================================================================

PJ_INTRO = """
# Experiment 1: the final LLM-judge job (GPU T4 x2, judge only, no sampling)

**MODE is fixed (`JUDGE`): do not edit anything.** Needs: Internet ON (public datasets for the gold aliases), the HF_TOKEN secret (Llama-3.1-8B licence accepted) and the
input dataset (see below). Estimated GPU time: about 2.2 h (budget 11 h; a time guard stops the judging cleanly and a re-run resumes from the checkpoint).

**Input dataset.** Create a Kaggle dataset from the zip made by `python pack_judge_input.py` (only `samples.jsonl` + `sample_config.json` of every trivia / PopQA run, about 50 MB)
and add it to this notebook. The notebook finds it automatically (any `/kaggle/input/*` folder that holds run folders).

**Steps.**
1. **Main judge: Llama-3.1-8B-Instruct** judges every distinct (item, answer) pair that the v2 grader calls wrong, over ALL trivia and PopQA runs (old and new): `runs_JUDGE/llama/judge_cache.json`.
2. **Cross-check: Qwen2.5-7B-Instruct** judges the pairs that ONLY Llama runs produced, plus a random calibration sample (3000) of pairs no Llama run produced: `runs_JUDGE/qwen_crosscheck/judge_cache.json`.
3. `judge_compare` (CPU): the self-bias of the Llama judge = (P(Llama says correct) - P(Qwen says correct)) on Llama's own answers minus the same difference on the calibration answers (difference-in-differences).

**Download at the end:** the whole `runs_JUDGE` folder (the two `judge_cache.json`, `judge_compare.json`, `status.json`; the `judge_partial.jsonl` checkpoints can be deleted).
Afterwards, on the laptop: `python exp1.py graders --roots <runs> --judge_cache runs_JUDGE/llama/judge_cache.json` gives v2 / v3 / v2+judge side by side for trivia and PopQA.
"""

PJ_CONFIG = """
# Config (fixed). The judge pipeline needs vLLM; MODE is fixed so nobody edits this cell.
import math, os, glob
MODE = "JUDGE"
JUDGE_MAIN = "meta-llama/Llama-3.1-8B-Instruct"
JUDGE_CROSS = "Qwen/Qwen2.5-7B-Instruct"
N_CALIB = 3000                 # calibration pairs (no Llama answer) added to the cross-check
CHUNK = 8000                   # pairs per vLLM call; a checkpoint (judge_partial.jsonl) is written after every chunk
TIME_BUDGET_H = 11.0           # stop cleanly before Kaggle's 12 h limit; just re-run to resume
OUT = "/kaggle/working/runs_JUDGE"
S_PER_PAIR = 0.07              # estimated judge seconds per pair on 2 x T4 (13,582 pairs ~ 15 min was the earlier estimate; NOT yet measured)
EST_LOAD_S = 400               # start-up + model download
INPUT_ROOT = ""                # "" = auto-detect the Kaggle input dataset that contains run folders
if not INPUT_ROOT:
    cands = sorted({os.path.relpath(p, "/kaggle/input").split(os.sep)[0] for p in glob.glob("/kaggle/input/**/sample_config.json", recursive=True)})
    if len(cands) != 1:
        raise SystemExit("Expected exactly ONE input dataset with run folders (sample_config.json + samples.jsonl) under /kaggle/input, found: %s. Add the judge-input dataset "
                         "(zip made by pack_judge_input.py) or set INPUT_ROOT." % (cands or "none"))
    INPUT_ROOT = os.path.join("/kaggle/input", cands[0])
n_runs = len(glob.glob(os.path.join(INPUT_ROOT, "**", "sample_config.json"), recursive=True))
print(dict(MODE=MODE, INPUT_ROOT=INPUT_ROOT, run_folders=n_runs, OUT=OUT, BACKEND=BACKEND))
if n_runs < 20:
    raise SystemExit(f"only {n_runs} run folders in {INPUT_ROOT}; expected about 25 (all trivia / PopQA runs, old and new)")
RUNS = [(JUDGE_MAIN, "judge", "judge"), (JUDGE_CROSS, "judge", "judge")]      # only used by the HF-token cell below (which models are gated)
import hashlib
try:
    print("exp1.py sha256:", hashlib.sha256(open("/kaggle/working/exp1.py", "rb").read()).hexdigest())
except OSError:
    pass
"""

PJ_RUN = """
# Run the judge steps (each its own process; resumable: a step is skipped when its judge_cache.json exists; the checkpoint inside a step makes a crash cheap).
import json, subprocess, sys, time
EXP1 = "/kaggle/working/exp1.py"
T_START = time.time()
os.makedirs(OUT, exist_ok=True)
STATUS_PATH = os.path.join(OUT, "status.json")
status = json.load(open(STATUS_PATH)) if os.path.exists(STATUS_PATH) else {}
failures = []
STEPS = [("llama_main", JUDGE_MAIN, "all", os.path.join(OUT, "llama"), "~71,445 pairs"),
         ("qwen_crosscheck", JUDGE_CROSS, "crosscheck", os.path.join(OUT, "qwen_crosscheck"), "~25,700 pairs")]


def wait_gpu_free(max_s=120, limit_mib=1500):
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            used = [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()]
        except Exception:
            return
        if not used or max(used) < limit_mib:
            return
        time.sleep(5)


def run_step(name, model, subset, out, what):
    marker = os.path.join(out, "judge_cache.json")
    if os.path.exists(marker):
        status[name] = "ok"
        print(f"skip (done): {name}")
        return True
    left_min = TIME_BUDGET_H * 60 - (time.time() - T_START) / 60
    if left_min < 25:
        print(f"SKIP for now: {name} ({what}): only {left_min:.0f} min of the session left; run this cell again in a new session (the checkpoint is kept).")
        status[name] = "NOT STARTED (time budget)"
        return False
    for attempt in range(2):
        wait_gpu_free()
        cmd = [sys.executable, EXP1, "judge_trivia", "--roots", INPUT_ROOT, "--model", model, "--judge_backend", "vllm", "--tp", "2", "--out", out,
               "--pair_subset", subset, "--n_calib", str(N_CALIB), "--chunk", str(CHUNK), "--max_minutes", str(max(10, left_min - 10))]
        print(f"\\n$ {name}: {what}\\n  {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print("  " + line.rstrip(), flush=True)
        p.wait()
        if os.path.exists(marker):
            status[name] = "ok"
            json.dump(status, open(STATUS_PATH, "w"), indent=1)
            return True
        status[name] = f"INCOMPLETE (exit {p.returncode}); re-run to resume from judge_partial.jsonl"
        json.dump(status, open(STATUS_PATH, "w"), indent=1)
        if p.returncode == 0:
            break                       # stopped by the time guard (not a crash): no retry
        print(f"!! {name}: exit {p.returncode}" + (" - retrying once (resumes from the checkpoint)" if attempt == 0 else ""), flush=True)
    failures.append(name)
    return False


for name, model, subset, out, what in STEPS:
    if not run_step(name, model, subset, out, what):
        if name == "llama_main":
            break                       # the cross-check is only meaningful next to the main judge
json.dump(status, open(STATUS_PATH, "w"), indent=1)
print("\\nSTATUS:", status)
if failures:
    print("FAILED / incomplete steps (re-run this cell to resume):", failures)
"""

PJ_COMPARE = """
# Self-bias of the Llama judge (CPU): needs both judge_cache.json files.
a, b = os.path.join(OUT, "llama", "judge_cache.json"), os.path.join(OUT, "qwen_crosscheck", "judge_cache.json")
if os.path.exists(a) and os.path.exists(b):
    r = subprocess.run([sys.executable, "/kaggle/working/exp1.py", "judge_compare", "--judge_cache", a, "--judge_cache2", b, "--out", OUT], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-1500:])
else:
    print("judge_compare skipped: both judge_cache.json files are needed (run the cell above again until the status says ok).")
print("\\nFiles to download:", [os.path.join(dp, f) for dp, _, fs in os.walk(OUT) for f in fs if not f.endswith(".jsonl")])
"""

save("exp1_JUDGE.ipynb", [
    md(PJ_INTRO), md("## 1. Install"), code(P1_INSTALL),
    md("## 2. Write the experiment script (self-contained)"), code(P1_WRITE),
    md("## 3. Config (fixed) and Hugging Face token"), code(PJ_CONFIG), code(P1_TOKEN),
    md("## 4. Judge (resumable, time-guarded)"), code(PJ_RUN),
    md("## 5. Self-bias of the Llama judge"), code(PJ_COMPARE),
])


# ===========================================================================
# PROMPT notebook (GPU): better "thinking" prompts on the knowledge tasks (recall, stepback) vs a same-session re-run of cot, on the stored UW selections + controls.
# ===========================================================================
import os as _os
_PIP = _os.path.join("runs_combined", "phase2", "prompt_items.json")
_PI = json.load(open(_PIP)) if _os.path.exists(_PIP) else {}
PROMPT_ITEMS = {k: {"model": v["model"], "task": v["task"], "n_pool": v["n_pool"], "seed": v["seed"], "ids": v["ids"]} for k, v in _PI.items()}
PROMPT_STYLES_TEST = ["cot", "recall", "stepback"]
# seconds per item (16 samples) of the stored full-size cot runs, start-up excluded; recall / stepback assumed up to 2x cot (longer replies); used only by the time guard
PROMPT_COT_S_PER_ITEM = {("Qwen/Qwen2.5-7B-Instruct", "trivia"): 0.72, ("Qwen/Qwen2.5-7B-Instruct", "popqa"): 0.87,
                         ("meta-llama/Llama-3.1-8B-Instruct", "trivia"): 4.06, ("meta-llama/Llama-3.1-8B-Instruct", "popqa"): 3.45}
PROMPT_LOAD_S = 360              # model load + canary per run
PROMPT_STYLE_FACTOR = {"cot": 1.0, "recall": 2.0, "stepback": 2.0}

PP_INTRO = """
# Experiment 1: prompt test on the knowledge tasks (GPU T4 x2)

**MODE is fixed (`PROMPT`): do not edit anything.** Question: is the low repair of knowledge errors just our plain CoT prompt? Two structured "thinking" prompts are tested on the
items that were unanimous-wrong on terse samples 1-8 in the stored runs (plus a random 200-item control per model x task):

* `recall`: "Before answering, write down the key facts you remember about the people, places, dates or things in the question, in 2-5 short lines. Then use those facts to reason to the answer."
* `stepback` (Step-Back prompting, Zheng et al. 2023): "First ask yourself a more general background question about this topic and answer it. Then use that background to answer the original question."
* `cot`: the plain cot prompt, **re-run in this session** on the same items (same vLLM version), so the new prompts are compared with cot under identical conditions.

Same system prompt, ANSWER line, K = 16, T = 0.7, seed 0 (seed_mode engine), max_tokens 1024. Models: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct; tasks: trivia, PopQA. 12 sampling runs, then the
Llama-3.1-8B judge (prompt v2) on the NEW wrong (item, answer) pairs only.

**Needs:** Internet ON (datasets and models), the **HF_TOKEN** secret (Llama-3.1-8B: 6 sampling runs and the judge step), GPU T4 x2. **Optional input dataset:** the earlier
`judge_cache.json` (Llama judge, 71,445 pairs); with it only new pairs are judged, without it all wrong pairs of these runs are judged (slower, same result).
Estimated time: about 4-6 h (budget 11 h; a time guard skips what would not finish, re-running the notebook resumes). **Download at the end:** the whole `runs_PROMPT` folder.
"""

PP_CONFIG = '''
# Config (fixed). Items: the ids are embedded below (made by runs_combined/phase2/prompt_items.py from the stored runs); they are written to prompt_items/ and passed with --ids_file.
import json, os, glob, hashlib
MODE = "PROMPT"
OUT = "/kaggle/working/runs_PROMPT"
ITEM_DIR = "/kaggle/working/prompt_items"
K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 16, 12, 0.7, 0, "engine"
TIME_BUDGET_H = 11.0
JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
STYLES = __STYLES__
ITEMS = __ITEMS__
COT_S_PER_ITEM = {tuple(k.split("|")): v for k, v in __COTS__.items()}
STYLE_FACTOR = __FACTOR__
LOAD_S = __LOAD__
os.makedirs(ITEM_DIR, exist_ok=True)
RUNS, IDS_FILE, N_POOL, EST_HOURS = [], {}, {}, {}
for key, it in ITEMS.items():
    model, task = it["model"], it["task"]
    p = os.path.join(ITEM_DIR, f"{model.split('/')[-1]}__{task}.json")
    json.dump({"ids": it["ids"]}, open(p, "w"))
    for style in STYLES:
        RUNS.append((model, task, style))
        IDS_FILE[(model, task, style)] = p
        N_POOL[(model, task, style)] = it["n_pool"]
        EST_HOURS[(model, task, style)] = round((LOAD_S + len(it["ids"]) * COT_S_PER_ITEM[(model, task)] * STYLE_FACTOR[style]) / 3600, 2)
RUNS.sort(key=lambda r: (r[0].startswith("meta-llama"), r[1], STYLES.index(r[2])))      # cheap Qwen runs first; cot first within a model x task
PREV = sorted(glob.glob("/kaggle/input/**/judge_cache.json", recursive=True))
if len(PREV) > 1:
    raise SystemExit(f"more than one judge_cache.json under /kaggle/input: {PREV}; attach only the Llama judge cache")
PREV_JUDGE_CACHE = PREV[0] if PREV else ""
print(dict(MODE=MODE, OUT=OUT, runs=len(RUNS), items={k: len(v["ids"]) for k, v in ITEMS.items()}, est_total_h=round(sum(EST_HOURS.values()), 2),
           prev_judge_cache=PREV_JUDGE_CACHE or "none (all wrong pairs are judged)"))
try:
    print("exp1.py sha256:", hashlib.sha256(open("/kaggle/working/exp1.py", "rb").read()).hexdigest())
except OSError:
    pass
'''.replace("__STYLES__", json.dumps(PROMPT_STYLES_TEST)).replace("__ITEMS__", json.dumps(PROMPT_ITEMS)).replace(
    "__COTS__", json.dumps({f"{m}|{t}": v for (m, t), v in PROMPT_COT_S_PER_ITEM.items()})).replace("__FACTOR__", json.dumps(PROMPT_STYLE_FACTOR)).replace("__LOAD__", str(PROMPT_LOAD_S))

PP_RUN = r'''
# Run loop: one `python exp1.py sample` process per run (frees GPU memory); a run is skipped when its sample_config.json (written last) exists; time guard; status.json; RUN SUMMARY.
import subprocess, sys, time
EXP1 = "/kaggle/working/exp1.py"
DETERMINISTIC_EXIT = 3
T_START = time.time()
os.makedirs(OUT, exist_ok=True)
STATUS_PATH = os.path.join(OUT, "status.json")
status = json.load(open(STATUS_PATH)) if os.path.exists(STATUS_PATH) else {}
failures = []


def wait_gpu_free(max_s=120, limit_mib=1500):
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            used = [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()]
        except Exception:
            return
        if not used or max(used) < limit_mib:
            return
        time.sleep(5)


def rdir(model, task, style):
    return os.path.join(OUT, f"{model.split('/')[-1]}__{task}__{style}")


def run_stage(label, marker, cmd, retries=1):
    """Done = exit 0 AND marker exists. Retried once only for possibly transient crashes; exit 3 (deterministic, e.g. canary failure or a missing item id) is not retried."""
    for attempt in range(retries + 1):
        wait_gpu_free()
        print(f"\n$ {label}\n  {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print("  " + line.rstrip(), flush=True)
        p.wait()
        if p.returncode == 0 and os.path.exists(marker):
            status[label] = "ok"
            json.dump(status, open(STATUS_PATH, "w"), indent=1)
            return True
        status[label] = ("NO OUTPUT (exit 0, marker missing)" if p.returncode == 0 else
                         "FAILED (deterministic error, exit code 3; not retried)" if p.returncode == DETERMINISTIC_EXIT else f"FAILED (exit code {p.returncode})")
        json.dump(status, open(STATUS_PATH, "w"), indent=1)
        if p.returncode in (0, DETERMINISTIC_EXIT) or attempt == retries:
            break
        print(f"!! {label}: {status[label]} - retrying once", flush=True)
    failures.append(label)
    return False


out_of_time = False
for model, task, style in RUNS:
    d = rdir(model, task, style)
    label = f"sample {model.split('/')[-1]}/{task}/{style}"
    if os.path.exists(os.path.join(d, "sample_config.json")):
        status[label] = "ok"
        print("skip (done):", label)
        continue
    el = (time.time() - T_START) / 3600
    if el + EST_HOURS[(model, task, style)] > TIME_BUDGET_H:
        print(f"SKIP for now: {label} needs ~{EST_HOURS[(model, task, style)]} h, {el:.2f} h used; run this cell again in a new session.")
        status[label] = "NOT STARTED (time budget)"
        out_of_time = True
        continue
    cmd = [sys.executable, EXP1, "sample", "--model", model, "--task", task, "--out", OUT, "--prompt_style", style, "--n_steps", str(N_POOL[(model, task, style)]),
           "--ids_file", IDS_FILE[(model, task, style)], "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE), "--seed", str(SEED),
           "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"]
    run_stage(label, os.path.join(d, "sample_config.json"), cmd)
    try:
        os.sync()
    except Exception:
        pass
    print(f"  [{(time.time() - T_START) / 3600:.2f} h elapsed]", flush=True)
json.dump(status, open(STATUS_PATH, "w"), indent=1)
print("\n" + ("STOPPED: time budget reached; re-run this cell to resume." if out_of_time else "Sampling loop finished."))
print("\nRUN SUMMARY (S = sampled, X = MISSING):")
missing = []
for model, task, style in RUNS:
    have = os.path.exists(os.path.join(rdir(model, task, style), "sample_config.json"))
    print(f"  {os.path.basename(rdir(model, task, style)):52s} {'S' if have else 'X'}")
    if not have:
        missing.append((model.split("/")[-1], task, style))
print("MISSING:", missing if missing else "none")
if failures:
    print("FAILED (re-run this cell to retry):", failures)
'''

PP_JUDGE = r'''
# Judge (Llama-3.1-8B, prompt v2) the NEW wrong (item, answer) pairs of the runs above. Needs all 12 runs (otherwise the cache would miss pairs); resumable and time-guarded.
JUDGE_OUT = os.path.join(OUT, "judge")
marker = os.path.join(JUDGE_OUT, "judge_cache.json")
done_runs = [r for r in RUNS if os.path.exists(os.path.join(rdir(*r), "sample_config.json"))]
left_min = TIME_BUDGET_H * 60 - (time.time() - T_START) / 60
if os.path.exists(marker):
    status["judge"] = "ok"
    print("skip (done): judge")
elif len(done_runs) < len(RUNS):
    status["judge"] = f"NOT STARTED ({len(RUNS) - len(done_runs)} sampling runs missing)"
    print("judge NOT started:", status["judge"], "- run the sampling cell again first.")
elif left_min < 25:
    status["judge"] = "NOT STARTED (time budget)"
    print(f"judge NOT started: only {left_min:.0f} min left; run this cell again in a new session (the checkpoint is kept).")
else:
    cmd = [sys.executable, EXP1, "judge_trivia", "--roots", OUT, "--model", JUDGE_MODEL, "--judge_backend", "vllm", "--tp", "2", "--out", JUDGE_OUT,
           "--pair_subset", "all", "--chunk", "4000", "--max_minutes", str(max(10, left_min - 10))] + (["--prev_judge_cache", PREV_JUDGE_CACHE] if PREV_JUDGE_CACHE else [])
    run_stage("judge", marker, cmd)
json.dump(status, open(STATUS_PATH, "w"), indent=1)
print("\nSTATUS:", json.dumps(status, indent=1))
print("\nDownload the whole folder:", OUT)
'''

if PROMPT_ITEMS:
    save("exp1_PROMPT.ipynb", [
        md(PP_INTRO), md("## 1. Install"), code(P1_INSTALL),
        md("## 2. Write the experiment script (self-contained)"), code(P1_WRITE),
        md("## 3. Config (fixed) and Hugging Face token"), code(PP_CONFIG), code(P1_TOKEN),
        md("## 4. Sample: cot (re-run), recall, stepback on the stored items (resumable, time-guarded)"), code(PP_RUN),
        md("## 5. Judge the new wrong pairs (Llama-3.1-8B, prompt v2)"), code(PP_JUDGE),
    ])
else:
    print("exp1_PROMPT.ipynb NOT written: runs_combined/phase2/prompt_items.json is missing (run runs_combined/phase2/prompt_items.py first)")


# ===========================================================================
# MECHANISM notebooks (runs_combined/mechanism/DECISION_RULES.md, PLAN.md): RECOG (recognition test), THIRD_SMOKE, THIRD (staged run).
# They embed NO big file (Kaggle: "kernel source must be less than 1 megabytes"): exp1.py and recognition_items.json are copied into
# kaggle_upload/blindspot-mech/ (+ MANIFEST.txt) for a Kaggle dataset; each notebook's first code cell finds them under /kaggle/input/**,
# checks their sha256 against the values written into the notebook, and stops if any differs or is missing.
# ===========================================================================
import hashlib as _hl
import shutil as _sh
_RIP = _os.path.join("runs_combined", "mechanism", "recognition_items.json")
_RI_OK = _os.path.exists(_RIP)


def _rule_sha(fname):
    p = _os.path.join("runs_combined", "mechanism", fname)
    return next((l.split(":", 1)[1].strip() for l in open(p) if l.startswith("sha256:")), "") if _os.path.exists(p) else ""


RULE_HASHES = {"DECISION_RULES.md": _rule_sha("DECISION_RULES.sha256.txt"),
               "DECISION_RULES_AMENDMENT_1.md": _rule_sha("DECISION_RULES_AMENDMENT_1.sha256.txt"),
               "DECISION_RULES_AMENDMENT_2.md": _rule_sha("DECISION_RULES_AMENDMENT_2.sha256.txt"),
               "DECISION_RULES_AMENDMENT_3.md": _rule_sha("DECISION_RULES_AMENDMENT_3.sha256.txt"),
               "DECISION_RULES_AMENDMENT_4.md": _rule_sha("DECISION_RULES_AMENDMENT_4.sha256.txt")}
THIRD_ELIGIBLE = ["ibm-granite/granite-3.1-8b-instruct"]      # amendment 4: Mistral failed the reasoning check; Granite is the only eligible third-family model
_RULES_OK = all(RULE_HASHES.values())
UPLOAD_DIR = _os.path.join("kaggle_upload", "blindspot-mech")
UPLOAD_SOURCES = {"exp1.py": "exp1.py", "recognition_items.json": _RIP}       # every file the three notebooks need from the dataset
THIRD_MODELS = ["mistralai/Mistral-7B-Instruct-v0.3", "ibm-granite/granite-3.1-8b-instruct"]
THIRD_TASKS = {"gsm8k": 1319, "cruxeval": 800, "trivia": 2000, "popqa": 2000}          # full item lists (seed 0), as in the Qwen / Llama runs
# seconds per item (16 samples), start-up excluded, of the stored Llama-3.1-8B runs (the slower family; used as the upper estimate by the time guards)
THIRD_S_PER_ITEM = {("gsm8k", "direct"): 0.24, ("gsm8k", "cot"): 4.86, ("cruxeval", "direct"): 0.82, ("cruxeval", "cot"): 9.56,
                    ("trivia", "direct"): 0.30, ("trivia", "cot"): 4.06, ("popqa", "direct"): 0.48, ("popqa", "cot"): 3.45}
THIRD_LOAD_S = 300
MECH_NOTEBOOKS = ("exp1_RECOG.ipynb", "exp1_THIRD_SMOKE.ipynb", "exp1_THIRD.ipynb")


def _file_sha(p):
    return _hl.sha256(open(p, "rb").read()).hexdigest()


def write_upload_dir():
    """Copy the dataset files (byte-exact) into kaggle_upload/blindspot-mech/ and write MANIFEST.txt; returns {name: sha256}."""
    _os.makedirs(UPLOAD_DIR, exist_ok=True)
    for f in _os.listdir(UPLOAD_DIR):                      # nothing stale may stay in the dataset folder
        if f not in UPLOAD_SOURCES and f != "MANIFEST.txt":
            _os.remove(_os.path.join(UPLOAD_DIR, f))
    shas = {}
    for name, src in UPLOAD_SOURCES.items():
        _sh.copyfile(src, _os.path.join(UPLOAD_DIR, name))
        shas[name] = _file_sha(_os.path.join(UPLOAD_DIR, name))
        assert shas[name] == _file_sha(src)
    lines = ["Files for the Kaggle dataset used by exp1_RECOG.ipynb, exp1_THIRD_SMOKE.ipynb and exp1_THIRD.ipynb (written by make_notebook.py).",
             "Upload exactly these files (any dataset name). Each notebook checks every sha256 below before it runs.", "",
             "sha256                                                            size_bytes  file"]
    lines += [f"{shas[n]}  {_os.path.getsize(_os.path.join(UPLOAD_DIR, n)):>10}  {n}" for n in UPLOAD_SOURCES]
    lines += ["", "rule hashes printed by the notebooks (the rule files themselves are in runs_combined/mechanism/):"] + [f"{v}  {k}" for k, v in RULE_HASHES.items()]
    open(_os.path.join(UPLOAD_DIR, "MANIFEST.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return shas


MECH_FETCH = r'''
# INPUT CHECK (first cell). The files come from the attached Kaggle dataset (any dataset name: they are found with a glob under /kaggle/input).
# Each must match the sha256 written below (= kaggle_upload/blindspot-mech/MANIFEST.txt); otherwise this cell STOPS the notebook.
import glob, hashlib, json, os, shutil
EXPECTED = __EXPECTED__
RULE_HASHES = __RULES__
NEED_SMOKE_DECISION = __SMOKE__


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_problems, FOUND = [], {}
for _name, _want in EXPECTED.items():
    _cands = sorted(glob.glob(os.path.join("/kaggle/input", "**", _name), recursive=True))
    _shas = {p: _sha256(p) for p in _cands}
    print(f"{_name}: expected sha256 {_want}")
    for p, s in _shas.items():
        print(f"   found {p}  sha256 {s}  {'OK' if s == _want else 'DOES NOT MATCH'}")
    _good = [p for p in _cands if _shas[p] == _want]
    if _good:
        FOUND[_name] = _good[0]
    else:
        _problems.append(f"{_name}: " + ("not found under /kaggle/input" if not _cands else f"{len(_cands)} file(s) found, none with the expected sha256"))
SMOKE_DECISION_PATH = ""
if NEED_SMOKE_DECISION:
    _sd = sorted(glob.glob(os.path.join("/kaggle/input", "**", "smoke_decision.json"), recursive=True))
    if not _sd:
        _problems.append("smoke_decision.json: not found under /kaggle/input (attach runs_THIRD_SMOKE/smoke_decision.json, the output of exp1_THIRD_SMOKE)")
    elif len(_sd) > 1:
        _problems.append(f"smoke_decision.json: {len(_sd)} copies found under /kaggle/input ({_sd}); attach exactly one")
    else:
        SMOKE_DECISION_PATH = _sd[0]
        print("smoke_decision.json:", SMOKE_DECISION_PATH, "sha256", _sha256(SMOKE_DECISION_PATH))
        print(open(SMOKE_DECISION_PATH).read())
if _problems:
    raise RuntimeError("STOP - input check failed:\n  " + "\n  ".join(_problems) +
                       "\nUpload the files of kaggle_upload/blindspot-mech/ (see MANIFEST.txt) as a Kaggle dataset, attach it to this notebook and run again.")
for _name, p in FOUND.items():
    _dst = os.path.join("/kaggle/working", _name)
    shutil.copyfile(p, _dst)
    if _sha256(_dst) != EXPECTED[_name]:
        raise RuntimeError(f"STOP - the copy of {_name} in /kaggle/working does not match its sha256")
    print("copied", p, "->", _dst)
for _k, _v in RULE_HASHES.items():
    print(f"{_k} sha256 recorded before this notebook was built: {_v}")
DECISION_RULES_SHA256 = RULE_HASHES["DECISION_RULES.md"]
print("INPUT CHECK PASSED")
'''

MECH_COMMON = r'''
# Shared helpers: one subprocess per stage (frees GPU memory); done = exit 0 AND marker file; status.json; exit 3 (deterministic) is not retried.
import json, os, sys, time, glob, shutil, hashlib, subprocess
EXP1 = "/kaggle/working/exp1.py"
DETERMINISTIC_EXIT = 3
T_START = time.time()
os.makedirs(OUT, exist_ok=True)
STATUS_PATH = os.path.join(OUT, "status.json")
status = json.load(open(STATUS_PATH)) if os.path.exists(STATUS_PATH) else {}
failures = []
print("exp1.py sha256:", hashlib.sha256(open(EXP1, "rb").read()).hexdigest())
print("DECISION_RULES.md sha256 recorded before this notebook was built:", DECISION_RULES_SHA256)


def save_status():
    json.dump(status, open(STATUS_PATH, "w"), indent=1)


def wait_gpu_free(max_s=120, limit_mib=1500):
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            used = [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()]
        except Exception:
            return
        if not used or max(used) < limit_mib:
            return
        time.sleep(5)


def run_stage(label, marker, cmd, retries=1):
    if os.path.exists(marker):
        status[label] = "ok"
        save_status()
        print("skip (done):", label)
        return True
    for attempt in range(retries + 1):
        wait_gpu_free()
        print(f"\n$ {label}\n  {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print("  " + line.rstrip(), flush=True)
        p.wait()
        if p.returncode == 0 and os.path.exists(marker):
            status[label] = "ok"
            save_status()
            return True
        status[label] = ("NO OUTPUT (exit 0, marker missing)" if p.returncode == 0 else
                         "FAILED (deterministic error, exit code 3; not retried)" if p.returncode == DETERMINISTIC_EXIT else f"FAILED (exit code {p.returncode})")
        save_status()
        if p.returncode in (0, DETERMINISTIC_EXIT) or attempt == retries:
            break
        print(f"!! {label}: {status[label]} - retrying once", flush=True)
    failures.append(label)
    return False


def hours_used():
    return (time.time() - T_START) / 3600


def zip_outputs():
    z = shutil.make_archive(OUT, "zip", OUT)
    print("zipped:", z, f"({os.path.getsize(z) / 1e6:.1f} MB) - download this file")
'''

MECH_TOKEN = r'''
# Hugging Face token (Kaggle secret HF_TOKEN), needed for the gated models listed in GATED. Never printed.
def _get_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")

if GATED:
    _tok = _get_hf_token()
    if not _tok:
        raise RuntimeError("HF_TOKEN is missing but these gated models are needed: " + ", ".join(GATED) + ". Add-ons -> Secrets -> HF_TOKEN (read token), "
                           "attach it, accept the licence / terms on each model page with the same account, then re-run this cell.")
    os.environ["HF_TOKEN"] = _tok
    del _tok
    print("HF_TOKEN found; gated models:", GATED)
else:
    print("no gated models; HF_TOKEN not needed")
'''

_INPUT_NOTE = ("**Input dataset (required):** upload the files of `kaggle_upload/blindspot-mech/` (`exp1.py`, `recognition_items.json`; see `MANIFEST.txt`) as a Kaggle "
               "dataset and attach it (any name). The first cell finds them under `/kaggle/input`, checks their sha256 and stops if anything is missing or different.")

# ---------------- RECOG ----------------
RC_INTRO = """
# Mechanism test 1: recognition (GPU T4 x2, HF transformers; no vLLM)

**MODE is fixed (`RECOG`): do not edit anything.** For the selected trivia / PopQA items of the stored runs (and 200 always-correct items per model x task),
the stored terse chat prompt + `ANSWER:` is continued with the gold answer, a same-type foil (the gold of another item) and the model's own wrong answer;
each continuation's mean log-prob per token is recorded (teacher forcing, fp16). The decision is made later on CPU by
`runs_combined/mechanism/recognition_analysis.py` with the rules frozen in `runs_combined/mechanism/DECISION_RULES.md` and its amendments 1-3 (hashes printed below).

""" + _INPUT_NOTE + """

**Needs:** GPU T4 x2, Internet ON, the **HF_TOKEN** secret (Llama-3.1-8B). **Estimated time: about 25-40 min** (2 model downloads + ~3,100 forward passes).
**Download at the end:** `/kaggle/working/runs_RECOG.zip` (or the `runs_RECOG` folder).
"""

RC_CONFIG = r'''
# Config (fixed). The items (runs_combined/mechanism/make_recognition_items.py) were copied and sha256-checked by the first cell.
import json, os, hashlib
MODE = "RECOG"
OUT = "/kaggle/working/runs_RECOG"
MODELS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]
GATED = [m for m in MODELS if m.startswith(("meta-llama/", "mistralai/"))]
ITEMS_FILE = "/kaggle/working/recognition_items.json"
_items = json.load(open(ITEMS_FILE, encoding="utf-8"))
print(MODE, "items:", len(_items["items"]), {m: sum(it["model"] == m for it in _items["items"]) for m in MODELS},
      "items sha256:", hashlib.sha256(open(ITEMS_FILE, "rb").read()).hexdigest()[:16])
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "GPUs", torch.cuda.device_count())
'''

RC_RUN = r'''
# Score both models (one process each; resumable: a re-run skips scored items; done = recognition_config.json, which holds versions + exp1 sha256).
for m in MODELS:
    tag = m.split("/")[-1]
    run_stage(f"recognition {tag}", os.path.join(OUT, tag, "recognition_config.json"),
              [sys.executable, EXP1, "recognition", "--model", m, "--items", ITEMS_FILE, "--out", OUT])
    print(f"  [{hours_used():.2f} h elapsed]")
save_status()
print("\nRUN SUMMARY:")
for m in MODELS:
    tag = m.split("/")[-1]
    cp = os.path.join(OUT, tag, "recognition_config.json")
    print(f"  {tag:28s}", "DONE" if os.path.exists(cp) else "MISSING", json.load(open(cp)).get("n_items") if os.path.exists(cp) else "")
print("FAILED:", failures or "none")
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''

# ---------------- THIRD SMOKE ----------------
TS_INTRO = """
# Third model family: smoke test, Granite-3.1-8B-Instruct (GPU T4 x2, vLLM)

**MODE is fixed (`THIRD_SMOKE`): do not edit anything.** Amendment 4 (`runs_combined/mechanism/DECISION_RULES_AMENDMENT_4.md`): Mistral-7B-Instruct-v0.3 passed the validity
smoke test but answered ~86% of trivia / PopQA cot prompts with a single ANSWER line, so the only eligible third-family model is now **Granite-3.1-8B-Instruct**.
50 items per task (gsm8k, CRUXEval, trivia, PopQA; the first 50 of the seed-0 item list), terse `direct` and `cot`, K = 16, T = 0.7, seed 0.

Two checks, both required (written in `smoke_decision.json`):
* **validity** (DECISION_RULES.md section 2): the canary passes in every run and, per task, >= 90% of terse and >= 80% of cot samples are valid;
* **reasoning** (amendment 4): per task, median cot reply >= 40 tokens AND >= 50% of cot replies with >= 40 tokens before the ANSWER line.

Granite runs in **fp16 on T4** (no bf16 on T4). After every run the notebook checks the outputs and **STOPS with a clear warning** if the replies are empty or the
log-probabilities are NaN (an fp16 numerical failure). If the chat template rejects a system message, the system text is put at the start of the user message (logged).

""" + _INPUT_NOTE + """

**Needs:** GPU T4 x2, Internet ON (Granite is not gated; the HF_TOKEN cell is harmless). **Estimated time: about 30-45 min.**
**Download at the end:** `/kaggle/working/runs_THIRD_SMOKE.zip`; its `smoke_decision.json` is a required input of the THIRD notebook.
"""

TS_CONFIG = r'''
# Config (fixed). Amendment 4: Granite-3.1-8B-Instruct is the only eligible third-family model.
import json, os
MODE = "THIRD_SMOKE"
OUT = "/kaggle/working/runs_THIRD_SMOKE"
CANDIDATES = __MODELS__
TASKS = __TASKS__
N_SMOKE, K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 50, 16, 12, 0.7, 0, "engine"
GATED = [m for m in CANDIDATES if m.startswith(("meta-llama/", "mistralai/"))]
print(MODE, CANDIDATES, TASKS)
'''

MECH_REASON = r'''
# Amendment 4 reasoning check and fp16 output-health check. The reasoning functions are IDENTICAL in definition to
# runs_combined/mechanism/third_family_analysis.py (tokens_before_answer, answer_only, reasoning_check); a test checks that both give the same result.
import re, math
import numpy as np
REASON_MIN_MEDIAN_TOKENS, REASON_MIN_TOKENS_BEFORE, REASON_MIN_SHARE = 40, 40, 0.50
_ANSWER_RE = re.compile(r"(?i)ANSWER\s*:")


def tokens_before_answer(sample):
    t = sample.get("text") or ""
    n = int(sample.get("n_tokens") or 0)
    m = list(_ANSWER_RE.finditer(t))
    return n if not m else int(n * m[-1].start() / max(1, len(t)))


def answer_only(sample):
    lines = [l for l in (sample.get("text") or "").strip().splitlines() if l.strip()]
    return len(lines) == 1 and bool(_ANSWER_RE.match(lines[0].strip().strip("*`")))


def reasoning_check(rows):
    s = [x for r in rows for x in r["samples"]]
    if not s:
        return {"n_replies": 0, "pass": False}
    med = float(np.median([int(x.get("n_tokens") or 0) for x in s]))
    share = float(np.mean([tokens_before_answer(x) >= REASON_MIN_TOKENS_BEFORE for x in s]))
    return {"n_replies": len(s), "median_tokens": med, "share_ge40_before_answer": round(share, 4), "share_answer_only": round(float(np.mean([answer_only(x) for x in s])), 4),
            "pass": bool(med >= REASON_MIN_MEDIAN_TOKENS and share >= REASON_MIN_SHARE)}


def output_health(rows):
    """fp16 failure check: share of empty replies and share of samples whose mean log-prob is NaN / inf."""
    s = [x for r in rows for x in r["samples"]]
    n = max(1, len(s))
    empty = sum(not (x.get("text") or "").strip() for x in s) / n
    bad_lp = sum(isinstance(x.get("mean_logprob"), float) and not math.isfinite(x["mean_logprob"]) for x in s) / n
    return {"n_samples": len(s), "empty_share": round(empty, 4), "nan_logprob_share": round(bad_lp, 4), "ok": empty <= 0.5 and bad_lp <= 0.01}


def load_rows(d):
    return [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]
'''

TS_RUN = r'''
# Granite smoke runs -> fp16 health check after every run (STOP on empty / NaN outputs) -> validity check (exp1.py smoke_check) -> reasoning check (amendment 4)
# -> smoke_decision.json (chosen_model only if BOTH checks pass).
chosen, decision = None, {}
for m in CANDIDATES:
    tag = m.split("/")[-1]
    mo = os.path.join(OUT, f"smoke_{tag}")
    for task, n_pool in TASKS.items():
        for style in ("direct", "cot"):
            d = os.path.join(mo, f"{tag}__{task}__{style}")
            run_stage(f"smoke {tag}/{task}/{style}", os.path.join(d, "sample_config.json"),
                      [sys.executable, EXP1, "sample", "--model", m, "--task", task, "--out", mo, "--prompt_style", style, "--n_steps", str(N_SMOKE),
                       "--pool_steps", str(n_pool), "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE), "--seed", str(SEED),
                       "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"])
            if os.path.exists(os.path.join(d, "samples.jsonl")):
                h = output_health(load_rows(d))
                print(f"  output health {tag}/{task}/{style}: {h}", flush=True)
                if not h["ok"]:
                    status[f"health {tag}/{task}/{style}"] = f"STOPPED: fp16 output failure {h}"
                    save_status()
                    print("!" * 80 + f"\nWARNING: {m} produced EMPTY replies or NaN log-probabilities in fp16 on T4 ({task}/{style}): {h}.\n"
                          "The model is not usable in fp16 on this hardware -> no third-family result under amendment 4. The notebook stops here.\n" + "!" * 80, flush=True)
                    zip_outputs()
                    raise RuntimeError(f"STOP - fp16 output failure for {m} on {task}/{style}: {h}")
    subprocess.run([sys.executable, EXP1, "smoke_check", "--model", m, "--out", mo])
    dec_p = os.path.join(mo, f"smoke_decision_{tag}.json")
    validity = bool(json.load(open(dec_p)).get("pass")) if os.path.exists(dec_p) else False
    reasoning = {t: reasoning_check(load_rows(os.path.join(mo, f"{tag}__{t}__cot"))) if os.path.exists(os.path.join(mo, f"{tag}__{t}__cot", "samples.jsonl"))
                 else {"n_replies": 0, "pass": False} for t in TASKS}
    reasoning_ok = all(v["pass"] for v in reasoning.values())
    for t, v in reasoning.items():
        print(f"  reasoning {tag}/{t}: {v}")
    status[f"validity {tag}"] = "PASS" if validity else "FAIL"
    status[f"reasoning {tag}"] = "PASS" if reasoning_ok else "FAIL"
    save_status()
    decision = {"model": m, "validity_pass": validity, "reasoning_pass": reasoning_ok, "reasoning_per_task": reasoning}
    if validity and reasoning_ok:
        chosen = m
        break
json.dump({"chosen_model": chosen, "validity_pass": bool(decision.get("validity_pass")), "reasoning_pass": bool(decision.get("reasoning_pass")),
           "reasoning_per_task": decision.get("reasoning_per_task"), "candidates_tried": CANDIDATES, "amendment": 4,
           "rule": "DECISION_RULES.md section 2 (validity) + DECISION_RULES_AMENDMENT_4.md (reasoning)",
           "decision_rules_sha256": DECISION_RULES_SHA256, "amendment_4_sha256": RULE_HASHES["DECISION_RULES_AMENDMENT_4.md"]},
          open(os.path.join(OUT, "smoke_decision.json"), "w"), indent=1)
print("\nCHOSEN THIRD MODEL:", chosen or "NONE (Granite failed the validity or the reasoning check: no third-family result; report this)")
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''

# ---------------- THIRD (staged) ----------------
TH_INTRO = """
# Third model family: staged run (GPU T4 x2, vLLM)

**MODE is fixed (`THIRD`): do not edit anything.** Terse `direct` K = 16 on the full item lists (gsm8k 1319, CRUXEval 800, trivia 2000, PopQA 2000; seed 0); then, per task,
`cot` K = 16 on the items selected as unanimous-wrong on terse samples 1-8 (strict / v2) plus 200 seeded control items; then the Llama-3.1-8B judge (prompt v2) on the
new wrong trivia / PopQA pairs. Rules frozen in `runs_combined/mechanism/DECISION_RULES.md` and its amendments (amendment 4: Granite-3.1-8B-Instruct only).

""" + _INPUT_NOTE + """ **Also required:** `smoke_decision.json` from the Granite THIRD_SMOKE run (amendment 4) in the same or another attached dataset. The notebook
**refuses to start** unless it names Granite-3.1-8B-Instruct and records `validity_pass: true` AND `reasoning_pass: true` (the old Mistral decision is rejected).
If the chat template rejects a system message, the system text goes at the start of the user message (logged; `system_in_user` in sample_config.json).

**Needs:** GPU T4 x2, Internet ON, **HF_TOKEN** (the Llama judge). Optional input: the earlier Llama `judge_cache.json` (only new pairs are judged).
**Estimated time: about 2-4 h** (time guard 11 h; re-running resumes). **Download at the end:** `/kaggle/working/runs_THIRD.zip`.
"""

TH_CONFIG = r'''
# Config (fixed). The model comes from smoke_decision.json (found and printed by the first cell); amendment 4: it must be Granite and pass BOTH checks.
import json, os, glob
MODE = "THIRD"
OUT = "/kaggle/working/runs_THIRD"
TASKS = __TASKS__
S_PER_ITEM = {tuple(k.split("|")): v for k, v in __SPI__.items()}
LOAD_S = __LOAD__
K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE, N_CONTROL = 16, 12, 0.7, 0, "engine", 200
TIME_BUDGET_H = 11.0
JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ELIGIBLE = __ELIGIBLE__
_sd = json.load(open(SMOKE_DECISION_PATH))
THIRD_MODEL = _sd.get("chosen_model")
_why = [w for w, bad in (("amendment != 4 (an old decision, e.g. the Mistral smoke run)", _sd.get("amendment") != 4),
                         (f"chosen_model {THIRD_MODEL!r} is not an eligible model {ELIGIBLE}", THIRD_MODEL not in ELIGIBLE),
                         ("validity_pass is not true", _sd.get("validity_pass") is not True),
                         ("reasoning_pass is not true", _sd.get("reasoning_pass") is not True)) if bad]
if _why:
    raise RuntimeError(f"STOP - {SMOKE_DECISION_PATH} does not allow a third-family run under amendment 4: " + "; ".join(_why) +
                       ". If Granite failed a check, there is no third-family result (report this).")
print("model from", SMOKE_DECISION_PATH, "->", THIRD_MODEL, "(validity and reasoning checks passed)")
TAG = THIRD_MODEL.split("/")[-1]
PREV = [p for p in sorted(glob.glob("/kaggle/input/**/judge_cache.json", recursive=True))]
if len(PREV) > 1:
    raise RuntimeError(f"STOP - more than one judge_cache.json under /kaggle/input: {PREV}; attach only the Llama judge cache")
PREV_JUDGE_CACHE = PREV[0] if PREV else ""
GATED = sorted({m for m in (THIRD_MODEL, JUDGE_MODEL) if m.startswith(("meta-llama/", "mistralai/"))})
print(dict(MODE=MODE, model=THIRD_MODEL, tasks=TASKS, prev_judge_cache=PREV_JUDGE_CACHE or "none"))
'''

TH_RUN = r'''
# 1) terse direct on every item; 2) stage ids (selected on terse 1-8 + 200 controls); 3) cot on those ids. Resumable; time-guarded.
def rd(task, style):
    return os.path.join(OUT, f"{TAG}__{task}__{style}")


def est_h(task, style, n):
    return (LOAD_S + n * S_PER_ITEM[(task, style)]) / 3600


ID_DIR = os.path.join(OUT, "stage_ids")
os.makedirs(ID_DIR, exist_ok=True)
base = [sys.executable, EXP1, "sample", "--model", THIRD_MODEL, "--out", OUT, "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE),
        "--seed", str(SEED), "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"]
out_of_time = False
for task, n in TASKS.items():                                    # stage 1: terse
    lab = f"terse {TAG}/{task}"
    if not os.path.exists(os.path.join(rd(task, "direct"), "sample_config.json")) and hours_used() + est_h(task, "direct", n) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"; out_of_time = True; continue
    run_stage(lab, os.path.join(rd(task, "direct"), "sample_config.json"), base + ["--task", task, "--prompt_style", "direct", "--n_steps", str(n)])
for task, n in TASKS.items():                                    # stage 2 + 3: ids, then cot
    if not os.path.exists(os.path.join(rd(task, "direct"), "sample_config.json")):
        continue
    idf = os.path.join(ID_DIR, f"{task}.json")
    run_stage(f"stage_ids {task}", idf, [sys.executable, EXP1, "stage_ids", "--model", THIRD_MODEL, "--task", task, "--prompt_style", "direct", "--out", OUT,
                                         "--n_control", str(N_CONTROL), "--seed", str(SEED), "--ids_out", idf])
    if not os.path.exists(idf):
        continue
    n_ids = len(json.load(open(idf))["ids"])
    lab = f"cot {TAG}/{task}"
    if not os.path.exists(os.path.join(rd(task, "cot"), "sample_config.json")) and hours_used() + est_h(task, "cot", n_ids) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"; out_of_time = True; continue
    run_stage(lab, os.path.join(rd(task, "cot"), "sample_config.json"), base + ["--task", task, "--prompt_style", "cot", "--n_steps", str(n), "--ids_file", idf])
    print(f"  [{hours_used():.2f} h elapsed]", flush=True)
save_status()
print("\n" + ("STOPPED: time budget reached; re-run this cell to resume." if out_of_time else "Sampling finished."))
print("RUN SUMMARY:")
for task, n in TASKS.items():
    for style in ("direct", "cot"):
        cp = os.path.join(rd(task, style), "sample_config.json")
        c = json.load(open(cp)) if os.path.exists(cp) else None
        print(f"  {TAG}__{task}__{style:7s}", "DONE" if c else "MISSING", (f"n {c['n_steps']} system_in_user {c.get('system_in_user')}" if c else ""))
print("FAILED:", failures or "none")
'''

TH_JUDGE = r'''
# 4) Llama-3.1-8B judge (prompt v2) on the third model's wrong trivia / PopQA pairs (only after all 4 trivia / PopQA runs exist). Resumable, time-guarded.
JUDGE_OUT = os.path.join(OUT, "judge")
marker = os.path.join(JUDGE_OUT, "judge_cache.json")
need = [rd(t, s) for t in ("trivia", "popqa") for s in ("direct", "cot")]
left_min = TIME_BUDGET_H * 60 - hours_used() * 60
if not all(os.path.exists(os.path.join(d, "sample_config.json")) for d in need):
    status["judge"] = "NOT STARTED (trivia / PopQA runs missing)"
elif left_min < 25 and not os.path.exists(marker):
    status["judge"] = "NOT STARTED (time budget)"
else:
    run_stage("judge", marker, [sys.executable, EXP1, "judge_trivia", "--roots", OUT, "--model", JUDGE_MODEL, "--judge_backend", "vllm", "--tp", "2", "--out", JUDGE_OUT,
                                "--pair_subset", "all", "--chunk", "4000", "--max_minutes", str(max(10, left_min - 10))]
              + (["--prev_judge_cache", PREV_JUDGE_CACHE] if PREV_JUDGE_CACHE else []))
save_status()
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''


def _fetch_cell(names, smoke):
    return (MECH_FETCH.replace("__EXPECTED__", json.dumps({n: _UP[n] for n in names}, indent=1)).replace("__RULES__", json.dumps(RULE_HASHES, indent=1))
            .replace("__SMOKE__", "True" if smoke else "False"))


_only = [x.strip() for x in _os.environ.get("NB_ONLY", "").split(",") if x.strip()]
if _RI_OK and _RULES_OK and (not _only or any(n in _only for n in MECH_NOTEBOOKS)):
    _UP = write_upload_dir()
    print("wrote", UPLOAD_DIR, {n: s[:12] for n, s in _UP.items()})
    save("exp1_RECOG.ipynb", [
        md(RC_INTRO),
        md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_fetch_cell(["exp1.py", "recognition_items.json"], False)),
        md("## 2. Config (fixed) and Hugging Face token"), code(RC_CONFIG), code(MECH_TOKEN),
        md("## 3. Helpers"), code(MECH_COMMON),
        md("## 4. Score both models (resumable)"), code(RC_RUN),
    ])
    save("exp1_THIRD_SMOKE.ipynb", [
        md(TS_INTRO),
        md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_fetch_cell(["exp1.py"], False)),
        md("## 2. Install"), code(P1_INSTALL),
        md("## 3. Config (fixed) and Hugging Face token"), code(TS_CONFIG.replace("__MODELS__", json.dumps(THIRD_ELIGIBLE)).replace("__TASKS__", json.dumps(THIRD_TASKS))),
        code(MECH_TOKEN),
        md("## 4. Helpers"), code(MECH_COMMON),
        md("## 5. Amendment 4 checks (reasoning, fp16 output health)"), code(MECH_REASON),
        md("## 6. Smoke runs and decision (validity + reasoning)"), code(TS_RUN),
    ])
    save("exp1_THIRD.ipynb", [
        md(TH_INTRO),
        md("## 1. Input check: dataset files (sha256) and smoke_decision.json; copy to /kaggle/working (stops on any problem)"), code(_fetch_cell(["exp1.py"], True)),
        md("## 2. Install"), code(P1_INSTALL),
        md("## 3. Config (fixed) and Hugging Face token"),
        code(TH_CONFIG.replace("__ELIGIBLE__", json.dumps(THIRD_ELIGIBLE)).replace("__TASKS__", json.dumps(THIRD_TASKS))
             .replace("__SPI__", json.dumps({f"{t}|{s}": v for (t, s), v in THIRD_S_PER_ITEM.items()})).replace("__LOAD__", str(THIRD_LOAD_S))),
        code(MECH_TOKEN),
        md("## 4. Helpers"), code(MECH_COMMON),
        md("## 5. Terse, stage ids, cot (resumable, time-guarded)"), code(TH_RUN),
        md("## 6. Judge the new wrong pairs (Llama-3.1-8B, prompt v2)"), code(TH_JUDGE),
    ])
elif not (_RI_OK and _RULES_OK):
    print("MECHANISM notebooks NOT written: recognition_items.json or a DECISION_RULES*.sha256.txt file is missing in runs_combined/mechanism/")


# ===========================================================================
# MIXED notebooks (runs_combined/mechanism/DECISION_RULES_AMENDMENT_5.md, DRAFT until frozen): exp1_MIXED_PILOT.ipynb and exp1_MIXED.ipynb.
# Dataset-input style like RECOG / THIRD: no big file is embedded (Kaggle: kernel source < 1 MB). The dataset folder kaggle_upload/blindspot-mixed/ holds exp1.py,
# mixed_pool.json (built by runs_combined/mechanism/mixed_build_pool.py from the official 2WikiMultihopQA release) and, once the amendment is frozen,
# DECISION_RULES_AMENDMENT_5.md + DECISION_RULES_AMENDMENT_5.sha256.txt. Every notebook checks the sha256 of each file in its first cell and stops on any difference.
#   exp1_MIXED_PILOT : 100 items per model, terse + cot; reports ONLY valid %, the unanimous-wrong selection rate and the reasoning check. No fate, broken or repaired.
#   exp1_MIXED       : refuses to run unless the amendment is frozen (its .sha256.txt exists, equals the file's sha256, equals the hash embedded at build time) and
#                      the full-run sample size N is fixed in the amendment ("FULL_RUN_N: <integer>").
# ===========================================================================
import re as _re
MIXED_DIR = _os.path.join("kaggle_upload", "blindspot-mixed")
MIXED_NOTEBOOKS = ("exp1_MIXED_PILOT.ipynb", "exp1_MIXED.ipynb")
MIXED_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]
MIXED_AMD = _os.path.join("runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_5.md")
MIXED_AMD_SHA = _os.path.join("runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_5.sha256.txt")
MIXED_S_PER_ITEM = {"terse": 0.5, "cot": 6.0, "hop": 0.5}       # seconds per item (16 samples), start-up excluded: the stored Llama-3.1-8B figures rounded UP
MIXED_LOAD_S = 300


def mixed_frozen():
    """(sha256 recorded in the hash file, N from the amendment) -- '' / None while the amendment is a draft."""
    sha = ""
    if _os.path.exists(MIXED_AMD_SHA) and _os.path.exists(MIXED_AMD):
        sha = next((l.split(":", 1)[1].strip() for l in open(MIXED_AMD_SHA) if l.startswith("sha256:")), "")
        if sha != _file_sha(MIXED_AMD):
            raise SystemExit(f"STOP: {MIXED_AMD} does not match the sha256 recorded in {MIXED_AMD_SHA}")
    n = None
    if _os.path.exists(MIXED_AMD):
        m = _re.search(r"(?m)^FULL_RUN_N:\s*(\d+)\s*$", open(MIXED_AMD, encoding="utf-8").read())
        n = int(m.group(1)) if m else None
    return sha, n


def write_mixed_upload_dir(frozen_sha):
    """kaggle_upload/blindspot-mixed/: exp1.py (copied), mixed_pool.json (must already be there), the amendment + its hash file when frozen; MANIFEST.txt. -> {name: sha256}"""
    _os.makedirs(MIXED_DIR, exist_ok=True)
    pool = _os.path.join(MIXED_DIR, "mixed_pool.json")
    if not _os.path.exists(pool):
        raise SystemExit("STOP: kaggle_upload/blindspot-mixed/mixed_pool.json is missing (python runs_combined/mechanism/mixed_build_pool.py ...)")
    srcs = {"exp1.py": "exp1.py"}
    if frozen_sha:
        srcs["DECISION_RULES_AMENDMENT_5.md"] = MIXED_AMD
        srcs["DECISION_RULES_AMENDMENT_5.sha256.txt"] = MIXED_AMD_SHA
    keep = set(srcs) | {"mixed_pool.json", "MANIFEST.txt"}
    for f in _os.listdir(MIXED_DIR):
        if f not in keep:
            _os.remove(_os.path.join(MIXED_DIR, f))
    shas = {}
    for name, src in srcs.items():
        _sh.copyfile(src, _os.path.join(MIXED_DIR, name))
        shas[name] = _file_sha(_os.path.join(MIXED_DIR, name))
    shas["mixed_pool.json"] = _file_sha(pool)
    lines = ["Files for the Kaggle dataset used by exp1_MIXED.ipynb, the mixed FULL run (written by make_notebook.py). The 2Wiki PILOT used the older dataset kept in kaggle_upload/blindspot-mixed-pilot/.",
             "Upload exactly these files (any dataset name). Each notebook checks every sha256 below before it runs.", "",
             "sha256                                                            size_bytes  file"]
    lines += [f"{shas[n]}  {_os.path.getsize(_os.path.join(MIXED_DIR, n)):>10}  {n}" for n in sorted(shas)]
    lines += ["",
              "exp1_MIXED.ipynb needs: exp1.py, mixed_pool.json" + (", DECISION_RULES_AMENDMENT_5.md, DECISION_RULES_AMENDMENT_5.sha256.txt." if frozen_sha else
                                                                    ". It ALSO needs the frozen amendment (DECISION_RULES_AMENDMENT_5.md + .sha256.txt), which do not exist yet: the notebook refuses to run."),
              f"amendment 5 sha256 recorded: {frozen_sha or '(none: amendment 5 is a draft)'}"]
    open(_os.path.join(MIXED_DIR, "MANIFEST.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return shas


MIXED_NOTE = ("**Input dataset (required):** upload the files of `kaggle_upload/blindspot-mixed/` (see `MANIFEST.txt`) as a Kaggle dataset and attach it (any name). "
              "The first cell finds them under `/kaggle/input`, checks their sha256 and stops if anything is missing or different.")

MP_INTRO = """
# Mixed task: PILOT (GPU T4 x2, vLLM)

**MODE is fixed (`MIXED_PILOT`): do not edit anything.** 2WikiMultihopQA dev, compositional + inference questions (`runs_combined/mechanism/DECISION_RULES_AMENDMENT_5.md`, a draft).
100 items per model (the first 100 of the seed-0 list of 2000), terse `direct` and `cot`, K = 16, T = 0.7, seed 0.

**It reports ONLY:** valid % (terse, cot), the share of items unanimous-wrong on terse samples 1-8 (strict / v2 grader, no judge: an upper bound of the final selection rate), and the
amendment-4 reasoning check on the cot replies. **It never computes a fate, "broken" or "repaired".** The numbers are used to fix the full-run sample size in the amendment before it is frozen.

""" + MIXED_NOTE + """

**Needs:** GPU T4 x2, Internet ON, the **HF_TOKEN** secret (Llama-3.1-8B). **Estimated time: about 25-35 min.** **Download at the end:** `/kaggle/working/runs_MIXED_PILOT.zip` (`pilot_report.json`).
"""

MP_CONFIG = r'''
# Config (fixed). The first 100 items of the 2000-item seed-0 list (--pool_steps), the same for both models and both styles.
import json, os
MODE = "MIXED_PILOT"
OUT = "/kaggle/working/runs_MIXED_PILOT"
MODELS = __MODELS__
N_PILOT, POOL_STEPS, K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 100, 2000, 16, 12, 0.7, 0, "engine"
GATED = [m for m in MODELS if m.startswith(("meta-llama/", "mistralai/"))]
os.environ["MIXED_POOL"] = "/kaggle/working/mixed_pool.json"
print(MODE, MODELS, "items", N_PILOT, "of", POOL_STEPS)
'''

MP_RUN = r'''
# Pilot runs (resumable; one subprocess each), fp16 output-health check after each run, then the report (valid %, unanimous-wrong rate, reasoning check ONLY).
import sys
sys.path.insert(0, "/kaggle/working")
for m in MODELS:
    tag = m.split("/")[-1]
    for style in ("direct", "cot"):
        d = os.path.join(OUT, f"{tag}__mixed__{style}")
        run_stage(f"pilot {tag}/{style}", os.path.join(d, "sample_config.json"),
                  [sys.executable, EXP1, "sample", "--model", m, "--task", "mixed", "--out", OUT, "--prompt_style", style, "--n_steps", str(N_PILOT), "--pool_steps", str(POOL_STEPS),
                   "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE), "--seed", str(SEED), "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"])
        if os.path.exists(os.path.join(d, "samples.jsonl")):
            h = output_health(load_rows(d))
            print(f"  output health {tag}/{style}: {h}", flush=True)
            if not h["ok"]:
                status[f"health {tag}/{style}"] = f"STOPPED: fp16 output failure {h}"
                save_status()
                zip_outputs()
                raise RuntimeError(f"STOP - empty replies or NaN log-probabilities for {m} ({style}): {h}")
import exp1
report = {}
for m in MODELS:
    tag = m.split("/")[-1]
    dt, dc = (os.path.join(OUT, f"{tag}__mixed__{s}") for s in ("direct", "cot"))
    if not (os.path.exists(os.path.join(dt, "sample_config.json")) and os.path.exists(os.path.join(dc, "sample_config.json"))):
        report[tag] = {"ran": False}
        continue
    ct, rt, rc = json.load(open(os.path.join(dt, "sample_config.json"))), load_rows(dt), load_rows(dc)
    kt, kc = exp1._keys_for(rt, "mixed", False, None), exp1._keys_for(rc, "mixed", False, None)
    n_t, n_c = sum(len(v) for v in kt.values()), sum(len(v) for v in kc.values())
    uw = [r["id"] for r in rt if exp1._selected(kt[r["id"]][:8], r["truth"])]
    report[tag] = {"ran": True, "n_items": len(rt), "k": ct.get("k"), "valid_terse": round(sum(x is not None for v in kt.values() for x in v) / max(1, n_t), 4),
                   "valid_cot": round(sum(x is not None for v in kc.values() for x in v) / max(1, n_c), 4), "n_unanimous_wrong_terse_1_8_strict": len(uw),
                   "unanimous_wrong_rate_strict": round(len(uw) / max(1, len(rt)), 4), "reasoning_check": reasoning_check(rc), "canary": (ct.get("sampler") or {}).get("canary"),
                   "mixed_pool_sha256": ct.get("mixed_pool_sha256"), "exp1_sha256": ct.get("exp1_sha256")}
json.dump(report, open(os.path.join(OUT, "pilot_report.json"), "w"), indent=1)
print("\nPILOT REPORT (only valid %, unanimous-wrong rate, reasoning check; no broken / repaired):")
for tag, v in report.items():
    print(f"  {tag}: " + (f"valid terse {100 * v['valid_terse']:.1f}%, valid cot {100 * v['valid_cot']:.1f}%, unanimous-wrong (terse 1-8, strict) {v['n_unanimous_wrong_terse_1_8_strict']} of {v['n_items']} "
                           f"({100 * v['unanimous_wrong_rate_strict']:.1f}%), reasoning check {v['reasoning_check']}" if v.get("ran") else "NOT RUN"))
save_status()
print("FAILED:", failures or "none")
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''

MX_INTRO = """
# Mixed task: full staged run (GPU T4 x2, vLLM)

**MODE is fixed (`MIXED`): do not edit anything.** Rules frozen in `runs_combined/mechanism/DECISION_RULES_AMENDMENT_5.md`. **This notebook refuses to run unless the amendment is frozen**
(its `.sha256.txt` exists, equals the file's sha256 and the hash embedded in this notebook when it was built) **and the full-run sample size N is fixed in the amendment.**

Per model (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct): terse `direct` K = 16 on the N-item seed-0 list of 2WikiMultihopQA dev compositional + inference questions; the unanimous-wrong items on terse
samples 1-8 (strict / v2) plus 200 seeded controls get `cot` K = 16; the selected items' two single-hop questions get terse `direct` K = 16 (`mixedhop`); then the Llama-3.1-8B judge (prompt v2)
judges the wrong answers of those items only (`--restrict_ids`).

""" + MIXED_NOTE + """ **Also required in the dataset:** `DECISION_RULES_AMENDMENT_5.md` and `DECISION_RULES_AMENDMENT_5.sha256.txt`.

**Needs:** GPU T4 x2, Internet ON, **HF_TOKEN** (Llama). **Estimated time: about 2-4 h** (time guard 11 h; re-running resumes). **Download at the end:** `/kaggle/working/runs_MIXED.zip`.
"""

MX_AMENDMENT_CHECK = r'''
# AMENDMENT CHECK (before anything is installed or run): the frozen amendment 5 must be attached, its recorded hash must equal its content and the hash embedded at build time,
# and the full-run sample size N must be fixed. Otherwise this cell STOPS the notebook.
import glob, hashlib, os, re
AMENDMENT5_SHA256_EMBEDDED = "__AMD__"
FULL_RUN_N = __N__
KAGGLE_INPUT = "/kaggle/input"
_problems = []
if not AMENDMENT5_SHA256_EMBEDDED or FULL_RUN_N is None:
    _problems.append("this notebook was built while amendment 5 was still a draft (no hash file and / or no FULL_RUN_N line in the amendment): rebuild it after the amendment is frozen")
_md = sorted(glob.glob(os.path.join(KAGGLE_INPUT, "**", "DECISION_RULES_AMENDMENT_5.md"), recursive=True))
_tx = sorted(glob.glob(os.path.join(KAGGLE_INPUT, "**", "DECISION_RULES_AMENDMENT_5.sha256.txt"), recursive=True))
if len(_md) != 1 or len(_tx) != 1:
    _problems.append(f"amendment 5 is not frozen in the attached dataset: found {len(_md)} DECISION_RULES_AMENDMENT_5.md and {len(_tx)} DECISION_RULES_AMENDMENT_5.sha256.txt (need exactly one of each)")
else:
    _actual = hashlib.sha256(open(_md[0], "rb").read()).hexdigest()
    _recorded = next((l.split(":", 1)[1].strip() for l in open(_tx[0], encoding="utf-8") if l.startswith("sha256:")), "")
    print("amendment 5 sha256: content", _actual, "| recorded", _recorded, "| embedded in this notebook", AMENDMENT5_SHA256_EMBEDDED)
    if not (_actual == _recorded == AMENDMENT5_SHA256_EMBEDDED):
        _problems.append("amendment 5 sha256 mismatch (content / recorded / embedded differ)")
    _n = re.search(r"(?m)^FULL_RUN_N:\s*(\d+)\s*$", open(_md[0], encoding="utf-8").read())
    if not _n or int(_n.group(1)) != FULL_RUN_N:
        _problems.append(f"FULL_RUN_N in the attached amendment ({_n.group(1) if _n else 'missing'}) differs from the N embedded in this notebook ({FULL_RUN_N})")
if _problems:
    raise RuntimeError("STOP - amendment 5 check failed:\n  " + "\n  ".join(_problems))
print("AMENDMENT CHECK PASSED: amendment 5 frozen, N =", FULL_RUN_N)
'''

MX_CONFIG = r'''
# Config (fixed). N comes from the frozen amendment (checked by the previous cell).
import json, os
MODE = "MIXED"
OUT = "/kaggle/working/runs_MIXED"
MODELS = __MODELS__
N = FULL_RUN_N
S_PER_ITEM = __SPI__
LOAD_S = __LOAD__
K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE, N_CONTROL = 16, 12, 0.7, 0, "engine", 200
TIME_BUDGET_H = 11.0
JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
GATED = sorted({m for m in MODELS + [JUDGE_MODEL] if m.startswith(("meta-llama/", "mistralai/"))})
os.environ["MIXED_POOL"] = "/kaggle/working/mixed_pool.json"
print(dict(MODE=MODE, models=MODELS, N=N))
'''

MX_RUN = r'''
# Per model: 1) terse direct on all N items; 2) stage ids (selected + 200 controls; + the single-hop ids of the selected items); 3) cot on the staged ids; 4) terse single-hop questions
# (task mixedhop, 2N-item list, only the selected items' hops). Resumable; time-guarded (an estimate from the stored Llama-3.1-8B seconds per item, rounded up).
def est_h(kind, n):
    return (LOAD_S + n * S_PER_ITEM[kind]) / 3600


ID_DIR = os.path.join(OUT, "stage_ids")
os.makedirs(ID_DIR, exist_ok=True)
out_of_time = False
IDF, HOPF = {}, {}
for m in MODELS:
    tag = m.split("/")[-1]
    rd = lambda task, style: os.path.join(OUT, f"{tag}__{task}__{style}")
    base = [sys.executable, EXP1, "sample", "--model", m, "--out", OUT, "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE), "--seed", str(SEED),
            "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"]
    lab = f"terse {tag}/mixed"
    if not os.path.exists(os.path.join(rd("mixed", "direct"), "sample_config.json")) and hours_used() + est_h("terse", N) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"; out_of_time = True; continue
    run_stage(lab, os.path.join(rd("mixed", "direct"), "sample_config.json"), base + ["--task", "mixed", "--prompt_style", "direct", "--n_steps", str(N)])
    if not os.path.exists(os.path.join(rd("mixed", "direct"), "sample_config.json")):
        continue
    h = output_health(load_rows(rd("mixed", "direct")))
    print(f"  output health {tag}/mixed/direct: {h}", flush=True)
    if not h["ok"]:
        status[f"health {tag}"] = f"STOPPED: {h}"; save_status(); zip_outputs()
        raise RuntimeError(f"STOP - empty replies or NaN log-probabilities for {m}: {h}")
    IDF[tag], HOPF[tag] = os.path.join(ID_DIR, f"mixed_{tag}.json"), os.path.join(ID_DIR, f"mixedhop_{tag}.json")
    run_stage(f"stage_ids {tag}", HOPF[tag], [sys.executable, EXP1, "stage_ids", "--model", m, "--task", "mixed", "--prompt_style", "direct", "--out", OUT, "--n_control", str(N_CONTROL),
                                               "--seed", str(SEED), "--ids_out", IDF[tag], "--hop_ids_out", HOPF[tag]])
    if not os.path.exists(HOPF[tag]):
        continue
    n_ids, n_hop = len(json.load(open(IDF[tag]))["ids"]), len(json.load(open(HOPF[tag]))["ids"])
    lab = f"cot {tag}/mixed"
    if not os.path.exists(os.path.join(rd("mixed", "cot"), "sample_config.json")) and hours_used() + est_h("cot", n_ids) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"; out_of_time = True; continue
    run_stage(lab, os.path.join(rd("mixed", "cot"), "sample_config.json"), base + ["--task", "mixed", "--prompt_style", "cot", "--n_steps", str(N), "--ids_file", IDF[tag]])
    lab = f"hops {tag}/mixedhop"
    if not os.path.exists(os.path.join(rd("mixedhop", "direct"), "sample_config.json")) and hours_used() + est_h("hop", n_hop) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"; out_of_time = True; continue
    run_stage(lab, os.path.join(rd("mixedhop", "direct"), "sample_config.json"), base + ["--task", "mixedhop", "--prompt_style", "direct", "--n_steps", str(2 * N), "--ids_file", HOPF[tag]])
    print(f"  [{hours_used():.2f} h elapsed]", flush=True)
save_status()
print("\n" + ("STOPPED: time budget reached; re-run this cell to resume." if out_of_time else "Sampling finished."))
print("RUN SUMMARY:")
for m in MODELS:
    tag = m.split("/")[-1]
    for task, style in (("mixed", "direct"), ("mixed", "cot"), ("mixedhop", "direct")):
        cp = os.path.join(OUT, f"{tag}__{task}__{style}", "sample_config.json")
        c = json.load(open(cp)) if os.path.exists(cp) else None
        print(f"  {tag}__{task}__{style:7s}", "DONE" if c else "MISSING", (f"n {c['n_steps']} pool sha {str(c.get('mixed_pool_sha256'))[:12]}" if c else ""))
print("FAILED:", failures or "none")
'''

MX_JUDGE = r'''
# 5) Llama-3.1-8B judge (prompt v2) on the wrong answers of the staged mixed items and of the single-hop questions (--restrict_ids), after all runs exist. Resumable, time-guarded.
JUDGE_OUT = os.path.join(OUT, "judge")
marker = os.path.join(JUDGE_OUT, "judge_cache.json")
need = [os.path.join(OUT, f"{m.split('/')[-1]}__{t}__{s}", "sample_config.json") for m in MODELS for t, s in (("mixed", "direct"), ("mixed", "cot"), ("mixedhop", "direct"))]
left_min = TIME_BUDGET_H * 60 - hours_used() * 60
if not all(os.path.exists(p) for p in need):
    status["judge"] = "NOT STARTED (a run is missing)"
elif left_min < 25 and not os.path.exists(marker):
    status["judge"] = "NOT STARTED (time budget)"
else:
    restrict = ",".join(sorted(IDF.values()) + sorted(HOPF.values()))
    run_stage("judge", marker, [sys.executable, EXP1, "judge_trivia", "--roots", OUT, "--model", JUDGE_MODEL, "--judge_backend", "vllm", "--tp", "2", "--out", JUDGE_OUT,
                                "--pair_subset", "all", "--chunk", "4000", "--max_minutes", str(max(10, left_min - 10)), "--restrict_ids", restrict])
save_status()
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''


def _mixed_fetch(shas):
    return (MECH_FETCH.replace("__EXPECTED__", json.dumps({n: shas[n] for n in ("exp1.py", "mixed_pool.json")}, indent=1)).replace("__RULES__", json.dumps(RULE_HASHES, indent=1))
            .replace("__SMOKE__", "False"))


_only = [x.strip() for x in _os.environ.get("NB_ONLY", "").split(",") if x.strip()]
if _RULES_OK and (not _only or any(n in _only for n in MIXED_NOTEBOOKS)):
    _amd_sha, _full_n = mixed_frozen()
    _MS = write_mixed_upload_dir(_amd_sha)
    print("wrote", MIXED_DIR, {n: s[:12] for n, s in _MS.items()}, "| amendment 5:", _amd_sha[:12] or "DRAFT (not frozen)", "| N:", _full_n)
    if _os.environ.get("REBUILD_MIXED_PILOT") != "1":     # the pilot is running / ran with exp1.py 455d3982 (kaggle_upload/blindspot-mixed-pilot/): never rewrite its notebook by accident
        print("kept exp1_MIXED_PILOT.ipynb (pinned to the pilot dataset kaggle_upload/blindspot-mixed-pilot/; REBUILD_MIXED_PILOT=1 forces a rebuild with the current exp1.py)")
    else:
      save("exp1_MIXED_PILOT.ipynb", [
          md(MP_INTRO),
          md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_mixed_fetch(_MS)),
          md("## 2. Install"), code(P1_INSTALL),
          md("## 3. Config (fixed) and Hugging Face token"), code(MP_CONFIG.replace("__MODELS__", json.dumps(MIXED_MODELS))), code(MECH_TOKEN),
          md("## 4. Helpers"), code(MECH_COMMON),
          md("## 5. Reasoning check and fp16 output health (amendment 4 definitions)"), code(MECH_REASON),
          md("## 6. Pilot runs and report (valid %, unanimous-wrong rate, reasoning check only)"), code(MP_RUN),
      ])
    save("exp1_MIXED.ipynb", [
        md(MX_INTRO),
        md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_mixed_fetch(_MS)),
        md("## 2. Amendment check: amendment 5 must be frozen and N fixed (stops otherwise)"),
        code(MX_AMENDMENT_CHECK.replace("__AMD__", _amd_sha).replace("__N__", repr(_full_n))),
        md("## 3. Install"), code(P1_INSTALL),
        md("## 4. Config (fixed) and Hugging Face token"),
        code(MX_CONFIG.replace("__MODELS__", json.dumps(MIXED_MODELS)).replace("__SPI__", json.dumps(MIXED_S_PER_ITEM)).replace("__LOAD__", str(MIXED_LOAD_S))), code(MECH_TOKEN),
        md("## 5. Helpers"), code(MECH_COMMON),
        md("## 6. Reasoning check and fp16 output health (amendment 4 definitions)"), code(MECH_REASON),
        md("## 7. Terse, stage ids, cot, single-hop questions (resumable, time-guarded)"), code(MX_RUN),
        md("## 8. Judge the wrong answers of the staged items (Llama-3.1-8B, prompt v2)"), code(MX_JUDGE),
    ])


# ===========================================================================
# LCB notebooks (runs_combined/mechanism/DECISION_RULES_AMENDMENT_6.md, frozen 2026-12-05): exp1_LCB_PILOT.ipynb and exp1_LCB.ipynb.
# Dataset-input style like MIXED: kaggle_upload/blindspot-lcb/ holds exp1.py, lcb_pool.json (built by runs_combined/mechanism/lcb_build_pool.py from the pinned parquet of
# livecodebench/execution-v2 @ ff6ea0e2) and, once the amendment is frozen, DECISION_RULES_AMENDMENT_6.md + DECISION_RULES_AMENDMENT_6.sha256.txt. Every notebook checks the sha256 of
# each file in its first cell and stops on any difference. Both run the G2 gold-output check (479 of 479 golds accepted, shuffled-wrong control rejected) before any model starts.
#   exp1_LCB_PILOT : 100 items per model (the first 100 of the seed-0 list of the 479), terse + cot; reports ONLY valid %, the unanimous-wrong selection rate and the reasoning check.
#   exp1_LCB       : Qwen2.5-7B-Instruct only; refuses to run unless amendment 6 is frozen (its .sha256.txt exists, equals the file's sha256, equals the hash embedded at build time).
# ===========================================================================
LCB_DIR = _os.path.join("kaggle_upload", "blindspot-lcb")
LCB_NOTEBOOKS = ("exp1_LCB_PILOT.ipynb", "exp1_LCB.ipynb")
LCB_AMD = _os.path.join("runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_6.md")
LCB_AMD_SHA = _os.path.join("runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_6.sha256.txt")
LCB_S_PER_ITEM = {"terse": 1.0, "cot": 11.5}       # seconds per item (16 samples), start-up excluded: the stored Llama-3.1-8B CRUXEval figures (0.82 terse, 9.56 cot) x 1.2, rounded UP
LCB_LOAD_S = 300
LCB_FULL_MODELS = ["Qwen/Qwen2.5-7B-Instruct"]      # amendment 6: the full run is Qwen only


def lcb_frozen():
    """sha256 recorded in the hash file of amendment 6 ('' while it is a draft)."""
    sha = ""
    if _os.path.exists(LCB_AMD_SHA) and _os.path.exists(LCB_AMD):
        sha = next((l.split(":", 1)[1].strip() for l in open(LCB_AMD_SHA) if l.startswith("sha256:")), "")
        if sha != _file_sha(LCB_AMD):
            raise SystemExit(f"STOP: {LCB_AMD} does not match the sha256 recorded in {LCB_AMD_SHA}")
    return sha


def write_lcb_upload_dir(frozen_sha):
    """kaggle_upload/blindspot-lcb/: exp1.py (copied), lcb_pool.json (must already be there), the amendment + its hash file when frozen; MANIFEST.txt. -> {name: sha256}"""
    _os.makedirs(LCB_DIR, exist_ok=True)
    pool = _os.path.join(LCB_DIR, "lcb_pool.json")
    if not _os.path.exists(pool):
        raise SystemExit("STOP: kaggle_upload/blindspot-lcb/lcb_pool.json is missing (py -3.13 -I runs_combined/mechanism/lcb_build_pool.py --parquet <pinned parquet>)")
    srcs = {"exp1.py": "exp1.py"}
    if frozen_sha:
        srcs["DECISION_RULES_AMENDMENT_6.md"] = LCB_AMD
        srcs["DECISION_RULES_AMENDMENT_6.sha256.txt"] = LCB_AMD_SHA
    keep = set(srcs) | {"lcb_pool.json", "MANIFEST.txt"}
    for f in _os.listdir(LCB_DIR):
        if f not in keep:
            _os.remove(_os.path.join(LCB_DIR, f))
    shas = {}
    for name, src in srcs.items():
        _sh.copyfile(src, _os.path.join(LCB_DIR, name))
        shas[name] = _file_sha(_os.path.join(LCB_DIR, name))
    shas["lcb_pool.json"] = _file_sha(pool)
    lines = ["Files for the Kaggle dataset used by exp1_LCB_PILOT.ipynb and exp1_LCB.ipynb (written by make_notebook.py).",
             "Upload exactly these files (any dataset name). Each notebook checks every sha256 below before it runs.", "",
             "sha256                                                            size_bytes  file"]
    lines += [f"{shas[n]}  {_os.path.getsize(_os.path.join(LCB_DIR, n)):>10}  {n}" for n in sorted(shas)]
    lines += ["", "exp1_LCB_PILOT.ipynb needs: exp1.py, lcb_pool.json.",
              "exp1_LCB.ipynb needs: exp1.py, lcb_pool.json" + (", DECISION_RULES_AMENDMENT_6.md, DECISION_RULES_AMENDMENT_6.sha256.txt." if frozen_sha else
                                                                ". It ALSO needs the frozen amendment (DECISION_RULES_AMENDMENT_6.md + .sha256.txt), which do not exist yet: the notebook refuses to run."),
              f"amendment 6 sha256 recorded: {frozen_sha or '(none: amendment 6 is a draft)'}",
              "lcb_pool.json: livecodebench/execution-v2 @ ff6ea0e2a638001006ddcc41259eff23a4283fb2, parquet sha256 c54e4377642f689758c2ee8664457af1b95ba95813a18208003c7a5a1efa410f, all 479 items."]
    open(_os.path.join(LCB_DIR, "MANIFEST.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return shas


LCB_NOTE = ("**Input dataset (required):** upload the files of `kaggle_upload/blindspot-lcb/` (see `MANIFEST.txt`) as a Kaggle dataset and attach it (any name). "
            "The first cell finds them under `/kaggle/input`, checks their sha256 and stops if anything is missing or different.")

LP_INTRO = """
# LiveCodeBench code execution: PILOT (GPU T4 x2, vLLM)

**MODE is fixed (`LCB_PILOT`): do not edit anything.** `livecodebench/execution-v2` @ ff6ea0e2 (479 LeetCode items, `runs_combined/mechanism/DECISION_RULES_AMENDMENT_6.md`, a draft).
100 items per model (the first 100 of the seed-0 list of the 479), terse `direct` and `cot`, K = 16, T = 0.7, seed 0.

**It reports ONLY:** valid % (terse, cot), the share of items unanimous-wrong on terse samples 1-8 (strict grader: the selection rate), and the amendment-4 reasoning check on the cot
replies. **It never computes a fate, "broken" or "repaired".** Before any model starts, the G2 check runs the 479 gold outputs through the grader (all must be accepted, a shuffled-wrong control
must be rejected); the notebook stops if it fails.

""" + LCB_NOTE + """

**Needs:** GPU T4 x2, Internet ON, the **HF_TOKEN** secret (Llama-3.1-8B). **Estimated time: about 25-35 min.** **Download at the end:** `/kaggle/working/runs_LCB_PILOT.zip` (`pilot_report.json`, `lcb_gold_check.json`).
"""

LP_CONFIG = r'''
# Config (fixed). The first 100 items of the 479-item seed-0 list (--pool_steps), the same for both models and both styles.
import json, os
MODE = "LCB_PILOT"
OUT = "/kaggle/working/runs_LCB_PILOT"
MODELS = __MODELS__
N_PILOT, POOL_STEPS, K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 100, 479, 16, 12, 0.7, 0, "engine"
GATED = [m for m in MODELS if m.startswith(("meta-llama/", "mistralai/"))]
os.environ["LCB_POOL"] = "/kaggle/working/lcb_pool.json"
print(MODE, MODELS, "items", N_PILOT, "of", POOL_STEPS)
'''

LCB_GOLD = r'''
# G2 (amendment 6), BEFORE any model runs: the grader must ACCEPT all 479 gold outputs (sandbox `call == gold literal` and the parse of "ANSWER: <gold>") and REJECT a shuffled-wrong-output
# control. This runs the dataset's own code in the sandbox (allow-list: exp1.LCB_ALLOWED); a model's text is never executed. Stops the notebook if it fails.
sys.path.insert(0, "/kaggle/working")
import exp1
G2 = exp1.lcb_gold_check()
json.dump(G2, open(os.path.join(OUT, "lcb_gold_check.json"), "w"), indent=1)
print(f"G2: gold accepted {G2['gold_accepted']} of {G2['n_items']}; control rejected {G2['control_rejected']} of {G2['control_n']}; allow-list {G2['allowed']}")
if not G2["passed"]:
    raise RuntimeError(f"STOP - G2 failed: gold rejected {G2['gold_rejected'][:5]}, control wrongly accepted {G2['control_accepted'][:5]}")
print("G2 PASSED")
'''

LP_RUN = r'''
# Pilot runs (resumable; one subprocess each), fp16 output-health check after each run, then the report (valid %, unanimous-wrong rate, reasoning check ONLY).
for m in MODELS:
    tag = m.split("/")[-1]
    for style in ("direct", "cot"):
        d = os.path.join(OUT, f"{tag}__lcbexec__{style}")
        run_stage(f"pilot {tag}/{style}", os.path.join(d, "sample_config.json"),
                  [sys.executable, EXP1, "sample", "--model", m, "--task", "lcbexec", "--out", OUT, "--prompt_style", style, "--n_steps", str(N_PILOT), "--pool_steps", str(POOL_STEPS),
                   "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE), "--seed", str(SEED), "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"])
        if os.path.exists(os.path.join(d, "samples.jsonl")):
            h = output_health(load_rows(d))
            print(f"  output health {tag}/{style}: {h}", flush=True)
            if not h["ok"]:
                status[f"health {tag}/{style}"] = f"STOPPED: fp16 output failure {h}"
                save_status()
                zip_outputs()
                raise RuntimeError(f"STOP - empty replies or NaN log-probabilities for {m} ({style}): {h}")
report = {}
for m in MODELS:
    tag = m.split("/")[-1]
    dt, dc = (os.path.join(OUT, f"{tag}__lcbexec__{s}") for s in ("direct", "cot"))
    if not (os.path.exists(os.path.join(dt, "sample_config.json")) and os.path.exists(os.path.join(dc, "sample_config.json"))):
        report[tag] = {"ran": False}
        continue
    ct, rt, rc = json.load(open(os.path.join(dt, "sample_config.json"))), load_rows(dt), load_rows(dc)
    kt, kc = exp1._keys_for(rt, "lcbexec", False, None), exp1._keys_for(rc, "lcbexec", False, None)
    n_t, n_c = sum(len(v) for v in kt.values()), sum(len(v) for v in kc.values())
    uw = [r["id"] for r in rt if exp1._selected(kt[r["id"]][:8], r["truth"])]
    report[tag] = {"ran": True, "n_items": len(rt), "k": ct.get("k"), "valid_terse": round(sum(x is not None for v in kt.values() for x in v) / max(1, n_t), 4),
                   "valid_cot": round(sum(x is not None for v in kc.values() for x in v) / max(1, n_c), 4), "n_unanimous_wrong_terse_1_8_strict": len(uw),
                   "unanimous_wrong_rate_strict": round(len(uw) / max(1, len(rt)), 4), "reasoning_check": reasoning_check(rc), "canary": (ct.get("sampler") or {}).get("canary"),
                   "lcb_pool_sha256": ct.get("lcb_pool_sha256"), "exp1_sha256": ct.get("exp1_sha256")}
report["_G2"] = {"passed": G2["passed"], "gold_accepted": G2["gold_accepted"], "n_items": G2["n_items"], "control_rejected": G2["control_rejected"]}
json.dump(report, open(os.path.join(OUT, "pilot_report.json"), "w"), indent=1)
print("\nPILOT REPORT (only valid %, unanimous-wrong rate, reasoning check; no broken / repaired):")
for tag, v in report.items():
    if tag.startswith("_"):
        continue
    print(f"  {tag}: " + (f"valid terse {100 * v['valid_terse']:.1f}%, valid cot {100 * v['valid_cot']:.1f}%, unanimous-wrong (terse 1-8, strict) {v['n_unanimous_wrong_terse_1_8_strict']} of {v['n_items']} "
                           f"({100 * v['unanimous_wrong_rate_strict']:.1f}%), reasoning check {v['reasoning_check']}" if v.get("ran") else "NOT RUN"))
save_status()
print("FAILED:", failures or "none")
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''

LX_INTRO = """
# LiveCodeBench code execution: full staged run (GPU T4 x2, vLLM)

**MODE is fixed (`LCB`): do not edit anything.** Rules frozen in `runs_combined/mechanism/DECISION_RULES_AMENDMENT_6.md`. **This notebook refuses to run unless the amendment is frozen**
(its `.sha256.txt` exists, equals the file's sha256 and the hash embedded in this notebook when it was built).

**Qwen2.5-7B-Instruct only** (amendment 6): terse `direct` K = 16 on all 479 items of `livecodebench/execution-v2` @ ff6ea0e2 (seed-0 order); the unanimous-wrong items on terse
samples 1-8 (strict) plus 200 seeded controls get `cot` K = 16. No judge (graded by execution). Before any model starts the G2 gold-output check must pass.

""" + LCB_NOTE + """ **Also required in the dataset:** `DECISION_RULES_AMENDMENT_6.md` and `DECISION_RULES_AMENDMENT_6.sha256.txt`.

**Needs:** GPU T4 x2, Internet ON (no HF_TOKEN: no gated model). **Estimated time: about 1-1.5 h** (time guard 11 h; re-running resumes). **Download at the end:** `/kaggle/working/runs_LCB.zip`.
"""

LX_AMENDMENT_CHECK = r'''
# AMENDMENT CHECK (before anything is installed or run): the frozen amendment 6 must be attached, its recorded hash must equal its content and the hash embedded at build time.
# Otherwise this cell STOPS the notebook.
import glob, hashlib, os
AMENDMENT6_SHA256_EMBEDDED = "__AMD__"
KAGGLE_INPUT = "/kaggle/input"
_problems = []
if not AMENDMENT6_SHA256_EMBEDDED:
    _problems.append("this notebook was built while amendment 6 was still a draft (no hash file): rebuild it after the amendment is frozen")
_md = sorted(glob.glob(os.path.join(KAGGLE_INPUT, "**", "DECISION_RULES_AMENDMENT_6.md"), recursive=True))
_tx = sorted(glob.glob(os.path.join(KAGGLE_INPUT, "**", "DECISION_RULES_AMENDMENT_6.sha256.txt"), recursive=True))
if len(_md) != 1 or len(_tx) != 1:
    _problems.append(f"amendment 6 is not frozen in the attached dataset: found {len(_md)} DECISION_RULES_AMENDMENT_6.md and {len(_tx)} DECISION_RULES_AMENDMENT_6.sha256.txt (need exactly one of each)")
else:
    _actual = hashlib.sha256(open(_md[0], "rb").read()).hexdigest()
    _recorded = next((l.split(":", 1)[1].strip() for l in open(_tx[0], encoding="utf-8") if l.startswith("sha256:")), "")
    print("amendment 6 sha256: content", _actual, "| recorded", _recorded, "| embedded in this notebook", AMENDMENT6_SHA256_EMBEDDED)
    if not (_actual == _recorded == AMENDMENT6_SHA256_EMBEDDED):
        _problems.append("amendment 6 sha256 mismatch (content / recorded / embedded differ)")
if _problems:
    raise RuntimeError("STOP - amendment 6 check failed:\n  " + "\n  ".join(_problems))
print("AMENDMENT CHECK PASSED: amendment 6 frozen")
'''

LX_CONFIG = r'''
# Config (fixed): all 479 items, K = 16, 200 seeded controls.
import json, os
MODE = "LCB"
OUT = "/kaggle/working/runs_LCB"
MODELS = __MODELS__
N = 479
S_PER_ITEM = __SPI__
LOAD_S = __LOAD__
K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE, N_CONTROL = 16, 12, 0.7, 0, "engine", 200
TIME_BUDGET_H = 11.0
GATED = sorted({m for m in MODELS if m.startswith(("meta-llama/", "mistralai/"))})
os.environ["LCB_POOL"] = "/kaggle/working/lcb_pool.json"
print(dict(MODE=MODE, models=MODELS, N=N))
'''

LX_RUN = r'''
# Per model: 1) terse direct on all 479 items; 2) stage ids (selected + 200 controls); 3) cot on the staged ids. Resumable; time-guarded (an estimate from the stored Llama-3.1-8B seconds per
# item on CRUXEval, x 1.2, rounded up). No judge: the grader is execution.
def est_h(kind, n):
    return (LOAD_S + n * S_PER_ITEM[kind]) / 3600


ID_DIR = os.path.join(OUT, "stage_ids")
os.makedirs(ID_DIR, exist_ok=True)
out_of_time = False
IDF = {}
for m in MODELS:
    tag = m.split("/")[-1]
    rd = lambda style: os.path.join(OUT, f"{tag}__lcbexec__{style}")
    base = [sys.executable, EXP1, "sample", "--model", m, "--task", "lcbexec", "--out", OUT, "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE),
            "--seed", str(SEED), "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"]
    lab = f"terse {tag}/lcbexec"
    if not os.path.exists(os.path.join(rd("direct"), "sample_config.json")) and hours_used() + est_h("terse", N) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"; out_of_time = True; continue
    run_stage(lab, os.path.join(rd("direct"), "sample_config.json"), base + ["--prompt_style", "direct", "--n_steps", str(N)])
    if not os.path.exists(os.path.join(rd("direct"), "sample_config.json")):
        continue
    h = output_health(load_rows(rd("direct")))
    print(f"  output health {tag}/lcbexec/direct: {h}", flush=True)
    if not h["ok"]:
        status[f"health {tag}"] = f"STOPPED: {h}"; save_status(); zip_outputs()
        raise RuntimeError(f"STOP - empty replies or NaN log-probabilities for {m}: {h}")
    IDF[tag] = os.path.join(ID_DIR, f"lcbexec_{tag}.json")
    run_stage(f"stage_ids {tag}", IDF[tag], [sys.executable, EXP1, "stage_ids", "--model", m, "--task", "lcbexec", "--prompt_style", "direct", "--out", OUT, "--n_control", str(N_CONTROL),
                                              "--seed", str(SEED), "--ids_out", IDF[tag]])
    if not os.path.exists(IDF[tag]):
        continue
    n_ids = len(json.load(open(IDF[tag]))["ids"])
    lab = f"cot {tag}/lcbexec"
    if not os.path.exists(os.path.join(rd("cot"), "sample_config.json")) and hours_used() + est_h("cot", n_ids) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"; out_of_time = True; continue
    run_stage(lab, os.path.join(rd("cot"), "sample_config.json"), base + ["--prompt_style", "cot", "--n_steps", str(N), "--ids_file", IDF[tag]])
    print(f"  [{hours_used():.2f} h elapsed]", flush=True)
save_status()
print("\n" + ("STOPPED: time budget reached; re-run this cell to resume." if out_of_time else "Sampling finished."))
print("RUN SUMMARY:")
for m in MODELS:
    tag = m.split("/")[-1]
    for style in ("direct", "cot"):
        cp = os.path.join(OUT, f"{tag}__lcbexec__{style}", "sample_config.json")
        c = json.load(open(cp)) if os.path.exists(cp) else None
        print(f"  {tag}__lcbexec__{style:6s}", "DONE" if c else "MISSING", (f"n {c['n_steps']} pool sha {str(c.get('lcb_pool_sha256'))[:12]}" if c else ""))
print("FAILED:", failures or "none")
save_status()
zip_outputs()
'''


def _lcb_fetch(shas):
    return (MECH_FETCH.replace("__EXPECTED__", json.dumps({n: shas[n] for n in ("exp1.py", "lcb_pool.json")}, indent=1)).replace("__RULES__", json.dumps(RULE_HASHES, indent=1))
            .replace("__SMOKE__", "False"))


_only = [x.strip() for x in _os.environ.get("NB_ONLY", "").split(",") if x.strip()]
if _RULES_OK and (not _only or any(n in _only for n in LCB_NOTEBOOKS)):
    _lcb_amd_sha = lcb_frozen()
    _LS = write_lcb_upload_dir(_lcb_amd_sha)
    print("wrote", LCB_DIR, {n: s[:12] for n, s in _LS.items()}, "| amendment 6:", _lcb_amd_sha[:12] or "DRAFT (not frozen)")
    if _os.environ.get("REBUILD_LCB_PILOT") != "1":     # the pilot ran with this notebook: never rewrite it by accident
        print("kept exp1_LCB_PILOT.ipynb (pinned; REBUILD_LCB_PILOT=1 forces a rebuild)")
    else:
        save("exp1_LCB_PILOT.ipynb", [
            md(LP_INTRO),
            md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_lcb_fetch(_LS)),
            md("## 2. Install"), code(P1_INSTALL),
            md("## 3. Config (fixed) and Hugging Face token"), code(LP_CONFIG.replace("__MODELS__", json.dumps(MIXED_MODELS))), code(MECH_TOKEN),
            md("## 4. Helpers"), code(MECH_COMMON),
            md("## 5. Reasoning check and fp16 output health (amendment 4 definitions)"), code(MECH_REASON),
            md("## 6. G2: the grader accepts all 479 gold outputs and rejects the shuffled-wrong control (stops otherwise)"), code(LCB_GOLD),
            md("## 7. Pilot runs and report (valid %, unanimous-wrong rate, reasoning check only)"), code(LP_RUN),
        ])
    save("exp1_LCB.ipynb", [
        md(LX_INTRO),
        md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_lcb_fetch(_LS)),
        md("## 2. Amendment check: amendment 6 must be frozen (stops otherwise)"), code(LX_AMENDMENT_CHECK.replace("__AMD__", _lcb_amd_sha)),
        md("## 3. Install"), code(P1_INSTALL),
        md("## 4. Config (fixed) and Hugging Face token"),
        code(LX_CONFIG.replace("__MODELS__", json.dumps(LCB_FULL_MODELS)).replace("__SPI__", json.dumps(LCB_S_PER_ITEM)).replace("__LOAD__", str(LCB_LOAD_S))), code(MECH_TOKEN),
        md("## 5. Helpers"), code(MECH_COMMON),
        md("## 6. Reasoning check and fp16 output health (amendment 4 definitions)"), code(MECH_REASON),
        md("## 7. G2: the grader accepts all 479 gold outputs and rejects the shuffled-wrong control (stops otherwise)"), code(LCB_GOLD),
        md("## 8. Terse, stage ids, cot (resumable, time-guarded)"), code(LX_RUN),
    ])


# ===========================================================================
# Qwen3 PILOT notebook (runs_combined/mechanism/DECISION_RULES_AMENDMENT_8_DRAFT.md, a DRAFT, not frozen): exp1_QWEN3_PILOT.ipynb. Dataset-input style (kaggle_upload/blindspot-qwen3/).
# VALIDITY ONLY: no accuracy, no selection count, no repair. The exp1.py in the dataset is the repository's exp1.py plus ONE new prompt style (qwen3_exp1_patch.py).
# ===========================================================================
QP_DIR = _os.path.join("kaggle_upload", "blindspot-qwen3")
QP_NOTEBOOK = "exp1_QWEN3_PILOT.ipynb"
QP_IDS = ("popqa_pilot_ids.json", "cruxeval_pilot_ids.json", "trivia_pilot_ids.json")


QF_AMD = _os.path.join("runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_8.md")
QF_AMD_SHA = _os.path.join("runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_8.sha256.txt")
_S1 = _os.path.join("run-pilot-results", "unzipped_S1", "runs_S1", "p2b")
_S2 = _os.path.join("run-pilot-results", "unzipped_S2", "runs_S2", "p2b")
QF_STORED = {   # dataset name -> stored Qwen3-8B terse (direct_nothink) run file: the selection arm of code / gsm8k / trivia, staged on Kaggle by exp1.py stage_ids
    "stored_terse_code_samples.jsonl": _os.path.join(_S1, "Qwen3-8B__code__direct_nothink", "samples.jsonl"),
    "stored_terse_code_sample_config.json": _os.path.join(_S1, "Qwen3-8B__code__direct_nothink", "sample_config.json"),
    "stored_terse_gsm8k_samples.jsonl": _os.path.join(_S2, "Qwen3-8B__gsm8k__direct_nothink", "samples.jsonl"),
    "stored_terse_gsm8k_sample_config.json": _os.path.join(_S2, "Qwen3-8B__gsm8k__direct_nothink", "sample_config.json"),
    "stored_terse_trivia_samples.jsonl": _os.path.join(_S1, "Qwen3-8B__trivia__direct_nothink", "samples.jsonl"),
    "stored_terse_trivia_sample_config.json": _os.path.join(_S1, "Qwen3-8B__trivia__direct_nothink", "sample_config.json"),
    "judge_cache_prev.json": _os.path.join("run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json"),
}
QF_NOTEBOOKS = ("exp1_QWEN3_A.ipynb", "exp1_QWEN3_B.ipynb")


def qf_frozen():
    """sha256 recorded in the hash file of amendment 8 ('' while it is not frozen)."""
    sha = ""
    if _os.path.exists(QF_AMD_SHA) and _os.path.exists(QF_AMD):
        sha = next((l.split(":", 1)[1].strip() for l in open(QF_AMD_SHA) if l.startswith("sha256:")), "")
        if sha != _file_sha(QF_AMD):
            raise SystemExit(f"STOP: {QF_AMD} does not match the sha256 recorded in {QF_AMD_SHA}")
    return sha


def write_qp_upload_dir():
    """kaggle_upload/blindspot-qwen3/: exp1.py (= exp1.py + the cot_nothink style), the pilot id files (must already be there), the stored terse runs and the earlier judge cache (copied),
    the frozen amendment 8 + its hash file (when frozen); MANIFEST.txt. -> {name: sha256}"""
    import qwen3_exp1_patch as _qp
    _os.makedirs(QP_DIR, exist_ok=True)
    for n in QP_IDS:
        if not _os.path.exists(_os.path.join(QP_DIR, n)):
            raise SystemExit(f"STOP: {QP_DIR}/{n} is missing")
    src = open("exp1.py", "rb").read().decode("utf-8")
    with open(_os.path.join(QP_DIR, "exp1.py"), "wb") as f:
        f.write(_qp.patch(src).encode("utf-8"))
    amd = {"DECISION_RULES_AMENDMENT_8.md": QF_AMD, "DECISION_RULES_AMENDMENT_8.sha256.txt": QF_AMD_SHA} if qf_frozen() else {}
    for name, srcp in {**QF_STORED, **amd}.items():
        if not _os.path.exists(srcp):
            raise SystemExit(f"STOP: {srcp} is missing")
        _sh.copyfile(srcp, _os.path.join(QP_DIR, name))
    keep = set(QP_IDS) | {"exp1.py", "MANIFEST.txt"} | set(QF_STORED) | set(amd)
    for f in _os.listdir(QP_DIR):
        if f not in keep and not f.startswith("__"):
            _os.remove(_os.path.join(QP_DIR, f))
    shas = {n: _file_sha(_os.path.join(QP_DIR, n)) for n in sorted(keep - {"MANIFEST.txt"})}
    lines = ["Files for the Kaggle dataset used by exp1_QWEN3_PILOT.ipynb (validity pilot), exp1_QWEN3_A.ipynb and exp1_QWEN3_B.ipynb (amendment 8; written by make_notebook.py).",
             "Upload exactly these files (any dataset name). Each notebook checks every sha256 below before it runs.", "",
             "sha256                                                            size_bytes  file"]
    lines += [f"{shas[n]}  {_os.path.getsize(_os.path.join(QP_DIR, n)):>10}  {n}" for n in sorted(shas)]
    lines += ["", f"exp1.py = the repository's exp1.py (sha256 {_file_sha('exp1.py')}) + one new prompt style, cot_nothink (cot prompt, Qwen3 enable_thinking=False, 2048 tokens); see qwen3_exp1_patch.py.",
              "*_pilot_ids.json: pilot only: the first 40 item ids (stored row order) of the stored full runs. Ids only.",
              "stored_terse_*: copies of the stored Qwen3-8B direct_nothink runs (code and trivia: run-pilot-results/unzipped_S1/runs_S1/p2b; gsm8k: unzipped_S2/runs_S2/p2b), the selection arm; the notebooks stage the items from them (exp1.py stage_ids).",
              "judge_cache_prev.json: the earlier Llama-3.1-8B judge cache (prompt v2, 71,445 pairs), passed as --prev_judge_cache so that only new pairs are judged.",
              "DECISION_RULES_AMENDMENT_8.md + .sha256.txt: the frozen amendment 8 (the full-run notebooks refuse to run without it)." + ("" if amd else " NOT PRESENT: amendment 8 is not frozen yet.")]
    open(_os.path.join(QP_DIR, "MANIFEST.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return shas


QP_INTRO = """
# Qwen3-8B pilot for amendment 8 (DRAFT): validity only (GPU T4 x2, vLLM)

**MODE is fixed (`QWEN3_PILOT`): do not edit anything.** `runs_combined/mechanism/DECISION_RULES_AMENDMENT_8_DRAFT.md` is a draft, not frozen. This pilot only checks that the three arms produce usable output.

Three arms on Qwen3-8B, K = 16, T = 0.7, top-p 0.95 (fixed in `exp1.py`), seed 0, same item ids in every arm:
- **terse** = `direct_nothink` (one-line prompt, `enable_thinking` off, 96 tokens);
- **think** = `direct_think` (same one-line prompt, `enable_thinking` on, 2048 tokens);
- **cot** = `cot_nothink` (the CoT prompt used for Qwen2.5 / Llama, `enable_thinking` off, 2048 tokens).

Items: 40 PopQA and 40 CRUXEval (all three arms) and 40 TriviaQA items already in the stored Qwen3 runs (cot arm only).

**It reports ONLY:** valid-answer rate, truncation rate, median tokens, share of replies with at least 40 tokens before the answer, share of answer-only replies, per task and arm.
**It never prints or keeps accuracy, selection counts, repair or any correctness number:** the lines of `exp1.py` that print category counts are filtered out, and each run's `samples.jsonl`
(which holds the truth and the labels) is deleted as soon as its validity numbers are written. The zip contains no truth, no labels and no answer text.

""" + "**Input dataset (required):** upload the files of `kaggle_upload/blindspot-qwen3/` (see `MANIFEST.txt`) as a Kaggle dataset and attach it (any name). The first cell checks their sha256 and stops on any difference." + """

**Needs:** GPU T4 x2, Internet ON (no HF_TOKEN: Qwen3-8B is not gated). **Estimated time: about 1.2 h** (7 runs; see `qwen3_gpu_estimate.py`). **Download at the end:** `/kaggle/working/runs_QWEN3_PILOT.zip` (`validity_report.json`).
"""

QP_CONFIG = r'''
# Config (fixed).
import json, os
MODE = "QWEN3_PILOT"
OUT = "/kaggle/working/runs_QWEN3_PILOT"
MODEL = "Qwen/Qwen3-8B"
GATED = []
K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 16, 12, 0.7, 0, "engine"
ARM_STYLE = {"terse": "direct_nothink", "think": "direct_think", "cot": "cot_nothink"}
N_POOL = {"popqa": 2000, "cruxeval": 800, "trivia": 2000}                       # size of each task's full item list (seed 0); the pilot items are named by the ids files
PLAN = [("popqa", ("terse", "think", "cot")), ("cruxeval", ("terse", "think", "cot")), ("trivia", ("cot",))]
IDS_FILE = {t: f"/kaggle/working/{t}_pilot_ids.json" for t in N_POOL}
print(MODE, MODEL, PLAN)
'''

QP_STAGE = r'''
# run_stage again, with ONE change: any output line that prints category counts ("categories:") is dropped, so no selection / correctness count reaches the log.
_BLOCKED = ("categories:",)


def run_stage(label, marker, cmd, retries=1):
    if os.path.exists(marker):
        status[label] = "ok"
        save_status()
        print("skip (done):", label)
        return True
    for attempt in range(retries + 1):
        wait_gpu_free()
        print(f"\n$ {label}\n  {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            if not any(b in line for b in _BLOCKED):
                print("  " + line.rstrip(), flush=True)
        p.wait()
        if p.returncode == 0 and os.path.exists(marker):
            status[label] = "ok"
            save_status()
            return True
        status[label] = ("NO OUTPUT (exit 0, marker missing)" if p.returncode == 0 else
                         "FAILED (deterministic error, exit code 3; not retried)" if p.returncode == DETERMINISTIC_EXIT else f"FAILED (exit code {p.returncode})")
        save_status()
        if p.returncode in (0, DETERMINISTIC_EXIT) or attempt == retries:
            break
        print(f"!! {label}: {status[label]} - retrying once", flush=True)
    failures.append(label)
    return False
'''

QP_RUN = r'''
# Per (task, arm): sample, health check, validity numbers, then DELETE samples.jsonl (it holds truth and labels). Only validity numbers are ever computed or printed.
def validity(rows):
    s = [x for r in rows for x in r["samples"]]
    n = max(1, len(s))
    tok = [int(x.get("n_tokens") or 0) for x in s]
    return {"n_items": len(rows), "n_samples": len(s),
            "valid_rate": round(sum(x.get("key") is not None for x in s) / n, 4),
            "truncation_rate": round(sum(x.get("finish") == "length" for x in s) / n, 4),
            "median_tokens": float(np.median(tok)) if tok else None,
            "share_ge40_tokens_before_answer": round(sum(tokens_before_answer(x) >= 40 for x in s) / n, 4),
            "share_answer_only": round(sum(answer_only(x) for x in s) / n, 4)}


VAL_DIR = os.path.join(OUT, "validity")
os.makedirs(VAL_DIR, exist_ok=True)
for task, arms in PLAN:
    for arm in arms:
        style = ARM_STYLE[arm]
        d = os.path.join(OUT, f"{MODEL.split('/')[-1]}__{task}__{style}")
        vp = os.path.join(VAL_DIR, f"{task}__{arm}.json")
        run_stage(f"pilot {task}/{arm}", os.path.join(d, "sample_config.json"),
                  [sys.executable, EXP1, "sample", "--model", MODEL, "--task", task, "--out", OUT, "--prompt_style", style, "--n_steps", str(N_POOL[task]), "--ids_file", IDS_FILE[task],
                   "--k", str(K), "--min_valid", str(MIN_VALID), "--temperature", str(TEMPERATURE), "--seed", str(SEED), "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"])
        sp = os.path.join(d, "samples.jsonl")
        if os.path.exists(sp):
            rows = load_rows(d)
            h = output_health(rows)
            print(f"  output health {task}/{arm}: {h}", flush=True)
            if not h["ok"]:
                status[f"health {task}/{arm}"] = f"STOPPED: fp16 output failure {h}"
                save_status()
                os.remove(sp)
                zip_outputs()
                raise RuntimeError(f"STOP - empty replies or NaN log-probabilities ({task}/{arm}): {h}")
            json.dump({"task": task, "arm": arm, "style": style, **validity(rows)}, open(vp, "w"), indent=1)
            os.remove(sp)              # truth and labels never leave the run
            del rows

report = {}
for task, arms in PLAN:
    for arm in arms:
        vp = os.path.join(VAL_DIR, f"{task}__{arm}.json")
        if os.path.exists(vp):
            report[f"{task}/{arm}"] = json.load(open(vp))
json.dump(report, open(os.path.join(OUT, "validity_report.json"), "w"), indent=1)
print("\nVALIDITY REPORT (no accuracy, no selection counts, no repair):")
print(f"  {'run':14s} {'items':>5s} {'valid':>7s} {'trunc':>7s} {'med tok':>8s} {'>=40 before ANSWER':>19s} {'answer-only':>12s}")
for k, v in report.items():
    print(f"  {k:14s} {v['n_items']:5d} {100*v['valid_rate']:6.1f}% {100*v['truncation_rate']:6.1f}% {v['median_tokens']:8.0f} {100*v['share_ge40_tokens_before_answer']:18.1f}% {100*v['share_answer_only']:11.1f}%")
left = [os.path.join(r, f) for r, _, fs in os.walk(OUT) for f in fs if f == "samples.jsonl"]
assert not left, f"samples.jsonl still present: {left}"
save_status()
print("FAILED:", failures or "none")
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''


def _qp_fetch(shas):
    return (MECH_FETCH.replace("__EXPECTED__", json.dumps(shas, indent=1)).replace("__RULES__", json.dumps(RULE_HASHES, indent=1)).replace("__SMOKE__", "False")
            .replace("kaggle_upload/blindspot-mech/", "kaggle_upload/blindspot-qwen3/"))


if _RULES_OK and (not _only or QP_NOTEBOOK in _only or any(n in _only for n in QF_NOTEBOOKS)):
    _QS = write_qp_upload_dir()
    print("wrote", QP_DIR, {n: s[:12] for n, s in _QS.items()})
    if not _only or QP_NOTEBOOK in _only:
      save(QP_NOTEBOOK, [
        md(QP_INTRO),
        md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_qp_fetch({n: _QS[n] for n in ("exp1.py",) + QP_IDS})),
        md("## 2. Install"), code(P1_INSTALL),
        md("## 3. Config (fixed)"), code(QP_CONFIG), code(MECH_TOKEN),
        md("## 4. Helpers"), code(MECH_COMMON), code(QP_STAGE),
        md("## 5. Reply-shape helpers and fp16 output health (amendment 4 definitions)"), code(MECH_REASON),
        md("## 6. Pilot runs and validity report (validity only)"), code(QP_RUN),
    ])


# ===========================================================================
# Qwen3 full-run notebooks (runs_combined/mechanism/DECISION_RULES_AMENDMENT_8.md, frozen): exp1_QWEN3_A.ipynb (facts) and exp1_QWEN3_B.ipynb (computing).
# Two INDEPENDENT Kaggle sessions: each stages its own items from the stored terse runs shipped in the dataset; B uses no output of A. Both refuse to run unless amendment 8 is frozen.
# ===========================================================================
QF_S_PER_ITEM = {"A": {"terse": 0.5, "think": 12.0, "cot_popqa": 4.9, "cot_trivia": 6.1}, "B": {"cot_code": 22.5, "cot_gsm8k": 19.7}}     # seconds per item (16 samples): pilot-based, high figures, rounded up
QF_LOAD_S = 300

QF_COMMON_NOTE = ("**Input dataset (required):** upload the files of `kaggle_upload/blindspot-qwen3/` (see `MANIFEST.txt`) as a Kaggle dataset and attach it (any name). The first cell checks their sha256 and stops on any difference; "
                  "the second cell checks that the frozen amendment 8 is attached and that its hash equals the hash embedded in this notebook.")

QA_INTRO = """
# Qwen3-8B, amendment 8, session A (facts: PopQA and TriviaQA) (GPU T4 x2, vLLM)

**MODE is fixed (`QWEN3_A`): do not edit anything.** Rules frozen in `runs_combined/mechanism/DECISION_RULES_AMENDMENT_8.md`. **This notebook refuses to run unless the amendment is frozen.**
Independent of session B: it uses no output of session B.

Model `Qwen/Qwen3-8B`, K = 16, T = 0.7, top-p 0.95, seed 0 (engine), terse `direct_nothink` (96 tokens), native thinking `direct_think` (2048), CoT prompting `cot_nothink` (2048).
1. PopQA: terse on all 2000 items; stage ids (terse samples 1-8 unanimous-wrong + 200 controls, seed 0); `direct_think` and `cot_nothink` on the staged items.
2. TriviaQA: stage ids from the STORED terse run (shipped in the dataset); `cot_nothink` on the staged items. (The stored `direct_think` run is used by the analysis, not re-run.)
3. Llama-3.1-8B judge (prompt v2) on the new wrong (item, answer) pairs only (the earlier cache is passed as `--prev_judge_cache`).

""" + QF_COMMON_NOTE + """

**Needs:** GPU T4 x2, Internet ON, the **HF_TOKEN** secret (Llama-3.1-8B judge). **Estimated time: about 3.4 h** (time guard 11 h; re-running resumes). **Download at the end:** `/kaggle/working/runs_QWEN3_FULL_A.zip`.
"""

QB_INTRO = """
# Qwen3-8B, amendment 8, session B (computing: code and GSM8K) (GPU T4 x2, vLLM)

**MODE is fixed (`QWEN3_B`): do not edit anything.** Rules frozen in `runs_combined/mechanism/DECISION_RULES_AMENDMENT_8.md`. **This notebook refuses to run unless the amendment is frozen.**
Independent of session A: it uses no output of session A.

Model `Qwen/Qwen3-8B`, K = 16, T = 0.7, top-p 0.95, seed 0 (engine), `cot_nothink` (CoT prompt, thinking off, 2048 tokens) on the staged items of code and GSM8K. The ids are staged from the STORED terse runs
shipped in the dataset (terse samples 1-8 unanimous-wrong, strict, + 200 controls, seed 0). The stored `direct_think` runs are used by the analysis, not re-run. No judge (strict graders).

""" + QF_COMMON_NOTE + """

**Needs:** GPU T4 x2, Internet ON (datasets; no HF_TOKEN: no gated model). **Estimated time: 2.3-6.1 h** (time guard 11 h; re-running resumes). **Download at the end:** `/kaggle/working/runs_QWEN3_FULL_B.zip`.
"""

QF_AMENDMENT_CHECK = (LX_AMENDMENT_CHECK.replace("AMENDMENT_6", "AMENDMENT_8").replace("amendment 6", "amendment 8").replace("AMENDMENT6_", "AMENDMENT8_"))

QF_CONFIG = r'''
# Config (fixed).
import json, os
MODE = "__MODE__"
OUT = "/kaggle/working/runs_QWEN3_FULL___SESSION__"
MODEL = "Qwen/Qwen3-8B"
TAG = "Qwen3-8B"
JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE, N_CONTROL = 16, 12, 0.7, 0, "engine", 200
TIME_BUDGET_H = 11.0
S_PER_ITEM = __SPI__
LOAD_S = __LOAD__
GATED = __GATED__
print(dict(MODE=MODE, model=MODEL, session="__SESSION__"))
'''

QF_STAGE_HELP = r'''
# Helpers for the staged runs. The stored terse runs (the selection arm of code / gsm8k / trivia) are copied into /kaggle/working/stored_terse/<tag>__<task>__direct_nothink/ (the layout exp1.py stage_ids expects).
import shutil
STORED = "/kaggle/working/stored_terse"
ID_DIR = os.path.join(OUT, "stage_ids")
os.makedirs(ID_DIR, exist_ok=True)


def put_stored(task):
    d = os.path.join(STORED, f"{TAG}__{task}__direct_nothink")
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(f"/kaggle/working/stored_terse_{task}_samples.jsonl", os.path.join(d, "samples.jsonl"))
    shutil.copyfile(f"/kaggle/working/stored_terse_{task}_sample_config.json", os.path.join(d, "sample_config.json"))
    return d


def rd(task, style):
    return os.path.join(OUT, f"{TAG}__{task}__{style}")


def est_h(kind, n):
    return (LOAD_S + n * S_PER_ITEM[kind]) / 3600


def base_cmd(task, style, n_steps, extra=()):
    return [sys.executable, EXP1, "sample", "--model", MODEL, "--task", task, "--out", OUT, "--prompt_style", style, "--n_steps", str(n_steps), "--k", str(K), "--min_valid", str(MIN_VALID),
            "--temperature", str(TEMPERATURE), "--seed", str(SEED), "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2", *extra]


def health(task, style):
    h = output_health(load_rows(rd(task, style)))
    print(f"  output health {task}/{style}: {h}", flush=True)
    if not h["ok"]:
        status[f"health {task}/{style}"] = f"STOPPED: fp16 output failure {h}"
        save_status()
        zip_outputs()
        raise RuntimeError(f"STOP - empty replies or NaN log-probabilities ({task}/{style}): {h}")


def stage(task, out_dir, ids_path):
    run_stage(f"stage_ids {task}", ids_path, [sys.executable, EXP1, "stage_ids", "--model", MODEL, "--task", task, "--prompt_style", "direct_nothink", "--out", out_dir,
                                              "--n_control", str(N_CONTROL), "--seed", str(SEED), "--ids_out", ids_path])
    return len(json.load(open(ids_path))["ids"]) if os.path.exists(ids_path) else None


def staged_cot(task, style, n_steps, pool_steps, ids_path, kind):
    """`style` run of `task` on the staged ids (--ids_file). n_steps / pool_steps = the item list of the stored runs (code: first 800 of 2000; others: the full list)."""
    n_ids = len(json.load(open(ids_path))["ids"])
    lab = f"{style} {task}"
    marker = os.path.join(rd(task, style), "sample_config.json")
    if not os.path.exists(marker) and hours_used() + est_h(kind, n_ids) > TIME_BUDGET_H:
        status[lab] = "NOT STARTED (time budget)"
        return False
    extra = ["--ids_file", ids_path] + (["--pool_steps", str(pool_steps)] if pool_steps else [])
    run_stage(lab, marker, base_cmd(task, style, n_steps, extra))
    if os.path.exists(os.path.join(rd(task, style), "samples.jsonl")):
        health(task, style)
    print(f"  [{hours_used():.2f} h elapsed]", flush=True)
    return os.path.exists(marker)
'''

QA_RUN = r'''
# Session A: PopQA (terse all 2000 -> stage -> think, CoT), TriviaQA (stage from the stored terse run -> CoT), then the judge. Resumable; time-guarded.
JUDGE_OUT = os.path.join(OUT, "judge")
IDS = {t: os.path.join(ID_DIR, f"{t}_staged.json") for t in ("popqa", "trivia")}
# 1) PopQA terse on all items
lab = "terse popqa"
mk = os.path.join(rd("popqa", "direct_nothink"), "sample_config.json")
if not os.path.exists(mk) and hours_used() + est_h("terse", 2000) > TIME_BUDGET_H:
    status[lab] = "NOT STARTED (time budget)"
else:
    run_stage(lab, mk, base_cmd("popqa", "direct_nothink", 2000))
    if os.path.exists(os.path.join(rd("popqa", "direct_nothink"), "samples.jsonl")):
        health("popqa", "direct_nothink")
if os.path.exists(mk):
    n = stage("popqa", OUT, IDS["popqa"])
    if n:
        staged_cot("popqa", "direct_think", 2000, 0, IDS["popqa"], "think")
        staged_cot("popqa", "cot_nothink", 2000, 0, IDS["popqa"], "cot_popqa")
# 2) TriviaQA: the selection arm is the stored terse run
put_stored("trivia")
n = stage("trivia", STORED, IDS["trivia"])
if n:
    staged_cot("trivia", "cot_nothink", 2000, 0, IDS["trivia"], "cot_trivia")
save_status()
# 3) Llama judge on the new wrong pairs (only when all four new runs exist); earlier cache = --prev_judge_cache
need = [rd("popqa", "direct_nothink"), rd("popqa", "direct_think"), rd("popqa", "cot_nothink"), rd("trivia", "cot_nothink")]
marker = os.path.join(JUDGE_OUT, "judge_cache.json")
left_min = TIME_BUDGET_H * 60 - hours_used() * 60
if not all(os.path.exists(os.path.join(d, "sample_config.json")) for d in need):
    status["judge"] = "NOT STARTED (a sampling run is missing)"
elif left_min < 25 and not os.path.exists(marker):
    status["judge"] = "NOT STARTED (time budget)"
else:
    run_stage("judge", marker, [sys.executable, EXP1, "judge_trivia", "--roots", OUT, "--model", JUDGE_MODEL, "--judge_backend", "vllm", "--tp", "2", "--out", JUDGE_OUT,
                                "--pair_subset", "all", "--chunk", "4000", "--max_minutes", str(max(10, left_min - 10)), "--prev_judge_cache", "/kaggle/working/judge_cache_prev.json"])
save_status()
print("\nRUN SUMMARY:")
for task, style in (("popqa", "direct_nothink"), ("popqa", "direct_think"), ("popqa", "cot_nothink"), ("trivia", "cot_nothink")):
    cp = os.path.join(rd(task, style), "sample_config.json")
    c = json.load(open(cp)) if os.path.exists(cp) else None
    print(f"  {TAG}__{task}__{style:15s}", "DONE" if c else "MISSING", (f"items {c['n_steps']} exp1 {c['exp1_sha256'][:12]} vllm {(c.get('versions') or {}).get('vllm')}" if c else ""))
print("  judge:", "DONE" if os.path.exists(marker) else "MISSING")
print("FAILED:", failures or "none")
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''

QB_RUN = r'''
# Session B: code and GSM8K: stage from the stored terse runs, then cot_nothink on the staged ids. Resumable; time-guarded. No judge (strict graders).
IDS = {t: os.path.join(ID_DIR, f"{t}_staged.json") for t in ("code", "gsm8k")}
LISTS = {"code": (800, 2000), "gsm8k": (1319, 0)}          # (n_steps, pool_steps) of the stored runs' item lists
for task in ("code", "gsm8k"):
    put_stored(task)
    n = stage(task, STORED, IDS[task])
    if n:
        staged_cot(task, "cot_nothink", LISTS[task][0], LISTS[task][1], IDS[task], f"cot_{task}")
save_status()
print("\nRUN SUMMARY:")
for task in ("code", "gsm8k"):
    cp = os.path.join(rd(task, "cot_nothink"), "sample_config.json")
    c = json.load(open(cp)) if os.path.exists(cp) else None
    print(f"  {TAG}__{task}__cot_nothink", "DONE" if c else "MISSING", (f"items {c['n_steps']} exp1 {c['exp1_sha256'][:12]} vllm {(c.get('versions') or {}).get('vllm')}" if c else ""))
print("FAILED:", failures or "none")
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
'''


def _qf_fetch(shas):
    return (MECH_FETCH.replace("__EXPECTED__", json.dumps(shas, indent=1)).replace("__RULES__", json.dumps(RULE_HASHES, indent=1)).replace("__SMOKE__", "False")
            .replace("kaggle_upload/blindspot-mech/", "kaggle_upload/blindspot-qwen3/"))


if _RULES_OK and any(n in _only for n in QF_NOTEBOOKS) or (_RULES_OK and not _only):
    _qf_amd = qf_frozen()
    if not _qf_amd:
        print("amendment 8 is not frozen: exp1_QWEN3_A / B not built")
    else:
        _QS2 = write_qp_upload_dir()
        _qf_files = {n: h for n, h in _QS2.items() if n not in QP_IDS}          # the pilot id files are not needed by the full-run notebooks
        for _sess, _intro, _run, _spi, _gated in (("A", QA_INTRO, QA_RUN, QF_S_PER_ITEM["A"], ["meta-llama/Llama-3.1-8B-Instruct"]), ("B", QB_INTRO, QB_RUN, QF_S_PER_ITEM["B"], [])):
            save(f"exp1_QWEN3_{_sess}.ipynb", [
                md(_intro),
                md("## 1. Input check: find the dataset files, verify sha256, copy to /kaggle/working (stops on any mismatch)"), code(_qf_fetch(_qf_files)),
                md("## 2. Amendment check: amendment 8 must be frozen (stops otherwise)"), code(QF_AMENDMENT_CHECK.replace("__AMD__", _qf_amd)),
                md("## 3. Install"), code(P1_INSTALL),
                md("## 4. Config (fixed) and Hugging Face token"),
                code(QF_CONFIG.replace("__MODE__", f"QWEN3_{_sess}").replace("__SESSION__", _sess).replace("__SPI__", json.dumps(_spi)).replace("__LOAD__", str(QF_LOAD_S)).replace("__GATED__", json.dumps(_gated))),
                code(MECH_TOKEN),
                md("## 5. Helpers"), code(MECH_COMMON),
                md("## 6. Reply-shape helpers and fp16 output health"), code(MECH_REASON),
                md("## 7. Staging helpers"), code(QF_STAGE_HELP),
                md("## 8. Runs (resumable, time-guarded)"), code(_run),
            ])
