# Script fixes to make by hand (not applied; nothing here was edited)

## 1. `runs_combined/mechanism/qwen3_think_vs_cot_analysis.py`: default roots stop on duplicate Qwen3 runs

**Symptom.** `python runs_combined/mechanism/qwen3_think_vs_cot_analysis.py` (no `--roots`) stops after the sha check with
`STOP: more than one run for the same (task, arm)`, for `('code','terse')`, `('trivia','terse')` and `('gsm8k','terse')`. Example: `Qwen3-8B__trivia__direct_nothink` is found both in `run-pilot-results/unzipped_S1/runs_S1/p2b` and in `runs_combined/qwen3_full/A/stored_terse`.

**Cause.** `NEW_DEFAULT = ["runs_combined/qwen3_full"]` (line 48) is searched recursively. Since the full runs were copied into the repo, `qwen3_full/A/stored_terse/` and `qwen3_full/B/stored_terse/` hold copies of the stored terse runs that are already found through `STORED_DEFAULT` (lines 47). The original result (commit `329549c`, `runs_combined/qwen3_full/integrity_check.txt`) used the new run folders only.

**Fix (line 48).** Pin the run folders of the original analysis:

```python
NEW_DEFAULT = [os.path.join("runs_combined", "qwen3_full", "A", "runs_QWEN3_FULL_A"),
               os.path.join("runs_combined", "qwen3_full", "B", "runs_QWEN3_FULL_B")]
```

**Second default that is also stale (line 495).** The default judge cache `runs_combined/qwen3_full/judge/judge_cache.json` does not exist; the cache is at `runs_combined/qwen3_full/A/runs_QWEN3_FULL_A/judge/judge_cache.json`. Replace `os.path.join(PROJ, "runs_combined", "qwen3_full", "judge", "judge_cache.json")` by
`os.path.join(PROJ, "runs_combined", "qwen3_full", "A", "runs_QWEN3_FULL_A", "judge", "judge_cache.json")`. (A missing cache does not stop the script, it silently drops the Qwen3 judge verdicts, which would change the v2+judge numbers.)

**Equivalent without editing the script** (what I used for the 10,000-draw rerun, which reproduces the frozen point estimates):

```
python runs_combined/mechanism/qwen3_think_vs_cot_analysis.py \
  --roots run-pilot-results/unzipped_S1/runs_S1/p2b run-pilot-results/unzipped_S2/runs_S2/p2b \
          runs_combined/qwen3_full/A/runs_QWEN3_FULL_A runs_combined/qwen3_full/B/runs_QWEN3_FULL_B \
  --judge_cache run-pilot-results/runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json \
                runs_combined/qwen3_full/A/runs_QWEN3_FULL_A/judge/judge_cache.json \
  --boot 2000 --out_md <somewhere other than the committed RESULTS file>
```

**Procedure notes (the script is frozen and hash-registered).**
* Current sha256 of the file starts `03546a9e4b09eea2`; `runs_combined/mechanism/ANALYSIS_SCRIPTS.sha256.txt` (append-only) records earlier hashes (lines 31-41). After the edit, append an UPDATE line with the new hash and the reason ("default roots pinned to the original run folders; no change to the analysis"); do not rewrite old lines.
* Do not let a rerun overwrite `RESULTS_QWEN3_THINK_VS_COT.md` / `.json`: the default `--out_md` points at them. Pass `--out_md` elsewhere to check, then compare point estimates (they match exactly at 2,000 draws, seed 1).
* Other scripts were checked afterwards: see section 2 (none is affected).

## 2. Which other scripts pick up the duplicate `stored_terse` folders (searched 2026-12-20; none edited)

Search: every .py / .txt / .json / .sh / .ps1 file for `qwen3_full`, `NEW_DEFAULT`, `STORED_DEFAULT`, `stored_terse`, plus every script that calls a recursive run finder (`exp1._discover_runs`, `find_runs`, `os.walk`, `recursive=True`) and its default roots.

**Will break (stops with "more than one run for the same (task, arm)"):**
* `runs_combined/mechanism/qwen3_think_vs_cot_analysis.py`, `main()` with no `--roots` (item 1 above). Nothing else.

**Not affected** (they pin the run folders or do not reach `qwen3_full`):
* `runs_combined/mechanism/qwen3_trivia_audit.py` line 34: `ROOTS_DEFAULT = STORED_DEFAULT + qwen3_full/A/runs_QWEN3_FULL_A + qwen3_full/B/runs_QWEN3_FULL_B` (pinned; this is the correct list).
* Scripts that import that constant instead of the analysis script's defaults, so they are safe: `h8_judge_removed_EXPLORATORY.py` (`TA.ROOTS_DEFAULT`), `grader_checks_EXPLORATORY.py` (`TA.ROOTS_DEFAULT`; the phase-2 roots come from `phase2/roots.txt`), `qwen3_trivia_audit_cluster_EXPLORATORY.py` (`A.ROOTS_DEFAULT`).
* `runs_combined/phase2/roots.txt` (used by `conversion_analysis.py`, `conversion_bins_exploratory.py`, `judge_selection_only_EXPLORATORY.py`, `lcb_analysis.py`, `paper_analysis.py` and others): the ten roots listed there are all under `run-pilot-results/`; it does not contain `qwen3_full`. The first-root-wins rule applies if you ever add `runs_combined/qwen3_full` to that file; do not add it, add the A and B run folders instead.
* `test_qwen3_full_notebooks.py` and `make_notebook.py`: write dummy / notebook files only; they mention `stored_terse` as an output name, they do not search for runs.
* `mixed_audit.py`, `lcb_analysis.py` (`--lcb_root` / `--mixed_root` single roots), `count_judge_pairs.py`, `extra_checks.py`, `robustness.py`, `temperature.py`, `policy_sim.py`: take their roots from `phase2/roots.txt` or from an explicit argument and none of them names `qwen3_full`.
* My own `scripts/exploratory/*`: `common_EXPLORATORY.py` pins `qwen3_full/A/runs_QWEN3_FULL_A` and `qwen3_full/B/runs_QWEN3_FULL_B`; `run_frozen_10k_EXPLORATORY.py` passes explicit `--roots` for the amendment-8 script.

**Rule to apply to future scripts:** never pass `runs_combined/qwen3_full` itself as a root; pass the `runs_QWEN3_FULL_A` and `runs_QWEN3_FULL_B` folders. The `stored_terse` folders hold copies of the S1 / S2 stored terse runs (same run names; I did not compare the bytes) and were made for the Kaggle notebooks.
