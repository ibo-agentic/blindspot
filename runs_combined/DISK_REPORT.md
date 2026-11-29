# DISK REPORT — c:\projects\blindspot (2026-11-29)

Read-only audit. Nothing was deleted, moved or changed. Units: **GB = 10^9 bytes** (Explorer shows GiB, about 7% smaller).
Free space on C: at audit time: **17 GB** of 475 GB.

**Project total: 73.76 GB in 917 files.**
* 33.0 GB is zip archives.
* 40.1 GB is hidden-state `.npy` arrays.
* Everything else adds up to about 0.7 GB.

## 0. Bottom line

| step | action | frees | risk |
|---|---|---|---|
| A | Delete exact duplicates. A verified identical copy stays on disk. | **11.87 GB** | none |
| B1 | Back up the 14 run zips, then delete them. Every zip is fully unpacked; all files pass a CRC32 check. | **29.93 GB** | none once backed up |
| B2 | Back up, then delete hidden states that no paper script reads: old pilots, relabel copies, `pre`/`placebo_pre`. | up to **20.13 GB** | see §5 |
| — | User-level caches outside the project. Report only, nothing touched. | up to ~34 GB | see §6 |

Free space after each step:
* After A: about **29 GB** free.
* After A + B1: about **59 GB** free.
* After A + B1 + B2: about **79 GB** free. That still keeps every file the paper scripts read.

---

## 1. Largest files and folders

### 40 largest files (GB)
| GB | file |
|---:|---|
| 7.759 | S1-result.zip |
| 5.905 | journalrun.zip |
| 5.310 | run-pilot-results/knowledgefull results.zip |
| 3.311 | run-pilot-results/fullrun results.zip |
| 3.180 | S3-result.zip |
| 3.017 | run-pilot-results/results.zip |
| 3.017 | results.zip |
| 1.410 | S2-results.zip |
| 0.497 ×4 | run-pilot-results/unzipped_journalrun/runs_journal/Llama-3.1-8B-Instruct__lists__direct/{pre,post,placebo_pre,placebo_post}.npy |
| 0.471 ×4 | run-pilot-results/unzipped_journalrun/runs_journal/Llama-3.1-8B-Instruct__strings__direct/{pre,post,placebo_pre,placebo_post}.npy |
| 0.446 ×4 | run-pilot-results/unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__direct/{pre,post,placebo_pre,placebo_post}.npy |
| 0.437 ×4 | run-pilot-results/unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__direct/{…}.npy |
| 0.436 ×4 | run-pilot-results/relabel_judge/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__direct/{…}.npy |
| 0.428 ×4 | run-pilot-results/unzipped_journalrun/runs_journal/Llama-3.1-8B-Instruct__code__direct/{…}.npy |
| 0.413 ×4 | results/runs/Qwen2.5-7B-Instruct__code/{…}.npy |
| 0.413 ×4 | run-pilot-results/unzipped_results_main/runs/Qwen2.5-7B-Instruct__code/{…}.npy |

(8 zips + 32 `.npy` = 40 files. "×4" means the four arrays of one run, each that size.)

### 20 largest folders (recursive, GB)
| GB | folder |
|---:|---|
| 43.538 | run-pilot-results |
| 7.443 | run-pilot-results/unzipped_S1 |
| 7.442 | run-pilot-results/unzipped_S1/runs_S1 |
| 7.354 | run-pilot-results/unzipped_S1/runs_S1/p2a |
| 5.604 | run-pilot-results/unzipped_journalrun |
| 5.604 | run-pilot-results/unzipped_journalrun/runs_journal |
| 5.130 | run-pilot-results/unzipped_knowledgefull |
| 5.130 | run-pilot-results/unzipped_knowledgefull/runs_knowledgefull |
| 3.146 | runs_full_analysis |
| 3.146 | run-pilot-results/unzipped_fullrun |
| 3.146 | run-pilot-results/unzipped_fullrun/runs_full |
| 3.082 | run-pilot-results/relabel_judge |
| 3.059 | run-pilot-results/relabel_judge/runs_knowledgefull |
| 3.056 | run-pilot-results/unzipped_S3 |
| 3.055 | run-pilot-results/unzipped_S3/runs_S3 |
| 3.055 | run-pilot-results/unzipped_S3/runs_S3/p2d |
| 2.869 | runs_analysis |
| 2.868 | results |
| 2.868 | run-pilot-results/unzipped_results_main |
| 2.868 | results/runs |

Other folders:
* Project root (files only): 21.30 GB, all zips.
* `runs_combined`: 0.039 GB.
* `runs_syn`, `tiny`, `runs`, `__pycache__`: under 0.005 GB each.
* `X/`: 22 empty folders, 0 bytes.

## 2. Space by category

| category | GB | files | notes |
|---|---:|---:|---|
| zips | 32.983 | 16 | 15 run zips + `runs_combined/phase2/judge_input.zip` (0.033) |
| hidden-state `placebo_pre` + `placebo_post` .npy | 20.034 | 58 | random-init model |
| hidden-state `post` .npy | 10.017 | 29 | |
| hidden-state `pre` .npy | 10.017 | 29 | |
| samples.jsonl | 0.674 | 106 | raw generations, needed by every analysis |
| unzipped run folders, other content | ~0.02 | ~450 | json / npz / config files, excluding .npy and samples |
| judge caches | 0.013 | 6 | `judge_cache.json` ×3 (6.9 MB) + `judge_partial.jsonl` ×3 |
| caches (`__pycache__`, .pyc) | 0.003 | 29 | no `.pytest_cache`, pip or HF cache inside the project |
| scratch / logs (`*.log`, `*.out`, `*.err`) | 0.001 | 16 | |
| everything else (code, notebooks, reports, csv, png, tiny model) | ~0.02 | ~200 | |

The unzipped run folders hold all the `.npy` and samples data: 40.1 GB in `.npy` and 0.67 GB in samples.

## 3. Exact duplicates (sha256)

I hashed every file whose size matched another file's: 414 files, 40.2 GB.

Result: **105 duplicate sets** (251 files). Keeping one copy of each would free **8.886 GB**.

| set | size each | copies | saved if one kept |
|---|---:|---:|---:|
| Qwen2.5-7B code {pre, post, placebo_pre, placebo_post}.npy (4 sets): `results/runs/…` = `run-pilot-results/unzipped_results_main/runs/…` = `runs_analysis/…` | 0.413 | 3 | 3.304 |
| Qwen2.5-3B code {pre, post, placebo_pre, placebo_post}.npy (4 sets), same three places | 0.300 | 3 | 2.400 |
| Qwen2.5-7B lists {…}.npy (4 sets): `run-pilot-results/unzipped_fullrun/runs_full/…` = `runs_full_analysis/…` | 0.395 | 2 | 1.580 |
| Qwen2.5-7B strings {…}.npy (4 sets), same two places | 0.387 | 2 | 1.548 |
| samples.jsonl of those 4 runs (4 sets), same places | 0.007–0.009 | 2–3 | 0.047 |
| 85 small sets: `exp1.py` / `.pyc` copies inside unzipped folders, `analysis.json` / `probe_metrics.json` copied into `runs_combined`, `__huggingface_repos__.json`, `runs_syn` | <0.001 | 2–3 | ~0.007 |

**`results.zip` (root) vs `run-pilot-results/results.zip`:**
* They are **not byte-identical**: 3,016,818,418 vs 3,016,818,554 bytes. The 136-byte difference is zip metadata, so the sha256 values differ.
* Their **contents are identical**: the same 25 entries, with matching names, sizes and CRC32s.
* Both are also fully unpacked, CRC-verified, in `results/` **and** in `run-pilot-results/unzipped_results_main/`.
* The data in this group therefore exists 4 times.

No other zip has a same-size twin.

## 4. Zips vs unpacked folders

For each zip, I checked every entry against its folder:
* the name and size match;
* the CRC32 of the file on disk matches the zip's stored CRC32.

| zip | GB | unpacked in | files | result |
|---|---:|---|---:|---|
| S1-result.zip | 7.759 | run-pilot-results/unzipped_S1 | 97 | all match |
| journalrun.zip | 5.905 | run-pilot-results/unzipped_journalrun | 38 | all match |
| run-pilot-results/knowledgefull results.zip | 5.310 | run-pilot-results/unzipped_knowledgefull | 67 | all match |
| run-pilot-results/fullrun results.zip | 3.311 | run-pilot-results/unzipped_fullrun | 27 | all match |
| S3-result.zip | 3.180 | run-pilot-results/unzipped_S3 | 34 | all match |
| results.zip | 3.017 | run-pilot-results/unzipped_results_main | 25 | all match |
| run-pilot-results/results.zip | 3.017 | results/ (also unzipped_results_main) | 25 | all match |
| S2-results.zip | 1.410 | run-pilot-results/unzipped_S2 | 41 | all match |
| judge-cache result.zip | 0.014 | run-pilot-results/unzipped_PROMPT | 33 | all match |
| knowledgepilot results.zip | 0.008 | run-pilot-results/unzipped_knowledgepilot | 25 | all match |
| run-pilot-results/tacl-results.zip | 0.006 | run-pilot-results/unzipped_tacl | 33 | all match |
| run-pilot-results/reasoningpilot results.zip | 0.005 | run-pilot-results/unzipped_reasoningpilot | 19 | all match |
| run-pilot-results/results (1).zip | 0.004 | run-pilot-results/unzipped_results1_pilot | 14 | all match |
| llm-judge job.zip | 0.004 | run-pilot-results/runs_JUDGE_unz | 8 | all match |
| run-pilot-results/runs_tacl_fix results.zip | 0.001 | run-pilot-results/unzipped_tacl_fix | 14 | all match |
| runs_combined/phase2/judge_input.zip | 0.033 | (no folder; built by `pack_judge_input.py`) | 50 | not unpacked; keep (small) |

**All 15 run zips are fully unpacked and safe to delete once backed up elsewhere.** Together they hold 32.95 GB.

These zips are the original Kaggle/Colab downloads. Keep one off-disk copy of each, for example on an external drive or in cloud storage. They are the compact, complete archive of the raw runs.

## 5. Which code reads the hidden-state .npy files

All reads go through `exp1.py: load_H()` (`exp1.py:1453`). Two things make this safe:
* `load_H` returns `None` when the file is missing, so the scripts skip that array instead of crashing.
* `refit_judge.py:45` checks that each array exists before copying it.

| reader | arrays read | what it produces for the paper | without the arrays |
|---|---|---|---|
| `exp1.py analyze` (`cmd_analyze`, :1838) | pre, post, placebo_pre, placebo_post | `analysis.json` (headline `real_post_linear_unanonly`, placebo probe, layer curves) + `oof_scores.npz` | Cannot re-fit. A re-run would **silently write an analysis.json with the probe rows missing**. Existing `analysis.json` / `oof_scores.npz` stay valid. |
| `runs_combined/phase2/refit_judge.py` (:45-56) → `analyze` | all four, from the roots in `roots.txt` | v2+judge refits in `run-pilot-results/relabel_judge/` (trivia / PopQA main-table rows) | Cannot redo the judge refit for trivia / PopQA. |
| `exp1.py power` (`cmd_power`, :3759; needs `post.npy`, :3743) | post, placebo_post | equal-power check (`phase2/main/power/`, FACTS "PW") | Every run without `post.npy` drops out ("no analysed runs with hidden states"). |
| `exp1.py rescore` (:1795) | post, placebo_post | old-run re-scoring | Prints "no hidden states" and skips. |
| `exp1.py graders` (`_typeA_for_labels`, :3949) | post | grader-version Type A table (`phase2/graders_v2/`) | Type A columns become `None`. |

These do **not** need the `.npy` files:
* `killer`, `router`, `probemetrics` and `trivia_proxy` read the small **`oof_scores.npz`**.
* `build_master.py`, `paper_analysis.py` and `robustness.py` read `analysis.json`.
* `policy_sim`, `extra_checks`, `temperature`, `prompt_analysis`, `mechanism/*` and `checks/*` read `samples.jsonl` and judge caches.
* All 17 `test_*.py` use synthetic data or `tiny/`. `test_prompt.py` also reads `samples.jsonl` and `runs_JUDGE_unz/.../judge_cache.json`.

**Conclusion.** The finished paper numbers come from `analysis.json`, `oof_scores.npz`, `samples.jsonl` and the judge caches. Deleting `.npy` files does not change any number already written.

What you lose is the ability to **re-fit** probes. Some open items in FACTS §8 would need that:
* per-bin PopQA decodability;
* any new layer or probe variant;
* re-doing the judge refit;
* re-doing equal-power.

Which arrays still matter:
* **Paper runs** are the runs under `runs_combined/phase2/roots.txt`:
  * `post` + `placebo_post` (11.10 GB) are needed for any re-fit of the headline, placebo and power checks. **Keep.**
  * `pre` + `placebo_pre` (11.10 GB) are only used by `analyze` for the "pre" probe rows and layer curves. No paper script or report reads `real_pre` / `placebo_pre`. **Back up, then delete** if you need the space. If `analyze` is re-run after that, it silently omits the pre rows.
* **Old pilots** (`unzipped_results_main`: Qwen 3B/7B code; `unzipped_fullrun`: Qwen 7B lists/strings) are not in `roots.txt`. No phase2 script reads them; FACTS §2.1 lists them only as history.
* **`relabel_judge/*.npy`** (3.04 GB) are row-subset copies of `unzipped_knowledgefull` arrays. `refit_judge.relabel()` rebuilds them deterministically from those arrays and the Llama judge cache. That script skips runs that already have an `analysis.json`, so give it a fresh `--out` to rebuild.

## 6. User-level caches (outside the project; measured only, not touched)

| path | size | notes |
|---|---:|---|
| `%USERPROFILE%\.cache\huggingface` | **27 GB** | |
| └ models--unsloth--Llama-3.2-3B-Instruct | 12 GB | not used by this project |
| └ models--Qwen--Qwen2.5-3B-Instruct | 5.8 GB | possibly from local tests of the 3B run |
| └ models--Qwen--Qwen2.5-1.5B-Instruct | 2.9 GB | not referenced by the project |
| └ models--OpenGVLab--InternVL3-8B-hf / -2B | 2.4 GB | other project |
| └ models--SWivid--F5-TTS | 1.3 GB | other project |
| └ models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2 | 0.46 GB | other project |
| └ datasets--wikimedia--wikipedia | 0.33 GB | other project |
| └ project datasets: trivia_qa, PopQA, gsm8k, cruxeval | 0.07 GB | used by `exp1.py` loaders; keep |
| └ the rest (Llama-3.1-8B, gemma, mistral, whisper ref files) | <0.1 GB | mostly metadata stubs |
| `%LOCALAPPDATA%\pip\cache` | **4.7 GB** | safe to clear with `pip cache purge` |
| `%USERPROFILE%\.cache\whisper` | 1.9 GB | other project |

These caches can be re-downloaded. Llama-3.2-3B (12 GB) and the pip cache (4.7 GB) are the easiest large wins outside the project.

## 7. Action table

| item | GB | category | action | reason |
|---|---:|---|---|---|
| `results.zip` (root) | 3.017 | zip | **delete** | Same 25 entries and CRCs as `run-pilot-results/results.zip`, and unpacked twice. |
| `results/` folder | 2.868 | unzipped run folder | **delete** | CRC-identical to `run-pilot-results/unzipped_results_main`. Nothing references `results/runs`. Its `exp1.py` is an old copy that is also inside the zip. |
| `runs_analysis/*/{pre,post,placebo_pre,placebo_post}.npy` | 2.852 | hidden-state npy | **delete** | sha256-identical to `unzipped_results_main`. Keep the small json/csv/png in `runs_analysis/`. |
| `runs_full_analysis/*/{…}.npy` | 3.131 | hidden-state npy | **delete** | sha256-identical to `unzipped_fullrun`. Keep the small files. |
| all `__pycache__/` (29 .pyc) | 0.003 | cache | **delete** | Regenerated automatically. |
| `X/` (22 empty folders) | 0 | scratch | **delete** | Empty. |
| `S1-result.zip` | 7.759 | zip | **back up then delete** | Fully unpacked (CRC-verified) in `unzipped_S1`. |
| `journalrun.zip` | 5.905 | zip | **back up then delete** | Fully unpacked in `unzipped_journalrun`. |
| `run-pilot-results/knowledgefull results.zip` | 5.310 | zip | **back up then delete** | Fully unpacked in `unzipped_knowledgefull`. |
| `run-pilot-results/fullrun results.zip` | 3.311 | zip | **back up then delete** | Fully unpacked in `unzipped_fullrun`. |
| `S3-result.zip` | 3.180 | zip | **back up then delete** | Fully unpacked in `unzipped_S3`. |
| `run-pilot-results/results.zip` | 3.017 | zip | **back up then delete** | Fully unpacked in `unzipped_results_main`. |
| `S2-results.zip` | 1.410 | zip | **back up then delete** | Fully unpacked in `unzipped_S2`. |
| 7 small run zips (judge-cache, knowledgepilot, tacl, reasoningpilot, results (1), llm-judge job, tacl_fix) | 0.041 | zip | **back up then delete** | All fully unpacked. They are tiny, so deleting them is optional. |
| `unzipped_results_main/**/*.npy` (old Qwen 3B/7B code pilot) | 2.852 | hidden-state npy | **back up then delete** | Not in `roots.txt`; no paper script reads them. The zip is the backup, so keep that zip off-disk. |
| `unzipped_fullrun/**/*.npy` (old Qwen 7B lists/strings) | 3.131 | hidden-state npy | **back up then delete** | Same reasons; superseded by S1 p2a. |
| `relabel_judge/runs_knowledgefull/*/*.npy` | 3.043 | hidden-state npy | **back up then delete** | Derived subset copies; rebuildable by `refit_judge.py` (fresh `--out`). Keep `analysis.json` / `oof_scores.npz` there: `build_master.py` reads them. |
| paper runs' `pre.npy` + `placebo_pre.npy` (16 runs in `roots.txt`) | 11.103 | hidden-state npy | **back up then delete** (optional) | Only used for "pre" probe rows, which no paper output uses. Re-running `analyze` then silently drops those rows. |
| paper runs' `post.npy` + `placebo_post.npy` (16 runs) | 11.103 | hidden-state npy | **keep** | Needed to re-fit the headline, placebo, power, judge refit and grader checks. |
| all `samples.jsonl` | 0.674 | samples | **keep** | Every analysis reads them; small. |
| `analysis.json`, `oof_scores.npz`, `*_ids.json`, `sample_config.json` in run folders | ~0.02 | run metadata | **keep** | Inputs to master table, killer, probemetrics and router. |
| judge caches (`runs_JUDGE_unz/…/judge_cache.json`, `unzipped_PROMPT/…/judge_cache.json`) + `judge_partial.jsonl` | 0.013 | judge cache | **keep** | Needed for the v2+judge labels, `prompt_analysis` and `test_prompt.py`. Expensive to regenerate (GPU judge run). |
| `runs_combined/phase2/judge_input.zip` | 0.033 | zip | **keep** | Small; it is the Kaggle judge input (rebuildable with `pack_judge_input.py`). |
| `*.log`, `queue*.out` in `runs_combined/phase2`, `analyze.log` in relabel_judge | 0.001 | scratch | **keep** | Tiny, and they record provenance. |
| code, notebooks, tests, reports, csv, figures, `tiny/` | ~0.02 | everything else | **keep** | Goes into git (§8). |

Totals:
* **delete:** 11.87 GB
* **back up then delete:** 29.93 GB of zips + 20.13 GB of `.npy` = 50.06 GB
* **keep:** about 11.8 GB, mostly paper `post` / `placebo_post` arrays plus 0.7 GB of samples and metadata

## 8. What goes into a private GitHub repo

The selection below is about **414 files, about 21 MB**. That includes 170 small run-metadata files (10 MB) under `run-pilot-results/`.

**Code**
* `exp1.py`, `make_notebook.py`, `make_tiny.py`, `pack_judge_input.py`, `phase2_popqa_bins.py`
* `exp1_*.ipynb` (7 notebooks, 0.3–0.4 MB each)
* `runs_combined/phase2/*.py`, `runs_combined/mechanism/*.py`, `runs_combined/checks/*.py`
* `runs_combined/phase2/roots.txt`

**Tests**
* `test_*.py` (17 files)
* `tiny/`: the tiny offline model the tests use, 0.6 MB, rebuildable with `make_tiny.py`

**Reports and notes**
* `blindspot-handover.md`
* `runs_combined/*.md`, `runs_combined/phase2/*.md`, `runs_combined/checks/*.md`, `runs_syn/REPORT_NOTES.md`

**Tables**
* `*.csv` and `*.json` / `*.txt` result files under `runs_combined/`, `runs_syn/`, `runs/`, `runs_analysis/`, `runs_full_analysis/`
* `style_comparison.csv`, `trivia_audit.csv`

**Figures**
* `*.png`, `*.pdf` under `runs_combined/` (including `phase2/figures/`), `runs_analysis/`, `runs_syn/`

**Small run metadata** (keeps the paper reproducible from code + metadata)
* Files under `run-pilot-results/**`: `analysis.json`, `probe_metrics.json`, `sample_config.json`, `oof_scores.npz`, `judge_cache.json`, `judge_compare.json`, `judge_eval.json`, `status.json`
* The largest of these is the 4.6 MB Llama judge cache.

**Not in git:**
* all zips and `.npy` files;
* `samples.jsonl`: 0.67 GB in total, and some files are 30 MB each. Keep these with the zip backups, or use Git LFS / Zenodo for a public release;
* `results/`, `X/`, `__pycache__`, logs.

### Proposed `.gitignore`

```gitignore
# --- big data: never commit ---
*.zip
*.npy
samples*.jsonl
judge_partial.jsonl
results/
X/

# --- run folders: ignore everything, then re-include small metadata only ---
run-pilot-results/**
!run-pilot-results/**/
!run-pilot-results/**/analysis.json
!run-pilot-results/**/probe_metrics.json
!run-pilot-results/**/sample_config.json
!run-pilot-results/**/oof_scores.npz
!run-pilot-results/**/judge_cache.json
!run-pilot-results/**/judge_compare.json
!run-pilot-results/**/judge_eval.json
!run-pilot-results/**/status.json
# old exp1.py copies shipped inside each zip
run-pilot-results/**/exp1.py

# --- caches / scratch ---
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
*.log
*.out
*.err
*.tmp
*.tmp.npy

# --- local / editor ---
.claude/settings.local.json
.vscode/
.env
```

Notes:
* `tiny/model.safetensors` stays included on purpose because the tests need it. If you prefer to rebuild it with `make_tiny.py`, add `tiny/`.
* `runs_combined/phase2/judge_input.zip` is excluded by `*.zip`. That is fine because `pack_judge_input.py` rebuilds it.
* After `git init`, check the result with `git status --ignored` and `git count-objects -vH` before the first commit.

---
Method:
* Full file walk with `os.stat`.
* sha256 over every file that shares its size with another file.
* `zipfile` central directory compared to the folders, plus a full CRC32 re-check of every unpacked file.
* `grep` of all `.py` files for `np.load` / `load_H` / `.npy`.
* `du` for the user caches.

The audit scripts are in the session scratchpad, not in the project.
