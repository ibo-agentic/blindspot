"""Builds kaggle/amendment9_compute_control.ipynb, prereg/AMENDMENT_9_compute_control.sha256.txt and kaggle_upload/blindspot-amend9/MANIFEST.txt.
Refuses to overwrite an existing notebook / sha file / manifest. Run: py -3.14 scripts/make_amend9_notebook.py"""
import hashlib, json, os, datetime, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
AM = os.path.join(R, "prereg", "AMENDMENT_9_compute_control.md")
SHA_TXT = os.path.join(R, "prereg", "AMENDMENT_9_compute_control.sha256.txt")
UP = os.path.join(R, "kaggle_upload", "blindspot-amend9")
MAN = os.path.join(UP, "MANIFEST.txt")
NB = os.path.join(R, "kaggle", "amendment9_compute_control.ipynb")
for p in (SHA_TXT, MAN, NB):
    if os.path.exists(p): sys.exit("refusing to overwrite " + p)
now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
am_sha = sha(AM)
open(SHA_TXT, "w", encoding="utf-8").write(
    f"file: prereg/AMENDMENT_9_compute_control.md\nsha256: {am_sha}\nsize_bytes: {os.path.getsize(AM)}\n"
    f"recorded: {now} (before any number of this analysis exists: no PAD sample, no --sample_seed sample and no new terse sample exists; the analysis script was tested on synthetic data only)\n"
    f"scripts/amend9_analysis.py: {sha(os.path.join(R,'scripts','amend9_analysis.py'))}\n"
    f"scripts/exploratory/test_amend9_analysis_SYNTHETIC.py: {sha(os.path.join(R,'scripts','exploratory','test_amend9_analysis_SYNTHETIC.py'))}\n"
    f"derived exp1.py (kaggle_upload/blindspot-amend9/exp1.py): {sha(os.path.join(UP,'exp1.py'))}\n"
    f"repository exp1.py (unchanged): {sha(os.path.join(R,'exp1.py'))}\n")
files = {}
files["AMENDMENT_9_compute_control.md"] = AM
files["AMENDMENT_9_compute_control.sha256.txt"] = SHA_TXT
files["exp1.py"] = os.path.join(UP, "exp1.py")
files["judge_cache_prev.json"] = os.path.join(R, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")
for f in sorted(os.listdir(os.path.join(UP, "ids"))):
    files[f] = os.path.join(UP, "ids", f)
exp = {k: sha(v) for k, v in files.items()}
with open(MAN, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("Files for the Kaggle dataset used by amendment9_compute_control.ipynb. Upload exactly these files FLAT (no folders; any dataset name).\n"
             "The notebook checks every sha256 below before it runs. Source paths are in the repo; ids/*.json come from kaggle_upload/blindspot-amend9/ids/, judge_cache_prev.json is the Result 1 Llama judge cache.\n\n")
    fh.write("sha256                                                            size_bytes  file\n")
    for k, v in exp.items():
        fh.write(f"{v}  {os.path.getsize(files[k]):>10}  {k}\n")
EXPECTED = json.dumps(exp, indent=1)
def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}
cells = []
cells.append(md("""
# Amendment 9: compute control (PAD and MORE-TERSE), Qwen2.5-7B-Instruct then Llama-3.1-8B-Instruct (GPU T4 x2, vLLM)

**Nothing is to be edited.** Rules frozen in `prereg/AMENDMENT_9_compute_control.md`. **This notebook refuses to run unless that amendment is attached and its hash equals the hash embedded here.**

For the Result 1 selected items only (id files in the dataset): per task (code, GSM8K, TriviaQA, PopQA)
* **PAD:** `--prompt_style pad`, K = 8, max 1,024 tokens, T = 0.7, top-p 0.95, `--sample_seed 9` (fresh draws);
* **MORE-TERSE:** the selection prompt (`direct`; Qwen2.5 PopQA: `default`), K = 32, `--sample_seed 9`;
* then the Llama-3.1-8B judge (prompt v2) on the new wrong (item, answer) pairs only (`--prev_judge_cache`).

**Needs:** GPU T4 x2, Internet ON, secret **HF_TOKEN** (Llama is gated). **Estimated about 2.5 h** (time guard 2.9 h; Llama stages are skipped, never started late). Re-running resumes. **Download:** `/kaggle/working/runs_AMEND9.zip`.
"""))
cells.append(md("## 1. Input check (stops on any mismatch)"))
cells.append(code("""
import glob, hashlib, json, os, shutil
EXPECTED = %s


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
    print(f"{_name}: expected {_want}")
    for p, s in _shas.items():
        print(f"   found {p}  {s}  {'OK' if s == _want else 'DOES NOT MATCH'}")
    _good = [p for p in _cands if _shas[p] == _want]
    if _good:
        FOUND[_name] = _good[0]
    else:
        _problems.append(f"{_name}: " + ("not found under /kaggle/input" if not _cands else "found, but no copy has the expected sha256"))
if _problems:
    raise RuntimeError("STOP - input check failed:\\n  " + "\\n  ".join(_problems))
for _name, p in FOUND.items():
    _dst = os.path.join("/kaggle/working", _name)
    shutil.copyfile(p, _dst)
    assert _sha256(_dst) == EXPECTED[_name], _name
print("INPUT CHECK PASSED:", len(FOUND), "files copied to /kaggle/working")
""" % EXPECTED))
cells.append(md("## 2. Amendment check (stops unless amendment 9 is frozen)"))
cells.append(code(f"""
import hashlib, glob, os
AMENDMENT9_SHA256_EMBEDDED = "{am_sha}"
_md = sorted(glob.glob("/kaggle/input/**/AMENDMENT_9_compute_control.md", recursive=True))
_tx = sorted(glob.glob("/kaggle/input/**/AMENDMENT_9_compute_control.sha256.txt", recursive=True))
_problems = []
if len(_md) != 1 or len(_tx) != 1:
    _problems.append(f"need exactly one amendment .md and one .sha256.txt, found {{len(_md)}} and {{len(_tx)}}")
else:
    _actual = hashlib.sha256(open(_md[0], "rb").read()).hexdigest()
    _recorded = next((l.split(":", 1)[1].strip() for l in open(_tx[0], encoding="utf-8") if l.startswith("sha256:")), "")
    print("amendment 9 sha256: content", _actual, "| recorded", _recorded, "| embedded", AMENDMENT9_SHA256_EMBEDDED)
    if not (_actual == _recorded == AMENDMENT9_SHA256_EMBEDDED):
        _problems.append("amendment 9 sha256 mismatch (content / recorded / embedded differ)")
if _problems:
    raise RuntimeError("STOP - amendment check failed:\\n  " + "\\n  ".join(_problems))
print("AMENDMENT CHECK PASSED: amendment 9 frozen")
"""))
cells.append(md("## 3. Install"))
cells.append(code("""
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
chk = subprocess.run([sys.executable, "-c", "import torch, vllm; assert torch.cuda.is_available(); print(torch.__version__, vllm.__version__, torch.cuda.device_count(), 'GPUs')"], capture_output=True, text=True)
if chk.returncode != 0:
    print(chk.stderr[-1500:])
    raise RuntimeError("STOP - vLLM unusable; the HF fallback is far too slow for this design and is not allowed by amendment 9")
BACKEND = "vllm"
print("OK:", chk.stdout.strip())
"""))
cells.append(md("## 4. Config (fixed) and HF token"))
cells.append(code("""
import json, os
OUT = "/kaggle/working/runs_AMEND9"
MODELS = [("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"), ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct")]   # order fixed: Qwen2.5 first
TASKS = ["code", "gsm8k", "trivia", "popqa"]
N_STEPS = {"code": 2000, "gsm8k": 1319, "trivia": 2000, "popqa": 2000}      # item lists of the stored runs
SEED, SAMPLE_SEED, TEMPERATURE, SEED_MODE = 0, 9, 0.7, "engine"
K_PAD, MINV_PAD, K_MT, MINV_MT = 8, 6, 32, 24
JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
TIME_BUDGET_H, JUDGE_RESERVE_H, LOAD_S = 2.9, 0.3, 300
# PAD output estimate (tokens per sample; section I of the amendment) and throughput (tokens/s of the stored CoT runs)
PAD_TOK = {"code": 367, "gsm8k": 399, "trivia": 282, "popqa": 239}
TPS = {"Qwen2.5-7B-Instruct": 1100, "Llama-3.1-8B-Instruct": 820}


def sel_style(tag, task):
    return "default" if (tag.startswith("Qwen") and task == "popqa") else "direct"      # amendment 9, section A
""" ))
cells.append(code("""
def _get_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")
_tok = _get_hf_token()
if not _tok:
    raise RuntimeError("HF_TOKEN missing (Llama-3.1-8B and the judge are gated): Add-ons -> Secrets -> HF_TOKEN, attach it, accept the licence on the model page, re-run.")
os.environ["HF_TOKEN"] = _tok
del _tok
print("HF_TOKEN found")
"""))
cells.append(md("## 5. Helpers"))
cells.append(code("""
import sys, time, shutil, hashlib, subprocess, math
import numpy as np
EXP1 = "/kaggle/working/exp1.py"
DETERMINISTIC_EXIT = 3
T_START = time.time()
os.makedirs(OUT, exist_ok=True)
STATUS_PATH = os.path.join(OUT, "status.json")
status = json.load(open(STATUS_PATH)) if os.path.exists(STATUS_PATH) else {}
failures = []
print("exp1.py sha256:", hashlib.sha256(open(EXP1, "rb").read()).hexdigest())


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
        status[label] = "ok"; save_status(); print("skip (done):", label); return True
    for attempt in range(retries + 1):
        wait_gpu_free()
        print(f"\\n$ {label}\\n  {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print("  " + line.rstrip(), flush=True)
        p.wait()
        if p.returncode == 0 and os.path.exists(marker):
            status[label] = "ok"; save_status(); return True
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


def load_rows(d):
    return [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]


def output_health(rows):
    s = [x for r in rows for x in r["samples"]]
    n = max(1, len(s))
    empty = sum(not (x.get("text") or "").strip() for x in s) / n
    bad = sum(isinstance(x.get("mean_logprob"), float) and not math.isfinite(x["mean_logprob"]) for x in s) / n
    return {"n_samples": len(s), "empty_share": round(empty, 4), "nan_logprob_share": round(bad, 4), "ok": empty <= 0.5 and bad <= 0.01}


def rd(arm, tag, task, style):
    return os.path.join(OUT, arm, f"{tag}__{task}" + ("" if style == "default" else f"__{style}"))


def ids_path(tag, task):
    return f"/kaggle/working/{tag}__{task}.json"


def n_ids(tag, task):
    return len(json.load(open(ids_path(tag, task)))["ids"])


def est_pad_h(tag, task):
    return (LOAD_S + n_ids(tag, task) * K_PAD * PAD_TOK[task] / TPS[tag]) / 3600


def est_mt_h(tag, task):
    return (LOAD_S + 90) / 3600


def stage(model, tag, task, arm):
    style = "pad" if arm == "pad" else sel_style(tag, task)
    k, minv = (K_PAD, MINV_PAD) if arm == "pad" else (K_MT, MINV_MT)
    est = est_pad_h(tag, task) if arm == "pad" else est_mt_h(tag, task)
    lab = f"{arm} {tag} {task}"
    marker = os.path.join(rd(arm, tag, task, style), "sample_config.json")
    if not os.path.exists(marker) and hours_used() + est > TIME_BUDGET_H - JUDGE_RESERVE_H:
        status[lab] = "NOT STARTED (time budget)"; save_status(); print("not started (time budget):", lab); return False
    cmd = [sys.executable, EXP1, "sample", "--model", model, "--task", task, "--out", os.path.join(OUT, arm), "--prompt_style", style, "--n_steps", str(N_STEPS[task]),
           "--k", str(k), "--min_valid", str(minv), "--temperature", str(TEMPERATURE), "--seed", str(SEED), "--sample_seed", str(SAMPLE_SEED), "--seed_mode", SEED_MODE,
           "--backend", BACKEND, "--tp", "2", "--ids_file", ids_path(tag, task)]
    run_stage(lab, marker, cmd)
    d = rd(arm, tag, task, style)
    if os.path.exists(os.path.join(d, "samples.jsonl")):
        rows = load_rows(d)
        h = output_health(rows)
        cfg = json.load(open(os.path.join(d, "sample_config.json"))) if os.path.exists(marker) else {}
        toks = [int(x.get("n_tokens") or 0) for r in rows for x in r["samples"]]
        cap = sum(x.get("finish") == "length" for r in rows for x in r["samples"]) / max(1, len(toks))
        print(f"  health {lab}: {h}; items {len(rows)} (ids {n_ids(tag, task)}); median tokens {np.median(toks) if toks else None}; share at cap {cap:.3f}; "
              f"temperature {cfg.get('temperature')} k {cfg.get('k')} max_tokens {cfg.get('max_tokens_used')} sample_seed {cfg.get('sample_seed')}", flush=True)
        status[f"health {lab}"] = h
        if not h["ok"]:
            save_status(); zip_outputs()
            raise RuntimeError(f"STOP - empty replies or NaN log-probabilities in {lab}: {h}")
        if len(rows) != n_ids(tag, task):
            raise RuntimeError(f"STOP - {lab}: {len(rows)} items sampled but the id file has {n_ids(tag, task)}")
    print(f"  [{hours_used():.2f} h elapsed]", flush=True)
    return os.path.exists(marker)
"""))
cells.append(md("## 6. Runs (Qwen2.5 first, then Llama; resumable and time-guarded)"))
cells.append(code("""
for model, tag in MODELS:
    for task in TASKS:
        stage(model, tag, task, "pad")
    for task in TASKS:
        stage(model, tag, task, "more_terse")
save_status()
"""))
cells.append(md("## 7. Judge (new wrong pairs of the fact tasks only)"))
cells.append(code("""
JUDGE_OUT = os.path.join(OUT, "judge")
marker = os.path.join(JUDGE_OUT, "judge_cache.json")
fact_runs = [rd(arm, tag, t, "pad" if arm == "pad" else sel_style(tag, t)) for _, tag in MODELS[:1] for arm in ("pad", "more_terse") for t in ("trivia", "popqa")]
left_min = TIME_BUDGET_H * 60 - hours_used() * 60
if not all(os.path.exists(os.path.join(d, "sample_config.json")) for d in fact_runs):
    status["judge"] = "NOT STARTED (a Qwen2.5 fact run is missing)"
elif left_min < 10 and not os.path.exists(marker):
    status["judge"] = "NOT STARTED (time budget)"
else:
    run_stage("judge", marker, [sys.executable, EXP1, "judge_trivia", "--roots", OUT, "--model", JUDGE_MODEL, "--judge_backend", "vllm", "--tp", "2", "--out", JUDGE_OUT,
                                "--pair_subset", "all", "--chunk", "4000", "--max_minutes", str(max(8, left_min - 5)), "--prev_judge_cache", "/kaggle/working/judge_cache_prev.json"])
save_status()
"""))
cells.append(md("## 8. Summary and download"))
cells.append(code("""
print("RUN SUMMARY:")
for model, tag in MODELS:
    for arm in ("pad", "more_terse"):
        for t in TASKS:
            style = "pad" if arm == "pad" else sel_style(tag, t)
            cp = os.path.join(rd(arm, tag, t, style), "sample_config.json")
            c = json.load(open(cp)) if os.path.exists(cp) else None
            print(f"  {arm:10s} {tag:22s} {t:7s} {style:8s}", "DONE" if c else "MISSING", (f"items {c['n_steps']} exp1 {c['exp1_sha256'][:12]}" if c else ""))
print("  judge:", "DONE" if os.path.exists(marker) else "MISSING")
print("FAILED:", failures or "none")
print("hours used: %.2f" % hours_used())
print("STATUS:", json.dumps(status, indent=1))
zip_outputs()
"""))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(NB, "w", encoding="utf-8", newline="\n"), indent=1)
print("amendment sha256", am_sha)
