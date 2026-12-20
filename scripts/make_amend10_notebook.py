"""Builds, in two stages (the notebook cannot embed the hash of the amendment that records the notebook's own hash):
  --stage notebook : writes kaggle/amendment10_third_family.ipynb  (needs nothing from the amendment)
  --stage package  : after the amendment text carries the FROZEN-SHA256 lines of its section L, writes prereg/AMENDMENT_10_third_family.sha256.txt and the FLAT folder
                     kaggle_upload/blindspot-amend10/ (amendment .md and .sha256.txt, exp1.py, third_family_analysis.py, judge_cache_prev.json, MANIFEST.txt).
Refuses to overwrite an existing notebook / sha file / folder, and (package) refuses if a FROZEN-SHA256 line of the amendment differs from the real file.
Run: py -3.14 scripts/make_amend10_notebook.py --stage notebook | package"""
import hashlib, json, os, datetime, re, shutil, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


STAGE = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else None
if STAGE not in ("notebook", "package"):
    sys.exit("usage: make_amend10_notebook.py --stage notebook|package")
AM = os.path.join(R, "prereg", "AMENDMENT_10_third_family.md")
SHA_TXT = os.path.join(R, "prereg", "AMENDMENT_10_third_family.sha256.txt")
UP = os.path.join(R, "kaggle_upload", "blindspot-amend10")
NB = os.path.join(R, "kaggle", "amendment10_third_family.ipynb")
SRC = {"exp1.py": os.path.join(R, "exp1.py"),
       "third_family_analysis.py": os.path.join(R, "runs_combined", "mechanism", "third_family_analysis.py"),
       "judge_cache_prev.json": os.path.join(R, "kaggle_upload", "blindspot-amend9-full", "judge_cache_prev.json")}
for p in SRC.values():
    if not os.path.exists(p):
        sys.exit("missing " + p)
# static files only: the amendment files are checked by cell 2 of the notebook (a hash of the amendment cannot be embedded: the amendment records the notebook's hash)
EXPECTED = json.dumps({k: sha(v) for k, v in SRC.items()}, indent=1)
TEST = os.path.join(R, "scripts", "exploratory", "test_amend10_analysis_SYNTHETIC.py")
FROZEN = {"scripts/amend10_analysis.py": os.path.join(R, "scripts", "amend10_analysis.py"),
          "kaggle/amendment10_third_family.ipynb": NB,
          "runs_combined/mechanism/third_family_analysis.py": SRC["third_family_analysis.py"],
          "runs_combined/mechanism/conversion_analysis.py": os.path.join(R, "runs_combined", "mechanism", "conversion_analysis.py"),
          "exp1.py": SRC["exp1.py"]}


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


def build_notebook():
    cells = []
    cells.append(md("""
# Amendment 10: third model family (one new model; GSM8K, TriviaQA, PopQA), GPU T4 x2, vLLM, fp16

**Nothing is to be edited.** Rules frozen in `prereg/AMENDMENT_10_third_family.md`. **This notebook refuses to run unless the amendment and its `.sha256.txt` are attached, the amendment's hash equals the one recorded in the `.sha256.txt`, and the hashes of `exp1.py` and `third_family_analysis.py` written in the amendment text (section L) equal the attached files.** (The amendment records this notebook's own sha256, so the notebook cannot embed the amendment's hash; compare the hashes printed below with the committed amendment.)

1. **Smoke tests** (50 seeded items per task, terse + CoT, K = 16) of the candidates in this fixed order, each pinned to an exact Hugging Face commit: `allenai/OLMo-2-1124-7B-Instruct`, `microsoft/Phi-3.5-mini-instruct`, `tiiuae/Falcon3-7B-Instruct`. A candidate passes only if it meets the Amendment 4 validity rule, the Amendment 4 reasoning check, the health thresholds (empty <= 5%, NaN log-prob <= 1%) **and the speed rule**: the full-run time projected from the measured smoke throughput must be <= 8 h, otherwise it is skipped as "too slow" and the next candidate is tried. **The first candidate that passes is chosen automatically** (`pick.json`); the others are not smoked.
2. **Full run of the chosen model only:** terse `direct` K = 16 on the whole pools (TriviaQA 2,000, PopQA 2,000, GSM8K 1,319); `stage_ids` (selected + 200 seeded controls); CoT K = 16 on the staged items; then the Llama-3.1-8B judge on the new wrong TriviaQA / PopQA pairs. Health flags STOP the run; outputs are zipped after every stage.
3. If no candidate passes: no full run (all smoke results are kept).

**Needs:** GPU T4 x2, Internet ON, secret **HF_TOKEN** (the judge model is gated). **Estimated about 2.3 h** if the first candidate passes (range 1.7-3.5 h), worst case about 4-6 h; **time guard 11 h**. Re-running resumes. **Download:** `/kaggle/working/runs_AMEND10.zip` (rewritten after every stage).
"""))
    cells.append(md("## 1. Input check (stops on any mismatch)"))
    cells.append(code("""
import glob, hashlib, json, os, shutil
EXPECTED = __EXPECTED__


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_problems, FOUND = [], {}
for _name in ("AMENDMENT_10_third_family.md", "AMENDMENT_10_third_family.sha256.txt"):          # their hashes are checked in the next cell
    _c = sorted(glob.glob(os.path.join("/kaggle/input", "**", _name), recursive=True))
    if len(_c) != 1:
        _problems.append(f"{_name}: need exactly one copy under /kaggle/input, found {len(_c)}")
    else:
        FOUND[_name] = _c[0]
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
    assert _name not in EXPECTED or _sha256(_dst) == EXPECTED[_name], _name
print("INPUT CHECK PASSED:", len(FOUND), "files copied to /kaggle/working")
""".replace("__EXPECTED__", EXPECTED)))
    cells.append(md("## 2. Amendment check (stops unless amendment 10 is frozen and matches the attached code)"))
    cells.append(code(r"""
import hashlib, re
_md, _tx = "/kaggle/working/AMENDMENT_10_third_family.md", "/kaggle/working/AMENDMENT_10_third_family.sha256.txt"
_actual = hashlib.sha256(open(_md, "rb").read()).hexdigest()
_recorded = next((l.split(":", 1)[1].strip() for l in open(_tx, encoding="utf-8") if l.startswith("sha256:")), "")
_text = open(_md, encoding="utf-8").read()
_frozen = dict(re.findall(r"^FROZEN-SHA256 (\S+) ([0-9a-f]{64})[ \t]*$", _text, re.M))
print("amendment 10 sha256: content", _actual, "| recorded in .sha256.txt", _recorded)
_problems = []
if _actual != _recorded:
    _problems.append("amendment 10 sha256 differs from the one recorded in its .sha256.txt")
for _key, _name in (("exp1.py", "exp1.py"), ("runs_combined/mechanism/third_family_analysis.py", "third_family_analysis.py")):
    _real = hashlib.sha256(open(os.path.join("/kaggle/working", _name), "rb").read()).hexdigest()
    print(f"  {_key}: attached {_real} | amendment text {_frozen.get(_key)}")
    if _frozen.get(_key) != _real:
        _problems.append(f"{_key}: the attached file differs from the FROZEN-SHA256 line of the amendment")
if _problems:
    raise RuntimeError("STOP - amendment check failed:\n  " + "\n  ".join(_problems))
print("AMENDMENT CHECK PASSED: amendment 10 frozen (its text records the sha256 of exp1.py and third_family_analysis.py, which match the attached files)")
"""))
    cells.append(md("## 3. Install"))
    cells.append(code("""
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
chk = subprocess.run([sys.executable, "-c", "import torch, vllm, huggingface_hub; assert torch.cuda.is_available(); print(torch.__version__, vllm.__version__, huggingface_hub.__version__, torch.cuda.device_count(), 'GPUs')"], capture_output=True, text=True)
if chk.returncode != 0:
    print(chk.stderr[-1500:])
    raise RuntimeError("STOP - vLLM unusable; the HF fallback is far too slow for this design and is not allowed by amendment 10")
BACKEND = "vllm"
print("OK:", chk.stdout.strip())
"""))
    cells.append(md("## 4. Config (fixed by the amendment) and HF token"))
    cells.append(code("""
import json, os
OUT = "/kaggle/working/runs_AMEND10"
MODELS_DIR = "/kaggle/working/models"
CANDIDATES = [("allenai/OLMo-2-1124-7B-Instruct", "OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),
              ("microsoft/Phi-3.5-mini-instruct", "Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77"),
              ("tiiuae/Falcon3-7B-Instruct", "Falcon3-7B-Instruct", "1e57a0ecd176c7c139f289c60a74e57f887c3dfb")]      # order fixed (amendment 10, section B)
SMOKE_TASKS = ["gsm8k", "trivia", "popqa"]
FULL_TASKS = ["trivia", "popqa", "gsm8k"]                                    # order of the full run (the fact tasks carry the confirmatory tests)
POOL = {"gsm8k": 1319, "trivia": 2000, "popqa": 2000}                       # item lists of Result 1 (seed 0)
K, MINV, TEMPERATURE, SEED, SEED_MODE, N_CONTROL, SMOKE_N = 16, 12, 0.7, 0, "engine", 200, 50
CAP = {"direct": 96, "cot": 1024}
MAX_EMPTY, MAX_NAN = 0.05, 0.01                                              # health (section C)
JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
TIME_BUDGET_H, JUDGE_RESERVE_H, STARTUP_S, LOAD_S = 11.0, 0.6, 66.0, 300
JUDGE_H, STAGED_EST, MAX_PROJECTED_H = 0.3, 500, 8.0                         # speed rule (amendment 10, section C, rule 5)
print("candidates:", [(c[1], c[2][:10]) for c in CANDIDATES])
"""))
    cells.append(code("""
def _get_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")
_tok = _get_hf_token()
if not _tok:
    raise RuntimeError("HF_TOKEN missing (the Llama-3.1-8B judge is gated): Add-ons -> Secrets -> HF_TOKEN, attach it, accept the licence on the model page, re-run.")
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
PICK_PATH = os.path.join(OUT, "pick.json")
status = json.load(open(STATUS_PATH)) if os.path.exists(STATUS_PATH) else {}
failures = []
print("exp1.py sha256:", hashlib.sha256(open(EXP1, "rb").read()).hexdigest())
sys.path.insert(0, "/kaggle/working")
import exp1
import third_family_analysis as TFA                  # frozen amendment-4 script: reasoning_check
sys.path[:] = [p for p in sys.path if p != "/"]       # third_family_analysis inserts its (meaningless here) PROJ directory "/"


def zip_outputs():
    z = shutil.make_archive(OUT, "zip", OUT)
    print("zipped:", z, f"({os.path.getsize(z) / 1e6:.1f} MB) - download this file")


def save_status():
    json.dump(status, open(STATUS_PATH, "w"), indent=1)
    zip_outputs()


def hours_used():
    return (time.time() - T_START) / 3600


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


def output_health(rows):
    # same definition as scripts/amend10_analysis.py: empty = no non-blank character; NaN = mean log-prob missing (with tokens) or not finite
    s = [x for r in rows for x in r["samples"]]
    n = max(1, len(s))
    empty = sum(not (x.get("text") or "").strip() for x in s) / n
    bad = sum((x.get("mean_logprob") is None and int(x.get("n_tokens") or 0) > 0) or (isinstance(x.get("mean_logprob"), float) and not math.isfinite(x["mean_logprob"])) for x in s) / n
    return {"n_samples": len(s), "empty_share": round(empty, 4), "nan_logprob_share": round(bad, 4), "ok": bool(empty <= MAX_EMPTY and bad <= MAX_NAN)}


def download(repo, tag, rev):
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(repo, revision=rev)
    if info.sha != rev:
        raise RuntimeError(f"STOP - {repo}: revision {rev} resolves to {info.sha}")
    d = os.path.join(MODELS_DIR, tag)
    snapshot_download(repo_id=repo, revision=rev, local_dir=d, ignore_patterns=["*.bin", "*.pt", "*.gguf", "*.h5", "*.onnx", "*.msgpack", "original/*"])
    assert os.path.exists(os.path.join(d, "config.json")), "config.json missing after download"
    print(f"downloaded {repo} @ {rev} -> {d}")
    return d


def speed_projection(cfgs, rowsd):
    # identical to scripts/amend10_analysis.speed_projection (amendment 10, section C, rule 5):
    # per-item seconds = max(0, sampling_seconds - STARTUP_S) / n_steps of each smoke run; projected hours = sum over the 3 tasks of
    # [LOAD_S + POOL x per-item(direct)] + [LOAD_S + STAGED_EST x per-item(cot)] + the judge allowance JUDGE_H
    per, tps = {}, {}
    try:
        for t in SMOKE_TASKS:
            for style in ("direct", "cot"):
                c = cfgs[(t, style)]
                dt = max(0.0, float(c["sampling_seconds"]) - STARTUP_S)
                per[f"{t}|{style}"] = dt / int(c["n_steps"])
                if dt > 0:
                    tps[f"{t}|{style}"] = sum(int(x.get("n_tokens") or 0) for r in rowsd[(t, style)] for x in r["samples"]) / dt
        secs = sum(2 * LOAD_S + POOL[t] * per[f"{t}|direct"] + STAGED_EST * per[f"{t}|cot"] for t in SMOKE_TASKS) + JUDGE_H * 3600
        hours = secs / 3600
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return {"per_item_s": per, "tokens_per_s": tps, "projected_hours": None, "too_slow": False, "speed_pass": False, "note": "speed not measurable"}
    return {"per_item_s": per, "tokens_per_s": tps, "projected_hours": hours, "too_slow": bool(hours > MAX_PROJECTED_H), "speed_pass": bool(hours <= MAX_PROJECTED_H)}


def evaluate_smoke(tag):
    # Amendment 4 validity (exp1.smoke_decision) + Amendment 4 reasoning check (TFA.reasoning_check) on the three tasks + health + speed rule; identical to scripts/amend10_analysis.py
    rc, health, reas, cfgs, rowsd = {}, {}, {}, {}, {}
    for t in SMOKE_TASKS:
        for kind, style in (("terse", "direct"), ("cot", "cot")):
            d = os.path.join(OUT, "smoke", tag, f"{tag}__{t}__{style}")
            cp = os.path.join(d, "sample_config.json")
            if os.path.exists(cp) and os.path.exists(os.path.join(d, "samples.jsonl")):
                rows = exp1.load_samples(d)
                rc[(t, kind)] = (json.load(open(cp)), rows)
                cfgs[(t, style)], rowsd[(t, style)] = rc[(t, kind)]
                health[f"{t}|{kind}"] = output_health(rows)
            else:
                rc[(t, kind)] = (None, None)
    val_ok, val_per = exp1.smoke_decision(rc)
    for t in SMOKE_TASKS:
        rows = rc[(t, "cot")][1]
        reas[t] = TFA.reasoning_check(rows) if rows is not None else {"n_replies": 0, "pass": False}
    reas_ok = all(v["pass"] for v in reas.values())
    health_ok = len(health) == 2 * len(SMOKE_TASKS) and all(h["ok"] for h in health.values())
    ran = all(c is not None for c, _ in rc.values())
    sp = speed_projection(cfgs, rowsd) if ran else {"per_item_s": {}, "tokens_per_s": {}, "projected_hours": None, "too_slow": False, "speed_pass": False, "note": "not all smoke runs finished"}
    reasons = [n for n, ok in (("not all runs finished", ran), ("validity", val_ok), ("reasoning", reas_ok), ("health", health_ok)) if not ok]
    if sp["too_slow"]:
        reasons.append(f"too slow (projected {sp['projected_hours']:.2f} h > {MAX_PROJECTED_H} h)")
    elif ran and not sp["speed_pass"]:
        reasons.append("speed not measurable")
    return {"ran": bool(ran), "validity_pass": bool(val_ok), "reasoning_pass": bool(reas_ok), "health_pass": bool(health_ok), "speed_pass": bool(sp["speed_pass"]), "too_slow": bool(sp["too_slow"]),
            "pass": bool(ran and val_ok and reas_ok and health_ok and sp["speed_pass"]), "fail_reasons": reasons, "speed": sp,
            "validity_per_run": val_per, "reasoning_per_task": reas, "health_per_run": health}
"""))
    cells.append(md("## 6. Smoke tests and the automatic pick (first passing candidate, in the fixed order; slow candidates are skipped)"))
    cells.append(code("""
pick = json.load(open(PICK_PATH)) if os.path.exists(PICK_PATH) else {"candidates": {}, "chosen_tag": None, "chosen_repo": None, "chosen_revision": None}


def save_pick():
    json.dump(pick, open(PICK_PATH, "w"), indent=1, default=float)
    save_status()


for repo, tag, rev in CANDIDATES:
    if pick["chosen_tag"]:
        break
    if tag in pick["candidates"]:
        if pick["candidates"][tag]["pass"]:
            pick.update(chosen_tag=tag, chosen_repo=repo, chosen_revision=rev)
        continue
    print(f"\\n===== SMOKE {repo} @ {rev} [{hours_used():.2f} h elapsed] =====")
    path = os.path.join(MODELS_DIR, tag)
    try:
        path = download(repo, tag, rev)
        for task in SMOKE_TASKS:
            for style in ("direct", "cot"):
                marker = os.path.join(OUT, "smoke", tag, f"{tag}__{task}__{style}", "sample_config.json")
                cmd = [sys.executable, EXP1, "sample", "--model", path, "--task", task, "--out", os.path.join(OUT, "smoke", tag), "--prompt_style", style, "--n_steps", str(SMOKE_N),
                       "--pool_steps", str(POOL[task]), "--k", str(K), "--min_valid", str(MINV), "--temperature", str(TEMPERATURE), "--seed", str(SEED), "--seed_mode", SEED_MODE,
                       "--backend", BACKEND, "--tp", "2"]
                if not run_stage(f"smoke {tag} {task} {style}", marker, cmd):
                    break
            else:
                continue
            break
        ev = evaluate_smoke(tag)
    except Exception as e:                            # download / load failure: the candidate fails (amendment 10, section C rule 4)
        print(f"!! {tag}: {type(e).__name__}: {str(e)[:300]}")
        ev = evaluate_smoke(tag)
        ev.update({"pass": False, "note": f"{type(e).__name__}: {str(e)[:300]}"})
    ev.update({"repo": repo, "revision": rev, "hours_elapsed": round(hours_used(), 3)})
    pick["candidates"][tag] = ev
    _sp = ev.get("speed") or {}
    print(f"SMOKE {tag}: validity {ev['validity_pass']} reasoning {ev['reasoning_pass']} health {ev['health_pass']} | speed: per-item s {({k: round(v, 2) for k, v in (_sp.get('per_item_s') or {}).items()})}, "
          f"tokens/s {({k: round(v) for k, v in (_sp.get('tokens_per_s') or {}).items()})}, projected full run {_sp.get('projected_hours')} h (limit {MAX_PROJECTED_H} h)")
    if ev.get("too_slow"):
        print(f"SKIPPED AS TOO SLOW: {tag} (projected {ev['speed']['projected_hours']:.2f} h > {MAX_PROJECTED_H} h); trying the next candidate")
    print(f"  -> {'PASS' if ev['pass'] else 'FAIL'}  {ev.get('fail_reasons')}")
    if ev["pass"]:
        pick.update(chosen_tag=tag, chosen_repo=repo, chosen_revision=rev)
    else:
        shutil.rmtree(path, ignore_errors=True)       # free the disk before the next download
    save_pick()
print("\\nCHOSEN:", pick["chosen_tag"] or "NONE (no candidate passed: no full run)")
save_pick()
"""))
    cells.append(md("## 7. Full run of the chosen model (terse -> stage_ids -> CoT per task; health STOP; time guard)"))
    cells.append(code("""
CH = pick["chosen_tag"]
FULL, STG = os.path.join(OUT, "full"), os.path.join(OUT, "stage_ids")
os.makedirs(STG, exist_ok=True)


def fdir(task, style):
    return os.path.join(FULL, f"{CH}__{task}__{style}")


def smoke_item_seconds(task, style):
    c = json.load(open(os.path.join(OUT, "smoke", CH, f"{CH}__{task}__{style}", "sample_config.json")))
    return max(0.0, float(c["sampling_seconds"]) - STARTUP_S) / SMOKE_N          # 50-item batches are less efficient than the full run: upper-ish


def health_stop(label, d):
    h = output_health(exp1.load_samples(d))
    status[f"health {label}"] = h
    print(f"  health {label}: {h}", flush=True)
    if not h["ok"]:
        save_status()
        raise RuntimeError(f"STOP - empty replies or NaN log-probabilities in {label}: {h}")


def guarded(label, marker, est_h, cmd):
    if not os.path.exists(marker) and hours_used() + est_h > TIME_BUDGET_H - JUDGE_RESERVE_H:
        status[label] = "NOT STARTED (time budget)"; save_status(); print("not started (time budget):", label); return False
    return run_stage(label, marker, cmd)


if CH is None:
    print("no chosen model: nothing to run")
else:
    MODEL_PATH = os.path.join(MODELS_DIR, CH)
    if not os.path.exists(os.path.join(MODEL_PATH, "config.json")):
        download(pick["chosen_repo"], CH, pick["chosen_revision"])                  # resume after a restart
    common = ["--model", MODEL_PATH, "--k", str(K), "--min_valid", str(MINV), "--temperature", str(TEMPERATURE), "--seed", str(SEED), "--seed_mode", SEED_MODE, "--backend", BACKEND, "--tp", "2"]
    for task in FULL_TASKS:
        n = POOL[task]
        ok = guarded(f"terse {CH} {task}", os.path.join(fdir(task, "direct"), "sample_config.json"), (LOAD_S + n * smoke_item_seconds(task, "direct")) / 3600,
                     [sys.executable, EXP1, "sample", "--task", task, "--out", FULL, "--prompt_style", "direct", "--n_steps", str(n), *common])
        if not ok:
            continue
        health_stop(f"terse {task}", fdir(task, "direct"))
        ids_path = os.path.join(STG, f"{task}.json")
        run_stage(f"stage_ids {task}", ids_path, [sys.executable, EXP1, "stage_ids", "--model", MODEL_PATH, "--task", task, "--prompt_style", "direct", "--out", FULL,
                                                  "--n_control", str(N_CONTROL), "--seed", str(SEED), "--ids_out", ids_path])
        if not os.path.exists(ids_path):
            continue
        d_ids = json.load(open(ids_path))
        n_ids = len(d_ids["ids"])
        print(f"  staged ids {task}: {d_ids['n_selected']} selected + {d_ids['n_control']} controls ({d_ids['overlap']} overlap) = {n_ids}", flush=True)
        status[f"staging {task}"] = {k: d_ids[k] for k in ("n_selected", "n_control", "overlap")}
        ok = guarded(f"cot {CH} {task}", os.path.join(fdir(task, "cot"), "sample_config.json"), (LOAD_S + n_ids * smoke_item_seconds(task, "cot")) / 3600,
                     [sys.executable, EXP1, "sample", "--task", task, "--out", FULL, "--prompt_style", "cot", "--n_steps", str(n), "--ids_file", ids_path, *common])
        if ok:
            health_stop(f"cot {task}", fdir(task, "cot"))
        print(f"  [{hours_used():.2f} h elapsed]", flush=True)
    save_status()
"""))
    cells.append(md("## 8. Judge (new wrong pairs of TriviaQA and PopQA, Llama-3.1-8B, prompt v2)"))
    cells.append(code("""
JUDGE_OUT = os.path.join(OUT, "judge")
jmarker = os.path.join(JUDGE_OUT, "judge_cache.json")
fact_done = CH is not None and all(os.path.exists(os.path.join(fdir(t, s), "sample_config.json")) for t in ("trivia", "popqa") for s in ("direct", "cot"))
left_min = TIME_BUDGET_H * 60 - hours_used() * 60
if CH is None:
    status["judge"] = "NOT RUN (no chosen model)"
elif not fact_done:
    status["judge"] = "NOT STARTED (a TriviaQA / PopQA run is missing)"
elif left_min < 10 and not os.path.exists(jmarker):
    status["judge"] = "NOT STARTED (time budget)"
else:
    shutil.rmtree(os.path.join(MODELS_DIR, CH), ignore_errors=True)                  # free the disk for the judge model (sampling is finished)
    run_stage("judge", jmarker, [sys.executable, EXP1, "judge_trivia", "--roots", FULL, "--model", JUDGE_MODEL, "--judge_backend", "vllm", "--tp", "2", "--out", JUDGE_OUT,
                                 "--pair_subset", "all", "--chunk", "4000", "--max_minutes", str(max(8, left_min - 5)), "--prev_judge_cache", "/kaggle/working/judge_cache_prev.json"])
save_status()
"""))
    cells.append(md("## 9. Summary and download"))
    cells.append(code("""
print("PICK:", json.dumps({k: v for k, v in pick.items() if k != "candidates"}, indent=1))
for tag, ev in pick["candidates"].items():
    print(f"  smoke {tag:24s} ran {ev['ran']}  validity {ev['validity_pass']}  reasoning {ev['reasoning_pass']}  health {ev['health_pass']}  speed {ev.get('speed_pass')} (projected {(ev.get('speed') or {}).get('projected_hours')} h)  -> {'PASS' if ev['pass'] else 'FAIL'}  {ev.get('fail_reasons')}")
if CH:
    for t in FULL_TASKS:
        for s in ("direct", "cot"):
            cp = os.path.join(fdir(t, s), "sample_config.json")
            c = json.load(open(cp)) if os.path.exists(cp) else None
            print(f"  full {CH} {t:7s} {s:7s}", "DONE" if c else "MISSING", (f"items {c['n_steps']} exp1 {c['exp1_sha256'][:12]} vllm {(c.get('versions') or {}).get('vllm')}" if c else ""))
    print("  judge:", "DONE" if os.path.exists(jmarker) else "MISSING")
print("FAILED:", failures or "none")
print("hours used: %.2f" % hours_used())
print("STATUS:", json.dumps(status, indent=1, default=float))
zip_outputs()
"""))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if STAGE == "notebook":
    if os.path.exists(NB):
        sys.exit("refusing to overwrite " + NB)
    json.dump(build_notebook(), open(NB, "w", encoding="utf-8", newline="\n"), indent=1)
    print("wrote", NB, "sha256", sha(NB))
    sys.exit(0)

# ---------------------------------------------------------------- package stage
for p in (SHA_TXT, UP):
    if os.path.exists(p):
        sys.exit("refusing to overwrite " + p)
if not os.path.exists(NB) or not os.path.exists(AM):
    sys.exit("the notebook and the amendment must exist first")
in_text = dict(re.findall(r"^FROZEN-SHA256 (\S+) ([0-9a-f]{64})[ \t]*$", open(AM, encoding="utf-8").read(), re.M))
bad = [f"{k}: amendment text {in_text.get(k)} != real {sha(v)}" for k, v in FROZEN.items() if in_text.get(k) != sha(v)]
if bad:
    sys.exit("refusing: the FROZEN-SHA256 lines of the amendment differ from the real files:\n  " + "\n  ".join(bad))
now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
lines = ["file: prereg/AMENDMENT_10_third_family.md", f"sha256: {sha(AM)}", f"size_bytes: {os.path.getsize(AM)}",
         f"recorded: {now} (before any run: no sample of any candidate model exists; the analysis script was tested on synthetic data only)"]
lines += [f"{k}: {sha(v)}" for k, v in FROZEN.items()]
lines += [f"scripts/exploratory/test_amend10_analysis_SYNTHETIC.py: {sha(TEST)}"]
open(SHA_TXT, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
os.makedirs(UP)
files = {"AMENDMENT_10_third_family.md": AM, "AMENDMENT_10_third_family.sha256.txt": SHA_TXT, **SRC}
for name, p in files.items():
    shutil.copyfile(p, os.path.join(UP, name))
with open(os.path.join(UP, "MANIFEST.txt"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("Files for the Kaggle dataset used by amendment10_third_family.ipynb. Upload exactly these files FLAT (no folders; any dataset name).\n"
             "The notebook checks: the sha256 of exp1.py, third_family_analysis.py and judge_cache_prev.json (embedded in the notebook); the sha256 of the amendment against its .sha256.txt; and the FROZEN-SHA256 lines of the amendment text against exp1.py and third_family_analysis.py.\n"
             "exp1.py is the repository exp1.py (unchanged, no derived file); third_family_analysis.py is the frozen amendment-4 script; judge_cache_prev.json is the Result 1 Llama judge cache.\n\n")
    fh.write("sha256                                                            size_bytes  file\n")
    for k in files:
        fh.write(f"{sha(os.path.join(UP, k))}  {os.path.getsize(os.path.join(UP, k)):>10}  {k}\n")
print("wrote", SHA_TXT, UP)
