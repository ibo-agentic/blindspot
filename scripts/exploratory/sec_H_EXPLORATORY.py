"""EXPLORATORY. Section H: reproducibility facts read from the run folders (sample_config.json) and __huggingface_repos__.json files. Prints markdown to argv[1]."""
import glob, json, os, sys
from collections import Counter, defaultdict
PROJ = r"C:\projects\blindspot"
out = sys.argv[1]
repos = defaultdict(lambda: defaultdict(set))     # repoId -> commit -> files that record it
for p in glob.glob(os.path.join(PROJ, "**", "__huggingface_repos__.json"), recursive=True):
    if os.sep + ".git" + os.sep in p:
        continue
    for r in json.load(open(p, encoding="utf-8")).get("repos", []):
        repos[r["repoId"]][r["commitHash"]].add(os.path.relpath(p, PROJ))
runs = defaultdict(list)
for p in glob.glob(os.path.join(PROJ, "**", "sample_config.json"), recursive=True):
    if os.sep + ".git" + os.sep in p:
        continue
    try:
        c = json.load(open(p, encoding="utf-8"))
    except Exception:
        continue
    if c.get("cmd") != "sample":
        continue
    runs[c.get("model")].append((p, c))
L = []
MODELS = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B"]
L += ["| model | HF checkpoint (repo id) | commit hash recorded | files recording it | sample runs found | of which with a `versions` field |", "|---|---|---|---|---|---|"]
for m in MODELS:
    for h, fs in repos[m].items():
        L.append(f"| {m.split('/')[-1]} | {m} | `{h}` | {len(fs)} | {len(runs[m])} | {sum(1 for _, c in runs[m] if c.get('versions'))} |")
    if not repos[m]:
        L.append(f"| {m.split('/')[-1]} | {m} | not recorded | 0 | {len(runs[m])} | - |")
L += ["", "Other repos recorded (judge, datasets):", "", "| repo | commit hash | files |", "|---|---|---|"]
for r, d in sorted(repos.items()):
    if r in MODELS:
        continue
    for h, fs in d.items():
        L.append(f"| {r} | `{h}` | {len(fs)} |")
L += ["", "Software, seed and sampling settings per model (counted over every sample_config.json of a sampling run in the repo, duplicates of the same run in zips/unzipped copies included):", ""]
L += ["| model | runs | vLLM | transformers | torch | python | numpy | backend | tp | seed | seed_mode | temperature | k | max_tokens_used | exp1 sha256 recorded |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
def cnt(it):
    c = Counter(it)
    return ", ".join(f"{k} (x{v})" for k, v in sorted(c.items(), key=lambda kv: str(kv[0])))
for m in MODELS:
    cs = [c for _, c in runs[m]]
    v = lambda k: [(c.get("versions") or {}).get(k, "not recorded") for c in cs]
    L.append(f"| {m.split('/')[-1]} | {len(cs)} | {cnt(v('vllm'))} | {cnt(v('transformers'))} | {cnt(v('torch'))} | {cnt(v('python'))} | {cnt(v('numpy'))} | {cnt(c.get('backend') for c in cs)} | {cnt(c.get('tp') for c in cs)} | "
             f"{cnt(c.get('seed') for c in cs)} | {cnt(c.get('seed_mode', 'not recorded') for c in cs)} | {cnt(c.get('temperature') for c in cs)} | {cnt(c.get('k') for c in cs)} | {cnt(c.get('max_tokens_used') for c in cs)} | {sum(1 for c in cs if c.get('exp1_sha256'))} of {len(cs)} |")
# GPU: search run folders and notebooks
gpu_cfg = Counter()
for _, c in [x for m in MODELS for x in runs[m]]:
    for k in c:
        if "gpu" in k.lower() or "device" in k.lower():
            gpu_cfg[(k, str(c[k]))] += 1
L += ["", f"GPU field inside the run configs: {dict(gpu_cfg) if gpu_cfg else 'not recorded (no gpu/device key in any sample_config.json)'}.", ""]
# engine seed canary
samp = Counter()
for _, c in [x for m in MODELS for x in runs[m]]:
    s = c.get("sampler")
    if s:
        samp[str(s)[:120]] += 1
L += ["Sampler record (first 120 characters, count):", ""] + [f"- `{k}` x{v}" for k, v in samp.most_common(4)]
# notebooks mentioning GPU
import re
nb_hits = []
for p in glob.glob(os.path.join(PROJ, "**", "*.ipynb"), recursive=True):
    if os.sep + ".git" + os.sep in p:
        continue
    try:
        txt = open(p, encoding="utf-8").read()
    except Exception:
        continue
    for mm in re.finditer(r"(GPU[^\"\\]{0,40}T4[^\"\\]{0,20}|T4 ?x ?2|2 ?x ?T4|accelerator[^\"\\]{0,40})", txt):
        nb_hits.append((os.path.relpath(p, PROJ), mm.group(0)[:70]))
        break
L += ["", "GPU as stated in notebooks / docs (not written by the sampler into the runs):", ""] + [f"- {a}: `{b}`" for a, b in nb_hits]
for p in [os.path.join(PROJ, "runs_combined", "phase2", "prompt_test.md")]:
    for i, ln in enumerate(open(p, encoding="utf-8"), 1):
        if "T4" in ln:
            L.append(f"- runs_combined/phase2/prompt_test.md line {i}: `{ln.strip()[:120]}`")
open(out, "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L)[:6000])
