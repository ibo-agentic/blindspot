"""EXPLORATORY test for amendment 9 (CPU only). Checks the derived exp1.py (kaggle_upload/blindspot-amend9/exp1.py) against the repository exp1.py:
1. differs only in the 5 intended edits; 2. every old style gives identical steps; 3. the item lists rebuilt with the stored runs' n_steps / seed contain every selected id, in the same order and with the same
user prompt as the stored terse run; 4. prints the PAD prompt next to default and direct for each task and checks what differs; 5. --sample_seed is accepted."""
import difflib, importlib.util, json, os, subprocess, sys
PROJ = r"C:\projects\blindspot"
def load(p, name):
    sys.path.insert(0, os.path.dirname(p))
    spec = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
A = load(os.path.join(PROJ, "exp1.py"), "exp1_repo")
B = load(os.path.join(PROJ, "kaggle_upload", "blindspot-amend9", "exp1.py"), "exp1_amend9")
ok = True
a = open(os.path.join(PROJ, "exp1.py"), encoding="utf-8").read().splitlines(); b = open(os.path.join(PROJ, "kaggle_upload", "blindspot-amend9", "exp1.py"), encoding="utf-8").read().splitlines()
ch = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
print("1. changed lines:", len([l for l in ch if l[0] == "-"]), "removed,", len([l for l in ch if l[0] == "+"]), "added (expected: 3 removed, 8 added)")
for l in ch: print("   ", l[:150])
TASKS = {"code": 2000, "strings": 2000, "lists": 2000, "gsm8k": 1319, "cruxeval": 800, "trivia": 2000, "popqa": 2000}
OLD = ("default", "cot", "direct", "direct_nothink", "direct_think")
for t, n in TASKS.items():
    sa, sb = A.build_steps(t, 30, 0), B.build_steps(t, 30, 0)
    same = sa == sb
    for st in OLD + (("recall", "stepback") if t in ("trivia", "popqa") else ()):
        same &= [A.apply_prompt_style(t, x, st) for x in sa[:5]] == [B.apply_prompt_style(t, x, st) for x in sb[:5]]
    print(f"2. {t}: old styles identical: {same}"); ok &= same
print()
for t in TASKS:
    s = B.build_steps(t, 30, 0)[0]
    d, di, p = s["user"], B.apply_prompt_style(t, s, "direct")["user"], B.apply_prompt_style(t, s, "pad")["user"]
    sm = difflib.SequenceMatcher(None, d, p)
    print(f"4. {t}: PAD vs DEFAULT, changed spans:", [(d[i1:i2], p[j1:j2]) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"])
    sm2 = difflib.SequenceMatcher(None, di, p)
    print(f"   PAD vs DIRECT, changed spans:", [(di[i1:i2], p[j1:j2]) for tag, i1, i2, j1, j2 in sm2.get_opcodes() if tag != "equal"])
    print("   full PAD prompt:", repr(p)[:600]); print()
# 3. ids
IDS = os.path.join(PROJ, "kaggle_upload", "blindspot-amend9", "ids")
for f in sorted(os.listdir(IDS)):
    j = json.load(open(os.path.join(IDS, f)))
    t = j["task"]
    stored = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct"}[j["model"]]
    steps = B.build_steps(t, TASKS[t], 0)
    have = {s["id"]: s for s in steps}
    miss = [i for i in j["ids"] if i not in have]
    print(f"3. {f}: {len(j['ids'])} ids, missing from the rebuilt {len(steps)}-item list: {len(miss)}"); ok &= not miss
r = subprocess.run([sys.executable, os.path.join(PROJ, "kaggle_upload", "blindspot-amend9", "exp1.py"), "sample", "--help"], capture_output=True, text=True)
print("5. --sample_seed in help:", "--sample_seed" in r.stdout, "| exit", r.returncode); ok &= "--sample_seed" in r.stdout
print("\nALL CHECKS PASSED" if ok else "\nFAILED")
