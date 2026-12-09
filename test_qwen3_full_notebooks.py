"""Tests of exp1_QWEN3_A.ipynb / exp1_QWEN3_B.ipynb and the kaggle_upload/blindspot-qwen3 dataset (amendment 8). SYNTHETIC only: the run cells are executed against a FAKE exp1.py that only records the
commands it receives and writes dummy files; nothing is sampled, no GPU. Run: py -3.14 test_qwen3_full_notebooks.py"""
import ast, hashlib, json, os, re, shutil, subprocess, sys, tempfile
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "kaggle_upload", "blindspot-qwen3")
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)) if (detail and not cond) else ""))
    if not cond:
        fails.append(name)


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
AMD_SHA = sha(os.path.join(ROOT, "runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_8.md"))
rec = next(l.split(":", 1)[1].strip() for l in open(os.path.join(ROOT, "runs_combined", "mechanism", "DECISION_RULES_AMENDMENT_8.sha256.txt")) if l.startswith("sha256:"))
check("amendment 8 hash file equals the amendment", rec == AMD_SHA)
man = open(os.path.join(DS, "MANIFEST.txt"), encoding="utf-8").read()
for f in sorted(os.listdir(DS)):
    if f != "MANIFEST.txt":
        check(f"MANIFEST lists the sha256 of {f}", sha(os.path.join(DS, f)) in man)
check("dataset exp1.py is the one of the pilot (c88ace49...)", sha(os.path.join(DS, "exp1.py")).startswith("c88ace49075a"))
check("dataset copy of the amendment equals the amendment", sha(os.path.join(DS, "DECISION_RULES_AMENDMENT_8.md")) == AMD_SHA)

FAKE = r'''
import sys, os, json, time
a = sys.argv[1:]
cmd = a[0]
g = lambda k, d=None: a[a.index(k) + 1] if k in a else d
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
if cmd == "sample":
    d = os.path.join(g("--out"), f"{g('--model').split('/')[-1]}__{g('--task')}__{g('--prompt_style')}")
    os.makedirs(d, exist_ok=True)
    ids = json.load(open(g("--ids_file")))["ids"] if "--ids_file" in a else [f"i{i}" for i in range(int(g("--n_steps")))]
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "samples": [{"text": "ANSWER: x", "n_tokens": 5, "finish": "stop", "mean_logprob": -0.1} for _ in range(2)]}) + "\n")
    json.dump({"n_steps": len(ids), "exp1_sha256": "c" * 64, "versions": {"vllm": "0.0"}}, open(os.path.join(d, "sample_config.json"), "w"))
elif cmd == "stage_ids":
    d = os.path.join(g("--out"), f"{g('--model').split('/')[-1]}__{g('--task')}__{g('--prompt_style')}")
    assert os.path.exists(os.path.join(d, "sample_config.json")), "terse run not found: " + d
    json.dump({"ids": ["i1", "i2", "i3"]}, open(g("--ids_out"), "w"))
elif cmd == "judge_trivia":
    os.makedirs(g("--out"), exist_ok=True)
    json.dump({"verdicts": {}}, open(os.path.join(g("--out"), "judge_cache.json"), "w"))
else:
    sys.exit(9)
'''


def cells_of(nb):
    j = json.load(open(os.path.join(ROOT, nb), encoding="utf-8"))
    return ["".join(c["source"]) for c in j["cells"] if c["cell_type"] == "code"]


def run_notebook(nb, session):
    cells = cells_of(nb)
    tmp = tempfile.mkdtemp()
    kw = os.path.join(tmp, "kaggle_working")
    os.makedirs(kw)
    fake = os.path.join(tmp, "fake_exp1.py")
    open(fake, "w").write(FAKE)
    log = os.path.join(tmp, "log.jsonl")
    os.environ["FAKE_LOG"] = log
    for t in ("code", "gsm8k", "trivia"):
        open(os.path.join(kw, f"stored_terse_{t}_samples.jsonl"), "w").write("{}\n")
        open(os.path.join(kw, f"stored_terse_{t}_sample_config.json"), "w").write("{}")
    open(os.path.join(kw, "judge_cache_prev.json"), "w").write("{}")
    fix = lambda s: s.replace("/kaggle/working", kw.replace("\\", "/")).replace('EXP1 = "%s/exp1.py"' % kw.replace("\\", "/"), "EXP1 = %r" % fake.replace("\\", "/"))
    pick = lambda key: [c for c in cells if key in c][0]
    ns = {"BACKEND": "vllm", "DECISION_RULES_SHA256": "x"}
    for key in ("MODE = ", "def wait_gpu_free", "def tokens_before_answer", "def put_stored"):
        exec(fix(pick(key)), ns)
        ns["wait_gpu_free"] = lambda *a, **k: None          # no GPU polling in the dry run
    exec(fix(cells[-1]), ns)
    cmds = [json.loads(l) for l in open(log)]
    return ns, cmds, kw


for nb, sess in (("exp1_QWEN3_A.ipynb", "A"), ("exp1_QWEN3_B.ipynb", "B")):
    cells = cells_of(nb)
    for i, c in enumerate(cells):
        try:
            ast.parse(c)
            ok = True
        except SyntaxError as e:
            ok = str(e)
        check(f"{nb} code cell {i} parses", ok is True, ok)
    allsrc = "\n".join(cells)
    exp = json.loads(allsrc.split("EXPECTED = ", 1)[1].split("\nRULE_HASHES", 1)[0])
    check(f"{nb}: EXPECTED hashes == dataset files (all files except the pilot id files)", all(sha(os.path.join(DS, n)) == h for n, h in exp.items())
          and set(exp) == set(os.listdir(DS)) - {"MANIFEST.txt", "popqa_pilot_ids.json", "cruxeval_pilot_ids.json", "trivia_pilot_ids.json"})
    check(f"{nb}: embeds the amendment-8 sha256", f'AMENDMENT8_SHA256_EMBEDDED = "{AMD_SHA}"' in allsrc and "AMENDMENT_8.md" in allsrc and "AMENDMENT_6" not in allsrc)
    check(f"{nb}: fixed settings", 'K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE, N_CONTROL = 16, 12, 0.7, 0, "engine", 200' in allsrc and "TIME_BUDGET_H = 11.0" in allsrc and '"--tp", "2"' in allsrc)
    other = "B" if sess == "A" else "A"
    check(f"{nb}: independent of session {other} (no reference to its output)", f"runs_QWEN3_FULL_{other}" not in allsrc and f"QWEN3_{other}" not in allsrc)
    check(f"{nb}: prints input hash checks and the amendment check", "INPUT CHECK PASSED" in allsrc and "AMENDMENT CHECK PASSED" in allsrc and "DOES NOT MATCH" in allsrc)
    check(f"{nb}: output zip is runs_QWEN3_FULL_{sess}", f'OUT = "/kaggle/working/runs_QWEN3_FULL_{sess}"' in allsrc)

# dry runs against the fake exp1
nsA, cA, kwA = run_notebook("exp1_QWEN3_A.ipynb", "A")
call = lambda c, key, task=None, style=None: [x for x in c if x[0] == key and (task is None or x[x.index("--task") + 1] == task) and (style is None or x[x.index("--prompt_style") + 1] == style)]
st = lambda c: [(x[x.index("--task") + 1], x[x.index("--prompt_style") + 1]) for x in c if x[0] == "sample"]
check("A: runs sample popqa terse(2000, no ids), think and CoT on the staged ids, trivia CoT on the staged ids",
      st(cA) == [("popqa", "direct_nothink"), ("popqa", "direct_think"), ("popqa", "cot_nothink"), ("trivia", "cot_nothink")], st(cA))
pt = call(cA, "sample", "popqa", "direct_nothink")[0]
check("A: popqa terse uses n_steps 2000 and no --ids_file", pt[pt.index("--n_steps") + 1] == "2000" and "--ids_file" not in pt)
for task, style in (("popqa", "direct_think"), ("popqa", "cot_nothink"), ("trivia", "cot_nothink")):
    x = call(cA, "sample", task, style)[0]
    check(f"A: {task}/{style}: --ids_file, n_steps 2000, K 16, T 0.7, seed 0 engine, tp 2", "--ids_file" in x and x[x.index("--n_steps") + 1] == "2000" and x[x.index("--k") + 1] == "16"
          and x[x.index("--temperature") + 1] == "0.7" and x[x.index("--seed") + 1] == "0" and x[x.index("--seed_mode") + 1] == "engine" and x[x.index("--tp") + 1] == "2" and "--pool_steps" not in x)
sg = call(cA, "stage_ids")
check("A: two stage_ids calls with --n_control 200 --seed 0 --prompt_style direct_nothink", len(sg) == 2 and all(x[x.index("--n_control") + 1] == "200" and x[x.index("--seed") + 1] == "0" and x[x.index("--prompt_style") + 1] == "direct_nothink" for x in sg))
check("A: trivia is staged from the STORED terse run directory, popqa from the new run", [x[x.index("--out") + 1].endswith("stored_terse") for x in sg if x[x.index("--task") + 1] == "trivia"] == [True]
      and [x[x.index("--out") + 1].endswith("runs_QWEN3_FULL_A") for x in sg if x[x.index("--task") + 1] == "popqa"] == [True])
jd = call(cA, "judge_trivia")
check("A: one judge run: Llama-3.1-8B, vllm, pair_subset all, --prev_judge_cache, roots = the run folder", len(jd) == 1 and jd[0][jd[0].index("--model") + 1] == "meta-llama/Llama-3.1-8B-Instruct"
      and jd[0][jd[0].index("--judge_backend") + 1] == "vllm" and jd[0][jd[0].index("--pair_subset") + 1] == "all" and jd[0][jd[0].index("--prev_judge_cache") + 1].endswith("judge_cache_prev.json") and jd[0][jd[0].index("--roots") + 1].endswith("runs_QWEN3_FULL_A"))
check("A: the zip is written", os.path.exists(os.path.join(kwA, "runs_QWEN3_FULL_A.zip")))

nsB, cB, kwB = run_notebook("exp1_QWEN3_B.ipynb", "B")
check("B: only cot_nothink on code and gsm8k; no terse, think or judge run", st(cB) == [("code", "cot_nothink"), ("gsm8k", "cot_nothink")] and not call(cB, "judge_trivia"), st(cB))
xc = call(cB, "sample", "code", "cot_nothink")[0]
xg = call(cB, "sample", "gsm8k", "cot_nothink")[0]
check("B: code uses the stored item list (n_steps 800, pool_steps 2000) with --ids_file", xc[xc.index("--n_steps") + 1] == "800" and xc[xc.index("--pool_steps") + 1] == "2000" and "--ids_file" in xc)
check("B: gsm8k uses n_steps 1319 and --ids_file, no pool_steps", xg[xg.index("--n_steps") + 1] == "1319" and "--ids_file" in xg and "--pool_steps" not in xg)
check("B: both staged from the stored terse runs", all(x[x.index("--out") + 1].endswith("stored_terse") for x in call(cB, "stage_ids")) and len(call(cB, "stage_ids")) == 2)
check("B: the zip is written", os.path.exists(os.path.join(kwB, "runs_QWEN3_FULL_B.zip")))
check("B ran with none of A's files present (independent)", not os.path.exists(os.path.join(kwB, "runs_QWEN3_FULL_A")))

# resumability: running the run cell again skips finished stages (no new sample calls)
n0 = len(cA)
cells = cells_of("exp1_QWEN3_A.ipynb")
log = os.path.join(os.path.dirname(kwA), "log.jsonl")
os.environ["FAKE_LOG"] = log
exec(cells[-1].replace("/kaggle/working", kwA.replace("\\", "/")), nsA)
n1 = len([1 for _ in open(log)])
check("A: re-running resumes (no sample / judge call is repeated; only the cheap stage_ids are skipped too)", n1 == n0, (n0, n1))

# amendment check cell refuses on a mismatch
cell = [c for c in cells_of("exp1_QWEN3_A.ipynb") if "AMENDMENT CHECK" in c][0]
td = tempfile.mkdtemp()
ki = os.path.join(td, "input", "d")
os.makedirs(ki)
open(os.path.join(ki, "DECISION_RULES_AMENDMENT_8.md"), "w").write("changed")
open(os.path.join(ki, "DECISION_RULES_AMENDMENT_8.sha256.txt"), "w").write("sha256: " + AMD_SHA + "\n")
try:
    exec(cell.replace('"/kaggle/input"', repr(os.path.join(td, "input"))), {})
    check("amendment cell stops on a content mismatch", False)
except RuntimeError as e:
    check("amendment cell stops on a content mismatch", "mismatch" in str(e))
shutil.copyfile(os.path.join(DS, "DECISION_RULES_AMENDMENT_8.md"), os.path.join(ki, "DECISION_RULES_AMENDMENT_8.md"))
shutil.copyfile(os.path.join(DS, "DECISION_RULES_AMENDMENT_8.sha256.txt"), os.path.join(ki, "DECISION_RULES_AMENDMENT_8.sha256.txt"))
try:
    exec(cell.replace('"/kaggle/input"', repr(os.path.join(td, "input"))), {})
    check("amendment cell passes with the frozen amendment", True)
except RuntimeError as e:
    check("amendment cell passes with the frozen amendment", False, e)

print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASSED")
sys.exit(1 if fails else 0)
