"""exp1_LCB_PILOT.ipynb and exp1_LCB.ipynb: size, no embedded files, sha256 input check against kaggle_upload/blindspot-lcb, the G2 gold-output cell runs before any model and STOPS the
notebook when it fails, the pilot computes ONLY valid % / unanimous-wrong rate / reasoning check (and agrees with lcb_analysis.pilot_section), exp1_LCB refuses to run while amendment 6
is a draft (no hash file) or when the hash differs, and the generator behaves when the amendment is frozen (hash file written) or tampered with."""
import contextlib, hashlib, io, json, os, re, shutil, subprocess, sys, tempfile, types
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join("runs_combined", "mechanism"))

UP = os.path.join("kaggle_upload", "blindspot-lcb")
M = os.path.join("runs_combined", "mechanism")


def fsha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def nb_code(name, root="."):
    nb = json.load(open(os.path.join(root, name), encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


NAMES = ("exp1_LCB_PILOT.ipynb", "exp1_LCB.ipynb")
man = open(os.path.join(UP, "MANIFEST.txt"), encoding="utf-8").read()
files = sorted(os.listdir(UP))
frozen_now = os.path.exists(os.path.join(M, "DECISION_RULES_AMENDMENT_6.sha256.txt"))
assert files == (["DECISION_RULES_AMENDMENT_6.md", "DECISION_RULES_AMENDMENT_6.sha256.txt", "MANIFEST.txt", "exp1.py", "lcb_pool.json"] if frozen_now else ["MANIFEST.txt", "exp1.py", "lcb_pool.json"]), files
assert fsha(os.path.join(UP, "exp1.py")) == fsha("exp1.py"), "the dataset copy of exp1.py differs from the project file: rebuild with NB_ONLY=exp1_LCB_PILOT.ipynb,exp1_LCB.ipynb python make_notebook.py"
for n in files:
    if n != "MANIFEST.txt":
        assert f"{fsha(os.path.join(UP, n))}  {os.path.getsize(os.path.join(UP, n)):>10}  {n}" in man, n
pool = json.load(open(os.path.join(UP, "lcb_pool.json"), encoding="utf-8"))
assert pool["header"]["n_items"] == len(pool["items"]) == 479 and pool["header"]["commit"] == "ff6ea0e2a638001006ddcc41259eff23a4283fb2"
assert "ff6ea0e2a638001006ddcc41259eff23a4283fb2" in man and "all 479 items" in man
print("dataset folder ok:", files)

for name in NAMES:
    assert os.path.getsize(name) < 200_000, f"{name} is {os.path.getsize(name)} bytes"
    cells = nb_code(name)
    allc = "\n".join(cells)
    assert not any("%%writefile" in c for c in cells), f"{name} must not embed exp1.py"
    for i, c in enumerate(cells):
        compile(c, f"{name} cell {i}", "exec")
    assert "status.json" in allc and "make_archive" in allc and "exp1.py sha256" in allc and 'EXP1 = "/kaggle/working/exp1.py"' in allc
    exp = json.loads(cells[0].split("EXPECTED = ", 1)[1].split("\nRULE_HASHES = ", 1)[0])
    assert exp == {"exp1.py": fsha(os.path.join(UP, "exp1.py")), "lcb_pool.json": fsha(os.path.join(UP, "lcb_pool.json"))}, f"{name}: pinned input hashes"
    assert 'os.environ["LCB_POOL"] = "/kaggle/working/lcb_pool.json"' in allc and '"--tp", "2"' in allc and '"--task", "lcbexec"' in allc
print("notebook files ok")


def run_cell(cell, layout, extra_replace=None, g=None):
    td = tempfile.mkdtemp().replace(chr(92), "/")
    try:
        for rel, src in layout.items():
            p = os.path.join(td, "input", rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(src if isinstance(src, bytes) else open(src, "rb").read())
        os.makedirs(os.path.join(td, "work"))
        cell = cell.replace("/kaggle/input", td + "/input").replace("/kaggle/working", td + "/work")
        for a, b in (extra_replace or {}).items():
            cell = cell.replace(a, b)
        g = {} if g is None else g
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                exec(cell, g)
                err = None
            except RuntimeError as e:
                err = str(e)
        return err, g, os.listdir(os.path.join(td, "work")), out.getvalue()
    finally:
        shutil.rmtree(td, ignore_errors=True)


GOOD = {"d/exp1.py": os.path.join(UP, "exp1.py"), "d/lcb_pool.json": os.path.join(UP, "lcb_pool.json")}
for name in NAMES:
    cell0 = nb_code(name)[0]
    err, g, copied, out = run_cell(cell0, GOOD)
    assert err is None and sorted(copied) == ["exp1.py", "lcb_pool.json"] and "INPUT CHECK PASSED" in out, (name, err)
    err, *_ = run_cell(cell0, {"d/exp1.py": os.path.join(UP, "exp1.py")})
    assert err and "lcb_pool.json: not found" in err
    err, *_ = run_cell(cell0, {**GOOD, "d/exp1.py": open("exp1.py", "rb").read() + b"\n# changed\n"})
    assert err and "exp1.py: 1 file(s) found, none with the expected sha256" in err
    err, *_ = run_cell(cell0, {**GOOD, "d/lcb_pool.json": b'{"items": []}'})
    assert err and "lcb_pool.json: 1 file(s) found, none with the expected sha256" in err
    err, *_ = run_cell(cell0, {**GOOD, "old/exp1.py": b"print('old version')\n"})
    assert err is None
print("input check ok")

# ---------------- G2 runs before any model and stops the notebook when it fails (a stub exp1 stands in for the real check, which test_lcb.py runs on the real pool)
for name in NAMES:
    cells = nb_code(name)
    gi = next(i for i, c in enumerate(cells) if "exp1.lcb_gold_check()" in c)
    ri = next(i for i, c in enumerate(cells) if '"--task", "lcbexec"' in c)
    assert gi < ri and cells.index(next(c for c in cells if "def reasoning_check" in c)) < gi, f"{name}: G2 must run before the model runs"
    for ok, label in ((True, "pass"), (False, "fail")):
        stub = types.ModuleType("exp1")
        res_ = {"n_items": 479, "gold_accepted": 479 if ok else 478, "gold_rejected": [] if ok else [["lcbexec_sample_1", "ImportError"]], "control_n": 479,
                "control_rejected": 479, "control_accepted": [], "allowed": ["numpy"], "passed": ok}
        stub.lcb_gold_check = lambda res_=res_: res_
        old = sys.modules.get("exp1")
        sys.modules["exp1"] = stub
        try:
            td_ = tempfile.mkdtemp()
            err, g, _, out = run_cell(cells[gi], {}, g={"OUT": td_, "json": json, "os": os, "sys": sys})
        finally:
            if old is None:
                sys.modules.pop("exp1", None)
            else:
                sys.modules["exp1"] = old
        if ok:
            assert err is None and "G2 PASSED" in out and json.load(open(os.path.join(td_, "lcb_gold_check.json")))["passed"] is True
        else:
            assert err and "STOP - G2 failed" in err and "G2 PASSED" not in out
        shutil.rmtree(td_, ignore_errors=True)
print("G2 cell ok")

# ---------------- the pilot: ONLY valid %, unanimous-wrong rate, reasoning check
pil = "\n".join(nb_code("exp1_LCB_PILOT.ipynb")[1:])
for bad in ("split_half_arrays", "_fate", "maj_correct", "stage_ids", "judge_trivia", "regress", "repaired(", "still_uw", "FATES", "ids_file"):
    assert bad not in pil, f"the pilot notebook must not use {bad}"
assert '"--n_steps", str(N_PILOT), "--pool_steps", str(POOL_STEPS)' in pil and "N_PILOT, POOL_STEPS, K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 100, 479, 16, 12, 0.7, 0, \"engine\"" in pil
assert "Qwen/Qwen2.5-7B-Instruct" in pil and "meta-llama/Llama-3.1-8B-Instruct" in pil
rep_cell = nb_code("exp1_LCB_PILOT.ipynb")[-1]
import lcb_analysis as LA
from test_lcb_analysis import row, write, Q, L          # noqa: E402  (runs that test's own checks first; they are fast)
td = tempfile.mkdtemp()
pr = os.path.join(td, "runs_LCB_PILOT")
for tag in (Q, L):
    terse = [row(f"lcbexec_p{i:03d}", "5", (["7"] * 16 if i < 12 else ["5"] * 16), f"lcbexec_q{i}") for i in range(100)]
    terse[12]["samples"][3]["text"] = "no answer line"
    cot = [row(f"lcbexec_p{i:03d}", "5", ["5"] * 16, f"lcbexec_q{i}", long_cot=True) for i in range(100)]
    write(pr, tag, "direct", terse)
    write(pr, tag, "cot", cot)
helpers = "\n".join(nb_code("exp1_LCB_PILOT.ipynb")[5:6])                                       # MECH_REASON: reasoning_check, output_health, load_rows
assert "def reasoning_check" in helpers
part = rep_cell.split("report = {}\n", 1)[1].split("json.dump(report", 1)[0]
ns = {"OUT": pr, "MODELS": ["x/" + Q, "y/" + L], "sys": sys, "G2": {"passed": True, "gold_accepted": 479, "n_items": 479, "control_rejected": 479}}
exec("import json, os, sys\nsys.path.insert(0, os.getcwd())\n" + helpers + "\nimport exp1\nreport = {}\n" + part, ns)
want = LA.pilot_section(pr)
for tag in (Q, L):
    a, b = ns["report"][tag], want[tag]
    for k in ("n_items", "valid_terse", "valid_cot", "n_unanimous_wrong_terse_1_8_strict", "unanimous_wrong_rate_strict", "reasoning_check", "canary"):
        assert a[k] == b[k], (tag, k, a[k], b[k])
assert ns["report"][Q]["n_unanimous_wrong_terse_1_8_strict"] == 12 and ns["report"]["_G2"]["passed"] is True
assert not any(("repair" in k or "broken" in k or "fate" in k) for v in ns["report"].values() for k in v)
print("pilot report ok (notebook = lcb_analysis.pilot_section)")

# ---------------- the full notebook refuses to run unless amendment 6 is frozen
lx = nb_code("exp1_LCB.ipynb")
amend = lx[1]
assert "AMENDMENT CHECK" in amend and lx.index(amend) < min(i for i, c in enumerate(lx) if "pip" in c and "install" in c), "the amendment check runs before the install"
cfg = "\n".join(lx[2:])
for s_ in ('"stage_ids"', '"--ids_file", IDF[tag]', '"--n_steps", str(N)', "N = 479", "TIME_BUDGET_H = 11.0", '"--n_control", str(N_CONTROL)', "N_CONTROL = 16, 12, 0.7, 0, \"engine\", 200"):
    assert s_ in cfg, s_
run_cells = lx[-1] + "\n" + next(c for c in lx if "MODE = \"LCB\"" in c)
assert 'MODELS = ["Qwen/Qwen2.5-7B-Instruct"]\n' in run_cells and "Llama-3.1-8B-Instruct" not in cfg, "the full run is Qwen only (amendment 6)"
assert "judge_trivia" not in run_cells and "--judge" not in run_cells and "mixedhop" not in run_cells and "FULL_RUN_N" not in "\n".join(lx), "no judge, no single-hop runs, no N from the amendment"
D = os.path.join(M, "DECISION_RULES_AMENDMENT_6.md")
amd_bytes = open(D, "rb").read()
LAY = lambda md=amd_bytes, tx=None: {"d/DECISION_RULES_AMENDMENT_6.md": md, **({"d/DECISION_RULES_AMENDMENT_6.sha256.txt": tx} if tx is not None else {})}
if not frozen_now:
    assert 'AMENDMENT6_SHA256_EMBEDDED = ""' in amend, "built while the amendment is a draft"
    err, *_ = run_cell(amend, LAY())
    assert err and "not frozen" in err and "rebuild it after the amendment is frozen" in err
    err, *_ = run_cell(amend, LAY(tx=b"sha256: " + hashlib.sha256(amd_bytes).hexdigest().encode() + b"\n"))     # even a hash file cannot help: nothing embedded
    assert err and "rebuild it after the amendment is frozen" in err
else:                                                                                          # frozen: the built notebook embeds the real hashes and accepts the real pair
    amd_sha = hashlib.sha256(amd_bytes).hexdigest()
    assert f'AMENDMENT6_SHA256_EMBEDDED = "{amd_sha}"' in amend
    assert fsha("exp1.py") in lx[0], "the full notebook pins the current exp1.py"
    err, g, _, out = run_cell(amend, LAY(tx=open(os.path.join(M, "DECISION_RULES_AMENDMENT_6.sha256.txt"), "rb").read()))
    assert err is None and "AMENDMENT CHECK PASSED" in out, err
    err, *_ = run_cell(amend, LAY(amd_bytes + b"changed", open(os.path.join(M, "DECISION_RULES_AMENDMENT_6.sha256.txt"), "rb").read()))
    assert err and "sha256 mismatch" in err
    for f_ in ("DECISION_RULES_AMENDMENT_6.md", "DECISION_RULES_AMENDMENT_6.sha256.txt"):
        assert fsha(os.path.join(UP, f_)) == fsha(os.path.join(M, f_)), f_
    assert fsha(os.path.join(M, "lcb_analysis.py")) in open(os.path.join(M, "ANALYSIS_SCRIPTS.sha256.txt"), encoding="utf-8").read(), "lcb_analysis.py differs from the hash recorded at freezing"
# synthetic checks: the embedded value is first blanked
amend = re.sub(r'AMENDMENT6_SHA256_EMBEDDED = "[0-9a-f]*"', 'AMENDMENT6_SHA256_EMBEDDED = ""', amend)
h = hashlib.sha256(b"FROZEN TEXT\nmore\n").hexdigest()
frozen_md = b"FROZEN TEXT\nmore\n"
cell = amend.replace('AMENDMENT6_SHA256_EMBEDDED = ""', f'AMENDMENT6_SHA256_EMBEDDED = "{h}"')
txok = f"file: x\nsha256: {h}\n".encode()
err, g, _, out = run_cell(cell, LAY(frozen_md, txok))
assert err is None and "AMENDMENT CHECK PASSED" in out
err, *_ = run_cell(cell, LAY(frozen_md))
assert err and "found 1 DECISION_RULES_AMENDMENT_6.md and 0" in err
err, *_ = run_cell(cell, LAY(frozen_md, f"sha256: {'0' * 64}\n".encode()))
assert err and "sha256 mismatch" in err
err, *_ = run_cell(cell, LAY(frozen_md + b"tamper\n", txok))
assert err and "sha256 mismatch" in err
err, *_ = run_cell(cell, {**LAY(frozen_md, txok), "e/DECISION_RULES_AMENDMENT_6.md": frozen_md})
assert err and "found 2" in err
print("amendment check ok")

# ---------------- the generator in a scratch copy of the repo: draft -> refuses; frozen (hash file) -> embeds it; tampered -> stops
scratch = tempfile.mkdtemp()
try:
    for f in ("exp1.py", "make_notebook.py", "nbhash.py"):
        shutil.copy(f, scratch)
    for d_ in (M, UP):
        os.makedirs(os.path.join(scratch, d_), exist_ok=True)
    for f in os.listdir(M):
        if f.endswith((".md", ".sha256.txt")) and f.startswith("DECISION_RULES"):
            shutil.copy(os.path.join(M, f), os.path.join(scratch, M, f))
    shutil.copy(os.path.join(UP, "lcb_pool.json"), os.path.join(scratch, UP, "lcb_pool.json"))
    env = {**os.environ, "NB_ONLY": ",".join(NAMES), "PYTHONIOENCODING": "utf-8"}

    def gen():
        return subprocess.run([sys.executable, "make_notebook.py"], cwd=scratch, env=env, capture_output=True, text=True)

    a6 = os.path.join(scratch, M, "DECISION_RULES_AMENDMENT_6.md")
    t6 = os.path.join(scratch, M, "DECISION_RULES_AMENDMENT_6.sha256.txt")
    if os.path.exists(t6):
        os.remove(t6)
    open(a6, "w", encoding="utf-8", newline="\n").write("DRAFT\nH3 text\n")
    r = gen()
    assert r.returncode == 0, r.stderr[-800:]
    c = nb_code("exp1_LCB.ipynb", scratch)[1]
    assert 'AMENDMENT6_SHA256_EMBEDDED = ""' in c and sorted(os.listdir(os.path.join(scratch, UP))) == ["MANIFEST.txt", "exp1.py", "lcb_pool.json"]
    assert not os.path.exists(os.path.join(scratch, "exp1_MIXED_PILOT.ipynb")) and not os.path.exists(os.path.join(scratch, "exp1_MIXED.ipynb")), "the LCB generator does not write the mixed notebooks"
    h = fsha(a6)
    open(t6, "w", encoding="utf-8", newline="\n").write(f"file: DECISION_RULES_AMENDMENT_6.md\nsha256: {h}\n")
    r = gen()
    assert r.returncode == 0, r.stderr[-800:]
    c = nb_code("exp1_LCB.ipynb", scratch)[1]
    assert f'AMENDMENT6_SHA256_EMBEDDED = "{h}"' in c
    ds = sorted(os.listdir(os.path.join(scratch, UP)))
    assert ds == ["DECISION_RULES_AMENDMENT_6.md", "DECISION_RULES_AMENDMENT_6.sha256.txt", "MANIFEST.txt", "exp1.py", "lcb_pool.json"], ds
    assert h in open(os.path.join(scratch, UP, "MANIFEST.txt")).read()
    err, g, _, out = run_cell(c, {"d/DECISION_RULES_AMENDMENT_6.md": open(a6, "rb").read(), "d/DECISION_RULES_AMENDMENT_6.sha256.txt": open(t6, "rb").read()})
    assert err is None and "AMENDMENT CHECK PASSED" in out
    open(a6, "a", encoding="utf-8").write("changed after freezing\n")
    r = gen()
    assert r.returncode != 0 and "does not match the sha256 recorded" in (r.stderr + r.stdout)
finally:
    shutil.rmtree(scratch, ignore_errors=True)
print("generator freeze logic ok")
print("ALL LCB NOTEBOOK TESTS PASSED")
