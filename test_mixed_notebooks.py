"""exp1_MIXED_PILOT.ipynb and exp1_MIXED.ipynb: size, no embedded files, sha256 input check against the dataset folder, the pilot computes ONLY valid % / unanimous-wrong rate /
reasoning check (and agrees with mixed_analysis.pilot_section), exp1_MIXED refuses to run while amendment 5 is a draft (no hash file / no N) or when the hash or N differ,
and the generator behaves when the amendment is frozen (hash file written, N set) or tampered with."""
import contextlib, hashlib, io, json, os, re, shutil, subprocess, sys, tempfile
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join("runs_combined", "mechanism"))

UP = os.path.join("kaggle_upload", "blindspot-mixed")                # the dataset of the FULL run (exp1.py with the LCB task)
UPP = os.path.join("kaggle_upload", "blindspot-mixed-pilot")         # the record of the dataset the 2Wiki PILOT ran with (exp1.py 455d3982)
PILOT_EXP1_SHA = "455d3982cfddfa1a21940c58f4aded0ade3a182027ac78d6597986cd1910c492"
PILOT_NB_SHA = "fb4e16bd4273cc8f80700d0f456fd6fa1f7ce7b32fbaa0bc6a11eedb93d71198"
M = os.path.join("runs_combined", "mechanism")


def fsha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def nb_code(name, root="."):
    nb = json.load(open(os.path.join(root, name), encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


NAMES = ("exp1_MIXED_PILOT.ipynb", "exp1_MIXED.ipynb")
man = open(os.path.join(UP, "MANIFEST.txt"), encoding="utf-8").read()
files = sorted(os.listdir(UP))
frozen_now = os.path.exists(os.path.join(M, "DECISION_RULES_AMENDMENT_5.sha256.txt"))
assert files == (["DECISION_RULES_AMENDMENT_5.md", "DECISION_RULES_AMENDMENT_5.sha256.txt", "MANIFEST.txt", "exp1.py", "mixed_pool.json"] if frozen_now
                 else ["MANIFEST.txt", "exp1.py", "mixed_pool.json"]), files
assert fsha(os.path.join(UP, "exp1.py")) == fsha("exp1.py"), "the dataset copy of exp1.py differs from the project file: rebuild with NB_ONLY=exp1_MIXED_PILOT.ipynb,exp1_MIXED.ipynb python make_notebook.py"
for n in files:
    if n != "MANIFEST.txt":
        assert f"{fsha(os.path.join(UP, n))}  {os.path.getsize(os.path.join(UP, n)):>10}  {n}" in man, n
pool = json.load(open(os.path.join(UP, "mixed_pool.json"), encoding="utf-8"))
assert pool["header"]["n_items"] == len(pool["items"]) == 6778
print("dataset folder ok:", files)
# the pilot record: pinned, never regenerated; the pilot notebook embeds exactly its hashes; amendment 5 records the hashes
assert sorted(os.listdir(UPP)) == ["MANIFEST.txt", "exp1.py", "mixed_pool.json"]
assert fsha(os.path.join(UPP, "exp1.py")) == PILOT_EXP1_SHA and fsha(os.path.join(UPP, "mixed_pool.json")) == fsha(os.path.join(UP, "mixed_pool.json"))
assert fsha("exp1_MIXED_PILOT.ipynb") == PILOT_NB_SHA, "exp1_MIXED_PILOT.ipynb is the notebook the pilot runs with and must not change (REBUILD_MIXED_PILOT=1 rebuilds it deliberately)"
assert fsha(os.path.join(UP, "exp1.py")) != PILOT_EXP1_SHA, "the full-run dataset carries the newer exp1.py"
amd5 = open(os.path.join(M, "DECISION_RULES_AMENDMENT_5.md"), encoding="utf-8").read()
assert PILOT_EXP1_SHA in amd5 and PILOT_NB_SHA in amd5 and "blindspot-mixed-pilot" in amd5, "amendment 5 must record the pilot hashes"
print("pilot record ok")

for name in NAMES:
    assert os.path.getsize(name) < 200_000, f"{name} is {os.path.getsize(name)} bytes"
    cells = nb_code(name)
    allc = "\n".join(cells)
    assert not any("%%writefile" in c for c in cells), f"{name} must not embed exp1.py"
    for i, c in enumerate(cells):
        compile(c, f"{name} cell {i}", "exec")                                               # every code cell is valid Python
    assert "status.json" in allc and "make_archive" in allc and "exp1.py sha256" in allc and 'EXP1 = "/kaggle/working/exp1.py"' in allc
    exp = json.loads(cells[0].split("EXPECTED = ", 1)[1].split("\nRULE_HASHES = ", 1)[0])
    DD = UPP if "PILOT" in name else UP
    assert exp == {"exp1.py": fsha(os.path.join(DD, "exp1.py")), "mixed_pool.json": fsha(os.path.join(DD, "mixed_pool.json"))}, f"{name}: pinned input hashes"
    assert 'os.environ["MIXED_POOL"] = "/kaggle/working/mixed_pool.json"' in allc and '"--tp", "2"' in allc
print("notebook files ok")


def run_cell(cell, layout, extra_replace=None, g=None):
    """Execute a cell with /kaggle/input and /kaggle/working redirected to a temp dir (layout: {relative path: bytes or source file})."""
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


GOODF = lambda n: {"d/exp1.py": os.path.join(UPP if "PILOT" in n else UP, "exp1.py"), "d/mixed_pool.json": os.path.join(UPP if "PILOT" in n else UP, "mixed_pool.json")}
for name in NAMES:
    GOOD = GOODF(name)
    cell0 = nb_code(name)[0]
    err, g, copied, out = run_cell(cell0, GOOD)
    assert err is None and sorted(copied) == ["exp1.py", "mixed_pool.json"] and "INPUT CHECK PASSED" in out, (name, err)
    err, *_ = run_cell(cell0, {"d/exp1.py": os.path.join(UP, "exp1.py")})
    assert err and "mixed_pool.json: not found" in err
    err, *_ = run_cell(cell0, {**GOOD, "d/exp1.py": open("exp1.py", "rb").read() + b"\n# changed\n"})
    assert err and "exp1.py: 1 file(s) found, none with the expected sha256" in err
    err, *_ = run_cell(cell0, {**GOOD, "d/mixed_pool.json": b'{"items": []}'})
    assert err and "mixed_pool.json: 1 file(s) found, none with the expected sha256" in err
    err, *_ = run_cell(cell0, {**GOOD, "old/exp1.py": b"print('old version')\n"})            # a decoy copy elsewhere is ignored
    assert err is None
print("input check ok")

# ---------------- the pilot: ONLY valid %, unanimous-wrong rate, reasoning check
pil = "\n".join(nb_code("exp1_MIXED_PILOT.ipynb")[1:])
for bad in ("split_half_arrays", "_fate", "maj_correct", "stage_ids", "judge_trivia", "regress", "repaired(", "still_uw", "FATES", "ids_file"):
    assert bad not in pil, f"the pilot notebook must not use {bad}"
assert '"--n_steps", str(N_PILOT), "--pool_steps", str(POOL_STEPS)' in pil and "N_PILOT, POOL_STEPS, K, MIN_VALID, TEMPERATURE, SEED, SEED_MODE = 100, 2000, 16, 12, 0.7, 0, \"engine\"" in pil
assert '"--task", "mixed"' in pil and '"mixedhop"' not in pil and "Qwen/Qwen2.5-7B-Instruct" in pil and "meta-llama/Llama-3.1-8B-Instruct" in pil
rep_cell = nb_code("exp1_MIXED_PILOT.ipynb")[-1]
# execute the report part of the pilot notebook on a fake pilot folder and compare with mixed_analysis.pilot_section
import mixed_analysis as MA
from test_mixed_analysis import row, write, Q, L          # noqa: E402  (runs that test's own checks first; they are fast)
td = tempfile.mkdtemp()
pr = os.path.join(td, "runs_MIXED_PILOT")
for tag in (Q, L):
    terse = [row(f"mixed_p{i:03d}", "paris", (["wrongville"] * 16 if i < 12 else ["paris"] * 16)) for i in range(100)]
    terse[12]["samples"][3]["text"] = "no answer line"
    cot = [row(f"mixed_p{i:03d}", "paris", ["paris"] * 16, long_cot=True) for i in range(100)]
    write(pr, tag, "mixed", "direct", terse)
    write(pr, tag, "mixed", "cot", cot)
helpers = "\n".join(nb_code("exp1_MIXED_PILOT.ipynb")[5:6])                                    # MECH_REASON: reasoning_check, output_health, load_rows
assert "def reasoning_check" in helpers
part = rep_cell.split("import exp1\n", 1)[1].split('json.dump(report', 1)[0]
ns = {"OUT": pr, "MODELS": ["x/" + Q, "y/" + L], "sys": sys}
exec("import json, os, sys\nsys.path.insert(0, os.getcwd())\n" + helpers + "\nimport exp1\n" + part, ns)
want = MA.pilot_section(pr)
for tag in (Q, L):
    a, b = ns["report"][tag], want[tag]
    for k in ("n_items", "valid_terse", "valid_cot", "n_unanimous_wrong_terse_1_8_strict", "unanimous_wrong_rate_strict", "reasoning_check", "canary"):
        assert a[k] == b[k], (tag, k, a[k], b[k])
assert ns["report"][Q]["n_unanimous_wrong_terse_1_8_strict"] == 12
assert not any(("repair" in k or "broken" in k or "fate" in k) for v in ns["report"].values() for k in v)
print("pilot report ok (notebook = mixed_analysis.pilot_section)")

# ---------------- the full notebook refuses to run unless amendment 5 is frozen
mx = nb_code("exp1_MIXED.ipynb")
amend = mx[1]
assert "AMENDMENT CHECK" in amend and mx.index(amend) < min(i for i, c in enumerate(mx) if "pip" in c and "install" in c), "the amendment check runs before the install"
cfg = "\n".join(mx[2:])
for s_ in ('"stage_ids"', '"--hop_ids_out", HOPF[tag]', '"--ids_file", IDF[tag]', '"--task", "mixedhop"', '"--n_steps", str(2 * N)', '"--restrict_ids", restrict', '"judge_trivia"', "N = FULL_RUN_N",
           "TIME_BUDGET_H = 11.0", '"--n_control", str(N_CONTROL)'):
    assert s_ in cfg, s_
D = os.path.join(M, "DECISION_RULES_AMENDMENT_5.md")
amd_bytes = open(D, "rb").read()
LAY = lambda md=amd_bytes, tx=None: {"d/DECISION_RULES_AMENDMENT_5.md": md, **({"d/DECISION_RULES_AMENDMENT_5.sha256.txt": tx} if tx is not None else {})}
if not frozen_now:
    assert 'AMENDMENT5_SHA256_EMBEDDED = ""' in amend and "FULL_RUN_N = None" in amend, "built while the amendment is a draft"
    err, *_ = run_cell(amend, LAY())                                                          # draft: no hash file in the dataset
    assert err and "not frozen" in err and "rebuild it after the amendment is frozen" in err
    err, *_ = run_cell(amend, LAY(tx=b"sha256: " + hashlib.sha256(amd_bytes).hexdigest().encode() + b"\n"))     # even a hash file cannot help: nothing embedded, N unset
    assert err and "rebuild it after the amendment is frozen" in err
else:                                                                                          # frozen: the built notebook embeds the real hash and N and accepts the real pair
    amd_sha = hashlib.sha256(amd_bytes).hexdigest()
    txt_ = open(os.path.join(M, "DECISION_RULES_AMENDMENT_5.sha256.txt"), "rb").read()
    assert f'AMENDMENT5_SHA256_EMBEDDED = "{amd_sha}"' in amend and "FULL_RUN_N = 6778" in amend
    err, g, _, out = run_cell(amend, LAY(tx=txt_))
    assert err is None and "AMENDMENT CHECK PASSED" in out and g["FULL_RUN_N"] == 6778, err
    err, *_ = run_cell(amend, LAY(amd_bytes + b"changed", txt_))
    assert err and "sha256 mismatch" in err
    for f_ in ("DECISION_RULES_AMENDMENT_5.md", "DECISION_RULES_AMENDMENT_5.sha256.txt"):          # the dataset carries the frozen pair, byte for byte
        assert fsha(os.path.join(UP, f_)) == fsha(os.path.join(M, f_)), f_
    rec_ = open(os.path.join(M, "ANALYSIS_SCRIPTS.sha256.txt"), encoding="utf-8").read()
    for f_ in ("mixed_analysis.py", "mixed_audit.py"):
        assert fsha(os.path.join(M, f_)) in rec_, f_ + " differs from the hash recorded at freezing"
# the same cell with a hash and N embedded (what the generator writes after freezing); the real values are first blanked
amend = re.sub(r'AMENDMENT5_SHA256_EMBEDDED = "[0-9a-f]*"', 'AMENDMENT5_SHA256_EMBEDDED = ""', amend)
amend = re.sub(r"FULL_RUN_N = \d+\n", "FULL_RUN_N = None" + chr(10), amend)
h = hashlib.sha256(b"FROZEN TEXT\nFULL_RUN_N: 1500\nmore\n").hexdigest()
frozen_md = b"FROZEN TEXT\nFULL_RUN_N: 1500\nmore\n"
cell = amend.replace('AMENDMENT5_SHA256_EMBEDDED = ""', f'AMENDMENT5_SHA256_EMBEDDED = "{h}"').replace("FULL_RUN_N = None", "FULL_RUN_N = 1500")
txok = f"file: x\nsha256: {h}\n".encode()
err, g, _, out = run_cell(cell, LAY(frozen_md, txok))
assert err is None and "AMENDMENT CHECK PASSED" in out and g["FULL_RUN_N"] == 1500
err, *_ = run_cell(cell, LAY(frozen_md))                                                       # hash file missing
assert err and "found 1 DECISION_RULES_AMENDMENT_5.md and 0" in err
err, *_ = run_cell(cell, LAY(frozen_md, f"sha256: {'0' * 64}\n".encode()))                       # recorded hash wrong
assert err and "sha256 mismatch" in err
err, *_ = run_cell(cell, LAY(frozen_md + b"tamper\n", txok))                                     # content changed after freezing
assert err and "sha256 mismatch" in err
err, *_ = run_cell(cell, {**LAY(frozen_md, txok), "e/DECISION_RULES_AMENDMENT_5.md": frozen_md})  # two copies
assert err and "found 2" in err
md2 = b"FROZEN TEXT\nFULL_RUN_N: 2000\nmore\n"
err, *_ = run_cell(cell.replace(h, hashlib.sha256(md2).hexdigest()), LAY(md2, f"sha256: {hashlib.sha256(md2).hexdigest()}\n".encode()))   # N in the amendment differs from the embedded N
assert err and "FULL_RUN_N in the attached amendment (2000) differs" in err
cell_noN = cell.replace("FULL_RUN_N = 1500", "FULL_RUN_N = None")
err, *_ = run_cell(cell_noN, LAY(frozen_md, txok))
assert err and "rebuild it after the amendment is frozen" in err
print("amendment check ok")

# ---------------- the generator in a scratch copy of the repo: draft -> refuses; frozen (hash file + N) -> embeds both; tampered -> stops
scratch = tempfile.mkdtemp()
try:
    for f in ("exp1.py", "make_notebook.py", "nbhash.py"):
        shutil.copy(f, scratch)
    for d_ in (M, os.path.join("kaggle_upload", "blindspot-mixed")):
        os.makedirs(os.path.join(scratch, d_), exist_ok=True)
    for f in os.listdir(M):
        if f.endswith((".md", ".sha256.txt")) and f.startswith("DECISION_RULES"):
            shutil.copy(os.path.join(M, f), os.path.join(scratch, M, f))
    shutil.copy(os.path.join(UP, "mixed_pool.json"), os.path.join(scratch, UP, "mixed_pool.json"))
    env = {**os.environ, "NB_ONLY": ",".join(NAMES), "PYTHONIOENCODING": "utf-8"}

    def gen():
        return subprocess.run([sys.executable, "make_notebook.py"], cwd=scratch, env=env, capture_output=True, text=True)

    a5 = os.path.join(scratch, M, "DECISION_RULES_AMENDMENT_5.md")
    t5 = os.path.join(scratch, M, "DECISION_RULES_AMENDMENT_5.sha256.txt")
    if os.path.exists(t5):
        os.remove(t5)
    # (1) draft: N line not an integer
    open(a5, "w", encoding="utf-8", newline="\n").write("DRAFT\nFULL_RUN_N: TBD (after the pilot)\n")
    r = gen()
    assert r.returncode == 0, r.stderr[-800:]
    c = nb_code("exp1_MIXED.ipynb", scratch)[1]
    assert 'AMENDMENT5_SHA256_EMBEDDED = ""' in c and "FULL_RUN_N = None" in c and sorted(os.listdir(os.path.join(scratch, UP))) == ["MANIFEST.txt", "exp1.py", "mixed_pool.json"]
    # (2) N set but no hash file: still refuses (embedded hash empty), N embedded
    open(a5, "w", encoding="utf-8", newline="\n").write("DRAFT\nFULL_RUN_N: 1500\n")
    assert gen().returncode == 0
    c = nb_code("exp1_MIXED.ipynb", scratch)[1]
    assert 'AMENDMENT5_SHA256_EMBEDDED = ""' in c and "FULL_RUN_N = 1500" in c
    # (3) frozen: hash file written -> hash embedded, the two amendment files join the dataset and the manifest
    h = fsha(a5)
    open(t5, "w", encoding="utf-8", newline="\n").write(f"file: DECISION_RULES_AMENDMENT_5.md\nsha256: {h}\n")
    r = gen()
    assert r.returncode == 0, r.stderr[-800:]
    c = nb_code("exp1_MIXED.ipynb", scratch)[1]
    assert f'AMENDMENT5_SHA256_EMBEDDED = "{h}"' in c and "FULL_RUN_N = 1500" in c
    ds = sorted(os.listdir(os.path.join(scratch, UP)))
    assert ds == ["DECISION_RULES_AMENDMENT_5.md", "DECISION_RULES_AMENDMENT_5.sha256.txt", "MANIFEST.txt", "exp1.py", "mixed_pool.json"], ds
    assert h in open(os.path.join(scratch, UP, "MANIFEST.txt")).read()
    err, g, _, out = run_cell(c, {"d/DECISION_RULES_AMENDMENT_5.md": open(a5, "rb").read(), "d/DECISION_RULES_AMENDMENT_5.sha256.txt": open(t5, "rb").read()})
    assert err is None and "AMENDMENT CHECK PASSED" in out                                      # the generated cell accepts the real pair
    # (4) tampered after freezing: the generator stops
    open(a5, "a", encoding="utf-8").write("changed after freezing\n")
    r = gen()
    assert r.returncode != 0 and "does not match the sha256 recorded" in (r.stderr + r.stdout)
finally:
    shutil.rmtree(scratch, ignore_errors=True)
print("generator freeze logic ok")
print("ALL MIXED NOTEBOOK TESTS PASSED")
