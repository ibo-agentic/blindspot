"""Build the frozen LiveCodeBench code-execution pool (DECISION_RULES_AMENDMENT_6.md draft). CPU only; executes NOTHING from the dataset (parses with `ast` only).
Input : the parquet of `livecodebench/execution-v2` at commit ff6ea0e2a638001006ddcc41259eff23a4283fb2 (`data/test-00000-of-00001.parquet`), checked against its sha256 (a mismatch stops the script).
Output: kaggle_upload/blindspot-lcb/lcb_pool.json = {"header": {...}, "items": [all 479 items, none dropped]}. The header records the dataset, commit, parquet sha256, the counts by
difficulty, and the static analysis that justifies the sandbox allow-list of `exp1.LCB_ALLOWED` / `exp1.LCB_PREAMBLE` (explicit imports and implicitly used names per item).
usage: py -3.13 -I runs_combined/mechanism/lcb_build_pool.py --parquet <file>  [--download]  [--out kaggle_upload/blindspot-lcb/lcb_pool.json]
(pyarrow is needed; `py -3.13 -I` has it.)"""
import argparse, ast, builtins, collections, hashlib, importlib, json, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
DATASET = "livecodebench/execution-v2"
COMMIT = "ff6ea0e2a638001006ddcc41259eff23a4283fb2"
PARQUET = "data/test-00000-of-00001.parquet"
PARQUET_SHA256 = "c54e4377642f689758c2ee8664457af1b95ba95813a18208003c7a5a1efa410f"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{COMMIT}/{PARQUET}"
CANDIDATE_MODULES = ["typing", "collections", "math", "heapq", "bisect", "itertools", "functools", "operator", "string", "re", "copy", "random", "statistics", "datetime", "io", "sys", "json"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def static_analysis(items):
    """Per item (ast only): explicit imports, and the global names that are loaded but neither defined, imported nor builtin ('free names'), mapped to the stdlib modules that provide them."""
    mods = {m: set(dir(importlib.import_module(m))) for m in CANDIDATE_MODULES}
    explicit, free_all, unresolved = collections.Counter(), collections.Counter(), collections.Counter()
    provides = collections.defaultdict(set)
    for x in items:
        tree = ast.parse(x["code"])
        stored, imported, loaded = set(), set(), []
        seen_mod = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    imported.add((a.asname or a.name).split(".")[0])
                seen_mod.add(((n.module if isinstance(n, ast.ImportFrom) else n.names[0].name) or "").split(".")[0])
            elif isinstance(n, ast.Name):
                (stored.add(n.id) if isinstance(n.ctx, (ast.Store, ast.Del)) else loaded.append(n.id))
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stored.add(n.name)
            elif isinstance(n, ast.arg):
                stored.add(n.arg)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                stored.add(n.name)
        for m in seen_mod:
            explicit[m] += 1
        for name in {n for n in loaded if n not in stored and n not in imported and not hasattr(builtins, n)}:
            free_all[name] += 1
            ps = [m for m in CANDIDATE_MODULES if name in mods[m]]
            if ps:
                provides[name].update(ps)
            else:
                unresolved[name] += 1
    return {"explicit_imports_items_per_module": dict(sorted(explicit.items())), "free_names_items_per_name": dict(free_all.most_common()),
            "free_names_provided_by": {k: sorted(v) for k, v in sorted(provides.items())}, "free_names_not_provided_by_any_candidate_module": dict(unresolved),
            "note": "free names are global names loaded but not defined, imported or builtin; 'Solution' (sample_268) is on a branch its call does not take"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--download", action="store_true", help=f"fetch {URL} to --parquet first (public file, 71 KB)")
    ap.add_argument("--out", default=os.path.join(PROJ, "kaggle_upload", "blindspot-lcb", "lcb_pool.json"))
    a = ap.parse_args()
    if a.download:
        urllib.request.urlretrieve(URL, a.parquet)
    if sha(a.parquet) != PARQUET_SHA256:
        raise SystemExit(f"STOP: {a.parquet} has sha256 {sha(a.parquet)}, not the pinned {PARQUET_SHA256} ({DATASET}@{COMMIT[:8]})")
    import pyarrow.parquet as pq
    rows = pq.read_table(a.parquet).to_pylist()
    items = []
    for r in rows:
        items.append({"id": r["id"], "question_id": str(r["question_id"]), "function_name": r["function_name"], "code": r["code"], "input": r["input"], "output": r["output"],
                      "numsteps": int(r["numsteps"]), "contest_id": r["contest_id"], "contest_date": r["contest_date"].strftime("%Y-%m-%d"), "difficulty": r["difficulty"]})
    ids = [i["id"] for i in items]
    assert len(set(ids)) == len(ids) == 479, (len(ids), len(set(ids)))
    for i in items:
        ast.literal_eval(i["output"])                       # every gold output is a Python literal (no item can be dropped for that reason)
        ast.parse(i["code"])
        assert i["input"].startswith(i["function_name"] + "(")
    header = {"dataset": DATASET, "commit": COMMIT, "parquet": PARQUET, "parquet_sha256": PARQUET_SHA256, "n_items": len(items), "n_problems": len({i["question_id"] for i in items}),
              "difficulty_items": dict(collections.Counter(i["difficulty"] for i in items)),
              "difficulty_problems": dict(collections.Counter(d for _, d in {(i["question_id"], i["difficulty"]) for i in items})),
              "contest_date_range": [min(i["contest_date"] for i in items), max(i["contest_date"] for i in items)],
              "platform": "LeetCode only (contest_id: weekly-contest-* / biweekly-contest-*)",
              "licence": "HF tag `cc` (no variant given); the code repository LiveCodeBench/LiveCodeBench is MIT; no separate data licence is stated",
              "static_analysis": static_analysis(items)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"header": header, "items": items}, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print("wrote", a.out, os.path.getsize(a.out), "bytes, sha256", sha(a.out))
    print(json.dumps({k: v for k, v in header.items() if k != "static_analysis"}, indent=1))


if __name__ == "__main__":
    main()
