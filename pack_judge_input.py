"""Pack the INPUT of the judge notebook (exp1_JUDGE.ipynb): only `samples.jsonl` and `sample_config.json` of every trivia / PopQA run (no hidden states), as ONE zip
that becomes ONE Kaggle dataset (about 50 MB).

usage:  python pack_judge_input.py [--out judge_input.zip] [--roots LABEL=FOLDER ...]
default roots = all trivia / PopQA runs of the project (old and new), looked up under run-pilot-results/.

Every run is stored as  <label>/<run folder>/{samples.jsonl, sample_config.json}  (the label keeps same-named runs of different sessions apart, e.g. the 150-item
tacl run and the 2000-item S1 run of the same model / task / style).

Upload: kaggle.com -> Datasets -> New Dataset -> drop judge_input.zip (Kaggle unzips it) -> add the dataset to exp1_JUDGE.ipynb (Add Input). The notebook finds it by itself."""
import argparse, json, os, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "run-pilot-results")
DEFAULT_ROOTS = [("S1_p2a", os.path.join(R, "unzipped_S1", "runs_S1", "p2a")), ("S1_p2b", os.path.join(R, "unzipped_S1", "runs_S1", "p2b")),
                 ("S1_p2e", os.path.join(R, "unzipped_S1", "runs_S1", "p2e")), ("S3_p2d", os.path.join(R, "unzipped_S3", "runs_S3", "p2d")),
                 ("knowledgefull", os.path.join(R, "unzipped_knowledgefull", "runs_knowledgefull")), ("knowledgepilot", os.path.join(R, "unzipped_knowledgepilot", "runs_knowledge")),
                 ("tacl", os.path.join(R, "unzipped_tacl", "runs_tacl")), ("tacl_fix", os.path.join(R, "unzipped_tacl_fix", "runs_tacl_fix"))]
TASKS = ("trivia", "popqa")
FILES = ("samples.jsonl", "sample_config.json")


def pack(roots, out):
    n_runs, n_bytes, per_task = 0, 0, {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for label, root in roots:
            if not os.path.isdir(root):
                print(f"WARNING: {label}: folder not found: {root}")
                continue
            for name in sorted(os.listdir(root)):
                d = os.path.join(root, name)
                cp = os.path.join(d, "sample_config.json")
                if not (os.path.isdir(d) and os.path.exists(cp) and os.path.exists(os.path.join(d, "samples.jsonl"))):
                    continue
                cfg = json.load(open(cp))
                if cfg.get("task") not in TASKS:
                    continue
                for f in FILES:
                    z.write(os.path.join(d, f), f"{label}/{name}/{f}")
                    n_bytes += os.path.getsize(os.path.join(d, f))
                n_runs += 1
                per_task[cfg["task"]] = per_task.get(cfg["task"], 0) + 1
                print(f"  {label}/{name}  ({cfg['task']}, {cfg.get('n_steps')} items)")
    print(f"\npacked {n_runs} runs {per_task}, {n_bytes / 1e6:.0f} MB uncompressed -> {out} ({os.path.getsize(out) / 1e6:.0f} MB)")
    return n_runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "judge_input.zip"))
    ap.add_argument("--roots", nargs="*", default=None, help="LABEL=FOLDER pairs; default = all trivia / PopQA runs of the project")
    a = ap.parse_args()
    roots = [tuple(x.split("=", 1)) for x in a.roots] if a.roots else DEFAULT_ROOTS
    n = pack(roots, a.out)
    if n < 20:
        sys.exit(f"only {n} runs packed (expected about 25); check the folders")
