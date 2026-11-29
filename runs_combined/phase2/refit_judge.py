"""Refit the probes of the trivia / PopQA hidden-state runs under the v2+judge labels, with EXACTLY the method of `exp1.py analyze` (nested layer selection, 5 repeats, same baselines).
How: for each run, a relabelled COPY of the run folder is written (samples.jsonl with answers re-parsed with the judge cache -> new keys and labels; hidden states restricted to the
steps that are still analysis steps) under <out>/<label>/<run>, then `exp1.py analyze` runs on that copy. The original run folders are not touched.
usage: python -I refit_judge.py --judge_cache .../llama/judge_cache.json --out run-pilot-results/relabel_judge [--only SUBSTRING ...] [--n_jobs 4]
Steps that were analysis steps under v2 but are low-valid / ties under v2+judge (or the other way round: not in the stored hidden states) are dropped; the counts are printed."""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1


def relabel(run_dir, out_dir, jmap):
    cfg = json.load(open(os.path.join(run_dir, "sample_config.json")))
    t = cfg["task"]
    rows = exp1.load_samples(run_dir)
    alias_map = exp1._maybe_alias_map([("", run_dir, cfg, rows)])
    keys = exp1._keys_for(rows, t, False, alias_map, judge=jmap)
    old_ids = json.load(open(os.path.join(run_dir, "hidden_ids.json")))["ids"]
    pos = {i: k for k, i in enumerate(old_ids)}
    mc = cfg.get("min_valid", 12)
    n_drop_new = 0
    for r in rows:
        k = keys[r["id"]]
        for x, kk in zip(r["samples"], k):
            x["key"] = kk
        r["label"] = exp1.label_step(k, r["truth"], mc)
        if r["label"]["category"] != "low_valid" and not r["label"].get("tie", False) and r["id"] not in pos:
            r["label"] = {"n_samples": len(k), "n_valid": 0, "category": "low_valid", "note": "no stored hidden state"}      # cannot be probed
            n_drop_new += 1
    ar = exp1.analysis_rows(rows)
    ids = [r["id"] for r in ar]
    sig = exp1.rows_signature(ar)
    sel = np.array([pos[i] for i in ids])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "samples.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(cfg, open(os.path.join(out_dir, "sample_config.json"), "w"), indent=1)
    json.dump({"model": cfg["model"], "placebo": False, "ids": ids, "sig": sig}, open(os.path.join(out_dir, "hidden_ids.json"), "w"))
    for pre in ("", "placebo_"):
        for rep in ("pre", "post"):
            src = os.path.join(run_dir, f"{pre}{rep}.npy")
            if not os.path.exists(src):
                continue
            H = np.load(src, mmap_mode="r")
            out = np.lib.format.open_memmap(os.path.join(out_dir, f"{pre}{rep}.npy"), mode="w+", dtype=H.dtype, shape=(len(sel),) + H.shape[1:])
            for a in range(0, len(sel), 256):
                out[a:a + 256] = H[sel[a:a + 256]]
            out.flush()
            del out
            meta = json.load(open(os.path.join(run_dir, f"{pre}{rep}_ids.json")))
            json.dump({**meta, "ids": ids, "sig": sig, "shape": [len(sel)] + list(H.shape[1:])}, open(os.path.join(out_dir, f"{pre}{rep}_ids.json"), "w"))
    cats = {c: sum(1 for r in rows if r["label"]["category"] == c) for c in ("unan_wrong", "unan_correct", "mixed", "low_valid")}
    print(f"  relabelled {os.path.basename(run_dir)}: {len(ids)} analysis steps (stored {len(old_ids)}; {n_drop_new} new analysis steps without hidden state dropped); categories {cats}", flush=True)
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--n_jobs", default="4")
    ap.add_argument("--roots_file", default=os.path.join(HERE, "roots.txt"))
    a = ap.parse_args()
    jc = json.load(open(a.judge_cache))
    jmap = {q: {x for x, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
    seen = set()
    for root in open(a.roots_file).read().split():
        for p in sorted(os.listdir(os.path.join(PROJ, root))):
            d = os.path.join(PROJ, root, p)
            cp = os.path.join(d, "sample_config.json")
            if not os.path.exists(cp) or not os.path.exists(os.path.join(d, "analysis.json")):
                continue
            c = json.load(open(cp))
            key = (c["model"], c["task"], c.get("prompt_style") or "default")
            if c["task"] not in ("trivia", "popqa") or key in seen or (a.only and not any(s in p for s in a.only)):
                continue
            seen.add(key)
            lab = os.path.basename(root)
            od = os.path.join(a.out, lab, p)
            if os.path.exists(os.path.join(od, "analysis.json")):
                print("skip (done)", lab, p)
                continue
            t0 = time.time()
            cfg = relabel(d, od, jmap)
            parent = os.path.join(a.out, lab)
            cmd = [sys.executable, os.path.join(PROJ, "exp1.py"), "analyze", "--model", cfg["model"], "--task", cfg["task"], "--out", parent, "--prompt_style", cfg.get("prompt_style") or "default",
                   "--min_valid", "12", "--repeats", "5", "--boot", "1", "--n_jobs", a.n_jobs, "--layer_stride", "1"]
            with open(os.path.join(od, "analyze.log"), "w") as f:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
            print(f"  analyze {p}: exit {rc}, {time.time() - t0:.0f} s", flush=True)
