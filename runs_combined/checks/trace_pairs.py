"""Read-only: emulate the run discovery / pairing of exp1.py (regress: _discover_runs + first (model, task, style) with k >= 16 wins;
graders / extra_checks: _terse_cot_pairs, first wins) over runs_combined/phase2/roots.txt, list the paired folders and common items,
and re-check n_selected (strict, v2) against the stored regress / graders outputs. Also the 83-id T=1.0 code set."""
import glob, json, os, sys
PROJ = r"c:\projects\blindspot"
sys.path.insert(0, PROJ)
import exp1

roots = [os.path.join(PROJ, r) for r in open(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")).read().split()]


def discover(roots):
    """Same order as exp1._discover_runs (roots in order; sorted recursive glob of samples.jsonl inside each root), configs only."""
    out = []
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "samples.jsonl"), recursive=True)):
            d = os.path.dirname(p)
            cp = os.path.join(d, "sample_config.json")
            if os.path.exists(cp):
                out.append((root, d, json.load(open(cp))))
    return out


def ids_of(d):
    return [json.loads(l)["id"] for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]


loaded = discover(roots)
reg, tcp, shadow = {}, {}, {}
for root, d, c in loaded:
    key = (c["model"].split("/")[-1], c["task"], c.get("prompt_style") or "default")
    if key not in reg and c.get("k", 16) >= 16:
        reg[key] = d
    elif key in reg:
        shadow.setdefault(key, []).append(d)
    tcp.setdefault(key, d)
assert all(reg[k] == tcp[k] for k in reg), "regress and _terse_cot_pairs choose different folders"
rel = lambda d: os.path.relpath(d, PROJ).replace("\\", "/")
pairs = [("default", "cot"), ("direct", "cot"), ("direct_nothink", "direct_think")]
res = []
for (m, t, s) in sorted(reg):
    for s1, s2 in pairs:
        if s != s1 or (m, t, s2) not in reg:
            continue
        dt, dc = reg[(m, t, s1)], reg[(m, t, s2)]
        it, ic = ids_of(dt), set(ids_of(dc))
        common = [i for i in it if i in ic]
        rows_t, rows_c = exp1.load_samples(dt), exp1.load_samples(dc)
        am = exp1._maybe_alias_map([("", "", {"task": t}, rows_t)])
        kt, kc = exp1._keys_for(rows_t, t, False, am), exp1._keys_for(rows_c, t, False, am)
        truth = {r["id"]: r["truth"] for r in rows_t}
        n_sel = sum(exp1._selected(kt[i][:8], truth[i]) for i in common)
        groups = len({r["group"] for r in rows_t if r["id"] in ic})
        res.append(dict(model=m, task=t, terse=s1, cot=s2, terse_dir=rel(dt), cot_dir=rel(dc), n_terse=len(it), n_cot=len(ic), common=len(common),
                        groups=groups, n_sel_v2_strict=n_sel, shadowed_terse=[rel(x) for x in shadow.get((m, t, s1), [])],
                        shadowed_cot=[rel(x) for x in shadow.get((m, t, s2), [])]))
        print(json.dumps(res[-1]))

# 83-id set (extra_checks.py section B, code)
R = os.path.join(PROJ, "run-pilot-results")
S = {"p2e_direct (T=1.0)": "unzipped_S1/runs_S1/p2e/Qwen2.5-7B-Instruct__code__direct", "p2e_cot (T=1.0)": "unzipped_S1/runs_S1/p2e/Qwen2.5-7B-Instruct__code__cot",
     "p2a_direct (T=0.7)": "unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__code__direct", "reasoningpilot_cot (T=0.7)": "unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__code__cot"}
I = {k: set(ids_of(os.path.join(R, v))) for k, v in S.items()}
names = list(I)
print("CODE83 sizes", {k: len(v) for k, v in I.items()})
for a in range(4):
    for b in range(a + 1, 4):
        print("CODE83 overlap", names[a], "&", names[b], len(I[names[a]] & I[names[b]]))
allc = set.intersection(*I.values())
print("CODE83 all four", len(allc), "programs", len({i.rsplit('_l', 1)[0] for i in allc}))
p2e = I["p2e_direct (T=1.0)"]
print("CODE83 p2e programs", len({i.rsplit('_l', 1)[0] for i in p2e}), "example ids", sorted(p2e)[:3])
cfg = json.load(open(os.path.join(R, S["p2e_direct (T=1.0)"], "sample_config.json")))
print("CODE83 p2e cfg", {k: cfg.get(k) for k in ("n_steps", "n_steps_pool", "seed", "temperature", "ids_file", "cmd")})
for k in ("unzipped_S1/runs_S1/p2e/Qwen2.5-7B-Instruct__gsm8k__direct", "unzipped_S1/runs_S1/p2e/Qwen2.5-7B-Instruct__trivia__direct"):
    print("p2e", k.split("/")[-1], len(ids_of(os.path.join(R, k))))
