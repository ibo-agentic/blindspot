"""EXPLORATORY (not preregistered). Shared loader for the review analyses A-M (notes/REVIEW_ANALYSES_EXPLORATORY.md). Read-only: reads the stored runs, writes nothing but
the cache pickle under %TEMP%. No GPU. Uses the Result 1 code unchanged: exp1._discover_runs / _keys_for / _fate / _selected / split_half_arrays / regress_stats and the frozen
conversion_analysis.py (imported read-only). Main grader: strict for computing tasks; for TriviaQA / PopQA BOTH v2 (no judge) and v2+judge (Llama-3.1-8B judge cache).

Bootstrap convention of Result 1 (exp1.regress_stats): groups resampled with replacement, the selection is re-applied inside every resample, percentile 95% CI, numpy default_rng(seed)
with one rng.integers(0, ng, ng) per draw. Result 1 used 500 draws (TriviaQA / PopQA, item groups) or 1000 (computing, `group`); here 10,000 draws, seed 0."""
import json, math, os, pickle, sys, tempfile
from collections import Counter
import numpy as np

sys.dont_write_bytecode = True
PROJ = r"C:\projects\blindspot"
MECH = os.path.join(PROJ, "runs_combined", "mechanism")
for p in (PROJ, MECH):
    if p not in sys.path:
        sys.path.insert(0, p)
import exp1  # noqa: E402
import conversion_analysis as CA  # noqa: E402  (frozen; read-only)

# the dataset loaders re-read the dataset on every call; memoise (same data, same order) so that the alias maps are built once per run
_memo = {}
for _name in list(exp1._DATASET_LOADERS):
    def _wrap(_f=exp1._DATASET_LOADERS[_name], _n=_name):
        if _n not in _memo:
            _memo[_n] = _f()
        return _memo[_n]
    exp1._DATASET_LOADERS[_name] = _wrap

BOOT, SEED = 10000, 0
FACT = ("trivia", "popqa")
COMPUTING = ("code", "strings", "lists", "gsm8k", "cruxeval")
FATES = exp1.FATES
UW, MW, MC, LOW = (FATES.index(f) for f in ("still_uw", "mixed_wrong", "maj_correct", "low_valid"))
CACHE = r"C:\Users\Ibo\AppData\Local\Temp\claude\ea9c442d3f25d348\90fce6ea-2392-436b-998a-88c1f3fe1ea8\scratchpad\review_world_cache.pkl"
JC_LLAMA = os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")
JC_QWEN3 = os.path.join(PROJ, "runs_combined", "qwen3_full", "A", "runs_QWEN3_FULL_A", "judge", "judge_cache.json")
rel = lambda p: os.path.relpath(p, PROJ).replace("\\", "/")

# Result 1 cells (model, task, terse style, cot style); the 3 Qwen3 pairs are thinking OFF -> ON, not a CoT prompt
CELLS = [
    ("Llama-3.1-8B-Instruct", "code", "direct", "cot"), ("Qwen2.5-7B-Instruct", "code", "default", "cot"), ("Qwen2.5-7B-Instruct", "code", "direct", "cot"),
    ("Llama-3.1-8B-Instruct", "strings", "direct", "cot"), ("Qwen2.5-7B-Instruct", "strings", "direct", "cot"),
    ("Llama-3.1-8B-Instruct", "lists", "direct", "cot"), ("Qwen2.5-7B-Instruct", "lists", "direct", "cot"),
    ("Llama-3.1-8B-Instruct", "gsm8k", "direct", "cot"), ("Qwen2.5-7B-Instruct", "gsm8k", "default", "cot"), ("Qwen2.5-7B-Instruct", "gsm8k", "direct", "cot"),
    ("Llama-3.1-8B-Instruct", "cruxeval", "direct", "cot"), ("Qwen2.5-7B-Instruct", "cruxeval", "default", "cot"),
    ("Llama-3.1-8B-Instruct", "trivia", "direct", "cot"), ("Qwen2.5-7B-Instruct", "trivia", "default", "cot"), ("Qwen2.5-7B-Instruct", "trivia", "direct", "cot"),
    ("Llama-3.1-8B-Instruct", "popqa", "direct", "cot"), ("Qwen2.5-7B-Instruct", "popqa", "default", "cot"),
    ("Qwen3-8B", "code", "direct_nothink", "direct_think"), ("Qwen3-8B", "gsm8k", "direct_nothink", "direct_think"), ("Qwen3-8B", "trivia", "direct_nothink", "direct_think"),
]
MAIN = [c for c in CELLS if not c[0].startswith("Qwen3")]            # CoT-prompt cells used by A, B, D, J, K, L, M
ORDER = {"code": 0, "strings": 1, "lists": 2, "gsm8k": 3, "cruxeval": 4, "trivia": 5, "popqa": 6}


def graders(task):
    return ("v2", "v2+judge") if task in FACT else ("strict",)


def fam(m):
    return CA.FAM(m)


# ------------------------------------------------------------------ loading
_RUNS = {}


def runs():
    """{(model, task, style): (dir, cfg, rows)} first-root-wins, as exp1._terse_cot_pairs / cmd_regress; roots = phase2/roots.txt (+ the Qwen3 full runs)."""
    if _RUNS:
        return _RUNS
    roots = [os.path.join(PROJ, r) for r in open(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")).read().split()]
    roots += [os.path.join(PROJ, "runs_combined", "qwen3_full", "A", "runs_QWEN3_FULL_A"), os.path.join(PROJ, "runs_combined", "qwen3_full", "B", "runs_QWEN3_FULL_B")]
    for root, d, cfg, rows in exp1._discover_runs(roots):
        key = (cfg["model"].split("/")[-1], cfg["task"], cfg.get("prompt_style") or "default")
        if key not in _RUNS and cfg.get("k", 16) >= 16:
            _RUNS[key] = (d, cfg, rows)
    return _RUNS


_JM = {}


def judge_map(model):
    """Llama judge cache (Llama / Qwen2.5 answers); Qwen3: union with the Qwen3 cache, as the amendment-8 audit code."""
    if model not in _JM:
        jm = {}
        for p in ([JC_LLAMA] + ([JC_QWEN3] if model.startswith("Qwen3") else [])):
            if os.path.exists(p):
                for q, d in json.load(open(p, encoding="utf-8"))["verdicts"].items():
                    jm.setdefault(q, set()).update(a for a, v in d.items() if v == "correct")
        _JM[model] = jm
    return _JM[model]


_KEYS = {}
_AM = {}
if os.path.exists(CACHE):                       # graded keys are saved after every run so that later scripts do not re-grade (CruxEval grading executes code, slow)
    _KEYS.update(pickle.load(open(CACHE, "rb")))


def _save():
    tmp = CACHE + ".tmp"
    pickle.dump(_KEYS, open(tmp, "wb"))
    os.replace(tmp, CACHE)


def keys(m, t, s, grader):
    """{id: [key of each of the 16 samples]} (None = invalid / truncated) under `grader`; same call as conversion_analysis.load_cells."""
    k = (m, t, s, grader)
    if k not in _KEYS:
        print("  grading", k, flush=True)
        d, cfg, rows = runs()[(m, t, s)]
        j = judge_map(m) if grader == "v2+judge" else None
        if (m, t, s) not in _AM:
            _AM[(m, t, s)] = exp1._maybe_alias_map([("", "", cfg, rows)])
        _KEYS[k] = exp1._keys_for(rows, t, False, _AM[(m, t, s)], judge=j)
        _save()
    return _KEYS[k]


class Cell:
    """One Result 1 cell under one grader: common items of the terse and CoT runs, truth, bootstrap groups and the 16 keys of both arms."""

    def __init__(self, m, t, s1, s2, grader):
        (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) = runs()[(m, t, s1)], runs()[(m, t, s2)]
        self.m, self.t, self.s1, self.s2, self.grader = m, t, s1, s2, grader
        self.dir_t, self.dir_c = rel(dt), rel(dc)
        self.n_terse_items, self.n_cot_items = len(rows_t), len(rows_c)
        self.kt, self.kc = keys(m, t, s1, grader), keys(m, t, s2, grader)
        cmap = {r["id"]: r for r in rows_c}
        self.rows_t = {r["id"]: r for r in rows_t}
        self.rows_c = cmap
        self.ids = [r["id"] for r in rows_t if r["id"] in cmap]
        self.truth = {r["id"]: r["truth"] for r in rows_t}
        grp = {r["id"]: r["group"] for r in rows_t}
        # Result 1 grouping: fact tasks = item bootstrap (np.arange, exp1._split_half_block); computing = `group` (cmd_regress)
        self.g = np.arange(len(self.ids)) if t in FACT else np.unique([grp[i] for i in self.ids], return_inverse=True)[1]
        self.sel, self.ctrl, self.cot = exp1.split_half_arrays(self.kt, self.kc, self.truth, self.ids, "b")

    def name(self):
        return f"{self.m.split('-')[0]} {self.t} ({self.s1})"


_CELLS = {}


def cell(m, t, s1, s2, grader):
    k = (m, t, s1, s2, grader)
    if k not in _CELLS:
        _CELLS[k] = Cell(*k)
    return _CELLS[k]


# ------------------------------------------------------------------ bootstrap
def weights(g, n_boot=BOOT, seed=SEED):
    """(n_boot, n_items) resampling weights; the same rng sequence as exp1.regress_stats (one rng.integers(0, ng, ng) per draw)."""
    ng = int(np.max(g)) + 1
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, len(g)), dtype=np.float32)
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, ng, size=ng), minlength=ng)[g]
    return W


def pct(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    return [float("nan")] * 2 if len(v) == 0 else [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def wm(W, v):
    """W @ v in float64 (W is float32 to keep 10,000 x n_items small)."""
    return (W @ np.asarray(v, dtype=np.float32)).astype(np.float64)


def share_diff(W, sel, a, b):
    """Weighted share among `sel` of indicator a minus indicator b (Result 1 convention: the selection is re-applied inside each draw).
    Returns (n_selected, point, [lo, hi], draws)."""
    sel, a, b = (np.asarray(x, dtype=float) for x in (sel, a, b))
    n1 = float(sel.sum())
    if n1 == 0:
        return 0, float("nan"), [float("nan")] * 2, np.full(W.shape[0], np.nan)
    pt = float((sel * (a - b)).sum() / n1)
    den = wm(W, sel)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = wm(W, sel * (a - b)) / den
    d[den == 0] = np.nan
    return int(n1), pt, pct(d), d


def ratio(W, num, den):
    """sum(w * num) / sum(w * den): point, CI, n (den count) and draws."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    d0 = float(den.sum())
    pt = float(num.sum() / d0) if d0 > 0 else float("nan")
    dd = wm(W, den)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = wm(W, num) / dd
    r[dd == 0] = np.nan
    return pt, pct(r), int(d0), r


def fate_effect(c, sel, ctrl_f, cot_f, W):
    """Per fate: control share, CoT share, CoT - control with CI among the selected items (the Result 1 quantity), from the fate arrays."""
    out = {}
    for k, f in enumerate(FATES):
        n, e, ci, _ = share_diff(W, sel, (np.asarray(cot_f) == k), (np.asarray(ctrl_f) == k))
        out[f] = {"effect": e, "ci": ci, "control": float(np.asarray(sel * (np.asarray(ctrl_f) == k)).sum() / max(1, sel.sum())), "cot": float(np.asarray(sel * (np.asarray(cot_f) == k)).sum() / max(1, sel.sum()))}
    out["n"] = int(np.asarray(sel).sum())
    return out


def fmt(x, d=1):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.{d}f}"


def fmt_ci(ci, d=1):
    return f"[{fmt(ci[0], d)}, {fmt(ci[1], d)}]"


def pc(x, d=1):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}"
