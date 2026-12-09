"""Tests of runs_combined/mechanism/conversion_analysis.py (amendment 7) on SYNTHETIC data only. No stored run is read or analysed; a guard checks that no result file exists.
Run: py -3.14 test_conversion_analysis.py"""
import hashlib, json, os, re, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "runs_combined", "mechanism")
sys.path[:0] = [HERE, M]
import exp1  # noqa: E402
import conversion_analysis as C  # noqa: E402

T, W = "T", "W"
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def rowset(ids, kt, kc, finish_c=None):
    rows_t = [{"id": i, "truth": T, "group": f"g{i}", "samples": [{"finish": "stop"}] * 16} for i in ids]
    rows_c = [{"id": i, "truth": T, "group": f"g{i}", "samples": [{"finish": (finish_c or {}).get((i, j), "stop")} for j in range(16)]} for i in ids]
    return rows_t, rows_c, kt, kc


# ------------------------------------------------------------------ 1. reachable / converted on hand-made items
def test_cell_definitions():
    sel_t = [W] * 16
    kt = {"A": sel_t, "B": sel_t, "C": sel_t, "D": sel_t, "E": sel_t, "F": [T] * 8 + [W] * 8, "G": sel_t}
    kc = {"A": [T] * 10 + [W] * 6,                       # reachable, strict plurality correct -> converted
          "B": [W] * 16,                                 # not reachable
          "C": [T] * 2 + [W] * 8 + ["Z"] * 6,            # reachable, plurality wrong
          "D": [T] * 8 + [None] * 8,                     # reachable, only 8 valid (< 12): cannot convert
          "E": [T] * 6 + [W] * 6 + [None] * 4,           # reachable, tie: not strict plurality
          "F": [T] * 16,                                 # not selected (terse not unanimous-wrong)
          "G": [T] + [W] * 15}                           # reachable by a single sample, plurality wrong
    A = C.build_cell(*rowset(list(kt), kt, kc, {("D", 12): "length", ("D", 15): "length"}))
    ix = {i: n for n, i in enumerate(A["ids"])}
    assert A["sel"].tolist() == [1, 1, 1, 1, 1, 0, 1]
    assert [bool(A["reach"][ix[i]]) for i in "ABCDEFG"] == [True, False, True, True, True, True, True]
    assert [bool(A["conv"][ix[i]]) for i in "ABCDEFG"] == [True, False, False, False, False, True, False]
    # selected A B C D E G (6); reachable A C D E G (5); converted A
    one = np.ones(7)
    assert abs(C.reach_share(A, one) - 5 / 6) < 1e-12, C.reach_share(A, one)          # selected A B C D E G -> 6, reachable A C D E G -> 5
    assert abs(C.conv_rate(A, one) - 1 / 5) < 1e-12                                    # converted A only, reachable 5
    assert A["n_cot"].tolist() == [16] * 7 and A["n_valid"][ix["D"]] == 8
    assert A["inv8"][ix["D"]] == 8 and A["trunc8"][ix["D"]] == 2                       # samples 9-16 of D: all None, two of them truncated
    # undefined when nothing is reachable
    only_b = C.build_cell(*rowset(["B"], {"B": sel_t}, {"B": [W] * 16}))
    assert np.isnan(C.conv_rate(only_b, np.ones(1))) and C.reach_share(only_b, np.ones(1)) == 0.0
    print("cell definitions ok")


def test_converted_matches_existing_vote_rule():
    rng = np.random.default_rng(5)
    alpha = [T, W, "Z", None]
    for _ in range(400):
        kc = [alpha[i] for i in rng.choice(4, 16, p=[0.4, 0.3, 0.1, 0.2])]
        A = C.build_cell(*rowset(["x"], {"x": [W] * 16}, {"x": kc}))
        v = exp1.item_vote(kc, T)
        assert bool(A["conv"][0]) == (v["correct"] and v["n_valid"] >= 12), kc
        assert bool(A["reach"][0]) == (T in kc)
        assert not A["conv"][0] or A["reach"][0]
    print("converted == strict plurality with >= 12 valid (item_vote) ok")


# ------------------------------------------------------------------ 2. synthetic ladders
def synth_cell(rng, n, p_reach, p_conv, p_low=0.0, p_sel=0.6):
    ids = [f"i{i}" for i in range(n)]
    kt, kc = {}, {}
    for i in ids:
        sel = rng.random() < p_sel
        kt[i] = [W] * 16 if sel else [T] * 16
        if sel and rng.random() < p_low:
            kc[i] = [None] * 10 + [W] * 6
        elif sel and rng.random() < p_reach:
            kc[i] = [T] * 12 + [W] * 4 if rng.random() < p_conv else [T] * 3 + [W] * 13
        else:
            kc[i] = [W] * 16
    return C.build_cell(*rowset(ids, kt, kc))


def synth_cells(seed, spec, n=160, sty_list=(C.STY, C.STY_TRIVIA_DEFAULT)):
    """spec[fam][rung] = (p_reach, p_conv); rung in computing / trivia / popqa."""
    rng = np.random.default_rng(seed)
    cells = {}
    for sty in sty_list:
        for fam in C.FAMS:
            for t, s in sty[fam].items():
                rung = "computing" if t in C.COMPUTING else t
                cells.setdefault((fam, t, s), synth_cell(rng, n, *spec[fam][rung]))
    return cells


def labels(spec, seed=1, boot=200):
    cells = synth_cells(seed, spec)
    R = C.cell_draws(cells, C.STY, boot, np.random.default_rng(C.SEED))
    return C.decide(R)


def test_labels():
    both = {"computing": (0.95, 0.9), "trivia": (0.95, 0.4), "popqa": (0.95, 0.1)}
    r = labels({"Qwen2.5": both, "Llama": both})
    assert r["G_conv (computing - TriviaQA)"]["label"] == C.DOMAIN and r["G_tp (TriviaQA - PopQA)"]["label"] == C.DOMAIN, r
    flat = {"computing": (0.9, 0.5), "trivia": (0.9, 0.5), "popqa": (0.9, 0.5)}
    r = labels({"Qwen2.5": flat, "Llama": flat})
    assert all(v["label"] == C.LADDER for v in r.values()), r
    # pooled lower bound > 0 but Llama's point estimate is negative -> ladder
    q = {"computing": (0.95, 1.0), "trivia": (0.95, 0.1), "popqa": (0.95, 0.1)}
    l_ = {"computing": (0.95, 0.4), "trivia": (0.95, 0.6), "popqa": (0.95, 0.1)}
    r = labels({"Qwen2.5": q, "Llama": l_}, seed=2)
    g = r["G_conv (computing - TriviaQA)"]
    assert g["pooled_ci"][0] > 0 and g["families"]["Llama"]["point"] < 0 and g["label"] == C.LADDER, g
    # a cell with no reachable item -> not evaluable
    dead = {"computing": (0.95, 0.9), "trivia": (0.0, 0.0), "popqa": (0.95, 0.1)}
    r = labels({"Qwen2.5": dead, "Llama": dead})
    assert r["G_conv (computing - TriviaQA)"]["label"] == C.NOT_EVAL and r["G_tp (TriviaQA - PopQA)"]["label"] == C.NOT_EVAL, r
    # rule table, directly
    L = C.label_gap
    assert L(10.0, [1.0, 20.0], {"a": 5.0, "b": 3.0}) == C.DOMAIN
    assert L(10.0, [0.0, 20.0], {"a": 5.0, "b": 3.0}) == C.LADDER            # lower bound must be > 0
    assert L(10.0, [1.0, 20.0], {"a": 5.0, "b": 0.0}) == C.LADDER            # point estimate must be > 0
    assert L(10.0, [1.0, 20.0], {"a": 5.0, "b": -2.0}) == C.LADDER
    assert L(float("nan"), [float("nan")] * 2, {"a": 1.0, "b": 1.0}) == C.NOT_EVAL
    print("labels ok")


def test_bootstrap():
    spec = {"computing": (0.9, 0.7), "trivia": (0.9, 0.4), "popqa": (0.9, 0.2)}
    cells = synth_cells(3, {"Qwen2.5": spec, "Llama": spec}, n=120)
    a = C.cell_draws(cells, C.STY, 100, np.random.default_rng(C.SEED))
    b = C.cell_draws(cells, C.STY, 100, np.random.default_rng(C.SEED))
    c = C.cell_draws(cells, C.STY, 100, np.random.default_rng(C.SEED + 1))
    for f in C.FAMS:
        for t in C.TASKS:
            for k in C.STATS:
                assert np.array_equal(a[f]["draws"][t][k], b[f]["draws"][t][k], equal_nan=True)
    assert not np.array_equal(a["Llama"]["draws"]["code"]["conv"], c["Llama"]["draws"]["code"]["conv"], equal_nan=True)
    # the point value lies inside its own bootstrap interval; the pooled value is the mean of the two models
    V = C.rung_values(a, "conv")
    for r in ("computing", "trivia", "popqa"):
        lo, hi = np.nanpercentile(V["pooled"][r][1], [2.5, 97.5])
        assert lo <= V["pooled"][r][0] <= hi
        assert abs(V["pooled"][r][0] - (V["Qwen2.5"][r][0] + V["Llama"][r][0]) / 2) < 1e-12
    # computing is the macro-average of the five tasks
    p = a["Qwen2.5"]["point"]
    assert abs(V["Qwen2.5"]["computing"][0] - np.mean([p[t]["conv"] for t in C.COMPUTING])) < 1e-12
    # weights: resampling by group; a group of two items is drawn as a unit
    A = {"sel": np.ones(4), "g": np.array([0, 0, 1, 1])}
    w = C.boot_weights(A, np.random.default_rng(0))
    assert w[0] == w[1] and w[2] == w[3] and w.sum() == 4
    print("bootstrap ok")


# ------------------------------------------------------------------ 3. abstention and exclusion
def fate_cell(items):
    """items: list of (ctrl_fate, cot_fate, inv8, ctrl_inv8, trunc8) of SELECTED items."""
    n = len(items)
    F = C.FATES.index
    return {"ids": list(range(n)), "sel": np.ones(n), "ctrl": np.array([F(i[0]) for i in items]), "cot": np.array([F(i[1]) for i in items]), "reach": np.zeros(n), "conv": np.zeros(n),
            "n_cot": np.full(n, 16.0), "n_valid": np.full(n, 16.0), "n8": np.full(n, 8.0), "inv8": np.array([i[2] for i in items], dtype=float),
            "ctrl_inv8": np.array([i[3] for i in items], dtype=float), "trunc8": np.array([i[4] for i in items], dtype=float), "g": np.arange(n)}


def test_abstention_table():
    A = fate_cell([("still_uw", "maj_correct", 0, 0, 0), ("still_uw", "low_valid", 6, 0, 4), ("still_uw", "mixed_wrong", 2, 0, 1), ("still_uw", "still_uw", 1, 0, 0)])
    t = C.abstention_table(A)
    assert t["broken"]["items"] == 3 and t["broken"]["low_valid_items"] == 1 and t["broken"]["samples_9_16"] == 24
    assert abs(t["broken"]["unparseable_share"] - 100 * 8 / 24) < 1e-9 and abs(t["broken"]["truncated_share"] - 100 * 5 / 24) < 1e-9
    assert t["not_broken"]["items"] == 1 and abs(t["not_broken"]["unparseable_share"] - 12.5) < 1e-9
    one = np.ones(4)
    assert C.broken(A, one) == (4 - 1) / 4 and C.repaired(A, one) == 1 / 4                       # control still_uw 4/4, cot still_uw 1/4
    assert abs(C.broken(A, one, C.finished_mask(A)) - 2 / 3) < 1e-12                           # finished-only drops the low_valid item
    assert C.parsed_mask(A).tolist() == [1, 0, 0, 0]
    print("abstention table ok")


def ladder_cells(trivia_items, comp_items, popqa_items):
    cells = {}
    for fam in C.FAMS:
        for t, s in C.STY[fam].items():
            cells[(fam, t, s)] = fate_cell(comp_items if t in C.COMPUTING else trivia_items if t == "trivia" else popqa_items)
    return cells


def test_exclusion_flag():
    mc = ("still_uw", "maj_correct", 0, 0, 0)
    low = ("still_uw", "low_valid", 7, 0, 5)
    other = ("still_uw", "mixed_wrong", 0, 0, 0)
    # trivia repaired 0.5 of all selected (5 low_valid), 1.0 of finished; computing 0.8; PopQA 0.6 -> trivia jumps above computing when low_valid are dropped
    cells = ladder_cells([mc] * 5 + [low] * 5, [mc] * 8 + [other] * 2, [mc] * 6 + [other] * 4)
    E = C.exclusion_table(cells, C.STY)
    assert E["ladder"]["Qwen2.5|all selected|repaired"]["order"] == ["computing", "popqa", "trivia"]
    assert E["ladder"]["Qwen2.5|finished-only|repaired"]["order"] == ["trivia", "computing", "popqa"]
    assert any(f.startswith("LADDER ORDER CHANGES: Qwen2.5, repaired, finished-only") for f in E["flags"]) and any("Llama" in f for f in E["flags"])
    # nothing unparseable anywhere: no flag at all
    clean = ladder_cells([mc] * 6 + [other] * 4, [mc] * 8 + [other] * 2, [mc] * 3 + [other] * 7)
    E = C.exclusion_table(clean, C.STY)
    assert E["flags"] == [] and E["ladder"]["Llama|fully parsed|broken"]["order"] == E["ladder"]["Llama|all selected|broken"]["order"]
    # cell order helpers
    assert C.ladder_order({"computing": 0.2, "trivia": 0.5, "popqa": float("nan")}) == ("trivia", "computing", "popqa")
    assert C.ladder_order({"computing": 0.5, "trivia": 0.5, "popqa": 0.1}) == ("computing", "trivia", "popqa")
    print("exclusion flags ok")


# ------------------------------------------------------------------ 4. settings audit
def cfg(model="Qwen/Qwen2.5-7B-Instruct", task="trivia", style="direct", T_=0.7, k=16, mt=None, sha=None, **extra):
    c = {"model": model, "task": task, "prompt_style": style, "temperature": T_, "k": k, "max_tokens": 0, "max_tokens_used": mt if mt is not None else exp1.STYLE_MAX_TOKENS.get(style) or exp1.MAX_TOKENS[task],
         "seed": 0, "backend": "vllm"}
    if sha:
        c["exp1_sha256"] = sha
    return {**c, **extra}


def test_settings():
    clean = [("a", cfg(style="direct")), ("b", cfg(style="cot")), ("c", cfg("meta-llama/Llama-3.1-8B-Instruct", style="direct")), ("d", cfg("meta-llama/Llama-3.1-8B-Instruct", style="cot")),
             ("e", cfg("Qwen/Qwen3-8B", style="direct_think")), ("f", cfg("Qwen/Qwen3-8B", style="direct_nothink"))]
    rows = C.settings_rows(clean)
    assert [r["arm"] for r in rows] == ["terse", "CoT", "terse", "CoT", "terse, thinking on", "terse, thinking off"]
    assert all(r["top_p"] == "not stored" for r in rows) and rows[0]["template_id"] == "trivia/direct"
    assert C.settings_flags(rows) == [], C.settings_flags(rows)          # 96 vs 1024 new tokens between the arms is by design
    assert C.settings_rows([("a", cfg(sha="ab" * 32))])[0]["template_id"] == "trivia/direct@abababab"
    bad = C.settings_flags(C.settings_rows([("a", cfg(style="direct")), ("b", cfg(style="cot", T_=1.0)), ("c", cfg("meta-llama/Llama-3.1-8B-Instruct", style="direct", k=8)),
                                            ("d", cfg(style="direct", mt=50)), ("e", cfg(style="direct", sha="1" * 64)), ("f", cfg(style="direct", sha="2" * 64))]))
    txt = "\n".join(bad)
    for needle in ("temperature 1.0 != 0.7", "K 8 != 16", "max new tokens 50 != expected 96", "temperature differs between the terse and CoT arms", "more than one exp1.py hash",
                   "different max_new_tokens", "the two models differ in (temperature, K)"):
        assert needle in txt, (needle, bad)
    assert C.expected_max_tokens(cfg(task="code", style="default")) == exp1.MAX_TOKENS["code"] and C.expected_max_tokens({**cfg(), "max_tokens": 200}) == 200
    print("settings audit ok")


# ------------------------------------------------------------------ 5. end to end on synthetic cells, markdown, determinism
def test_end_to_end():
    spec = {"computing": (0.9, 0.8), "trivia": (0.9, 0.4), "popqa": (0.9, 0.2)}
    cells = synth_cells(7, {"Qwen2.5": spec, "Llama": spec}, n=100)
    cfgs = [("run/a", cfg(style="direct")), ("run/b", cfg(style="cot"))]
    r1, r2 = C.analyse(cells, cfgs, boot=40), C.analyse(cells, cfgs, boot=40)
    j = lambda r: json.dumps(r, sort_keys=True, default=lambda o: o.tolist())
    assert j(r1) == j(r2)
    md = C.to_md(r1)
    for needle in ("## B. Decision", "## A. Per model and task", "## C. Abstention audit", "## D. Settings audit", C.DOMAIN, "top-p is not stored", "ladder order"):
        assert needle in md, needle
    assert len(r1["A_rows"]) == 14 and len(r1["sample_counts"]) == 14 and set(r1["B"]) == {"G_conv (computing - TriviaQA)", "G_tp (TriviaQA - PopQA)"}
    assert all(v["total"] == 16 * v["selected"] for v in r1["sample_counts"].values())
    print("end to end ok")


# ------------------------------------------------------------------ 6. amendment text, hash gate, frozen files, no real result
def test_amendment_and_gate():
    md = open(os.path.join(M, C.AMENDMENT), encoding="utf-8").read()
    for needle in (C.DOMAIN, C.LADDER, C.NOT_EVAL, "descriptive and not causal", "2,000 draws", "generator seed 1", "strict plurality", "0.75 × K = 12", "Qwen3-8B has no chain-of-thought arm",
                   "lower 95% CI bound of the pooled gap is > 0", "positive point estimate", "no refusal detector", "not stored", "exploratory", "mean of the two models"):
        assert needle in md, needle
    assert C.BOOT == 2000 and C.SEED == 1 and C.MIN_VALID_FRACTION == 0.75 and C.REF_TEMPERATURE == 0.7 and C.REF_K == 16
    assert "| CRUXEval | `default` | `direct` |" in md and "| PopQA | `default` | `direct` |" in md and "| TriviaQA | `direct` (primary)" in md
    # the hash gate: stops when the files are missing or differ, passes when they agree
    old = C.HERE
    try:
        with tempfile.TemporaryDirectory() as d:
            C.HERE = d
            try:
                C.check_amendment()
                raise AssertionError("gate did not stop")
            except SystemExit as e:
                assert "must both exist" in str(e)
            open(os.path.join(d, C.AMENDMENT), "wb").write(b"rules")
            open(os.path.join(d, C.AMENDMENT_SHA), "w").write("sha256: " + "0" * 64 + "\n")
            try:
                C.check_amendment()
                raise AssertionError("gate did not stop")
            except SystemExit as e:
                assert "mismatch" in str(e)
            open(os.path.join(d, C.AMENDMENT_SHA), "w").write("file: x\nsha256: " + hashlib.sha256(b"rules").hexdigest() + "\n")
            assert C.check_amendment() == hashlib.sha256(b"rules").hexdigest()
    finally:
        C.HERE = old
    # the frozen analysis scripts are byte-identical to their latest recorded hashes
    rec = open(os.path.join(M, "ANALYSIS_SCRIPTS.sha256.txt"), encoding="utf-8").read()
    for name in ("third_family_analysis.py", "recognition_analysis.py", "mixed_analysis.py", "mixed_audit.py", "lcb_analysis.py"):
        last = re.findall(r"^([0-9a-f]{64})\s+runs_combined/mechanism/" + re.escape(name), rec, re.M)[-1]
        assert fsha(os.path.join(M, name)) == last, name
    # the freeze records: the real amendment matches its recorded hash and the script is the recorded one
    assert C.check_amendment() == fsha(os.path.join(M, C.AMENDMENT))
    assert fsha(os.path.join(M, "conversion_analysis.py")) in rec
    # no result of this analysis exists (it must not have been run on the stored data)
    for f in ("RESULTS_CONVERSION.md", "RESULTS_CONVERSION.json"):
        assert not os.path.exists(os.path.join(M, f)), f
    src = open(os.path.join(M, "conversion_analysis.py"), encoding="utf-8").read()
    assert "json.dump(" in src and src.count("open(") >= 1 and "__main__" in src and "check_amendment()" in src.split("def main")[1]
    print("amendment text, hash gate, frozen files, no result file ok")


# ------------------------------------------------------------------ 7. loader and main() glue on fake runs (parsers replaced; nothing real is read)
def test_loader_and_main():
    calls = []
    rows_for = {}

    def fake_rows(seed):
        r = np.random.default_rng(seed)
        out_t, out_c = [], []
        for i in range(30):
            sel = r.random() < 0.6
            kt = [W] * 16 if sel else [T] * 16
            kc = [T] * 12 + [W] * 4 if (sel and r.random() < 0.5) else [W] * 16
            out_t.append({"id": f"i{i}", "truth": T, "group": f"g{i}", "keys": kt, "samples": [{"finish": "stop"}] * 16})
            out_c.append({"id": f"i{i}", "truth": T, "group": f"g{i}", "keys": kc, "samples": [{"finish": "stop"}] * 16})
        return out_t, out_c

    pairs, n = [], 0
    for model in ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct", "Qwen3-8B"):
        for t in C.TASKS:
            for style in {"direct", "default"}:
                n += 1
                rt, rc = fake_rows(n)
                rows_for[(model, t, style)] = (rt, rc)
                pairs.append((model, t, style, ("d", {"task": t}, rt), ("d", {"task": t}, rc)))
    old = (exp1._discover_runs, exp1._terse_cot_pairs, exp1._keys_for, exp1._maybe_alias_map)
    exp1._discover_runs = lambda roots: ["loaded"]
    exp1._terse_cot_pairs = lambda loaded: pairs
    exp1._maybe_alias_map = lambda l: None

    def keys_for(rows, task, lenient, am, rule=None, judge=None):
        calls.append((task, judge is not None))
        return {r["id"]: r["keys"] for r in rows}

    exp1._keys_for = keys_for
    try:
        cells = C.load_cells(["root"], {"q": {"x"}})
        assert set(cells) == {(f, t, s) for sty in (C.STY, C.STY_TRIVIA_DEFAULT) for f in C.FAMS for t, s in sty[f].items()} and len(cells) == 15
        assert all(j == (t in ("trivia", "popqa")) for t, j in calls), "the judge must be used for TriviaQA and PopQA only"
        assert not any(k[0] == "Qwen3" for k in cells)
        rt, rc = rows_for[("Llama-3.1-8B-Instruct", "popqa", "direct")]
        assert cells[("Llama", "popqa", "direct")]["ids"] == [r["id"] for r in rt]          # the right pair was used
        # main(): gate, judge map, configs, markdown and json written; the cells are the fake ones
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "runA"))
            json.dump(cfg(style="direct"), open(os.path.join(d, "runA", "sample_config.json"), "w"))
            open(os.path.join(d, "roots.txt"), "w").write(os.path.join(d, "runA"))
            json.dump({"verdicts": {"q1": {"paris": "correct", "rome": "incorrect"}}}, open(os.path.join(d, "judge.json"), "w"))
            assert C.load_judge(os.path.join(d, "judge.json")) == {"q1": {"paris"}}
            assert [x[1]["task"] for x in C.load_configs([os.path.join(d, "runA")])] == ["trivia"]
            open(os.path.join(d, C.AMENDMENT), "wb").write(b"rules")
            open(os.path.join(d, C.AMENDMENT_SHA), "w").write("sha256: " + hashlib.sha256(b"rules").hexdigest() + "\n")
            oldh, oldargv = C.HERE, sys.argv
            C.HERE = d
            sys.argv = ["x", "--judge_cache", os.path.join(d, "judge.json"), "--roots_file", os.path.join(d, "roots.txt"), "--boot", "20", "--out_md", os.path.join(d, "out.md")]
            try:
                import contextlib, io
                with contextlib.redirect_stdout(io.StringIO()):
                    C.main()
            finally:
                C.HERE, sys.argv = oldh, oldargv
            assert "## B. Decision" in open(os.path.join(d, "out.md"), encoding="utf-8").read()
            assert json.load(open(os.path.join(d, "out.json")))["amendment7_sha256"] == hashlib.sha256(b"rules").hexdigest()
    finally:
        exp1._discover_runs, exp1._terse_cot_pairs, exp1._keys_for, exp1._maybe_alias_map = old
    assert not os.path.exists(os.path.join(M, "RESULTS_CONVERSION.md"))
    print("loader and main glue ok")


if __name__ == "__main__":
    for fn in (test_cell_definitions, test_converted_matches_existing_vote_rule, test_labels, test_bootstrap, test_abstention_table, test_exclusion_flag, test_settings, test_end_to_end, test_amendment_and_gate, test_loader_and_main):
        fn()
    print("ALL CONVERSION ANALYSIS TESTS PASSED")
