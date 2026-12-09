"""Tests of runs_combined/mechanism/conversion_bins_exploratory.py (EXPLORATORY) on synthetic data only. Run: py -3.14 test_conversion_bins.py"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "runs_combined", "mechanism")
sys.path[:0] = [HERE, M]
import conversion_analysis as C  # noqa: E402
import conversion_bins_exploratory as B  # noqa: E402

T, W = "T", "W"


def cell_from_counts(counts, n_not_selected=0):
    ids = [f"i{k}" for k in range(len(counts) + n_not_selected)]
    kt = {i: ([W] * 16 if k < len(counts) else [T] * 16) for k, i in enumerate(ids)}
    kc = {i: ([T] * c + [W] * (16 - c) if k < len(counts) else [T] * 16) for k, (i, c) in enumerate(zip(ids, list(counts) + [16] * n_not_selected))}
    rows_t = [{"id": i, "truth": T, "group": f"g{i}", "samples": [{"finish": "stop"}] * 16} for i in ids]
    rows_c = [{"id": i, "truth": T, "group": f"g{i}", "samples": [{"finish": "stop"}] * 16} for i in ids]
    return B.build_cell(rows_t, rows_c, kt, kc)


def test_bins_and_stats():
    assert [B.bin_of(n) for n in (0, 1, 2, 3, 5, 6, 9, 10, 16)] == [-1, 0, 0, 1, 1, 2, 2, 3, 3]
    A = cell_from_counts([0, 1, 2, 4, 6, 9, 9, 10, 16], n_not_selected=3)       # c >= 9 converts (16 valid, the rest wrong); 0 is not reachable
    s = B.cell_stats(A, np.ones(len(A["sel"])))
    assert s["n"] == 8 and [s[f"n_{b}"] for b in B.BIN_NAMES] == [2, 1, 3, 2]                            # reachable selected items only
    assert abs(sum([s[f"share_{b}"] for b in B.BIN_NAMES]) - 1) < 1e-12 and [s[f"share_{b}"] for b in B.BIN_NAMES] == [2 / 8, 1 / 8, 3 / 8, 2 / 8]
    assert [s[f"conv_{b}"] for b in B.BIN_NAMES] == [0.0, 0.0, 2 / 3, 1.0]                                   # bin 6-9: only the two items with 9 correct convert
    assert [s["q25"], s["median"], s["q75"]] == [float(np.percentile([1, 2, 4, 6, 9, 9, 10, 16], q)) for q in (25, 50, 75)]
    # weights repeat items (a bootstrap draw)
    w = np.zeros(len(A["sel"])); w[1] = 3
    s2 = B.cell_stats(A, w)
    assert s2["n"] == 3 and [s2[f"n_{b}"] for b in B.BIN_NAMES] == [3, 0, 0, 0] and np.isnan(s2["conv_3-5"]) and [s2["q25"], s2["median"], s2["q75"]] == [1.0, 1.0, 1.0]
    assert B.wmedian(np.array([1.0, 5.0]), np.array([1, 3])) == 5.0 and np.isnan(B.wmedian(np.array([1.0]), np.array([0])))
    # reachable <=> count >= 1 is asserted when the counts are added
    bad = cell_from_counts([3, 5]); bad["reach"][0] = 0.0
    try:
        B.add_counts(bad, {i: [W] * 16 for i in bad["ids"]}, {i: [T] * 3 + [W] * 13 for i in bad["ids"]})
        raise AssertionError("inconsistent counts accepted")
    except AssertionError as e:
        assert "disagree" in str(e)
    print("bins and cell statistics ok")


def synth(seed, spec, n=120):
    rng = np.random.default_rng(seed)
    cells = {}
    for fam in C.FAMS:
        for t, s in C.STY[fam].items():
            rung = "computing" if t in C.COMPUTING else t
            lo, hi = spec[rung]
            cells[(fam, t, s)] = cell_from_counts(rng.integers(lo, hi + 1, n), n_not_selected=5)
    return cells


def test_pooled_and_marks():
    cells = synth(1, {"computing": (8, 16), "trivia": (1, 12), "popqa": (1, 3)})
    r = B.analyse(cells, boot=60)
    r2 = B.analyse(cells, boot=60)
    j = lambda x: json.dumps(x, sort_keys=True, default=lambda o: o.tolist())
    assert j(r) == j(r2) and r["exploratory"] is True
    P = r["pooled"]
    # pooled share over the four bins sums to 1 for every rung; computing sits in the top bins, popqa in the bottom one
    for rung in B.RUNGS:
        assert abs(sum(P[rung][f"share_{b}"]["value"] for b in B.BIN_NAMES) - 1) < 1e-9
    assert P["computing"]["share_10-16"]["value"] > P["trivia"]["share_10-16"]["value"] > P["popqa"]["share_10-16"]["value"] == 0.0
    assert P["computing"]["median"]["value"] > P["trivia"]["median"]["value"] > P["popqa"]["median"]["value"]
    # pooled value = mean of the models; the gap is the difference of pooled values
    g = r["gaps"]["computing - trivia"]["conv_6-9"]
    assert abs(g["value"] - (P["computing"]["conv_6-9"]["value"] - P["trivia"]["conv_6-9"]["value"])) < 1e-9
    # popqa has no item above 3 correct: its high bins are marked, and so is a gap that uses it
    assert B.marked(r, "popqa", 3) and B.marked(r, "popqa", 2) and not B.marked(r, "computing", 3)
    md = B.to_md(r)
    for needle in ("EXPLORATORY", "Not a frozen rule", "†", "## 5. Within-bin gaps", "## 4. Pooled: conversion rate inside each bin"):
        assert needle in md, needle
    src = open(os.path.join(M, "conversion_bins_exploratory.py"), encoding="utf-8").read()
    assert "EXPLORATORY" in src.split('"""')[1] and not os.path.exists(os.path.join(M, "RESULTS_CONVERSION_BINS_EXPLORATORY.md"))
    print("pooled values, marks and markdown ok")


def test_wpct_matches_numpy():
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(1, 12))
        v, w = rng.integers(0, 17, n).astype(float), rng.integers(0, 4, n)
        for q in (25, 50, 75):
            got = B.wpct(v, w, q)
            want = float(np.percentile(np.repeat(v, w), q)) if w.sum() else float("nan")
            assert (np.isnan(got) and np.isnan(want)) or abs(got - want) < 1e-12, (v, w, q, got, want)
    print("weighted percentile == numpy percentile of the repeated array ok")


def test_lockin_and_broken():
    # lock-in: share of the 16 CoT samples equal to the ORIGINAL wrong answer (terse sample 1); other wrong answers and None do not count
    ids = ["a", "b", "c", "d"]
    kt = {i: ["W"] * 16 for i in ids}
    kc = {"a": [T] * 1 + ["W"] * 15, "b": [T] * 2 + ["W"] * 14, "c": [T] * 3 + ["Z"] * 5 + ["W"] * 8, "d": [T] * 10 + [None] * 2 + ["W"] * 4}
    rows = [{"id": i, "truth": T, "group": f"g{i}", "samples": [{"finish": "stop"}] * 16} for i in ids]
    A = B.build_cell(rows, rows, kt, kc)
    assert A["orig_share"].tolist() == [15 / 16, 14 / 16, 8 / 16, 4 / 16] and A["n_correct"].tolist() == [1, 2, 3, 10]
    s = B.cell_stats(A, np.ones(4))
    assert s["orig_1-2"] == float(np.median([15 / 16, 14 / 16])) and s["orig_3-5"] == 0.5 and s["orig_10-16"] == 0.25 and np.isnan(s["orig_6-9"])
    assert s["conv_1-2"] == 0.0 and s["conv_10-16"] == 1.0                          # item d: 10 correct of 16 valid 14 -> converted
    # broken without parsing failures: A cot MC, B still_uw, C low_valid (6 of samples 9-16 unparseable)
    ids = ["A", "B", "C"]
    kt = {i: ["W"] * 16 for i in ids}
    kc = {"A": [T] * 16, "B": ["W"] * 16, "C": [None] * 14 + ["W"] * 2}
    rows = [{"id": i, "truth": T, "group": f"g{i}", "samples": [{"finish": "stop"}] * 16} for i in ids]
    A = B.build_cell(rows, rows, kt, kc)
    s = B.cell_stats(A, np.ones(3))
    assert abs(s["broken_all"] - 2 / 3) < 1e-12 and abs(s["broken_fin"] - 1 / 2) < 1e-12 and s["n_sel"] == 3 and s["n_sel_fin"] == 2 and s["n_low"] == 1
    print("lock-in and broken without parsing failures ok")


def test_computing_definitions():
    rng = np.random.default_rng(4)
    cells = {}
    for fam in C.FAMS:
        for t, st in C.STY[fam].items():
            lo, hi = {"cruxeval": (3, 9), "gsm8k": (12, 16)}.get(t, (6, 16)) if t in C.COMPUTING else ((1, 10) if t == "trivia" else (1, 3))
            cells[(fam, t, st)] = cell_from_counts(rng.integers(lo, hi + 1, 100), n_not_selected=4)
    r = B.analyse(cells, boot=40)
    P = r["pooled"]
    assert set(P) == set(B.RUNGDEFS) and set(r["gaps"]) == {"computing - trivia", "trivia - popqa", "CRUXEval only - trivia", "GSM8K only - trivia"}
    for f in C.FAMS:                                                              # single-task rungs are that task's cell; computing is the macro-average of five
        assert abs(P["CRUXEval only"]["conv_all"]["models"][f]["value"] - r["cells"][f"{f}|cruxeval"]["conv_all"]) < 1e-12
        assert abs(P["GSM8K only"]["conv_all"]["models"][f]["value"] - r["cells"][f"{f}|gsm8k"]["conv_all"]) < 1e-12
        assert abs(P["computing"]["conv_all"]["models"][f]["value"] - np.mean([r["cells"][f"{f}|{t}"]["conv_all"] for t in C.COMPUTING])) < 1e-12
    g = r["gaps"]["CRUXEval only - trivia"]["conv_all"]
    assert abs(g["value"] - (P["CRUXEval only"]["conv_all"]["value"] - P["trivia"]["conv_all"]["value"])) < 1e-12
    assert all(abs(g["models"][f]["value"] - (P["CRUXEval only"]["conv_all"]["models"][f]["value"] - P["trivia"]["conv_all"]["models"][f]["value"])) < 1e-12 for f in C.FAMS)
    assert r["rung_counts"]["Llama|CRUXEval only"] == [int(r["cells"]["Llama|cruxeval"][f"n_{b}"]) for b in B.BIN_NAMES]
    md = B.to_md(r)
    for needle in ("## 7. Conservative computing check", "### 7b.", "## 8. Broken without parsing failures", "## 2. Per model and task: lock-in", "CRUXEval only - trivia", "GSM8K only - trivia"):
        assert needle in md, needle
    assert B.to_md(B.analyse(cells, boot=40)) == md
    print("computing definitions, gaps and markdown ok")


if __name__ == "__main__":
    test_bins_and_stats()
    test_pooled_and_marks()
    test_wpct_matches_numpy()
    test_lockin_and_broken()
    test_computing_definitions()
    print("ALL CONVERSION BINS TESTS PASSED")
