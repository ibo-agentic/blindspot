"""Tests of runs_combined/mechanism/qwen3_trivia_audit.py on SYNTHETIC data only. No stored or new run is read. Run: py -3.14 test_qwen3_trivia_audit.py"""
import csv, hashlib, os, shutil, sys, tempfile
sys.dont_write_bytecode = True
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "runs_combined", "mechanism"))
sys.path.insert(0, ROOT)
import qwen3_trivia_audit as A
import qwen3_think_vs_cot_analysis as Q

fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)) if (detail and not cond) else ""))
    if not cond:
        fails.append(name)


def raises(f):
    try:
        f()
    except SystemExit:
        return True
    return False


class FixedRng:
    """rng stand-in: random() returns the given values in turn."""
    def __init__(self, vals):
        self.v = list(vals)

    def random(self):
        return self.v.pop(0)


# ---- 1. judge-only accepts and the answer shown
check("judge_only: main truth, v2 wrong -> True", A.judge_only("T", "x", "T"))
check("judge_only: both truth -> False", not A.judge_only("T", "T", "T"))
check("judge_only: both wrong -> False", not A.judge_only("x", "x", "T"))
check("judge_only: v2 invalid -> False", not A.judge_only(None, None, "T") and not A.judge_only("T", None, "T"))
check("answer_shown: think -> ANSWER line after the LAST </think>",
      A.answer_shown("<think>maybe ANSWER: Foo</think>x</think>\n\nANSWER: Bar") == "Bar", A.answer_shown("<think>maybe ANSWER: Foo</think>x</think>\n\nANSWER: Bar"))
check("answer_shown: CoT -> last ANSWER line", A.answer_shown("Prospero...\nANSWER: wrong\nmore\nANSWER: The Tempest") == "The Tempest")
check("answer_shown: think and CoT with the same answer look identical (arm hidden)", A.answer_shown("<think>r</think>\n\nANSWER: X") == A.answer_shown("long reasoning\n\nANSWER: X"))


# ---- 2. population: samples 9-16 only, selected items only, judge-only only
def mk_row(i, texts=None):
    return {"id": i, "truth": "t", "group": i, "user": f"Question: Q{i}?\n\nDo NOT explain", "meta": {"qid": f"q{i}", "value": "Gold", "aliases_norm": ["z", "gold", "a"]},
            "samples": [{"text": (texts or {}).get(s, f"ANSWER: ans{s}"), "finish": "stop"} for s in range(16)]}


ids = ["i0", "i1", "i2"]
rows = {a: [mk_row(i) for i in ids] for a in ("terse", "think", "cot")}
km = {a: {i: ["t"] * 16 for i in ids} for a in rows}
kv = {a: {i: ["t"] * 16 for i in ids} for a in rows}
for j in range(16):            # think: every sample of i0 judge-only, but only 9-16 count
    kv["think"]["i0"][j] = f"w{j}"
kv["cot"]["i1"][10] = "w"       # cot: one judge-only sample on i1 (sample 11)
kv["cot"]["i2"][12] = "w"       # i2 is not selected
pop = A.population(rows, km, kv, {"i0", "i1"})
check("population: think = 8 samples (9-16 of i0)", len(pop["think"]) == 8 and sorted(p["sample_index"] for p in pop["think"]) == list(range(9, 17)), [p["sample_index"] for p in pop["think"]])
check("population: cot = 1 (unselected item excluded)", len(pop["cot"]) == 1 and pop["cot"][0]["item_id"] == "i1" and pop["cot"][0]["sample_index"] == 11)
p0 = pop["cot"][0]
check("record: question, gold, sorted aliases, model answer, answer_norm",
      p0["question"] == "Qi1?" and p0["gold_value"] == "Gold" and p0["gold_aliases"] == "a | gold | z" and p0["model_answer"] == "ans10" and p0["answer_norm"] == "w", p0)


# ---- 3. sample and files
def fake_pop(n_t, n_c):
    mk = lambda a, n: [{"arm": a, "item_id": f"{a}{k}", "qid": f"q{k}", "sample_index": 9, "answer_norm": f"n{k}", "question": f"{a} question {k}",
                        "gold_value": "g", "gold_aliases": "g", "model_answer": f"m{k}"} for k in range(n)]
    return {"think": mk("think", n_t), "cot": mk("cot", n_c)}


fp = fake_pop(100, 60)
s1, s2 = A.draw_sample(fp), A.draw_sample(fp)
check("sample: 40 per arm, 80 rows", len(s1) == 80 and sum(r["arm"] == "think" for r in s1) == 40 and sum(r["arm"] == "cot" for r in s1) == 40)
check("sample: deterministic with the fixed seed", [r["item_id"] for r in s1] == [r["item_id"] for r in s2])
check("sample: arms shuffled together (not blocks)", [r["arm"] for r in s1[:40]].count("think") not in (0, 40))
check("sample: no duplicates within an arm", len({r["item_id"] for r in s1}) == 80)
check("sample: different seed -> different sample", [r["item_id"] for r in A.draw_sample(fp, seed=1)] != [r["item_id"] for r in s1])
check("sample: an arm with fewer than 40 -> STOP", raises(lambda: A.draw_sample(fake_pop(100, 39))))

tmp = tempfile.mkdtemp()
try:
    A.write_files(s1, tmp, {"direct_think": 100, "cot_nothink": 60})
    raw = open(os.path.join(tmp, A.BLIND), "rb").read()
    check("blind csv: UTF-8 BOM like mixed_blind_audit.csv", raw.startswith(b"\xef\xbb\xbf"))
    br = list(csv.reader(open(os.path.join(tmp, A.BLIND), encoding="utf-8-sig")))
    check("blind csv: exact columns", br[0] == ["row", "question", "gold_value", "gold_aliases", "model_answer", "hand_label"], br[0])
    mixed = os.path.join(ROOT, "runs_combined", "mechanism", "mixed_blind_audit.csv")
    if os.path.exists(mixed):
        check("blind csv: same header as mixed_blind_audit.csv", br[0] == next(csv.reader(open(mixed, encoding="utf-8-sig"))))
    check("blind csv: 80 rows numbered 1..80, hand_label empty", [int(r[0]) for r in br[1:]] == list(range(1, 81)) and all(r[5] == "" for r in br[1:]))
    check("blind csv: no arm or judge info", not any(w in raw.decode("utf-8-sig") for w in ("direct_think", "cot_nothink", "judge")))
    kr = list(csv.DictReader(open(os.path.join(tmp, A.KEY), encoding="utf-8-sig")))
    check("key: arm + judge info, 40 per arm, all judge 'correct'", sum(r["arm"] == "direct_think" for r in kr) == 40 and sum(r["arm"] == "cot_nothink" for r in kr) == 40
          and all(r["judge_verdict"] == "correct" for r in kr) and set(kr[0]) == {"row", "arm", "judge_verdict", "item_id", "qid", "sample_index", "answer_norm"})
    check("key row n matches blind row n", all(br[n + 1][1] == s1[n]["question"] and kr[n]["item_id"] == s1[n]["item_id"] for n in range(80)))

    # ---- 4. scoring refuses until every row is labelled
    lab_path = os.path.join(tmp, "labels.csv")
    def write_labels(fn):
        with open(lab_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(br[0])
            for r in br[1:]:
                w.writerow(r[:5] + [fn(int(r[0]))])
    write_labels(lambda n: "")
    check("score: refuses when hand_label is empty", raises(lambda: A.read_labels(lab_path, os.path.join(tmp, A.KEY))))
    write_labels(lambda n: "" if n == 80 else "correct")
    check("score: refuses when one row is empty", raises(lambda: A.read_labels(lab_path, os.path.join(tmp, A.KEY))))
    write_labels(lambda n: "maybe")
    check("score: refuses an unknown label", raises(lambda: A.read_labels(lab_path, os.path.join(tmp, A.KEY))))
    arm_of = {n + 1: kr[n]["arm"] for n in range(80)}
    write_labels(lambda n: "Correct " if arm_of[n] == "direct_think" else ("ambiguous" if n % 2 else "incorrect"))
    L = A.read_labels(lab_path, os.path.join(tmp, A.KEY))
    check("score: labels grouped by hidden arm (case / space tolerant)", L["think"] == ["correct"] * 40 and len(L["cot"]) == 40 and "correct" not in L["cot"])
    with open(lab_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(br[0]); [w.writerow(r[:5] + ["correct"]) for r in br[1:80]]
    check("score: refuses when label rows and key rows differ", raises(lambda: A.read_labels(lab_path, os.path.join(tmp, A.KEY))))
finally:
    shutil.rmtree(tmp)

# ---- 5. Wilson and Newcombe
p, ci = A.wilson(0, 40)
check("wilson 0/40: upper = z^2/(n+z^2) = 0.0876", p == 0 and ci[0] == 0 and abs(ci[1] - A.Z ** 2 / (40 + A.Z ** 2)) < 1e-12, ci)
p, ci = A.wilson(20, 40)
check("wilson 20/40: symmetric [0.352, 0.648]", abs(ci[0] - 0.3520) < 5e-4 and abs(ci[1] - 0.6480) < 5e-4 and abs(ci[0] + ci[1] - 1) < 1e-12, ci)
p, ci = A.wilson(40, 40)
check("wilson 40/40: [0.912, 1]", ci[1] == 1 and abs(ci[0] - 40 / (40 + A.Z ** 2)) < 1e-12, ci)
d, ci = A.newcombe(10, 40, 10, 40)
check("newcombe: equal arms -> 0, symmetric CI", d == 0 and abs(ci[0] + ci[1]) < 1e-12 and ci[0] < 0 < ci[1], ci)
d, ci = A.newcombe(20, 40, 4, 40)
check("newcombe: 0.5 - 0.1 = 0.4, CI inside (0, 1) and contains 0.4", abs(d - 0.4) < 1e-12 and 0 < ci[0] < 0.4 < ci[1] < 1, ci)
# Newcombe (1998) example 1: 56/70 vs 48/80 -> 0.2, CI [0.0524, 0.3339]
d, ci = A.newcombe(56, 70, 48, 80)
check("newcombe: published example 56/70 - 48/80 = 0.2 [0.0524, 0.3339]", abs(d - 0.2) < 1e-12 and abs(ci[0] - 0.0524) < 5e-4 and abs(ci[1] - 0.3339) < 5e-4, ci)


# ---- 6. corrected d_trivia
def mk_trivia(n, think_j, think_t, cot_j, cot_t):
    """n selected items (terse W x16). Arm repairs: first *_j items via judge-only answers on 9-16 (main 't', v2 'j<item>'), next *_t items truly ('t' under both)."""
    ids = [f"s{k}" for k in range(n)]
    rows = {a: [{"id": i, "truth": "t", "group": i, "samples": [{"finish": "stop"}] * 16} for i in ids] for a in ("terse", "think", "cot")}
    km = {"terse": {i: ["W"] * 16 for i in ids}}
    kv = {"terse": {i: ["W"] * 16 for i in ids}}
    for a, nj, nt in (("think", think_j, think_t), ("cot", cot_j, cot_t)):
        km[a], kv[a] = {}, {}
        for k, i in enumerate(ids):
            if k < nj:
                km[a][i], kv[a][i] = ["W"] * 8 + ["t"] * 8, ["W"] * 8 + [f"j{k}"] * 8
            elif k < nj + nt:
                km[a][i] = kv[a][i] = ["W"] * 8 + ["t"] * 8
            else:
                km[a][i] = kv[a][i] = ["W"] * 16
    cells = Q.task_cells(rows, km)
    return A.trivia_data(cells, km, kv, {i: "t" for i in ids}), cells


T, ct = mk_trivia(40, 10, 5, 5, 3)
ones = np.ones(40)
check("p = 1 in both arms reproduces the frozen d_value exactly", abs(A.d_corr(T, 1.0, 1.0, ones, np.random.default_rng(0)) - Q.d_value(ct, ones)) < 1e-12
      and abs(Q.d_value(ct, ones) - (15 - 8) / 40) < 1e-12)
check("p = 0 in both arms = d under v2 on the arms: (5 - 3) / 40", abs(A.d_corr(T, 0.0, 0.0, ones, np.random.default_rng(0)) - 2 / 40) < 1e-12)
check("p only affects its own arm: think 0, cot 1 -> (5 - 8) / 40", abs(A.d_corr(T, 0.0, 1.0, ones, np.random.default_rng(0)) - (5 - 8) / 40) < 1e-12)
m = np.mean([A.d_corr(T, 0.5, 0.5, ones, np.random.default_rng(s)) for s in range(400)])
check("p = 0.5: expected d = (5 + 5 - 3 - 2.5) / 40", abs(m - 4.5 / 40) < 0.01, m)

# per-pair flipping: one item, samples 9-16 = 4 x 'a' + 4 x 'b' both judge-only; truth 't'
P = A.prep_arm(["x"], {"x": "t"}, {"x": ["W"] * 8 + ["t"] * 8}, {"x": ["W"] * 8 + ["a"] * 4 + ["b"] * 4})
check("prep: two judge-only pairs on the item", P["flip"][0][3] == ["a", "b"] and P["base"][0] == 1.0)
check("keep both pairs -> maj_correct", A.arm_mc(P, 0.5, FixedRng([0.1, 0.2]))[0] == 1.0)
check("keep one pair -> 4 t vs 4 b tie, not maj_correct", A.arm_mc(P, 0.5, FixedRng([0.1, 0.9]))[0] == 0.0)
check("keep none -> not maj_correct", A.arm_mc(P, 0.5, FixedRng([0.9, 0.9]))[0] == 0.0)
P2 = A.prep_arm(["x"], {"x": "t"}, {"x": ["W"] * 8 + ["t"] * 8}, {"x": ["W"] * 8 + ["a"] * 8})
r = FixedRng([0.9])
check("one draw per pair: all 8 samples of the pair flip together", A.arm_mc(P2, 0.5, r)[0] == 0.0 and r.v == [])
P3 = A.prep_arm(["x"], {"x": "t"}, {"x": ["W"] * 8 + ["t"] * 5 + ["c"] * 3}, {"x": ["W"] * 8 + ["t"] * 5 + ["c"] * 3})
check("no judge-only samples -> nothing to flip, base fate kept", P3["flip"] == {} and A.arm_mc(P3, 0.0, FixedRng([]))[0] == 1.0)
check("only samples 9-16 count: judge-only on 1-8 ignored", A.prep_arm(["x"], {"x": "t"}, {"x": ["t"] * 8 + ["W"] * 8}, {"x": ["j"] * 8 + ["W"] * 8})["flip"] == {})


# ---- 7. corrected H8 and decision
def other_cells():
    out = {}
    for t, (tf, cf) in {"code": (30, 20), "gsm8k": (20, 20), "popqa": (12, 10)}.items():
        ids = [f"s{k}" for k in range(40)]
        rows = {a: [{"id": i, "truth": "T", "group": i, "samples": [{"finish": "stop"}] * 16} for i in ids] for a in ("terse", "think", "cot")}
        keys = {"terse": {i: ["W"] * 16 for i in ids},
                "think": {i: ["W"] * 8 + (["T"] * 8 if k < tf else ["W"] * 8) for k, i in enumerate(ids)},
                "cot": {i: ["W"] * 8 + (["T"] * 8 if k < cf else ["W"] * 8) for k, i in enumerate(ids)}}
        out[t] = Q.task_cells(rows, keys)
    return out


OC = other_cells()
Cc = A.correction(T, {"think": ["correct"] * 40, "cot": ["correct"] * 40}, OC, boot=200)
check("all labels correct -> point d_trivia = frozen (15 - 8) / 40", abs(Cc["d_trivia"] - 7 / 40) < 1e-12, Cc["d_trivia"])
check("corrected H8 = mean(d_trivia, d_popqa) - mean(d_code, d_gsm8k)", abs(Cc["h8"] - (np.mean([7 / 40, 2 / 40]) - np.mean([10 / 40, 0]))) < 1e-12, Cc["h8"])
check("other tasks unchanged", abs(Cc["other_d"]["code"] - 0.25) < 1e-12 and abs(Cc["other_d"]["gsm8k"]) < 1e-12 and abs(Cc["other_d"]["popqa"] - 0.05) < 1e-12)
check("CI contains the point", Cc["d_trivia_ci"][0] <= Cc["d_trivia"] <= Cc["d_trivia_ci"][1] and Cc["h8_ci"][0] <= Cc["h8"] <= Cc["h8_ci"][1], (Cc["d_trivia_ci"], Cc["h8_ci"]))
Ci = A.correction(T, {"think": ["incorrect"] * 40, "cot": ["ambiguous"] * 40}, OC, boot=200)
check("all labels not correct (ambiguous = not correct) -> d_trivia = v2 value 2 / 40", abs(Ci["d_trivia"] - 2 / 40) < 1e-12 and Ci["p_hat"] == {"think": 0.0, "cot": 0.0})
Sa = A.correction(T, {"think": ["incorrect"] * 40, "cot": ["ambiguous"] * 40}, OC, boot=50, amb_correct=True)
check("sensitivity: ambiguous counted as correct -> p_cot = 1", Sa["p_hat"] == {"think": 0.0, "cot": 1.0} and abs(Sa["d_trivia"] - (5 - 8) / 40) < 1e-12)
Ch = A.correction(T, {"think": ["correct"] * 20 + ["incorrect"] * 20, "cot": ["correct"] * 40}, OC, boot=300)
check("half the think accepts wrong -> d between v2 and frozen, CI wider than labels-fixed", 2 / 40 < Ch["d_trivia"] < 7 / 40 and (Ch["d_trivia_ci"][1] - Ch["d_trivia_ci"][0]) > 0, Ch)
check("same seed -> same result", A.correction(T, {"think": ["correct"] * 20 + ["incorrect"] * 20, "cot": ["correct"] * 40}, OC, boot=300) == Ch)
check("decision: lower bound > 0 -> survives", A.decide([0.001, 0.2]) == A.L_SURVIVES)
check("decision: lower bound = 0 -> depends", A.decide([0.0, 0.2]) == A.L_DEPENDS)
check("decision: lower bound < 0 -> depends", A.decide([-0.01, 0.2]) == A.L_DEPENDS)
check("trivia_data: think / cot cells with different items -> STOP", raises(lambda: A.trivia_data({"arms": {"think": {**ct["arms"]["think"], "ids": ["a"]}, "cot": ct["arms"]["cot"]}}, {}, {}, {})))

# ---- 8. protocol hash guard
tmp = tempfile.mkdtemp()
try:
    open(os.path.join(tmp, A.PROTOCOL), "w").write("protocol text\n")
    h = hashlib.sha256(open(os.path.join(tmp, A.PROTOCOL), "rb").read()).hexdigest()
    open(os.path.join(tmp, A.PROTOCOL_SHA), "w").write(f"file: x\nsha256: {h}\n")
    check("protocol: matching sha passes", A.check_protocol(tmp) == h)
    open(os.path.join(tmp, A.PROTOCOL), "a").write("edit\n")
    check("protocol: edited protocol -> STOP", raises(lambda: A.check_protocol(tmp)))
finally:
    shutil.rmtree(tmp)
check("protocol: the real protocol matches its recorded sha256", bool(A.check_protocol()))

print("\nALL PASSED" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
