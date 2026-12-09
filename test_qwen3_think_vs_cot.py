"""Tests of runs_combined/mechanism/qwen3_think_vs_cot_analysis.py on SYNTHETIC data only (amendment 8). No stored or new run is read. Run: py -3.14 test_qwen3_think_vs_cot.py"""
import hashlib, json, math, os, sys, tempfile
sys.dont_write_bytecode = True
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "runs_combined", "mechanism"))
sys.path.insert(0, ROOT)
import qwen3_think_vs_cot_analysis as Q
import conversion_analysis as CA

fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)) if (detail and not cond) else ""))
    if not cond:
        fails.append(name)


def mk_rows(ids, truth="T", finish=None):
    return [{"id": i, "truth": truth, "group": i, "samples": [{"finish": (finish or {}).get((i, s), "stop")} for s in range(16)]} for i in ids]


def mk_task(n_sel, n_other, think_fix, cot_fix, think_trunc=0.0, n_cot_extra=0):
    """n_sel unanimous-wrong items (terse 1-16 all 'W'); think / cot arms repair the first think_fix / cot_fix of them (samples 9-16 all 'T', else all 'W').
    n_other items that are correct on terse. Arms hold the same items; returns rows, keys."""
    sel_ids = [f"s{i}" for i in range(n_sel)]
    oth = [f"o{i}" for i in range(n_other)]
    ids = sel_ids + oth
    rows = {"terse": mk_rows(ids), "think": mk_rows(ids), "cot": mk_rows(ids)}
    kt = {i: ["W"] * 16 for i in sel_ids}
    kt.update({i: ["T"] * 16 for i in oth})
    def arm(fix):
        k = {}
        for j, i in enumerate(sel_ids):
            k[i] = ["W"] * 8 + (["T"] * 8 if j < fix else ["W"] * 8)
        k.update({i: ["T"] * 16 for i in oth})
        return k
    keys = {"terse": kt, "think": arm(think_fix), "cot": arm(cot_fix)}
    return rows, keys


def mk_all(spec):
    """spec: {task: (n_sel, think_fix, cot_fix)}"""
    cells = {}
    for t, (ns, tf, cf) in spec.items():
        rows, keys = mk_task(ns, 20, tf, cf)
        cells[t] = Q.task_cells(rows, keys)
    return cells


# ---- 1. d_t, Facts, Computing, H8 on a hand-checkable example
cells = mk_all({"code": (40, 30, 30), "gsm8k": (40, 20, 20), "trivia": (40, 30, 10), "popqa": (40, 20, 20)})
R = Q.h8_run(cells, 50, np.random.default_rng(1))
check("d_code = 0", abs(R["point"]["code"]) < 1e-12)
check("d_trivia = (30-10)/40 = 0.5", abs(R["point"]["trivia"] - 0.5) < 1e-12, R["point"])
check("Facts = mean(0.5, 0) = 0.25; Computing = 0; H8 = 0.25", abs(R["facts"] - 0.25) < 1e-12 and abs(R["computing"]) < 1e-12 and abs(R["h8"] - 0.25) < 1e-12, (R["facts"], R["computing"], R["h8"]))
check("H8 uses the repaired difference, control cancels: repaired(think) = 30/40 etc.", abs(CA.repaired(cells["trivia"]["arms"]["think"], np.ones(60)) - 0.75) < 1e-12)
# selected counts only the staged selected items
check("n_selected = 40 per task", all(cells[t]["n_selected"] == 40 for t in Q.TASKS))

# ---- 2. labels (rule D) and gates (rule E)
check("label: CI lower > 0 -> repairs facts", Q.label_h8(5.0, [1.0, 9.0]) == Q.L_YES)
check("label: CI includes 0 -> no extra effect shown", Q.label_h8(5.0, [-1.0, 9.0]) == Q.L_NO)
check("label: CI upper < 0 -> reverse", Q.label_h8(-5.0, [-9.0, -1.0]) == Q.L_REV)
check("label: lower bound exactly 0 -> no extra effect", Q.label_h8(5.0, [0.0, 9.0]) == Q.L_NO)
check("label: NaN -> NOT EVALUABLE", Q.label_h8(float("nan"), [1.0, 2.0]) == Q.NOT_EVAL and Q.label_h8(1.0, [float("nan"), 2.0]) == Q.NOT_EVAL)
check("a failed gate overrides a significant label", Q.final_label(5.0, [1.0, 9.0], ["x"]) == Q.NOT_EVAL and Q.final_label(5.0, [1.0, 9.0], []) == Q.L_YES)

res = Q.analyse(cells, boot=200)
check("analyse: all gates pass on clean synthetic data", res["gate_failures"] == [], res["gate_failures"])
check("analyse: H8 positive with a CI above 0 -> label repairs facts", res["H8"]["h8"] > 0 and res["label"] == Q.L_YES, (res["H8"]["h8"], res["H8"]["h8_ci"], res["label"]))

# gate: valid rate. 12 of 16 samples None in think/code for ALL items -> valid 25%
rows, keys = mk_task(40, 20, 30, 30)
keys["think"] = {i: [None if s % 4 else k for s, k in enumerate(v)] for i, v in keys["think"].items()}
c2 = dict(cells); c2["code"] = Q.task_cells(rows, keys)
r2 = Q.analyse(c2, boot=50)
check("gate: valid rate below 90% -> NOT EVALUABLE and the failure is named", r2["label"] == Q.NOT_EVAL and any("code/direct_think" in f and "valid rate" in f for f in r2["gate_failures"]), r2["gate_failures"])
# gate: exactly 90% valid passes, 89.x% fails
rows, keys = mk_task(40, 20, 30, 30)
n_bad = 0
def with_valid(keys_arm, share_none):
    out = {}
    tot = sum(len(v) for v in keys_arm.values()); k_none = int(round(share_none * tot)); c = 0
    for i, v in keys_arm.items():
        vv = list(v)
        for s in range(16):
            if c < k_none:
                vv[s] = None; c += 1
        out[i] = vv
    return out
keys["cot"] = with_valid(keys["cot"], 0.10)
g = Q.gates({**cells, "gsm8k": Q.task_cells(rows, keys)})[0]
row = [x for x in g if x["task"] == "gsm8k" and x["arm"] == "cot"][0]
check("gate: valid rate exactly 90% passes", abs(row["valid_rate"] - 0.9) < 1e-9 and row["valid_ok"], row)
keys["cot"] = with_valid({i: ["W"] * 16 for i in keys["cot"]}, 0.1015)
g = Q.gates({**cells, "gsm8k": Q.task_cells(rows, keys)})[0]
row = [x for x in g if x["task"] == "gsm8k" and x["arm"] == "cot"][0]
check("gate: valid rate just under 90% fails", not row["valid_ok"], row)
# gate: truncation 5% passes, above fails
rows, keys = mk_task(40, 20, 30, 30)
tot = 60 * 16
def trunc_rows(share):
    k = int(round(share * tot)); out = []; c = 0
    for r in rows["think"]:
        s = []
        for j in range(16):
            s.append({"finish": "length" if c < k else "stop"}); c += c < k
        out.append({**r, "samples": s})
    return out
rows["think"] = trunc_rows(0.05)
row = [x for x in Q.gates({**cells, "popqa": Q.task_cells(rows, keys)})[0] if x["task"] == "popqa" and x["arm"] == "think"][0]
check("gate: truncation exactly 5% passes", abs(row["truncation_rate"] - 0.05) < 1e-9 and row["trunc_ok"], row)
rows["think"] = trunc_rows(0.0525)
row = [x for x in Q.gates({**cells, "popqa": Q.task_cells(rows, keys)})[0] if x["task"] == "popqa" and x["arm"] == "think"][0]
check("gate: truncation just above 5% fails", not row["trunc_ok"], row)
# gate: selected items >= 30
cs = mk_all({"code": (29, 10, 10), "gsm8k": (40, 20, 20), "trivia": (40, 30, 10), "popqa": (40, 20, 20)})
check("gate: 29 selected fails, 30 passes", any("code: 29 selected" in f for f in Q.gates(cs)[1]) and not Q.gates(mk_all({"code": (30, 10, 10), "gsm8k": (40, 1, 1), "trivia": (40, 1, 1), "popqa": (40, 1, 1)}))[1])

# ---- 3. rule D point: Computing larger than Facts -> reverse
cr = mk_all({"code": (40, 38, 2), "gsm8k": (40, 38, 2), "trivia": (40, 10, 10), "popqa": (40, 10, 10)})
rr = Q.analyse(cr, boot=200)
check("reverse: computing repaired more by thinking than facts -> label reverse", rr["H8"]["h8"] < 0 and rr["label"] == Q.L_REV, (rr["H8"]["h8"], rr["H8"]["h8_ci"], rr["label"]))
cn = mk_all({"code": (40, 20, 20), "gsm8k": (40, 20, 20), "trivia": (40, 20, 20), "popqa": (40, 20, 20)})
rn = Q.analyse(cn, boot=200)
check("no difference at all -> H8 = 0 -> no extra effect shown", rn["H8"]["h8"] == 0 and rn["label"] == Q.L_NO, (rn["H8"]["h8"], rn["label"]))

# ---- 4. paired resampling, determinism, seed
a1 = Q.h8_run(cells, 30, np.random.default_rng(1))["h8_draws"]
a2 = Q.h8_run(cells, 30, np.random.default_rng(1))["h8_draws"]
a3 = Q.h8_run(cells, 30, np.random.default_rng(2))["h8_draws"]
check("bootstrap is deterministic for a seed and changes with the seed", np.array_equal(a1, a2) and not np.array_equal(a1, a3))
# within a draw the two arms share the resample: with identical arms every draw of d_t is exactly 0
ci = mk_all({"code": (40, 15, 15), "gsm8k": (40, 15, 15), "trivia": (40, 15, 15), "popqa": (40, 15, 15)})
Ri = Q.h8_run(ci, 100, np.random.default_rng(1))
check("identical arms: every bootstrap draw of every d_t is 0 (shared resample)", all(np.all(Ri["draws"][t] == 0) for t in Q.TASKS))
# groups: items of one group resample together
rows, keys = mk_task(40, 0, 20, 0)
for r in rows["terse"] + rows["think"] + rows["cot"]:
    r["group"] = "g" + str(int(r["id"][1:]) // 10)
cg = Q.task_cells(rows, keys)
check("group index follows `group` (4 groups of 10)", len(np.unique(cg["arms"]["think"]["g"])) == 4)

# ---- 5. common items across the three arms
rows, keys = mk_task(40, 20, 30, 30)
rows["cot"] = rows["cot"][:50]                      # the CoT arm lacks 10 items
ct = Q.task_cells(rows, keys)
check("analysis set = items present in all three arms", len(ct["ids"]) == 50 and len(ct["arms"]["think"]["sel"]) == 50 and ct["gate"]["terse"]["n_items"] == 50)

# ---- 6. finished-only (both arms) mask
rows, keys = mk_task(40, 0, 40, 40)
keys["think"]["s0"] = [None] * 16
cm = {t: Q.task_cells(rows, keys) for t in Q.TASKS}
fm = Q.finished_both(cm["code"])
check("finished-only drops an item that is low-valid in either arm", fm.sum() == 39 and fm[0] == 0)

# ---- 7. exploratory: reachability, conversion, bins, lock-in
rows, keys = mk_task(12, 0, 0, 0)
# CoT arm: item s_i has n_correct = [0,1,2,3,5,6,9,10,16,16,12,4] of 16 samples; the rest "W" (original wrong) -> lock-in 16 - n
ncs = [0, 1, 2, 3, 5, 6, 9, 10, 16, 16, 12, 4]
keys["cot"] = {f"s{i}": ["T"] * n + ["W"] * (16 - n) for i, n in enumerate(ncs)}
cx = {t: Q.task_cells(rows, keys) for t in Q.TASKS}
P = Q.exploratory_points(cx)["code|cot"]
check("reachable = items with >= 1 correct sample (11 of 12)", P["selected"] == 12 and P["reachable"] == 11, P)
check("converted = strict plurality correct on all 16 (n >= 9: 9,10,16,16,12 -> 5)", P["converted"] == 5, P)
check("bins 1-2 / 3-5 / 6-9 / 10-16 hold 2 / 3 / 2 / 4 reachable items", [P["bins"][b]["items"] for b in ("1-2", "3-5", "6-9", "10-16")] == [2, 3, 2, 4], P["bins"])
check("conversion inside bins: 6-9 -> 1 of 2 (n=9 converts, 6 does not); 10-16 -> 4 of 4", P["bins"]["6-9"]["conversion"] == 0.5 and P["bins"]["10-16"]["conversion"] == 1.0, P["bins"])
check("lock-in share of item with 10 correct = 6/16; median over reachable computed", abs(P["bins"]["10-16"]["median_lock_in"] - np.median([(16 - n) / 16 for n in (10, 16, 16, 12)])) < 1e-12)
check("bins with fewer than 10 items are marked small", all(v["small"] for v in P["bins"].values()))

# ---- 8. preconditions
good = {"model": Q.MODEL, "k": 16, "temperature": 0.7, "seed": 0, "seed_mode": "engine", "max_tokens_used": 2048, "exp1_sha256": Q.DERIVED_EXP1_SHA, "prompt_style": "cot_nothink"}
check("settings: a correct new run passes", Q.settings_problems({("code", "cot"): good}) == [])
for field, val in (("model", "Qwen/Qwen3-4B"), ("k", 8), ("temperature", 1.0), ("seed", 1), ("seed_mode", "request"), ("max_tokens_used", 1024), ("exp1_sha256", "0" * 64), ("prompt_style", "cot")):
    check(f"settings: wrong {field} is reported", len(Q.settings_problems({("code", "cot"): {**good, field: val}})) == 1)
stored = {**good, "max_tokens_used": 96, "exp1_sha256": Q.STORED_EXP1_SHA, "prompt_style": "direct_nothink"}
check("settings: stored terse run needs the stored hash; derived hash is refused there", Q.settings_problems({("code", "terse"): stored}) == [] and len(Q.settings_problems({("code", "terse"): {**stored, "exp1_sha256": Q.DERIVED_EXP1_SHA}})) == 1)
check("settings: new popqa terse run needs the DERIVED hash", Q.settings_problems({("popqa", "terse"): {**stored, "exp1_sha256": Q.DERIVED_EXP1_SHA}}) == [])
ids = {t: {"terse": {"a", "b", "c"}, "think": {"a", "b"}, "cot": {"a", "b"}} for t in Q.TASKS}
check("staging: complete when every selected item is in think and cot", Q.staging_problems(ids, {t: {"a"} for t in Q.TASKS}) == [])
check("staging: a selected item missing from the cot run is reported", len(Q.staging_problems(ids, {**{t: {"a"} for t in Q.TASKS}, "code": {"a", "c"}})) == 1)

# ---- 9. amendment hash refusal and duplicate runs
tmp = tempfile.mkdtemp()
open(os.path.join(tmp, Q.AMENDMENT), "w").write("text")
open(os.path.join(tmp, Q.AMENDMENT_SHA), "w").write("sha256: " + "0" * 64 + "\n")
old = Q.HERE
Q.HERE = tmp
try:
    Q.check_amendment()
    check("refuses to run when the amendment hash differs", False)
except SystemExit as e:
    check("refuses to run when the amendment hash differs", "mismatch" in str(e))
open(os.path.join(tmp, Q.AMENDMENT_SHA), "w").write("sha256: " + hashlib.sha256(b"text").hexdigest() + "\n")
check("accepts the matching hash", Q.check_amendment() == hashlib.sha256(b"text").hexdigest())
os.remove(os.path.join(tmp, Q.AMENDMENT_SHA))
try:
    Q.check_amendment()
    check("refuses to run when the hash file is missing", False)
except SystemExit as e:
    check("refuses to run when the hash file is missing", "frozen" in str(e))
Q.HERE = old
d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
for d in (d1, d2):
    os.makedirs(os.path.join(d, "r"))
    json.dump({"model": Q.MODEL, "task": "code", "prompt_style": "cot_nothink"}, open(os.path.join(d, "r", "sample_config.json"), "w"))
try:
    Q.find_runs([d1, d2])
    check("two runs for the same (task, arm) are refused", False)
except SystemExit as e:
    check("two runs for the same (task, arm) are refused", "more than one run" in str(e))
try:
    Q.find_runs([d1])
    check("missing runs are refused", False)
except SystemExit as e:
    check("missing runs are refused", "missing runs" in str(e))

# ---- 9b. sensitivities added before any data: pooled d and headroom-adjusted H8
check("F pooled d_facts / d_computing equal the H8 components (same paired draws)", res["F_pooled"]["d_facts"] == res["H8"]["facts"] and res["F_pooled"]["d_computing_ci"] == res["H8"]["computing_ci"])
# code: cot repairs 30/40 (headroom 25 pp), think 38/40 -> d = 20 pp -> adjusted 80% of the headroom
ch = mk_all({"code": (40, 38, 30), "gsm8k": (40, 20, 20), "trivia": (40, 30, 10), "popqa": (40, 20, 20)})
Rh = Q.h8_run(ch, 300, np.random.default_rng(1))
H = Q.headroom_adjusted(Rh)
check("headroom code = 100 - 75 = 25 pp; adjusted = 20 / 25 = 80%", abs(H["tasks"]["code"]["headroom_pp"] - 25) < 1e-9 and abs(H["tasks"]["code"]["adjusted"] - 80) < 1e-9, H["tasks"]["code"])
check("trivia: headroom 75 pp, d 50 pp -> adjusted 66.7%", abs(H["tasks"]["trivia"]["adjusted"] - 100 * 50 / 75) < 1e-9)
fa = np.mean([H["tasks"][t]["adjusted"] for t in ("trivia", "popqa")]); ca = np.mean([H["tasks"][t]["adjusted"] for t in ("code", "gsm8k")])
check("adjusted H8 = facts mean - computing mean of the adjusted values", abs(H["stable_only"]["h8_adjusted"] - (fa - ca)) < 1e-9 and H["unstable"] == [], (H["stable_only"], H["unstable"]))
check("adjusted CIs exist and bracket the point (stable case)", H["stable_only"]["h8_adjusted_ci"][0] <= H["stable_only"]["h8_adjusted"] <= H["stable_only"]["h8_adjusted_ci"][1])
# zero headroom: cot repairs 40/40 in gsm8k -> unstable, computing = code only
cz = mk_all({"code": (40, 38, 30), "gsm8k": (40, 40, 40), "trivia": (40, 30, 10), "popqa": (40, 20, 20)})
Hz = Q.headroom_adjusted(Q.h8_run(cz, 300, np.random.default_rng(1)))
check("headroom 0 pp -> gsm8k UNSTABLE and left out; computing = code alone", Hz["unstable"] == ["gsm8k"] and Hz["stable_only"]["computing_tasks"] == ["code"]
      and abs(Hz["stable_only"]["computing"] - Hz["tasks"]["code"]["adjusted"]) < 1e-9 and math.isnan(Hz["tasks"]["gsm8k"]["adjusted"]), Hz)
check("all-tasks reference value is NaN when a task has zero headroom", math.isnan(Hz["all_tasks"]["computing"]))
# point headroom >= 5 pp but many draws below 5 pp -> unstable by the draw rule
cd = mk_all({"code": (40, 38, 37), "gsm8k": (40, 20, 20), "trivia": (40, 30, 10), "popqa": (40, 20, 20)})
Hd = Q.headroom_adjusted(Q.h8_run(cd, 400, np.random.default_rng(1)))
x = Hd["tasks"]["code"]
check("headroom 7.5 pp in the point estimate but > 5% of draws below 5 pp -> UNSTABLE", abs(x["headroom_pp"] - 7.5) < 1e-9 and x["share_draws_headroom_below_5"] > 0.05 and x["unstable"], x)
check("stable task far from the ceiling: no draw below 5 pp", Hd["tasks"]["trivia"]["share_draws_headroom_below_5"] == 0 and not Hd["tasks"]["trivia"]["unstable"])
# point headroom below 5 pp: cot 39/40 -> 2.5 pp
cp = mk_all({"code": (40, 40, 39), "gsm8k": (40, 20, 20), "trivia": (40, 30, 10), "popqa": (40, 20, 20)})
check("headroom 2.5 pp in the point estimate -> UNSTABLE", Q.headroom_adjusted(Q.h8_run(cp, 100, np.random.default_rng(1)))["tasks"]["code"]["unstable"])
# both tasks of a group unstable -> adjusted group NaN, adjusted H8 NaN
cb = mk_all({"code": (40, 40, 40), "gsm8k": (40, 40, 40), "trivia": (40, 30, 10), "popqa": (40, 20, 20)})
Hb = Q.headroom_adjusted(Q.h8_run(cb, 100, np.random.default_rng(1)))
check("no stable computing task -> adjusted Computing and adjusted H8 are NaN", math.isnan(Hb["stable_only"]["computing"]) and math.isnan(Hb["stable_only"]["h8_adjusted"]))
# the additions do not change H8: the primary result equals a run without them (same rng stream)
Ra, Rb = Q.h8_run(cells, 200, np.random.default_rng(1)), Q.h8_run(cells, 200, np.random.default_rng(1))
check("H8 draws are unchanged by the extra sensitivity bookkeeping (deterministic, same stream)", np.array_equal(Ra["h8_draws"], Rb["h8_draws"]) and res["label"] == Q.L_YES)
manual = []
rng = np.random.default_rng(1)
for _ in range(200):
    d = {}
    for t in Q.TASKS:
        w = CA.boot_weights(cells[t]["arms"]["think"], rng)
        d[t] = CA.repaired(cells[t]["arms"]["think"], w) - CA.repaired(cells[t]["arms"]["cot"], w)
    manual.append(Q.combine(d)[2])
check("H8 draws equal an independent re-implementation of the frozen rule D bootstrap", np.allclose(np.array(manual), Ra["h8_draws"]))
mdh = Q.to_md({**Q.analyse(cz, boot=100), "settings": [], "judge_coverage": []})
check("markdown shows the pooled d rows, the headroom table and the UNSTABLE mark", "Pooled d" in mdh and "Headroom-adjusted" in mdh and "**UNSTABLE**" in mdh and "adjusted H8" in mdh)

# ---- 10. report renders, frozen amendment-7 code untouched
md = Q.to_md({**res, "settings": ["x"], "judge_coverage": ["y"]})
check("markdown renders with the label, gates, sensitivities and the exploratory section", "## Label (H8)" in md and "## E. Gates" in md and "EXPLORATORY" in md and "Finished-only" in md)
rec = [l.split()[0] for l in open(os.path.join(ROOT, "runs_combined", "mechanism", "ANALYSIS_SCRIPTS.sha256.txt")) if "conversion_analysis.py" in l and len(l.split()[0]) == 64][-1]
check("amendment-7 conversion_analysis.py is unchanged (hash equals its record)", hashlib.sha256(open(os.path.join(ROOT, "runs_combined", "mechanism", "conversion_analysis.py"), "rb").read()).hexdigest() == rec)

print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASSED")
sys.exit(1 if fails else 0)
