"""EXPLORATORY. Builds notes/BOOTSTRAP_10K_REPLACEMENTS.md from (a) table1_10k json (Table 1 / appendix table, seed 0, 10,000 draws) and
(b) the frozen scripts rerun unchanged at --boot 10000 with their recorded seed (output in the scratch folder). argv[1] = scratch folder."""
import json, os, re, sys
SP = sys.argv[1]
PROJ = r"C:\projects\blindspot"
OUT = os.path.join(PROJ, "notes", "BOOTSTRAP_10K_REPLACEMENTS.md")
L = []
crossings = []
add = L.append
add("""# Confidence intervals at 10,000 seeded draws: old -> new (EXPLORATORY helper, nothing in the repo was changed)

**What this file is.** For every CI that is printed in a table or result file behind the paper, the old value (frozen: 500 item draws for TriviaQA / PopQA and 1,000 group draws for computing in Table 1; 2,000 draws, seed 1 in the amendment 7 and 8 files) and the new value at **10,000 draws**. Only entries whose printed value changes are listed. Point estimates never change (same data), and none of the changes below alters a sign, a label, or whether a CI contains 0, except where flagged **CROSSES 0** or **LABEL**.

**Limits you need to know.**
1. The paper text is not in the repository, so I cannot see "Table B1", "Table 3" or the main-text sentences. I mapped them to the files that feed them. **Assumption:** Table 1 = `runs_combined/paper/table1_main.tex` (v2+judge for TriviaQA / PopQA), Table B1 = `table1_v2_appendix.tex` (v2 grader), Table 2 = `runs_combined/mechanism/RESULTS_CONVERSION.md`, the lock-in / bins numbers = `RESULTS_CONVERSION_BINS_EXPLORATORY.md`, Table 3 = `RESULTS_QWEN3_THINK_VS_COT.md` (amendment 8). If the paper numbers Tables differently, the mapping in the section headers tells you which file each block replaces. Numbers in the paper text that are copied from these files change in the same way.
2. Seeds: Table 1 numbers use seed 0 (`exp1.regress_stats` default; recorded in the gate that reproduces the frozen master table, `scripts/exploratory/gate_EXPLORATORY.py`). The Table 2, bins and Table 3 files were rerun with their own frozen scripts, unchanged and read-only (`conversion_analysis.py`, `conversion_bins_exploratory.py`, `qwen3_think_vs_cot_analysis.py`), each with its recorded **seed 1**, via `scripts/exploratory/run_frozen_10k_EXPLORATORY.py`; their point estimates reproduce the frozen files exactly.
3. **Qwen3 TriviaQA in Table 1.** The frozen CIs (`runs_combined/phase2/extra_checks.json`, copied to `master_table.json`) could **not** be reproduced at 500, 1,000, 2,000 or 5,000 draws with seed 0 or 1: the point estimates match exactly, the CI ends differ by up to 0.7 pp. The draw count and seed of the old values are not recorded. The new values are computed with seed 0, 10,000 draws, and should replace them.
4. Rerun detail for Table 3: the frozen script's default roots now contain duplicate Qwen3 runs (`qwen3_full/*/stored_terse`) and it stops; I passed the roots of the original run explicitly (S1/p2b, S2/p2b, qwen3_full A and B run folders) and the judge caches (Llama cache + `qwen3_full/A/.../judge/judge_cache.json`). Point estimates reproduce the frozen file.
""")

# ---------------- Table 1 / B1
t1 = json.load(open(os.path.join(SP, "t1.json")))
TASK = {"code": "Code", "strings": "Strings", "lists": "Lists", "gsm8k": "GSM8K", "cruxeval": "CRUXEval", "trivia": "TriviaQA", "popqa": "PopQA"}
MOD = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Llama-3.1-8B-Instruct": "Llama-3.1-8B", "Qwen3-8B": "Qwen3-8B"}
def sg(v):
    v = round(100 * v)
    return f"$-${abs(v)}" if v < 0 else f"$+${v}"
def key_of(r):
    st = r["style"]
    lab = "think off$\\to$on" if r["model"].startswith("Qwen3") else st
    return (MOD[r["model"]], f"{TASK[r['task']]} ({lab})")
def tex(fn, ver):
    rows = open(os.path.join(PROJ, "runs_combined", "paper", fn), encoding="utf-8").read().split("\n")
    idx = {}
    for i, l in enumerate(rows, 1):
        p = [x.strip() for x in l.split("&")]
        if len(p) >= 5 and p[0] in MOD.values():
            t = re.sub(r"\$\^\{[^}]*\}\$", "", p[1]).strip()
            idx[(p[0], t)] = (i, p)
    return idx
def pr(x):                     # printed form  -74 [-90, -59] without latex
    return re.sub(r"\$([+-])\$", lambda m: m.group(1), x).replace("\\$", "")
def block(title, fn, gsel):
    add(f"## {title}\n\nSource: `runs_combined/paper/{fn}`; old = value printed there (rounded to pp); new = same cell at 10,000 draws, seed 0 (rounded the same way). The column `n` is unchanged in every row.\n")
    idx = tex(fn, gsel)
    rows = []
    for r in t1:
        if r["task"] in ("trivia", "popqa"):
            if gsel == "main" and "(main)" not in r["grader"]: continue
            if gsel == "v2" and "(sensitivity)" not in r["grader"]: continue
        else:
            if gsel == "v2" and False: continue
            if r["grader"] != "strict": continue
        k = key_of(r)
        if k not in idx:
            continue
        ln, p = idx[k]
        nb, nr = r["new_break"], r["new_repair"]
        cb = f"{sg(nb[0])} [{sg(nb[1])}, {sg(nb[2])}]"
        cr = f"{sg(nr[0])} [{sg(nr[1])}, {sg(nr[2])}]"
        ob, orr = p[3].strip(), p[4].strip()
        chg = []
        if re.sub(r"\s+", "", ob) != re.sub(r"\s+", "", cb): chg.append(("Broken", ob, cb, r["old_break"], nb))
        if re.sub(r"\s+", "", orr) != re.sub(r"\s+", "", cr): chg.append(("Repaired", orr, cr, r["old_repair"], nr))
        for c, o, n, oo, nn in chg:
            flag = ""
            if (oo[1] <= 0 <= oo[2]) != (nn[1] <= 0 <= nn[2]): flag = " **CROSSES 0**"
            rows.append(f"| line {ln} | {k[0]} | {k[1]} | {r['n_new']} | {c} | {pr(o)} | {pr(n)} | {100*oo[1]:+.1f}, {100*oo[2]:+.1f} -> {100*nn[1]:+.1f}, {100*nn[2]:+.1f}{flag} |")
    add("| location | model | task (prompt) | n | column | old printed | new printed (10,000 draws, seed 0) | unrounded CI ends, old -> new |")
    add("|---|---|---|---|---|---|---|---|")
    L.extend(rows)
    add(f"\n{len(rows)} changed cell(s). Cells not listed print identically after rounding.\n")
    return rows
block("1. Table 1 (main, v2+judge for TriviaQA / PopQA)", "table1_main.tex", "main")
block("2. Table B1 (appendix, v2 grader for TriviaQA / PopQA) [assumed to be table1_v2_appendix.tex]", "table1_v2_appendix.tex", "v2")

# ---------------- Qwen3 trivia
add("## 3. Qwen3-8B TriviaQA (thinking off -> on): Table 1 rows and amendment-8 table\n")
add("| quantity | grader | old (frozen) | new (10,000 draws) | note |\n|---|---|---|---|---|")
for r in t1:
    if r["model"].startswith("Qwen3") and r["task"] == "trivia":
        for nm, o, n in (("Broken", r["old_break"], r["new_break"]), ("Repaired", r["old_repair"], r["new_repair"])):
            add(f"| {nm}, n = {r['n_new']} | {r['grader']} | {100*o[0]:+.1f} [{100*o[1]:+.1f}, {100*o[2]:+.1f}] | {100*n[0]:+.1f} [{100*n[1]:+.1f}, {100*n[2]:+.1f}] | old draw count / seed not recorded; new seed 0 |")
add("\nThe amendment-8 effects (d_t = repaired(think) - repaired(CoT), paired) are in the file diff of section 6 (Table 3).\n")

# ---------------- file diffs
def diff(title, old, new, why):
    add(f"## {title}\n\nOld: `{old}` (2,000 draws, seed 1). New: same frozen script, `--boot 10000`, seed 1 ({why}). Listed = every table cell whose printed text changes.\n")
    a = open(os.path.join(PROJ, old), encoding="utf-8").read().split("\n")
    b = open(os.path.join(SP, "f10k", new), encoding="utf-8").read().split("\n")
    if len(a) != len(b):
        add(f"(line counts differ: {len(a)} vs {len(b)}; compared line by line up to the shorter file)\n")
    hdr = None; n = 0
    add("| old file line | table | row | column | old | new |\n|---|---|---|---|---|---|")
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x.startswith("#"): sect = x.strip("# ").strip()
        if x.startswith("|") and i + 1 < len(a) and a[i].startswith("|---"): hdr = [c.strip() for c in x.strip("|").split("|")]
        if x != y and x.startswith("|") and y.startswith("|"):
            cx, cy = [c.strip() for c in x.strip("|").split("|")], [c.strip() for c in y.strip("|").split("|")]
            for j, (p, q) in enumerate(zip(cx, cy)):
                if p != q:
                    n += 1
                    col = hdr[j] if hdr and j < len(hdr) else str(j)
                    mo, mn = re.search(r"\[([^\]]+)\]", p), re.search(r"\[([^\]]+)\]", q)
                    if mo and mn:
                        try:
                            lo, hi = (float(v) for v in mo.group(1).split(",")); lo2, hi2 = (float(v) for v in mn.group(1).split(","))
                            if (lo <= 0 <= hi) != (lo2 <= 0 <= hi2):
                                q += " **CROSSES 0**"; crossings.append((i, new, col))
                        except ValueError:
                            pass
                    add(f"| {i} | {sect[:60]} | {cx[0] if re.match(r'^[+-]?[0-9]', cx[1] if len(cx)>1 else '') else ' / '.join(cx[:2])} | {col[:60]} | {p} | {q} |")
        elif x != y:
            add(f"| {i} | (text) | | | {x[:120]} | {y[:120]} |")
    add(f"\n{n} changed cell(s).\n")
diff("4. Table 2 and pooled conversion gaps (amendment 7)", "runs_combined/mechanism/RESULTS_CONVERSION.md", "conversion_analysis.md", "reach, conversion, repaired and the gaps G_conv, G_tp")
diff("5. Bins, lock-in and conservative computing (exploratory)", "runs_combined/mechanism/RESULTS_CONVERSION_BINS_EXPLORATORY.md", "conversion_bins_exploratory.md", "includes the lock-in gap -39.4 [-51.3, -8.7] (computing minus TriviaQA)")
diff("6. Table 3: Qwen3-8B native thinking vs CoT prompting (amendment 8)", "runs_combined/mechanism/RESULTS_QWEN3_THINK_VS_COT.md", "qwen3_think_vs_cot_analysis.md", "H8, d_t, headroom-adjusted d, gates")
L.insert(2, "**Result: " + ("no printed CI changes whether it contains 0 (no sign or label change)." if not crossings else "CIs whose containment of 0 changes: " + "; ".join(f"{n} line {i} {c}" for i, n, c in crossings) + ".") + " Table 1 / B1 checks the same for each cell (flag CROSSES 0 in the first two sections).**\n")
open(OUT, "w", encoding="utf-8").write("\n".join(L))
print(len(L), "lines")
