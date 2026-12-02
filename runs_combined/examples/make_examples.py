"""Random worked examples for the master-table cells (CPU only; reads existing results, changes none of them).

Pairing / selection / grading are the master table's (runs_combined/phase2/paper_analysis.py, build_master.py):
  * runs: first run per (model, task, style) over phase2/roots.txt, terse style per family as in paper_analysis.STY, partner = the `cot` run
          (Qwen3: direct_nothink = terse, direct_think = thinking ON);
  * grading: strict parsing; trivia / PopQA = v2 aliases + Llama judge cache (v2+judge, main);
  * selected item = terse samples 1-8 all valid, identical and wrong (exp1._selected);
  * repaired = cot samples 9-16: the correct answer is the strict plurality (exp1._fate == maj_correct); not repaired = still_uw / mixed_wrong.
The EXAMPLES are drawn at random (fixed SEED) from the selected items, after removing every item whose question appears in
popqa_blind_audit.csv, unrepaired_audit.csv or outdated_gold_check.csv.  An item is only eligible if the 16-sample cot vote agrees with its 9-16 status.

usage: python -I runs_combined/examples/make_examples.py      -> EXAMPLES.md, examples.csv, selection_check.txt (next to this file)"""
import csv, glob, json, os, random, re, sys
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1

SEED = 2026
N_REP, N_NOT, N_Q3 = 2, 2, 3
ROOTS = open(os.path.join(PROJ, "runs_combined", "phase2", "roots.txt")).read().split()
JUDGE_CACHE = os.path.join(PROJ, "run-pilot-results", "runs_JUDGE_unz", "runs_JUDGE", "llama", "judge_cache.json")
JM = {q: {x for x, v in d.items() if v == "correct"} for q, d in json.load(open(JUDGE_CACHE))["verdicts"].items()}
TASKS = ["code", "strings", "lists", "gsm8k", "cruxeval", "trivia", "popqa"]
TNAME = {"code": "code", "strings": "strings", "lists": "lists", "gsm8k": "GSM8K", "cruxeval": "CRUXEval", "trivia": "TriviaQA", "popqa": "PopQA"}
STY = {"Qwen2.5": {"code": "direct", "strings": "direct", "lists": "direct", "gsm8k": "direct", "cruxeval": "default", "trivia": "direct", "popqa": "default"},
       "Llama": {t: "direct" for t in TASKS}}
MODEL = {"Qwen2.5": "Qwen2.5-7B-Instruct", "Llama": "Llama-3.1-8B-Instruct", "Qwen3": "Qwen3-8B"}


# ------------------------------------------------------------------ run discovery (same first-wins rule as exp1._discover_runs)
def find_runs():
    runs = {}
    for r in ROOTS:
        for cp in sorted(glob.glob(os.path.join(PROJ, r, "*", "sample_config.json"))):
            c = json.load(open(cp))
            runs.setdefault((c["model"].split("/")[-1], c["task"], c.get("prompt_style") or "default"), os.path.dirname(cp))
    return runs


RUNS = find_runs()
_cache = {}


def load(key):
    if key not in _cache:
        d = RUNS[key]
        cfg = json.load(open(os.path.join(d, "sample_config.json")))
        _cache[key] = (d, cfg, exp1.load_samples(d))
    return _cache[key]


# ------------------------------------------------------------------ audit exclusion (matched on the question text)
def norm_q(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def audit_questions():
    out = {}
    for name, rel in (("popqa_blind_audit", "runs_combined/checks/popqa_blind_audit.csv"), ("unrepaired_audit", "runs_combined/mechanism/unrepaired_audit.csv"),
                      ("outdated_gold_check", "runs_combined/mechanism/outdated_gold_check.csv")):
        with open(os.path.join(PROJ, rel), encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                out.setdefault(norm_q(row["question"]), set()).add(name)
    return out


AUDIT = audit_questions()


def question_of(row):
    m = re.search(r"Question:\s*(.*?)\n\s*\n", row["user"], re.S)
    return m.group(1) if m else None


# ------------------------------------------------------------------ helpers
def fence(text, lang=""):
    n = max([len(x) for x in re.findall(r"`+", text)] + [2]) + 1
    return "`" * n + lang + "\n" + text.rstrip("\n") + "\n" + "`" * n


def cut_lines(text, n, head=None, tail=0):
    ls = text.rstrip().split("\n")
    if len(ls) <= n:
        return "\n".join(ls), False
    head = head if head is not None else n
    keep = ls[:head] + [f"[... {len(ls) - head - tail} more lines omitted ...]"] + (ls[-tail:] if tail else [])
    return "\n".join(keep), True


def clip_long(text, w=500):
    return "\n".join(l if len(l) <= w else l[:w] + " [...]" for l in text.split("\n"))


def answer_line(text):
    ls = [l for l in text.strip().split("\n") if l.strip()]
    for l in reversed(ls):
        if l.strip().upper().startswith("ANSWER"):
            return l.strip()
    return ls[-1].strip() if ls else ""


def counts_str(keys):
    c = Counter(k for k in keys if k is not None)
    s = "; ".join(f"{k} = {v}" for k, v in sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0]))))
    n_inv = sum(k is None for k in keys)
    return s + (f"; (invalid/truncated) = {n_inv}" if n_inv else "")


def count_table(keys, truth, topn=8):
    c = Counter(k for k in keys if k is not None)
    items = sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0])))
    lines = ["| answer | count / 16 | |", "|---|---:|---|"]
    for k, v in items[:topn]:
        lines.append(f"| {str(k).replace('|', '/')} | {v} | {'**correct**' if k == truth else ''} |")
    rest = items[topn:]
    if rest:
        lines.append(f"| ({len(rest)} other answers) | {sum(v for _, v in rest)} | {'**correct** among them' if any(k == truth for k, _ in rest) else ''} |")
    n_inv = sum(k is None for k in keys)
    if n_inv:
        lines.append(f"| (invalid / truncated) | {n_inv} | |")
    return "\n".join(lines)


def top_key(keys):
    c = Counter(k for k in keys if k is not None)
    if not c:
        return None, 0, 0
    best = max(c.values())
    k = sorted([k for k, v in c.items() if v == best], key=str)[0]
    return k, best, sum(c.values())


def truth_display(row, task):
    meta = row.get("meta", {})
    if task in ("trivia", "popqa"):
        al = [a for a in meta.get("aliases_norm", []) if a != row["truth"]]
        return str(meta.get("value", row["truth"])), al
    return str(row["truth"]), []


def pair_data(fam, task, terse_key, cot_key, grade_judge):
    print("pair", fam, task, terse_key[2], flush=True)
    d_t, cfg_t, rows_t = load(terse_key)
    d_c, cfg_c, rows_c = load(cot_key)
    print("  loaded; alias map...", flush=True)
    am_t = exp1._maybe_alias_map([("", "", cfg_t, rows_t)])
    am_c = exp1._maybe_alias_map([("", "", cfg_c, rows_c)])
    kt = exp1._keys_for(rows_t, task, False, am_t, judge=JM if grade_judge else None)
    kc = exp1._keys_for(rows_c, task, False, am_c, judge=JM if grade_judge else None)
    byc = {r["id"]: r for r in rows_c}
    items = []
    for r in rows_t:
        i = r["id"]
        if i not in byc:
            continue
        t, c = kt[i], kc[i]
        truth = r["truth"]
        sel = exp1._selected(t[:8], truth)
        lab16 = exp1.label_step(t, truth, 12)
        fate = exp1._fate(c[8:16], truth)
        cc = Counter(k for k in c if k is not None)
        topc = max(cc.values()) if cc else 0
        plur16 = bool(cc.get(truth, 0) > 0 and all(cc[truth] > v for k, v in cc.items() if k != truth))
        truth_is_top = bool(cc.get(truth, 0) == topc and topc > 0)
        q = question_of(r)
        excl = sorted(AUDIT.get(norm_q(q), [])) if q else []
        items.append(dict(id=i, row=r, crow=byc[i], kt=t, kc=c, truth=truth, sel=sel, uw16=lab16["category"] == "unan_wrong", fate=fate, plur16=plur16,
                          truth_is_top=truth_is_top, question=q, excluded=excl))
    return dict(fam=fam, task=task, terse_key=terse_key, cot_key=cot_key, d_t=d_t, d_c=d_c, cfg_t=cfg_t, cfg_c=cfg_c, items=items, judge=grade_judge)


def summarize(P):
    S = [x for x in P["items"] if x["sel"]]
    rep = [x for x in S if x["fate"] == "maj_correct"]
    notrep = [x for x in S if x["fate"] in ("still_uw", "mixed_wrong")]
    lowv = [x for x in S if x["fate"] == "low_valid"]
    elig_rep = [x for x in rep if x["plur16"] and not x["excluded"]]
    elig_not = [x for x in notrep if (not x["plur16"]) and (not x["truth_is_top"]) and not x["excluded"]]
    return dict(n_items=len(P["items"]), n_uw16=sum(x["uw16"] for x in P["items"]), n_sel=len(S), n_rep=len(rep), n_notrep=len(notrep), n_lowv=len(lowv),
                n_excl=sum(1 for x in S if x["excluded"]), elig_rep=elig_rep, elig_not=elig_not, S=S)


def draw(pool, k, tag):
    rng = random.Random(f"{SEED}|{tag}")
    pool = sorted(pool, key=lambda x: x["id"])
    return rng.sample(pool, min(k, len(pool)))


# ------------------------------------------------------------------ example rendering
CSV_FIELDS = ["example_id", "section", "family", "model", "task", "terse_style", "cot_style", "grader", "item_id", "group", "pop_bin", "s_pop", "seed",
              "system_prompt", "prompt_as_shown", "correct_answer", "aliases", "terse_top_answer", "terse_top_count", "terse_n_valid", "terse_counts_16",
              "terse_samples_1_8_unanimous", "terse_one_reply", "cot_counts_16", "cot_top_answer", "cot_top_count", "cot_n_valid", "cot_correct_count_16",
              "cot_correct_is_strict_plurality_16", "cot_fate_samples_9_16", "master_status", "shown_reply_sample_index", "shown_reply_full", "shown_reply_cut_in_md",
              "thinking_trace_full", "thinking_off_counts_16", "thinking_on_counts_16", "audit_excluded_matches"]
CSV_ROWS = []
MD = {}


def render(P, x, section, label, ex_no, eid):
    row, task, fam = x["row"], P["task"], P["fam"]
    meta = row.get("meta", {})
    value, aliases = truth_display(row, task)
    tk, tcnt, tvalid = top_key(x["kt"])
    ck, ccnt, cvalid = top_key(x["kc"])
    cot_correct = sum(1 for k in x["kc"] if k == x["truth"])
    # reply ending in the cot majority answer: random among cot samples whose key == majority (seeded)
    cands = [j for j, k in enumerate(x["kc"]) if k is not None and k == ck]
    j = random.Random(f"{SEED}|reply|{eid}").choice(cands)
    reply = x["crow"]["samples"][j]["text"]
    reply_cut, was_cut = cut_lines(clip_long(reply), 60, head=60)
    prompt_full = row["user"]
    prompt_cut, pcut = cut_lines(prompt_full, 25, head=18, tail=5)
    system = row.get("system", "")
    tersej = next(j2 for j2, k in enumerate(x["kt"]) if k == tk)
    status = "repaired" if x["fate"] == "maj_correct" else x["fate"]
    pop = f"{meta.get('pop_bin')} (0 = rarest ... 4 = most famous; popularity s_pop = {meta.get('s_pop')})" if task == "popqa" else None
    md = [f"#### {label} — item `{x['id']}`", ""]
    md.append(f"*{TNAME[task]} · {MODEL[fam]} · terse = {P['terse_key'][2]}, cot = {P['cot_key'][2]}*" + (f" · **popularity bin: {pop}**" if pop else ""))
    md += ["", "**Prompt as shown to the model** (system, then user)" + (f" — shortened: {len(prompt_full.splitlines())} lines" if pcut else ""), "", fence(f"[system] {system}\n[user]\n{prompt_cut}"), ""]
    ans = f"**Correct answer:** {value}" + (f"  ·  accepted aliases: {', '.join(aliases[:12])}" + (" …" if len(aliases) > 12 else "") if aliases else "")
    md += [ans, ""]
    md += [f"**Terse answer:** `{tk}` in **{tcnt}/16** samples (valid {tvalid}/16; the first 8 samples were unanimous)", ""]
    md += [f"**Cot answers (16 samples)** — correct answer given {cot_correct}/16; samples 9-16 outcome: **{status}**", "", count_table(x["kc"], x["truth"]), ""]
    md += [f"**One cot reply** (sample {j + 1}, ends in the majority answer `{ck}`){' — cut at 60 lines' if was_cut else ''}", "", fence(reply_cut), ""]
    MD.setdefault((fam, task, section), []).append("\n".join(md))
    CSV_ROWS.append({
        "example_id": eid, "section": section, "family": fam, "model": MODEL[fam], "task": task, "terse_style": P["terse_key"][2], "cot_style": P["cot_key"][2],
        "grader": "v2+judge" if P["judge"] else "strict", "item_id": x["id"], "group": row.get("group"), "pop_bin": meta.get("pop_bin") if task == "popqa" else "",
        "s_pop": meta.get("s_pop") if task == "popqa" else "", "seed": SEED, "system_prompt": system, "prompt_as_shown": prompt_full, "correct_answer": value,
        "aliases": " | ".join(aliases), "terse_top_answer": tk, "terse_top_count": tcnt, "terse_n_valid": tvalid, "terse_counts_16": counts_str(x["kt"]),
        "terse_samples_1_8_unanimous": True, "terse_one_reply": row["samples"][tersej]["text"], "cot_counts_16": counts_str(x["kc"]), "cot_top_answer": ck,
        "cot_top_count": ccnt, "cot_n_valid": cvalid, "cot_correct_count_16": cot_correct, "cot_correct_is_strict_plurality_16": x["plur16"],
        "cot_fate_samples_9_16": x["fate"], "master_status": status, "shown_reply_sample_index": j + 1, "shown_reply_full": reply, "shown_reply_cut_in_md": was_cut,
        "thinking_trace_full": "", "thinking_off_counts_16": "", "thinking_on_counts_16": "", "audit_excluded_matches": ""})


def render_q3(P, x, ex_no, eid):
    row, task = x["row"], P["task"]
    value, aliases = truth_display(row, task)
    tk, tcnt, tvalid = top_key(x["kt"])
    ck, ccnt, cvalid = top_key(x["kc"])
    on_correct = sum(1 for k in x["kc"] if k == x["truth"])
    cands = [j for j, k in enumerate(x["kc"]) if k is not None and k == ck]
    j = random.Random(f"{SEED}|think|{eid}").choice(cands)
    full = x["crow"]["samples"][j]["text"]
    m = re.search(r"<think>(.*?)</think>", full, re.S)
    trace = (m.group(1) if m else full).strip()
    final = full.split("</think>")[-1].strip() if "</think>" in full else ""
    tl = len(trace.splitlines())
    trace_cut, tcut = cut_lines(clip_long(trace, 400), 18, head=12, tail=5)
    status = "repaired" if x["fate"] == "maj_correct" else x["fate"]
    prompt_cut, pcut = cut_lines(row["user"], 25, head=18, tail=5)
    md = [f"#### Example {ex_no} — item `{x['id']}` — thinking ON outcome (samples 9-16): **{status}**", ""]
    md += [f"*{TNAME[task]} · Qwen3-8B · terse = thinking OFF (direct_nothink), thinking ON = direct_think*", ""]
    md += ["**Prompt as shown to the model**" + (f" — shortened: {len(row['user'].splitlines())} lines" if pcut else ""), "", fence(f"[system] {row.get('system', '')}\n[user]\n{prompt_cut}"), ""]
    md += [f"**Correct answer:** {value}" + (f"  ·  accepted aliases: {', '.join(aliases[:12])}" if aliases else ""), ""]
    md += [f"**Thinking OFF:** `{tk}` in **{tcnt}/16** samples (first 8 unanimous)", "", count_table(x["kt"], x["truth"]), ""]
    md += [f"**Thinking ON (16 samples)** — correct answer given {on_correct}/16", "", count_table(x["kc"], x["truth"]), ""]
    md += [f"**One thinking trace** (sample {j + 1}, ends in `{ck}`; {tl} lines" + (", shortened" if tcut else "") + ")", "", fence(trace_cut), "",
           f"Final line of that reply: `{final.splitlines()[-1] if final else '(none)'}`", ""]
    MD.setdefault(("Qwen3", task, "think"), []).append("\n".join(md))
    CSV_ROWS.append({
        "example_id": eid, "section": "C_qwen3_thinking", "family": "Qwen3", "model": MODEL["Qwen3"], "task": task, "terse_style": "direct_nothink", "cot_style": "direct_think",
        "grader": "v2+judge" if P["judge"] else "strict", "item_id": x["id"], "group": row.get("group"), "pop_bin": "", "s_pop": "", "seed": SEED,
        "system_prompt": row.get("system", ""), "prompt_as_shown": row["user"], "correct_answer": value, "aliases": " | ".join(aliases), "terse_top_answer": tk,
        "terse_top_count": tcnt, "terse_n_valid": tvalid, "terse_counts_16": counts_str(x["kt"]), "terse_samples_1_8_unanimous": True, "terse_one_reply": "",
        "cot_counts_16": counts_str(x["kc"]), "cot_top_answer": ck, "cot_top_count": ccnt, "cot_n_valid": cvalid, "cot_correct_count_16": on_correct,
        "cot_correct_is_strict_plurality_16": x["plur16"], "cot_fate_samples_9_16": x["fate"], "master_status": status, "shown_reply_sample_index": j + 1,
        "shown_reply_full": full, "shown_reply_cut_in_md": tcut, "thinking_trace_full": trace, "thinking_off_counts_16": counts_str(x["kt"]),
        "thinking_on_counts_16": counts_str(x["kc"]), "audit_excluded_matches": ""})


# ------------------------------------------------------------------ main
SUMMARY = []
CHECK = []
master = {(r["model"][:6], r["task"], r["style"], r["grader"]): r for r in json.load(open(os.path.join(PROJ, "runs_combined", "phase2", "master_table.json")))}
AUDIT_HITS = Counter()
for fam in ("Qwen2.5", "Llama"):
    for task in TASKS:
        style = STY[fam][task]
        P = pair_data(fam, task, (MODEL[fam], task, style), (MODEL[fam], task, "cot"), task in ("trivia", "popqa"))
        S = summarize(P)
        reps = draw(S["elig_rep"], N_REP, f"{fam}|{task}|rep")
        nots = draw(S["elig_not"], N_NOT, f"{fam}|{task}|not")
        for n, x in enumerate(reps, 1):
            render(P, x, "A", f"A{n}. REPAIRED", n, f"{fam}-{task}-A{n}")
        for n, x in enumerate(nots, 1):
            render(P, x, "B", f"B{n}. NOT REPAIRED", n, f"{fam}-{task}-B{n}")
        for x in S["S"]:
            for a in x["excluded"]:
                AUDIT_HITS[(fam, task, a)] += 1
        SUMMARY.append(dict(fam=fam, task=task, style=style, **{k: v for k, v in S.items() if k not in ("elig_rep", "elig_not", "S")}, n_elig_rep=len(S["elig_rep"]),
                            n_elig_not=len(S["elig_not"]), shown_rep=len(reps), shown_not=len(nots)))
        mk = (MODEL[fam][:6], task, style, "v2+judge (main)" if task in ("trivia", "popqa") else "strict")
        mr = master.get(mk)
        mn = mr["fix"]["n"] if mr and mr.get("fix") else None
        CHECK.append(f"{fam:8s} {task:9s} {style:8s} my n_sel={S['n_sel']:4d}  master n_sel={mn}  {'OK' if mn == S['n_sel'] else 'MISMATCH'}")
Q3 = {"code": "strict", "gsm8k": "strict", "trivia": "v2+judge (main)"}
Q3S = []
for task in ("code", "gsm8k", "trivia"):
    P = pair_data("Qwen3", task, ("Qwen3-8B", task, "direct_nothink"), ("Qwen3-8B", task, "direct_think"), task == "trivia")
    S = summarize(P)
    pool = [x for x in S["S"] if not x["excluded"] and x["fate"] != "low_valid" and any(k is not None and k == top_key(x["kc"])[0] for k in x["kc"])]
    picks = draw(pool, N_Q3, f"Qwen3|{task}|think")
    for n, x in enumerate(picks, 1):
        render_q3(P, x, n, f"Qwen3-{task}-T{n}")
    Q3S.append(dict(task=task, n_uw16=S["n_uw16"], n_sel=S["n_sel"], n_rep=S["n_rep"], n_notrep=S["n_notrep"], n_lowv=S["n_lowv"], n_excl=S["n_excl"], shown=len(picks)))
    mr = master.get(("Qwen3-", task, "direct_nothink", Q3[task]))
    mn = mr["fix"]["n"] if mr and mr.get("fix") else None
    CHECK.append(f"Qwen3     {task:9s} nothink  my n_sel={S['n_sel']:4d}  master n_sel={mn}  {'OK' if mn == S['n_sel'] else 'MISMATCH'}")

# ------------------------------------------------------------------ write
out = ["# Worked examples: terse unanimously wrong → does cot repair it?", ""]
out += ["Random examples from the cells of the master table. **Nothing is cherry-picked**: items are drawn with a fixed seed "
        f"(`{SEED}`, `random.Random` on a per-cell string) from the selected items, after removing every item whose question is in `popqa_blind_audit.csv`, "
        "`unrepaired_audit.csv` or `outdated_gold_check.csv` (labelling unfinished).", ""]
out += ["**Definitions (as in the master table).** Pairing: the terse run (style per family as in `paper_analysis.py`) and its `cot` run, same items. "
        "Grading: strict for computing tasks; v2 aliases + Llama judge for TriviaQA / PopQA. "
        "*Selected* = terse samples 1-8 all valid, identical and wrong. *Repaired* = in the cot samples 9-16 the correct answer is the strict plurality; "
        "*not repaired* = still unanimous-wrong or mixed-but-wrong. (Samples 9-16 are the split-half 'fresh' samples; the tables below show all 16.) "
        "To be shown, an item's 16-sample cot vote must agree with its 9-16 status. Terse counts are out of 16 and can be below 16/16 because only samples 1-8 had to be unanimous.", ""]
out += ["## Summary", "", "| model | task | terse style | items | unanimous-wrong, all 16 | **selected** (UW on samples 1-8) | repaired (cot 9-16) | not repaired | cot low-valid | excluded (in audit files) | eligible rep / not | shown A / B |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
for s in SUMMARY:
    out.append(f"| {s['fam']} | {TNAME[s['task']]} | {s['style']} | {s['n_items']} | {s['n_uw16']} | {s['n_sel']} | {s['n_rep']} ({100 * s['n_rep'] / max(1, s['n_sel']):.0f}%) | {s['n_notrep']} | "
               f"{s['n_lowv']} | {s['n_excl']} | {s['n_elig_rep']} / {s['n_elig_not']} | {s['shown_rep']} / {s['shown_not']} |")
for t in Q3S:
    out.append(f"| Qwen3 (OFF → ON) | {TNAME[t['task']]} | direct_nothink | – | {t['n_uw16']} | {t['n_sel']} | {t['n_rep']} ({100 * t['n_rep'] / max(1, t['n_sel']):.0f}%) | {t['n_notrep']} | {t['n_lowv']} | {t['n_excl']} | – | {t['shown']} (random) |")
out += ["", "'Repaired' here is the **raw** share of selected items whose cot 9-16 majority is correct; the master table's *repaired* is that share minus the control (terse 9-16) share, so the two differ. "
        "The *selected* column equals the master table's `n sel` (checked in `selection_check.txt`).", ""]
for fam in ("Qwen2.5", "Llama"):
    out += [f"## {MODEL[fam]}", ""]
    for task in TASKS:
        out += [f"### {MODEL[fam]} · {TNAME[task]}", "", "##### A) REPAIRED — terse unanimously wrong, cot made the correct answer the majority", ""]
        out += MD.get((fam, task, "A"), ["*(no eligible example)*"])
        out += ["##### B) NOT REPAIRED — terse unanimously wrong, cot did not fix it", ""]
        out += MD.get((fam, task, "B"), ["*(no eligible example)*"])
out += ["## Qwen3-8B: thinking OFF vs ON", "", "Items selected on thinking-OFF samples 1-8 (unanimous, wrong); thinking-ON outcome from samples 9-16. 3 random items per task, whatever the outcome.", ""]
for task in ("code", "gsm8k", "trivia"):
    out += [f"### Qwen3-8B · {TNAME[task]}", ""] + MD.get(("Qwen3", task, "think"), ["*(none)*"])
open(os.path.join(HERE, "EXAMPLES.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
with open(os.path.join(HERE, "examples.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    w.writeheader()
    w.writerows(CSV_ROWS)
chk = CHECK + ["", "audit-question hits among selected items (matched on question text):"] + [f"  {k}: {v}" for k, v in sorted(AUDIT_HITS.items())]
chk += ["", f"audit questions loaded: {len(AUDIT)}"]
open(os.path.join(HERE, "selection_check.txt"), "w", encoding="utf-8").write("\n".join(chk) + "\n")
print("\n".join(chk))
print(len(CSV_ROWS), "examples written")
