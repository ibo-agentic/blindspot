"""A. "Does the gold answer ever appear?"  B. unrepaired-answer audit sheet.  CPU only; reads the stored runs, writes into this folder.

Cells: the 16 master-table cells with hidden states + the 3 Qwen3 rows (thinking OFF -> ON), paired exactly as exp1.py pairs them
(first run per (model, task, style) over runs_combined/phase2/roots.txt; see runs_combined/checks/PAIRING_AND_AUDIT_CHECK.md, table 1.2).
Grader: strict for computing tasks; v2+judge (Llama-3.1-8B judge cache, prompt v2) for trivia / PopQA, as in the master table.
Selected item  = unanimous-wrong on terse samples 1-8 (exp1._selected), under that grader.
repaired       = cot fate on cot samples 9-16 is 'maj_correct' (exp1._fate; the item-level version of the split-half 'repaired';
                 the control fate is never maj_correct for a selected item in the stored data).
n_correct_cot  = number of the 16 cot samples whose key equals the truth;  ever_correct_cot = n_correct_cot >= 1.
gold_in_reasoning (trivia / PopQA): some accepted gold form (normalize_answer of the gold value and of every v2 alias in the item's
                 meta, >= 4 characters) occurs as WHOLE WORDS in normalize_answer(reply) of any of the 16 cot replies.
                 Main variant ignores forms that already occur in the question text (they would be echoed); 'any' keeps them.
CIs: item bootstrap (resample items within each cell; pooled groups resample within every cell), 2000 draws, percentile 95%.
usage: python runs_combined/mechanism/gold_presence.py"""
import csv, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1  # noqa: E402

R = "run-pilot-results/"
CELLS = [  # (label, model, task, terse style, terse folder, cot folder, group)
    ("Llama code direct", "Llama", "code", "direct", "unzipped_journalrun/runs_journal/Llama-3.1-8B-Instruct__code__direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__code__cot", "computing"),
    ("Llama strings direct", "Llama", "strings", "direct", "unzipped_journalrun/runs_journal/Llama-3.1-8B-Instruct__strings__direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__strings__cot", "computing"),
    ("Llama lists direct", "Llama", "lists", "direct", "unzipped_journalrun/runs_journal/Llama-3.1-8B-Instruct__lists__direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__lists__cot", "computing"),
    ("Llama gsm8k direct", "Llama", "gsm8k", "direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__gsm8k__direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__gsm8k__cot", "computing"),
    ("Llama cruxeval direct", "Llama", "cruxeval", "direct", "unzipped_S2/runs_S2/p2c/Llama-3.1-8B-Instruct__cruxeval__direct", "unzipped_S2/runs_S2/p2c/Llama-3.1-8B-Instruct__cruxeval__cot", "computing"),
    ("Qwen2.5 code direct", "Qwen2.5", "code", "direct", "unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__code__direct", "unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__code__cot", "computing"),
    ("Qwen2.5 strings direct", "Qwen2.5", "strings", "direct", "unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__strings__direct", "unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__strings__cot", "computing"),
    ("Qwen2.5 lists direct", "Qwen2.5", "lists", "direct", "unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__lists__direct", "unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__lists__cot", "computing"),
    ("Qwen2.5 gsm8k default", "Qwen2.5", "gsm8k", "default", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__gsm8k", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__gsm8k__cot", "computing"),
    ("Qwen2.5 gsm8k direct", "Qwen2.5", "gsm8k", "direct", "unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__gsm8k__direct", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__gsm8k__cot", "computing"),
    ("Qwen2.5 cruxeval default", "Qwen2.5", "cruxeval", "default", "unzipped_S2/runs_S2/p2c/Qwen2.5-7B-Instruct__cruxeval", "unzipped_S2/runs_S2/p2c/Qwen2.5-7B-Instruct__cruxeval__cot", "computing"),
    ("Llama trivia direct", "Llama", "trivia", "direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__cot", "trivia"),
    ("Qwen2.5 trivia default", "Qwen2.5", "trivia", "default", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia__cot", "trivia"),
    ("Qwen2.5 trivia direct", "Qwen2.5", "trivia", "direct", "unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__trivia__direct", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia__cot", "trivia"),
    ("Llama popqa direct", "Llama", "popqa", "direct", "unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__direct", "unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__cot", "popqa"),
    ("Qwen2.5 popqa default", "Qwen2.5", "popqa", "default", "unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa", "unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa__cot", "popqa"),
    ("Qwen3 code nothink->think", "Qwen3", "code", "direct_nothink", "unzipped_S1/runs_S1/p2b/Qwen3-8B__code__direct_nothink", "unzipped_S1/runs_S1/p2b/Qwen3-8B__code__direct_think", "qwen3"),
    ("Qwen3 gsm8k nothink->think", "Qwen3", "gsm8k", "direct_nothink", "unzipped_S2/runs_S2/p2b/Qwen3-8B__gsm8k__direct_nothink", "unzipped_S2/runs_S2/p2b/Qwen3-8B__gsm8k__direct_think", "qwen3"),
    ("Qwen3 trivia nothink->think", "Qwen3", "trivia", "direct_nothink", "unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_nothink", "unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_think", "qwen3"),
]
EXPECTED_NSEL = {"Llama trivia direct": 59, "Qwen2.5 trivia default": 108, "Qwen2.5 trivia direct": 159, "Llama popqa direct": 118, "Qwen2.5 popqa default": 98,
                 "Qwen3 trivia nothink->think": 213, "Llama code direct": 15, "Qwen2.5 code direct": 95, "Qwen2.5 cruxeval default": 32, "Qwen3 gsm8k nothink->think": 419}
BOOT, SEED = 2000, 20261129
jc = json.load(open(os.path.join(PROJ, R, "runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json"), encoding="utf-8"))
JM = {q: {a for a, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
MC = "maj_correct"


def question_of(row):
    return row["user"].split("\n")[0].replace("Question:", "").strip()


def gold_forms(row):
    m = row["meta"]
    return sorted({f for f in [exp1.normalize_answer(m["value"]), *m.get("aliases_norm", [])] if len(f) >= 4})


def find_gold(texts, forms, qn):
    """First (form, sample index) whose normalized form occurs as whole words in a normalized reply; main = forms not in the question."""
    hit_main = hit_any = None
    for si, t in enumerate(texts):
        tn = f" {exp1.normalize_answer(t)} "
        for f in forms:
            if f" {f} " in tn:
                if hit_any is None:
                    hit_any = (f, si)
                if hit_main is None and f" {f} " not in f" {qn} ":
                    hit_main = (f, si)
        if hit_main:
            break
    return hit_main, hit_any


items, texts_keep = [], {}
for label, fam, task, style, dt, dc, grp in CELLS:
    rt, rc = exp1.load_samples(os.path.join(PROJ, R, dt)), exp1.load_samples(os.path.join(PROJ, R, dc))
    know = task in ("trivia", "popqa")
    jm = JM if know else None
    kt = exp1._keys_for(rt, task, False, exp1._maybe_alias_map([("", "", {"task": task}, rt)]) if know else None, judge=jm)
    kc = exp1._keys_for(rc, task, False, exp1._maybe_alias_map([("", "", {"task": task}, rc)]) if know else None, judge=jm)
    cmap = {r["id"]: r for r in rc}
    n_sel = 0
    for r in rt:
        i = r["id"]
        if i not in cmap or not exp1._selected(kt[i][:8], r["truth"]):
            continue
        n_sel += 1
        keys16 = kc[i]
        fate = exp1._fate(keys16[8:16], r["truth"])
        rec = dict(cell=label, family=fam, task=task, terse_style=style, group=grp, item_id=i, terse_answer=kt[i][0], cot_fate_9_16=fate,
                   repaired=int(fate == MC), n_correct_cot=sum(k == r["truth"] for k in keys16), n_valid_cot=sum(k is not None for k in keys16))
        rec["ever_correct_cot"] = int(rec["n_correct_cot"] >= 1)
        if know:
            ctexts = [x["text"] for x in cmap[i]["samples"]]
            forms = gold_forms(r)
            qn = exp1.normalize_answer(question_of(r))
            hm, ha = find_gold(ctexts, forms, qn)
            rec.update(gold_in_reasoning=int(hm is not None), gold_in_reasoning_any=int(ha is not None), n_gold_forms=len(forms),
                       matched_form=hm[0] if hm else "", pop_bin=r["meta"].get("pop_bin", ""), s_pop=r["meta"].get("s_pop", ""))
            texts_keep[(label, i)] = (r, cmap[i], keys16, hm)
        items.append(rec)
    if label in EXPECTED_NSEL:
        assert n_sel == EXPECTED_NSEL[label], f"{label}: n_sel {n_sel} != stored {EXPECTED_NSEL[label]}"
    print(f"{label:30s} selected {n_sel}", flush=True)

fields = list(dict.fromkeys(k for x in items for k in x))
with open(os.path.join(HERE, "gold_presence_items.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(items)

# ---------------- tables ----------------
rng = np.random.default_rng(0)


def share(sub, var, cells):
    """Pooled share of var among `sub` items, CI by item bootstrap stratified by cell."""
    by = [np.array([x[var] for x in sub if x["cell"] == c], dtype=float) for c in cells]
    by = [b for b in by if len(b)]
    if not by:
        return None
    pt = np.concatenate(by).mean()
    draws = [np.concatenate([b[rng.integers(0, len(b), len(b))] for b in by]).mean() for _ in range(BOOT)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return pt, lo, hi, sum(len(b) for b in by)


def fmt(s, pct=True):
    if s is None:
        return "–"
    pt, lo, hi, n = s
    return f"{100 * pt:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] (n {n})" if pct else f"{pt:.2f} [{lo:.2f}, {hi:.2f}] (n {n})"


def row_for(sub, cells, know):
    rep = [x for x in sub if x["repaired"]]
    nrep = [x for x in sub if not x["repaired"]]
    out = [str(len(sub)), str(len(rep)),
           fmt(share(sub, "ever_correct_cot", cells)), fmt(share(nrep, "ever_correct_cot", cells)),
           fmt(share(sub, "n_correct_cot", cells), pct=False).replace("%", ""), fmt(share(nrep, "n_correct_cot", cells), pct=False)]
    if know:
        out += [fmt(share(sub, "gold_in_reasoning", cells)), fmt(share(rep, "gold_in_reasoning", cells)), fmt(share(nrep, "gold_in_reasoning", cells)),
                fmt(share([x for x in nrep if not x["ever_correct_cot"]], "gold_in_reasoning", cells)), fmt(share(nrep, "gold_in_reasoning_any", cells))]
    return out


H1 = "| cell / group | n selected | n repaired | ever correct (≥1 of 16 cot), all | ever correct, NOT repaired | mean n correct of 16, all | mean n correct, NOT repaired |"
H2 = H1[:-1] + " | gold in reasoning, all | … repaired | … NOT repaired | … NOT repaired and no cot sample correct | … NOT repaired, incl. forms in the question |"
md = ["# Does the gold answer ever appear? (part A)", "",
      "Generated by `gold_presence.py` (definitions in its docstring). Items: `gold_presence_items.csv`. Spot check: `gold_in_reasoning_spotcheck.txt`.",
      "Grader: strict (computing), v2+judge (trivia / PopQA). 95% CIs: item bootstrap within cells (2000 draws). Selected-item counts equal the stored split-half counts (asserted for 10 cells, matched for all).",
      "Caveat: the two Qwen2.5 gsm8k cells and the two Qwen2.5 trivia cells share one cot run each, so the pooled group rows count those cot replies twice (for different selected items).", ""]
master = [c for c in CELLS if c[6] != "qwen3"]
for gname, know in (("computing", False), ("trivia", True), ("popqa", True)):
    cells = [c[0] for c in master if c[6] == gname]
    md += [f"## {gname}", "", H2 if know else H1, "|" + "---|" * (len((H2 if know else H1).split("|")) - 2)]
    for c in cells:
        md.append(f"| {c} | " + " | ".join(row_for([x for x in items if x["cell"] == c], [c], know)) + " |")
    md.append(f"| **all {gname} cells** | " + " | ".join(row_for([x for x in items if x["cell"] in cells], cells, know)) + " |")
    md.append("")
md += ["## Qwen3-8B (thinking OFF selection -> thinking ON replies)", "", H1 + " gold in reasoning (trivia), all | … NOT repaired |", "|" + "---|" * 9]
for c in [c[0] for c in CELLS if c[6] == "qwen3"]:
    sub = [x for x in items if x["cell"] == c]
    extra = ([fmt(share(sub, "gold_in_reasoning", [c])), fmt(share([x for x in sub if not x["repaired"]], "gold_in_reasoning", [c]))] if "trivia" in c else ["–", "–"])
    md.append(f"| {c} | " + " | ".join(row_for(sub, [c], False) + extra) + " |")
md += ["", "## PopQA by popularity bin (both models pooled; bin 0 = rarest)", "",
       "| bin | n selected | n repaired | ever correct, all | ever correct, NOT repaired | gold in reasoning, all | gold in reasoning, NOT repaired | … NOT repaired and no cot sample correct |", "|---|---|---|---|---|---|---|---|"]
pcells = [c[0] for c in master if c[6] == "popqa"]
for b in range(5):
    sub = [x for x in items if x["cell"] in pcells and x.get("pop_bin") == b]
    nrep = [x for x in sub if not x["repaired"]]
    md.append(f"| {b} | {len(sub)} | {sum(x['repaired'] for x in sub)} | {fmt(share(sub, 'ever_correct_cot', pcells))} | {fmt(share(nrep, 'ever_correct_cot', pcells))} | "
              f"{fmt(share(sub, 'gold_in_reasoning', pcells))} | {fmt(share(nrep, 'gold_in_reasoning', pcells))} | {fmt(share([x for x in nrep if not x['ever_correct_cot']], 'gold_in_reasoning', pcells))} |")
open(os.path.join(HERE, "gold_presence.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("wrote gold_presence.md")

# ---------------- spot check: 20 gold_in_reasoning hits (prefer items where NO cot sample is correct) ----------------
rs = random.Random(SEED)
hits = [(k, v) for k, v in texts_keep.items() if v[3] is not None]
none_ok = [h for h in hits if sum(kk == h[1][0]["truth"] for kk in h[1][2]) == 0]
pick = rs.sample(none_ok, min(20, len(none_ok)))
if len(pick) < 20:
    pick += rs.sample([h for h in hits if h not in pick], 20 - len(pick))
sp = [f"Spot check of gold_in_reasoning hits: {len(pick)} of {len(hits)} hits ({len(none_ok)} hits on items where no cot sample is correct; those are sampled first). Seed {SEED}.", ""]
for n, ((label, i), (r, crow, keys16, (form, si))) in enumerate(pick, 1):
    txt = crow["samples"][si]["text"]
    m = re.search(r"\b" + r"\W+".join(re.escape(w) for w in form.split()) + r"\b", exp1.normalize_answer(txt))
    norm = exp1.normalize_answer(txt)
    ctx = norm[max(0, m.start() - 160): m.end() + 160] if m else norm[:320]
    sp += [f"#{n} {label} {i} | Q: {question_of(r)}", f"   gold: {r['meta']['value']} | matched form: '{form}' | cot sample {si + 1} key: {keys16[si]} | n correct of 16: {sum(k == r['truth'] for k in keys16)}",
           f"   context (normalized reply): ...{ctx}...", ""]
open(os.path.join(HERE, "gold_in_reasoning_spotcheck.txt"), "w", encoding="utf-8").write("\n".join(sp) + "\n")
print("wrote spot check")

# ---------------- B. unrepaired-answer audit sheet ----------------
pool = {}
for (label, i), (r, crow, keys16, hm) in texts_keep.items():
    if "Qwen3" in label:
        continue
    rec = next(x for x in items if x["cell"] == label and x["item_id"] == i)
    if rec["repaired"]:
        continue
    key = (rec["family"], rec["task"], i)                 # Qwen2.5 trivia default/direct share the cot run: one entry per item
    pool.setdefault(key, (label, r, crow, keys16, rec))
rb = random.Random(SEED)
chosen = []
for task in ("trivia", "popqa"):
    for fam in ("Llama", "Qwen2.5"):
        cand = sorted(k for k in pool if k[0] == fam and k[1] == task)
        chosen += [pool[k] for k in rb.sample(cand, 25)]
rb.shuffle(chosen)
sheet, keyrows = [], []
for n, (label, r, crow, keys16, rec) in enumerate(chosen, 1):
    valid = [k for k in keys16 if k is not None]
    from collections import Counter
    maj = Counter(valid).most_common(1)[0][0] if valid else None
    si = next((s for s, k in enumerate(keys16) if k == maj), 0)
    reply = crow["samples"][si]["text"]
    m = r["meta"]
    sheet.append({"row_id": f"U{n:03d}", "question": question_of(r), "gold": m["value"],
                  "aliases": " | ".join(a for a in m.get("aliases_norm", []) if a != exp1.normalize_answer(m["value"]))[:300],
                  "final_cot_answer": exp1.judge_answer_text(reply) if maj is not None else "(no valid answer in the 16 cot replies)",
                  "cot_reply": reply.strip(), "failure_type": ""})
    keyrows.append({"row_id": f"U{n:03d}", "cell": label, "model": rec["family"], "task": rec["task"], "item_id": rec["item_id"],
                    "terse_unanimous_answer": rec["terse_answer"], "cot_majority_key": maj, "cot_majority_count": sum(k == maj for k in keys16) if maj else 0,
                    "cot_fate_9_16": rec["cot_fate_9_16"], "n_correct_cot": rec["n_correct_cot"], "n_valid_cot": rec["n_valid_cot"],
                    "gold_in_reasoning": rec["gold_in_reasoning"], "matched_form": rec["matched_form"], "pop_bin": rec.get("pop_bin", ""),
                    "reply_sample_index_1based": si + 1, "reply_finish": crow["samples"][si].get("finish")})
for name, rows in (("unrepaired_audit.csv", sheet), ("unrepaired_audit_KEY.csv", keyrows)):
    with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print("wrote unrepaired audit:", len(sheet), "rows; pool sizes:", {f"{f_}|{t_}": sum(1 for k in pool if k[0] == f_ and k[1] == t_) for f_ in ("Llama", "Qwen2.5") for t_ in ("trivia", "popqa")})
