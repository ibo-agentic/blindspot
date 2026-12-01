"""Reasoning-length check of the MAIN cot runs (every cot run of the master table + the Qwen3 thinking-ON runs), from the stored samples (CPU only).
Per reply (sample): n_tokens (stored generation length), words (whitespace split),
  answer_only  = the reply has exactly one non-empty line and it is the ANSWER line,
  tokens_before_answer = n_tokens x (characters before the LAST 'ANSWER:' line / characters of the reply)  [no ANSWER line: all n_tokens]
                         (proportional estimate from the stored token count; the same definition as DECISION_RULES_AMENDMENT_4.md),
  reasoned40   = tokens_before_answer >= 40.
Reported per model x task: median tokens, median words, share answer-only, share reasoned40 -- over ALL replies of the run and over the replies to
the selected unanimous-wrong items of that cell only (selection as in the master table; runs_combined/mechanism/gold_presence_items.csv).
usage: python runs_combined/checks/cot_length_check.py  -> COT_LENGTH_CHECK.md"""
import csv, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(PROJ, "run-pilot-results")
ANS = re.compile(r"(?i)ANSWER\s*:")
RUNS = [  # (cell label as in gold_presence_items.csv, task, cot run folder)
    ("Llama code direct", "code", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__code__cot"),
    ("Llama strings direct", "strings", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__strings__cot"),
    ("Llama lists direct", "lists", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__lists__cot"),
    ("Llama gsm8k direct", "gsm8k", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__gsm8k__cot"),
    ("Llama cruxeval direct", "cruxeval", "unzipped_S2/runs_S2/p2c/Llama-3.1-8B-Instruct__cruxeval__cot"),
    ("Llama trivia direct", "trivia", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__cot"),
    ("Llama popqa direct", "popqa", "unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__cot"),
    ("Qwen2.5 code direct", "code", "unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__code__cot"),
    ("Qwen2.5 strings direct", "strings", "unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__strings__cot"),
    ("Qwen2.5 lists direct", "lists", "unzipped_reasoningpilot/runs_reasoning/Qwen2.5-7B-Instruct__lists__cot"),
    ("Qwen2.5 gsm8k default", "gsm8k", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__gsm8k__cot"),
    ("Qwen2.5 gsm8k direct", "gsm8k", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__gsm8k__cot"),
    ("Qwen2.5 cruxeval default", "cruxeval", "unzipped_S2/runs_S2/p2c/Qwen2.5-7B-Instruct__cruxeval__cot"),
    ("Qwen2.5 trivia default", "trivia", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia__cot"),
    ("Qwen2.5 trivia direct", "trivia", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia__cot"),
    ("Qwen2.5 popqa default", "popqa", "unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa__cot"),
    ("Qwen3 code nothink->think", "code", "unzipped_S1/runs_S1/p2b/Qwen3-8B__code__direct_think"),
    ("Qwen3 gsm8k nothink->think", "gsm8k", "unzipped_S2/runs_S2/p2b/Qwen3-8B__gsm8k__direct_think"),
    ("Qwen3 trivia nothink->think", "trivia", "unzipped_S1/runs_S1/p2b/Qwen3-8B__trivia__direct_think"),
]
KNOW = ("trivia", "popqa")


def reply_stats(x):
    t = x["text"] or ""
    lines = [l for l in t.strip().splitlines() if l.strip()]
    m = list(ANS.finditer(t))
    n = x.get("n_tokens") or 0
    before = n if not m else int(n * (m[-1].start() / max(1, len(t))))
    return n, len(t.split()), len(lines) == 1 and bool(ANS.match(lines[0].strip().strip("*`"))), before >= 40


def summarise(stats):
    if not stats:
        return None
    a = np.array(stats, dtype=float)
    return {"n_replies": len(a), "median_tokens": float(np.median(a[:, 0])), "median_words": float(np.median(a[:, 1])),
            "answer_only": float(a[:, 2].mean()), "reasoned40": float(a[:, 3].mean())}


sel = {}
for x in csv.DictReader(open(os.path.join(PROJ, "runs_combined", "mechanism", "gold_presence_items.csv"), encoding="utf-8")):
    sel.setdefault(x["cell"], set()).add(x["item_id"])
cache, res = {}, []
for cell, task, d in RUNS:
    if d not in cache:
        rows = [json.loads(l) for l in open(os.path.join(R, d, "samples.jsonl"), encoding="utf-8")]
        cache[d] = {r["id"]: [reply_stats(x) for x in r["samples"]] for r in rows}
    per = cache[d]
    allst = [s for v in per.values() for s in v]
    selst = [s for i, v in per.items() if i in sel.get(cell, ()) for s in v]
    res.append({"cell": cell, "task": task, "run": d, "all": summarise(allst), "selected": summarise(selst), "n_selected_items": len(sel.get(cell, ()))})
    print(cell, res[-1]["all"], flush=True)

flag = [r for r in res if r["task"] in KNOW and ((r["all"] and r["all"]["answer_only"] > 0.5) or (r["selected"] and r["selected"]["answer_only"] > 0.5))]
f = lambda s: "–" if not s else f"{s['median_tokens']:.0f} | {s['median_words']:.0f} | {100 * s['answer_only']:.1f}% | {100 * s['reasoned40']:.1f}%"
L = ["# Cot reasoning-length check (main runs)", "",
     "Generated by `cot_length_check.py` from the stored samples (all 16 cot samples per item). answer-only = the reply is a single non-empty line, the ANSWER line; "
     "reasoned >= 40 = at least 40 tokens before the last ANSWER line (n_tokens x share of characters before it; the definition of DECISION_RULES_AMENDMENT_4.md).", "",
     "**Knowledge cells where most cot replies are ANSWER-only one-liners: " + ("; ".join(f"{r['cell']} (all {100 * r['all']['answer_only']:.1f}%, selected {100 * r['selected']['answer_only']:.1f}%)" for r in flag)
                                                                             if flag else "NONE") + "**", "",
     f"For comparison, Mistral-7B-Instruct-v0.3 in the third-family smoke test: trivia cot 698 / 800 and PopQA cot 680 / 800 single-line replies (`runs_combined/mechanism/RESULTS_THIRD_SMOKE.md`).", ""]
ok4 = lambda s: bool(s) and s["median_tokens"] >= 40 and s["reasoned40"] >= 0.5
near = [r for r in res if not ok4(r["all"]) or not ok4(r["selected"]) or r["all"]["reasoned40"] < 0.6]
L += ["**For information: the amendment-4 reasoning thresholds (median >= 40 tokens AND >= 50% of replies with >= 40 tokens before the ANSWER line) applied to these main runs** "
      "(the amendment applies to the third-family smoke test only; nothing here changes any main result). Runs that fail or are close (< 60% reasoned on all replies): "
      + ("; ".join(f"{r['cell']}: all replies {'pass' if ok4(r['all']) else 'FAIL'} (median {r['all']['median_tokens']:.0f}, {100 * r['all']['reasoned40']:.1f}%), "
                   f"selected items {'pass' if ok4(r['selected']) else 'FAIL'} (median {r['selected']['median_tokens']:.0f}, {100 * r['selected']['reasoned40']:.1f}%)" for r in near) or "none"), "",
      "| cell (cot run) | task | ALL replies: median tokens | median words | answer-only | reasoned >= 40 | SELECTED UW items: median tokens | median words | answer-only | reasoned >= 40 | amendment-4 thresholds (all / selected) |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in res:
    L.append(f"| {r['cell']} (`{os.path.basename(r['run'])}`) | {r['task']} | {f(r['all'])} | {f(r['selected'])} (n {r['n_selected_items']} items) | "
             f"{'pass' if ok4(r['all']) else 'FAIL'} / {'pass' if ok4(r['selected']) else 'FAIL'} |")
L += ["", "The Qwen2.5 gsm8k and trivia cells share one cot run each (same 'ALL' columns); their selected items differ. Qwen3 rows: thinking-ON replies (the <think> block counts as text before the ANSWER line)."]
open(os.path.join(HERE, "COT_LENGTH_CHECK.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(res, open(os.path.join(HERE, "cot_length_check.json"), "w"), indent=1)
print("\n".join(L[:6]))
