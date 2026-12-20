"""EXPLORATORY, read-only. Task 1 of FINAL_CHECKS_4: the instruction sentence of the Qwen2.5 DEFAULT and DIRECT prompt per task, from the code (exp1.apply_prompt_style applied to the stored default prompt)
and from a stored sample's saved `user` prompt; reply lengths. argv[1] = output json."""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_EXPLORATORY as C
exp1 = C.exp1
Q = "Qwen/Qwen2.5-7B-Instruct"
found = {}
for p in glob.glob(os.path.join(C.PROJ, "**", "sample_config.json"), recursive=True):
    if os.sep + ".git" + os.sep in p: continue
    try: c = json.load(open(p, encoding="utf-8"))
    except Exception: continue
    if c.get("cmd") != "sample" or c.get("model") != Q: continue
    st = c.get("prompt_style") or "default"
    if st not in ("default", "direct"): continue
    d = os.path.dirname(p); sp = os.path.join(d, "samples.jsonl")
    if not os.path.exists(sp): continue
    n = c.get("n_steps") or 0
    k = (c["task"], st)
    if k not in found or n > found[k][1]: found[k] = (d, n)
def instr(user, task):
    u = user.replace("\r", "")
    i = u.find("ANSWER:")
    head = u[:i] if i >= 0 else u
    # drop the format lead (it is part of the template but not the "instruction sentence")
    head = re.sub(r"(End your response with a final line in this EXACT format:|Your entire response must be exactly ONE line in this format:)\s*$", "", head.strip())
    m = re.search(r"(What is the new value of `[^`]+`\?[^\n]*|What does it return\?[^\n]*|Compute the new running total[^\n]*|Question:.*?\n\n(.*)|Problem:.*?\n\n(.*))", head, re.S)
    sents = re.split(r"(?<=[.?])\s+", head.strip().split("\n\n")[-1] if task in ("trivia", "gsm8k", "popqa") else head.strip().split("\n")[-1])
    fmt = re.search(r"(End your response with a final line in this EXACT format:|Your entire response must be exactly ONE line in this format:)", u)
    return " ".join(s for s in sents if s), (fmt.group(1) if fmt else None)
out = {}
for task in ("code", "strings", "lists", "gsm8k", "cruxeval", "trivia", "popqa"):
    rec = {}
    rows = {}
    for st in ("default", "direct"):
        if (task, st) not in found: rec[st] = None; continue
        d, n = found[(task, st)]
        rows[st] = exp1.load_samples(d)
        r0 = rows[st][0]
        s = [x["n_tokens"] for r in rows[st] for x in r["samples"]]
        rec[st] = {"dir": os.path.relpath(d, C.PROJ), "n_items": len(rows[st]), "id": r0["id"], "stored_user_tail": instr(r0["user"], task)[0], "stored_format_lead": instr(r0["user"], task)[1], "full_user": r0["user"],
                   "prompt_style_field": r0.get("prompt_style"), "tok_median": float(np.median(s)), "tok_q": [float(x) for x in np.percentile(s, [25, 75])], "tok_p95": float(np.percentile(s, 95)),
                   "share_gt20": float(np.mean(np.array(s) > 20)), "share_gt50": float(np.mean(np.array(s) > 50)), "n_samples": len(s)}
    # code check: apply_prompt_style(task, default stored step, "direct") must equal the stored direct user prompt
    if rec["default"] and rec["direct"]:
        dm = {r["id"]: r for r in rows["default"]}
        ok = tot = 0
        for r in rows["direct"]:
            if r["id"] in dm:
                tot += 1
                try: ok += exp1.apply_prompt_style(task, {"user": dm[r["id"]]["user"], "system": dm[r["id"]]["system"]}, "direct")["user"] == r["user"]
                except Exception as e: rec["code_check_error"] = str(e)[:100]
        rec["code_check"] = [ok, tot]
    out[task] = rec
json.dump(out, open(sys.argv[1], "w"), indent=1)
for t, r in out.items():
    print(t, {st: (None if not v else (v["dir"], v["n_items"], v["stored_user_tail"][:140], round(v["tok_median"]), v["tok_q"], round(v["tok_p95"]), round(v["share_gt20"], 3))) for st, v in r.items() if st in ("default", "direct")}, r.get("code_check"))
