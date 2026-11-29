"""Tests for the LLM-judge grader pipeline: judge_eval metrics (agreement, kappa, false-accept / false-reject), audit mode and pairs mode of judge_trivia with a MOCKED
judge model, and the 'v2 + judge' grader in `graders`. (The judge model itself runs on a GPU; here it is replaced by a fake generator.)"""
import contextlib, csv, io, json, os, shutil, subprocess, sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, ".")
import exp1

NL = chr(10)
# ---------------- units ----------------
assert exp1.parse_judge("CORRECT") == "correct" and exp1.parse_judge("Incorrect.") == "incorrect" and exp1.parse_judge("It is AMBIGUOUS") == "ambiguous" and exp1.parse_judge("") == ""
assert exp1.judge_answer_text("ANSWER: Solitaire.") == "Solitaire." and exp1.judge_answer_text("husbands ANSWER: husbands") == "husbands"
assert exp1.judge_answer_text("Ankle ANSWER: <short answer>") == "Ankle"                                    # the echoed template is stripped
assert exp1.judge_answer_text("just a bare reply") == "just a bare reply"
pr = exp1.build_judge_prompt("What is patience?", "Patience", ["Solitaire"], "Solitaire")
assert "Reference answer: Patience" in pr and "Solitaire" in pr and "CORRECT, INCORRECT or AMBIGUOUS" in pr and "more specific answer that is true" in pr
assert abs(exp1._kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"], ("a", "b")) - 1.0) < 1e-12 and abs(exp1._kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"], ("a", "b"))) < 1e-12
assert abs(exp1._kappa(["a"] * 9 + ["b"], ["a"] * 8 + ["b", "b"], ("a", "b")) - 0.6153846153846154) < 1e-9          # hand-computed: po = .9, pe = .9 * .8 + .1 * .2 = .74
print("judge units ok")

root = "runs_judge"
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)

# ---------------- judge_eval on a judged CSV with a KNOWN confusion matrix ----------------
rows = []
conf = {"correct": ["correct"] * 16 + ["incorrect"] * 3 + ["ambiguous"], "incorrect": ["correct"] * 2 + ["incorrect"] * 17 + ["ambiguous"]}
for hand, judges in conf.items():
    for i, j in enumerate(judges):
        rows.append({"model": "Qwen2.5-7B-Instruct" if i % 2 else "Llama-3.1-8B-Instruct", "stratum": "terse_unanimous_wrong", "item_id": f"{hand}{i}", "hand_label": hand, "llm_judge": j})
rows.append({"model": "Qwen2.5-7B-Instruct", "stratum": "random_wrong", "item_id": "amb", "hand_label": "ambiguous", "llm_judge": "ambiguous"})
rows.append({"model": "Qwen2.5-7B-Instruct", "stratum": "random_wrong", "item_id": "unjudged", "hand_label": "correct", "llm_judge": ""})        # no judge verdict: skipped
with open(os.path.join(root, "judged.csv"), "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
r = subprocess.run([sys.executable, "exp1.py", "judge_eval", "--labels", os.path.join(root, "judged.csv"), "--out", root], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
ev = json.load(open(os.path.join(root, "judge_eval.json")))["both"]
assert ev["n"] == 41 and ev["n_hand_correct"] == 20 and ev["n_hand_incorrect"] == 20
assert abs(ev["false_accept"] - 2 / 20) < 1e-12 and abs(ev["false_reject"] - 4 / 20) < 1e-12                       # judge correct | hand incorrect = 2/20; judge not-correct | hand correct = 4/20
assert abs(ev["agree_3class"] - (16 + 17 + 1) / 41) < 1e-12 and abs(ev["agree_binary"] - 35 / 41) < 1e-12        # binary: 16 + (17 + 1) + 1 agree
assert ev["confusion"]["hand=correct"] == {"judge=correct": 16, "judge=incorrect": 3, "judge=ambiguous": 1} and 0.5 < ev["kappa_binary"] < 1
assert set(json.load(open(os.path.join(root, "judge_eval.json")))) == {"both", "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"}
print("judge_eval ok: false-accept %.2f, false-reject %.2f, kappa(binary) %.2f" % (ev["false_accept"], ev["false_reject"], ev["kappa_binary"]))

# ---------------- audit mode with a mocked judge model ----------------
seen = []


def fake_generate(prompts, model, backend="hf", tp=1, batch=8, chunk_size=0, on_chunk=None):
    seen.extend(prompts)
    return ["CORRECT" if ("Alt" in p.split("Model answer: ")[1].split(NL)[0]) else "INCORRECT" for p in prompts]


exp1._judge_generate = fake_generate
audit = [{"stratum": "terse_unanimous_wrong", "model": "Qwen2.5-7B-Instruct", "item_id": f"i{i}", "question": f"Q{i}?", "gold_value": f"Gold{i}", "gold_aliases_raw": f"Gold{i} | G{i}",
          "terse_answer_example": ("ANSWER: Alt answer" if i % 2 else "ANSWER: Wrong") + f" {i}", "hand_label": "correct" if i % 2 else "incorrect", "llm_judge": ""} for i in range(10)]
with open(os.path.join(root, "audit.csv"), "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
exp1.cmd_judge_trivia(SimpleNamespace(labels=os.path.join(root, "audit.csv"), model="fake/judge", judge_backend="hf", tp=1, roots=[], out=root))
out = list(csv.DictReader(open(os.path.join(root, "audit_judged.csv"), encoding="utf-8-sig")))
assert [x["llm_judge"] for x in out] == ["incorrect", "correct"] * 5
assert all("Model answer: Alt answer" in p or "Model answer: Wrong" in p for p in seen) and not any("ANSWER:" in p.split("Model answer: ")[1].split(NL)[0] for p in seen)   # the judge sees the cleaned answer
r = subprocess.run([sys.executable, "exp1.py", "judge_eval", "--labels", os.path.join(root, "audit_judged.csv"), "--out", root], capture_output=True, text=True)
assert r.returncode == 0 and json.load(open(os.path.join(root, "judge_eval.json")))["both"]["agree_3class"] == 1.0
print("judge audit mode ok")

# ---------------- pairs mode + the 'v2 + judge' grader ----------------
N = 100
items = [{"qid": f"q{i}", "question": f"Which thing number {i}?", "value": f"Gold{i}", "aliases": [f"Gold{i}"], "norm_aliases": []} for i in range(N)]
json.dump(items, open(os.path.join(root, "items.json"), "w"))
N_ = exp1.normalize_answer


def make_rows(cot):
    rows = []
    for i in range(N):
        truth = N_(f"Gold{i}")
        aliases = exp1.trivia_alias_set(f"Gold{i}", [f"Gold{i}"], [])
        ans = f"Gold{i}" if (cot or i >= 50) else f"Alt answer {i}"                            # terse: 50 items answered with a different wording of the right thing
        texts = [f"ANSWER: {ans}"] * 16
        smp = [{"text": t, "n_tokens": 5, "finish": "stop", "mean_logprob": -0.1, "key": "x"} for t in texts]
        keys = [exp1.trivia_parse(t, {"truth": truth, "meta": {"aliases_norm": aliases}}) for t in texts]
        rows.append({"id": f"i{i}", "group": f"i{i}", "user": f"Question: Which thing number {i}?" + NL, "truth": truth, "samples": smp,
                     "meta": {"qid": f"q{i}", "value": f"Gold{i}", "aliases_norm": aliases, "alias_rule": "v2"}, "label": exp1.label_step(keys, truth, 12)})
    return rows


for name, style, cot in (("Qwen2.5-7B-Instruct__trivia", "default", False), ("Qwen2.5-7B-Instruct__trivia__cot", "cot", True)):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for r_ in make_rows(cot):
            f.write(json.dumps(r_) + NL)
    json.dump({"model": "Qwen/Qwen2.5-7B-Instruct", "task": "trivia", "prompt_style": style, "k": 16, "n_steps": N, "sampling_seconds": 1.0, "max_tokens_used": 384}, open(os.path.join(d, "sample_config.json"), "w"))
exp1._DATASET_LOADERS["trivia"] = lambda: items
seen.clear()
exp1.cmd_judge_trivia(SimpleNamespace(labels="", model="fake/judge", judge_backend="hf", tp=1, roots=[root], out=root))
jc = json.load(open(os.path.join(root, "judge_cache.json")))
assert jc["n_pairs"] == 50 and len(seen) == 50 and jc["judge_model"] == "fake/judge"                  # only the 50 distinct wrong (item, answer) pairs; correct and cot answers are not judged
assert sum(v == "correct" for d_ in jc["verdicts"].values() for v in d_.values()) == 50 and all(len(d_) == 1 for d_ in jc["verdicts"].values())
# plant a judge that rejects 30 of the 50 alternatives
for i in range(30):
    jc["verdicts"][f"q{i}"] = {k: "incorrect" for k in jc["verdicts"][f"q{i}"]}
json.dump(jc, open(os.path.join(root, "judge_cache.json"), "w"))
LOADER = ("import sys, json; sys.path.insert(0, '.'); import exp1; pth = sys.argv[1]; exp1._DATASET_LOADERS['trivia'] = lambda: json.load(open(pth)); "
          "sys.argv = ['exp1.py'] + sys.argv[2:]; exp1.main()")
r = subprocess.run([sys.executable, "-c", LOADER, os.path.join(root, "items.json"), "graders", "--roots", root, "--out", root, "--judge_cache", os.path.join(root, "judge_cache.json"), "--n_boot", "100"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
tab = json.load(open(os.path.join(root, "trivia_graders.json")))["table"]
g = lambda rule: next(x for x in tab if x["grader"] == rule and x["parse"] == "strict" and not x["excl_time_dependent"])
assert g("v2")["n_unan_wrong"] == 50 and g("v2+judge")["n_unan_wrong"] == 30, (g("v2")["n_unan_wrong"], g("v2+judge")["n_unan_wrong"])        # the judge accepts 20 of the 50
assert g("v2+judge")["terse_acc"] > g("v2")["terse_acc"] and abs(g("v2+judge")["terse_acc"] - 0.70) < 1e-9 and "judge cache: fake/judge" in r.stdout
print("pairs mode + 'v2+judge' grader ok")
shutil.rmtree(root, ignore_errors=True)

# ================= PopQA + trivia pairs mode, v2 aliases for old trivia runs, subsets, chunks / resume, judge_compare, graders on PopQA =================
root2 = "runs_judge2"
shutil.rmtree(root2, ignore_errors=True)
os.makedirs(root2)
ALIAS = exp1.ALIAS_RULE
saved_loaders = dict(exp1._DATASET_LOADERS)
T_ITEMS = [{"qid": "5", "question": "Capital of France?", "value": "Paris (France)", "aliases": ["Paris (France)"], "norm_aliases": []},       # v2 adds 'paris' (parenthetical dropped), v1 does not
           {"qid": "6", "question": "Largest planet?", "value": "Jupiter", "aliases": ["Jupiter"], "norm_aliases": []}]
P_ITEMS = [{"id": 1000 + i, "question": f"Popq {i}?", "possible_answers": [f"Gold{i}", f"Goldie{i}"], "s_pop": 10 ** (i % 5 + 1), "prop": "occupation", "subj": "s", "obj": "o"} for i in range(100)]
exp1._DATASET_LOADERS["trivia"] = lambda: T_ITEMS
exp1._DATASET_LOADERS["popqa"] = lambda: P_ITEMS


def write_run(name, model, task, style, rows):
    d = os.path.join(root2, name)
    os.makedirs(d)
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        for r_ in rows:
            f.write(json.dumps(r_) + NL)
    json.dump({"model": model, "task": task, "prompt_style": style, "k": 16, "n_steps": len(rows), "sampling_seconds": 1.0, "max_tokens_used": 96}, open(os.path.join(d, "sample_config.json"), "w"))


def mk_row(task, qid, question, value, raw_aliases, answers, rule=ALIAS, extra=None):
    truth = N_(value)
    al = exp1.trivia_alias_set(value, raw_aliases) if rule == ALIAS else exp1.trivia_alias_set(value, raw_aliases, rule="v1")
    texts = [f"ANSWER: {a}" for a in answers]
    smp = [{"text": t, "n_tokens": 5, "finish": "stop", "mean_logprob": -0.1, "key": "x"} for t in texts]
    keys = [exp1.trivia_parse(t, {"truth": truth, "meta": {"aliases_norm": al}}) for t in texts]
    meta = {"qid": qid, "value": value, "aliases_norm": al, "alias_rule": rule, **(extra or {})}
    return {"id": f"{task}_{qid}", "group": f"{task}_{qid}", "user": f"Question: {question}" + NL, "truth": truth, "samples": smp, "meta": meta, "label": exp1.label_step(keys, truth, 12)}


def pop_row(i, answers):
    return mk_row("popqa", 1000 + i, f"Popq {i}?", f"Gold{i}", [f"Gold{i}", f"Goldie{i}"], answers, extra={"s_pop": 10 ** (i % 5 + 1), "pop_bin": i % 5, "prop": "occupation"})


# OLD trivia runs (alias rule v1 stored): 'Paris' is right under v2 but wrong under v1; 'Lyon' is wrong
write_run("Llama-3.1-8B-Instruct__trivia", "meta-llama/Llama-3.1-8B-Instruct", "trivia", "default",
          [mk_row("trivia", "5", "Capital of France?", "Paris (France)", ["Paris (France)"], ["Paris"] * 8 + ["Lyon"] * 8, rule="v1"),
           mk_row("trivia", "6", "Largest planet?", "Jupiter", ["Jupiter"], ["Saturn"] * 16)])
write_run("Qwen2.5-7B-Instruct__trivia", "Qwen/Qwen2.5-7B-Instruct", "trivia", "default",
          [mk_row("trivia", "5", "Capital of France?", "Paris (France)", ["Paris (France)"], ["Lyon"] * 16, rule="v1"),
           mk_row("trivia", "6", "Largest planet?", "Jupiter", ["Jupiter"], ["Mars"] * 16)])
# PopQA runs (new): both families answer an alternative wording for items 0-39 (AltL i / AltQ i); ids 1000 + i, popularity bin i % 5
write_run("Llama-3.1-8B-Instruct__popqa__direct", "meta-llama/Llama-3.1-8B-Instruct", "popqa", "direct", [pop_row(i, [f"AltL {i}"] * 16 if i < 40 else [f"Gold{i}"] * 16) for i in range(100)])
write_run("Qwen2.5-7B-Instruct__popqa", "Qwen/Qwen2.5-7B-Instruct", "popqa", "default", [pop_row(i, [f"AltQ {i}"] * 16 if i < 40 else [f"Gold{i}"] * 16) for i in range(100)])
write_run("Llama-3.1-8B-Instruct__popqa__cot", "meta-llama/Llama-3.1-8B-Instruct", "popqa", "cot", [pop_row(i, [f"Gold{i}"] * 16) for i in range(100)])
write_run("Qwen2.5-7B-Instruct__popqa__cot", "Qwen/Qwen2.5-7B-Instruct", "popqa", "cot", [pop_row(i, [f"Gold{i}"] * 16) for i in range(100)])

loaded2 = exp1._discover_runs([root2])
items2 = exp1._judge_items(loaded2)
pr_all = exp1.judge_pairs(loaded2, items2)
bykey = {(p["qid"], p["answer_norm"]): p for p in pr_all}
assert ("5", "paris") not in bykey, "an old (v1) trivia run must be re-graded with the v2 alias sets: 'Paris' is correct under v2"
assert ("5", "lyon") in bykey and bykey[("5", "lyon")]["fams"] == ["Llama", "Qwen2.5"] and bykey[("6", "saturn")]["fams"] == ["Llama"] and bykey[("6", "mars")]["fams"] == ["Qwen2.5"]
assert sum(p["task"] == "trivia" for p in pr_all) == 3 and sum(p["task"] == "popqa" for p in pr_all) == 80       # trivia: lyon, saturn, mars; popqa: 40 AltL + 40 AltQ answers
assert all(p["qid"].startswith("popqa:") for p in pr_all if p["task"] == "popqa") and bykey[("popqa:1003", "altl 3")]["gold"] == "Gold3" and "Goldie3" in bykey[("popqa:1003", "altl 3")]["aliases"]
assert len({(p["qid"], p["answer_norm"]) for p in pr_all}) == len(pr_all)                                            # distinct
sub = lambda name, **kw: exp1.judge_pairs(loaded2, items2, subset=name, **kw)
lo = sub("llama_only")
assert all(p["fams"] == ["Llama"] for p in lo) and len(lo) == 40 + 1                                                 # 40 popqa AltL + 'saturn'
cc = sub("crosscheck", n_calib=10, seed=0)
assert len(cc) == len(lo) + 10 and all(p["fams"] == ["Llama"] for p in cc[:len(lo)]) and all("Llama" not in p["fams"] for p in cc[len(lo):]) and cc == sub("crosscheck", n_calib=10, seed=0)
mj = sub("majority")
assert len(mj) == len(pr_all) - 0 and ("5", "lyon") in {(p["qid"], p["answer_norm"]) for p in mj}                    # Lyon is the plurality of the Qwen step; every other wrong answer is unanimous
print("pairs: PopQA + trivia, v2 aliases for old trivia runs, subsets all / majority / llama_only / crosscheck ok")

# chunked, resumable judging with a time guard (the engine is mocked: it honours chunk_size / on_chunk like the vLLM path)
calls = []


def chunk_generate(prompts, model, backend="hf", tp=1, batch=8, chunk_size=0, on_chunk=None):
    calls.append(len(prompts))
    res = []
    step = chunk_size or len(prompts)
    for i in range(0, len(prompts), step):
        part = ["CORRECT" if "AltL" in p.split("Model answer: ")[1].split(NL)[0] else "INCORRECT" for p in prompts[i:i + step]]
        res += part
        if on_chunk is not None and on_chunk(i, part) is False:
            break
    return res


exp1._judge_generate = chunk_generate
o1 = os.path.join(root2, "judge_llama")
args1 = SimpleNamespace(labels="", model="fake/llama-judge", judge_backend="vllm", tp=1, roots=[root2], out=o1, pair_subset="all", n_calib=3000, chunk=30, max_minutes=1e-9)
exp1.cmd_judge_trivia(args1)
n_part = sum(1 for _ in open(os.path.join(o1, "judge_partial.jsonl")))
assert not os.path.exists(os.path.join(o1, "judge_cache.json")) and n_part == 30 < len(pr_all), "time guard: one chunk checkpointed, no final cache"
calls.clear()
exp1.cmd_judge_trivia(SimpleNamespace(**{**vars(args1), "max_minutes": 0}))                       # resume
assert calls == [len(pr_all) - 30] and os.path.exists(os.path.join(o1, "judge_cache.json")) and sum(1 for _ in open(os.path.join(o1, "judge_partial.jsonl"))) == len(pr_all)
jc1 = json.load(open(os.path.join(o1, "judge_cache.json")))
assert jc1["n_pairs"] == len(pr_all) and jc1["subset"] == "all" and jc1["fams"]["5"]["lyon"] == ["Llama", "Qwen2.5"] and jc1["n_by_task"] == {"trivia": 3, "popqa": 80}
assert jc1["verdicts"]["popqa:1003"]["altl 3"] == "correct" and jc1["verdicts"]["popqa:1003"]["altq 3"] == "incorrect"
print("chunked judging: checkpoint after every chunk, time guard stops cleanly, resume judges only the remaining pairs ok")


# cross-check judge (stricter: accepts only the even-numbered Llama answers, and every Qwen answer) -> judge_compare
def qwen_generate(prompts, model, backend="hf", tp=1, batch=8, chunk_size=0, on_chunk=None):
    out = []
    for p in prompts:
        ans = p.split("Model answer: ")[1].split(NL)[0]
        num = int("".join(ch for ch in ans if ch.isdigit()) or 1)
        out.append("CORRECT" if (("altl" in ans.lower() and num % 2 == 0) or "altq" in ans.lower()) else "INCORRECT")
    if on_chunk:
        on_chunk(0, out)
    return out


exp1._judge_generate = qwen_generate
o2 = os.path.join(root2, "judge_qwen")
exp1.cmd_judge_trivia(SimpleNamespace(labels="", model="fake/qwen-judge", judge_backend="vllm", tp=1, roots=[root2], out=o2, pair_subset="crosscheck", n_calib=40, chunk=0, max_minutes=0))
jc2 = json.load(open(os.path.join(o2, "judge_cache.json")))
assert jc2["subset"] == "crosscheck" and jc2["n_pairs"] == 41 + 40                                                  # 41 Llama-only pairs + 40 of the 41 pairs without any Llama answer
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exp1.cmd_judge_compare(SimpleNamespace(judge_cache=os.path.join(o1, "judge_cache.json"), judge_cache2=os.path.join(o2, "judge_cache.json"), out=o2))
jcmp = json.load(open(os.path.join(o2, "judge_compare.json")))
lo_s, ca_s = jcmp["Llama-only pairs"], jcmp["calibration pairs (no Llama answer)"]
n_even = sum(1 for p in lo if p["task"] == "popqa" and int(p["answer_norm"].split()[-1]) % 2 == 0)
assert abs(lo_s["A_correct"] - 40 / 41) < 1e-9 and abs(lo_s["B_correct"] - n_even / 41) < 1e-9 and jcmp["n_llama_only"] == 41, (lo_s, n_even)
cal = [p for p in sub("crosscheck", n_calib=40, seed=0)[41:]]
assert jcmp["n_calibration"] == len(cal) == 40 and abs(ca_s["A_correct"] - 0.0) < 1e-9 and abs(ca_s["B_correct"] - sum("altq" in p["answer_norm"] for p in cal) / len(cal)) < 1e-9
assert jcmp["self_bias_pp"]["estimate"] > 0 and "SELF-BIAS" in buf.getvalue()
print("judge_compare: self-bias estimate (difference-in-differences) ok: %+.1fpp" % jcmp["self_bias_pp"]["estimate"])

# graders on trivia AND PopQA: v2 / v3 / v2+judge, split-half control, per popularity bin
# the terse Llama popqa answers of items 20-29 become 'The Gold<i> Mountains' (v3 accepts: the gold appears as whole words in the answer; v2 does not)
p_ = os.path.join(root2, "Llama-3.1-8B-Instruct__popqa__direct", "samples.jsonl")
rr = [json.loads(line) for line in open(p_)]
for i in range(20, 30):
    rr[i] = pop_row(i, [f"The Gold{i} Mountains"] * 16)
with open(p_, "w") as f:
    for r_ in rr:
        f.write(json.dumps(r_) + NL)
verd = {f"popqa:{1000 + i}": {f"altl {i}": "correct"} for i in range(10)}                        # the judge accepts the alternative wording of items 0-9
json.dump({"judge_model": "fake/judge", "prompt_version": "v2", "n_pairs": 10, "verdicts": verd}, open(os.path.join(root2, "gj.json"), "w"))
json.dump(T_ITEMS, open(os.path.join(root2, "t_items.json"), "w"))
json.dump(P_ITEMS, open(os.path.join(root2, "p_items.json"), "w"))
GRADERS = ("import sys, json; sys.path.insert(0, '.'); import exp1; tp, pp = sys.argv[1], sys.argv[2]; exp1._DATASET_LOADERS['trivia'] = lambda: json.load(open(tp)); "
           "exp1._DATASET_LOADERS['popqa'] = lambda: json.load(open(pp)); sys.argv = ['exp1.py'] + sys.argv[3:]; exp1.main()")
r = subprocess.run([sys.executable, "-c", GRADERS, os.path.join(root2, "t_items.json"), os.path.join(root2, "p_items.json"), "graders", "--roots", root2, "--out", root2,
                    "--judge_cache", os.path.join(root2, "gj.json"), "--n_boot", "100"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
tab = json.load(open(os.path.join(root2, "trivia_graders.json")))["table"]
pq = lambda rule, b=None, parse="strict": next(x for x in tab if x["task"] == "popqa" and x["model"] == "Llama-3.1-8B-Instruct" and x["grader"] == rule and x["parse"] == parse and x["bin"] == b and not x["excl_time_dependent"])
# Llama popqa direct: items 0-19 alternative wording (the judge accepts 0-9), 20-29 'The GoldN Mountains' (v3 accepts), 30-39 alternative wording; the other 60 correct
assert (pq("v2")["n_unan_wrong"], pq("v3")["n_unan_wrong"], pq("v2+judge")["n_unan_wrong"]) == (40, 30, 30), (pq("v2")["n_unan_wrong"], pq("v3")["n_unan_wrong"], pq("v2+judge")["n_unan_wrong"])
assert pq("v2")["sh_n_selected"] and pq("v2")["sh_effect_still_uw"] < 0 and pq("v2")["sh_effect_maj_correct"] is not None                    # cot removes the terse unanimous errors; the control keeps them
bins = [x for x in tab if x["task"] == "popqa" and x["grader"] == "v2" and x["bin"] is not None and x["model"] == "Llama-3.1-8B-Instruct"]
assert sorted(x["bin"] for x in bins) == [0, 1, 2, 3, 4] and sum(x["n_unan_wrong"] for x in bins) == 40 and all(x["items"] == 20 for x in bins)
assert any(x["task"] == "popqa" and x["grader"] == "v2+judge" and x["bin"] == 0 for x in tab) and "per popularity bin" in r.stdout and "split-half control" in r.stdout
print("graders: trivia AND popqa, v2 / v3 / v2+judge, split-half control and per-bin rows ok")
exp1._DATASET_LOADERS.clear()
exp1._DATASET_LOADERS.update(saved_loaders)
shutil.rmtree(root2, ignore_errors=True)
print("ALL JUDGE TESTS PASSED")
