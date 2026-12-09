"""Amendment 8 (DRAFT) GPU-time estimate. Uses ONLY token counts and sampling seconds of stored runs (no labels, no correctness). Prints a table; changes nothing."""
import glob, json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "run-pilot-results")
LOAD_S = 300            # model load + vLLM start per stage (the LCB notebooks' figure)
COT_FACTOR = 1.5        # no stored Qwen3 CoT-prompt run: Qwen2.5 cot tokens x 1.5 (assumption, flagged)


def stats(model_sub, task, style):
    out = []
    for cp in glob.glob(os.path.join(ROOT, "**", "sample_config.json"), recursive=True):
        c = json.load(open(cp, encoding="utf-8"))
        if model_sub in c["model"] and c["task"] == task and c.get("prompt_style") == style and "tacl" not in cp and (c.get("n_steps") or 0) >= 100:
            rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(cp), "samples.jsonl"), encoding="utf-8")]
            tok = [s["n_tokens"] for r in rows for s in r["samples"]]            # token counts only
            out.append((float(np.mean(tok)), c["sampling_seconds"] / len(rows), len(rows)))
    return max(out, key=lambda x: x[2]) if out else None


def main():
    thinkrate = []
    print("stored Qwen3 (tokens/sample, seconds/item, items):")
    for t in ("code", "trivia", "gsm8k"):
        for st in ("direct_nothink", "direct_think"):
            s = stats("Qwen3", t, st)
            print(f"  {t:7s} {st:15s} tok {s[0]:6.1f}  s/item {s[1]:6.2f}  items {s[2]}")
            if st == "direct_think":
                thinkrate.append(s[1] / (16 * s[0]))
    ms = 1000 * max(thinkrate)
    print(f"seconds per generated token per item-sample: {min(thinkrate)*1000:.2f}-{ms:.2f} ms; the estimate uses the upper figure {ms:.2f} ms")
    spt = max(thinkrate)
    # tokens per sample assumed for the NEW runs
    q25 = {t: stats("Qwen2.5", t, "cot") for t in ("code", "gsm8k", "trivia", "popqa", "cruxeval")}
    print("stored Qwen2.5 cot (tokens/sample):", {t: (round(v[0]), round(v[1], 2)) for t, v in q25.items() if v})
    cot_tok = {t: q25[t][0] * COT_FACTOR for t in q25}
    think_tok = {"code": 241, "gsm8k": 411, "trivia": 325, "popqa": 325, "cruxeval": 600}          # code/gsm8k/trivia stored; popqa = trivia; cruxeval 600 is an ASSUMPTION (no stored Qwen3 think run)
    nothink_s = {"popqa": 0.5, "cruxeval": 0.5, "trivia": 0.5}                                             # stored Qwen3 no-think s/item 0.36-0.63
    sec = lambda tok: 16 * tok * spt

    def hrs(x):
        return x / 3600

    print("\nPILOT (seconds of sampling):")
    p = {"popqa terse": 40 * nothink_s["popqa"], "popqa think": 40 * sec(think_tok["popqa"]), "popqa cot": 40 * sec(cot_tok["popqa"]),
         "cruxeval terse": 40 * nothink_s["cruxeval"], "cruxeval think": 40 * sec(think_tok["cruxeval"]), "cruxeval cot": 40 * sec(cot_tok["cruxeval"]), "trivia cot": 40 * sec(cot_tok["trivia"])}
    for k, v in p.items():
        print(f"  {k:16s} {v:7.0f} s")
    ps, nst = sum(p.values()), len(p)
    print(f"  sampling {hrs(ps):.2f} h + {nst} stages x {LOAD_S}s load {hrs(nst*LOAD_S):.2f} h = {hrs(ps + nst*LOAD_S):.2f} h")

    # selected counts: code/gsm8k/trivia from master_table.md (published); popqa/cruxeval ASSUMED from the Qwen2.5 / Llama rows there (up to ~120 / ~60)
    sel = {"code": 230, "gsm8k": 419, "trivia": 213, "popqa": 120, "cruxeval": 60}
    n_items = {"code": 800, "gsm8k": 1319, "trivia": 2000, "popqa": 2000, "cruxeval": 800}
    print("\nFULL RUN (seconds of sampling), selected + 200 controls per task:")
    f = {"popqa terse (all items)": n_items["popqa"] * nothink_s["popqa"], "cruxeval terse (all items)": n_items["cruxeval"] * nothink_s["cruxeval"]}
    for t in ("popqa", "cruxeval"):
        f[f"{t} think (new run)"] = (sel[t] + 200) * sec(think_tok[t])
    for t in sel:
        f[f"{t} cot-prompt"] = (sel[t] + 200) * sec(cot_tok[t])
    for k, v in f.items():
        print(f"  {k:28s} {v:7.0f} s  {hrs(v):5.2f} h")
    fs, nst = sum(f.values()), len(f)
    print(f"  sampling {hrs(fs):.2f} h + {nst} stages x {LOAD_S}s load {hrs(nst*LOAD_S):.2f} h = {hrs(fs + nst*LOAD_S):.2f} h  (Kaggle session limit 12 h; split into sessions of at most ~9 h)")
    print("  (trivia selection under the v2 sensitivity grader is 342, not 213; this estimate stages the main-grader set)")


if __name__ == "__main__":
    sys.exit(main())
