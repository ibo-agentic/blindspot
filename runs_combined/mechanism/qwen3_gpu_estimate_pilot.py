"""Amendment 8 (DRAFT): full-run GPU estimate re-done with the MEASURED Qwen3 pilot speeds. Inputs: sampling_seconds / n_steps from the pilot sample_config.json files (validity-only pilot; no
labels, no correctness) and sampling seconds of stored runs. The pilot stores only MEDIAN tokens (no means), so measured seconds per item are used instead of token counts. Changes nothing."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(HERE, "..", "qwen3_pilot", "runs_QWEN3_PILOT")
START_S = 100                       # per stage; measured 66 s in the pilot, 100 s in the stored runs (kept as the upper figure)
SEL = {"code": 230, "gsm8k": 419, "trivia": 213, "popqa": 120, "cruxeval": 60}     # code/gsm8k/trivia: master_table.md; popqa/cruxeval ASSUMED (Qwen2.5 / Llama order of magnitude)
Q25_COT_SPI = {"code": 2.78, "gsm8k": 2.44, "trivia": 0.75, "popqa": 0.91, "cruxeval": 5.24}   # stored Qwen2.5 cot seconds per item (qwen3_gpu_estimate.py)
Q3_THINK_SPI = {"code": 5.08, "gsm8k": 13.34, "trivia": 9.50}                                   # stored Qwen3 think, all-items runs
TERSE_SPI = 0.5                                                                                 # stored Qwen3 no-think 0.36-0.63 s/item (pilot terse is dominated by fixed overhead: 40 items)
ITEMS_ALL = {"popqa": 2000, "cruxeval": 800}


def pilot_spi():
    out = {}
    for p in glob.glob(os.path.join(PILOT, "*", "sample_config.json")):
        c = json.load(open(p))
        out[(c["task"], c["prompt_style"])] = c["sampling_seconds"] / c["n_steps"]
    return out


def main():
    s = pilot_spi()
    print("pilot seconds per item (40 items, K=16, T4 x2):")
    for k in sorted(s):
        print(f"  {k[0]:9s} {k[1]:15s} {s[k]:6.2f}")
    cot_ratio = {t: s[(t, "cot_nothink")] / Q25_COT_SPI[t] for t in ("popqa", "cruxeval", "trivia")}
    print("CoT arm: Qwen3 pilot s/item / stored Qwen2.5 cot s/item:", {t: round(r, 2) for t, r in cot_ratio.items()})
    lo, hi = min(cot_ratio.values()), max(cot_ratio.values())
    # per-task seconds per item for the full run (low / high)
    cot = {t: (s[(t, "cot_nothink")],) * 2 for t in cot_ratio}
    cot["code"] = (Q25_COT_SPI["code"] * lo, Q25_COT_SPI["code"] * hi)
    cot["gsm8k"] = (Q25_COT_SPI["gsm8k"] * lo, Q25_COT_SPI["gsm8k"] * hi)
    think_new = {t: s[(t, "direct_think")] for t in ("popqa", "cruxeval")}
    rows, tot = [], [0.0, 0.0]
    for t, n in ITEMS_ALL.items():
        rows.append((f"{t} terse (all {n} items)", n * TERSE_SPI / 3600, n * TERSE_SPI / 3600))
    for t, v in think_new.items():
        rows.append((f"{t} think (new run, {SEL[t] + 200} items)", (SEL[t] + 200) * v / 3600, (SEL[t] + 200) * v / 3600))
    for t in SEL:
        rows.append((f"{t} CoT arm ({SEL[t] + 200} items)", (SEL[t] + 200) * cot[t][0] / 3600, (SEL[t] + 200) * cot[t][1] / 3600))
    print("\nFULL RUN (hours of sampling; low / high):")
    for n, a, b in rows:
        print(f"  {n:38s} {a:5.2f} / {b:5.2f}")
        tot[0] += a
        tot[1] += b
    ns = len(rows)
    print(f"  sampling {tot[0]:.2f} / {tot[1]:.2f} h + {ns} stages x {START_S}s start-up {ns * START_S / 3600:.2f} h = {tot[0] + ns * START_S / 3600:.2f} / {tot[1] + ns * START_S / 3600:.2f} h")
    print("  caveats: the CoT code/gsm8k figures extrapolate the Qwen3/Qwen2.5 ratio of the other tasks (no Qwen3 pilot data for them); pilot batches are small (640 sequences), so long-tail items weigh more than in a")
    print("  full run: the think/CoT figures are probably somewhat high. Selected counts for popqa (120) and cruxeval (60) are assumptions.")


if __name__ == "__main__":
    sys.exit(main())
