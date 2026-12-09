"""Amendment 8: GPU-time estimate of the frozen plan (CRUXEval dropped), split into the two Kaggle sessions. Uses the measured pilot speeds (qwen3_gpu_estimate_pilot.py inputs) and the stored
Qwen2.5 CoT speeds; no labels, no correctness. Selected counts: code 230, gsm8k 419 (strict, master_table.md), trivia 342 (v2 selection = the staged set, master_table.md sensitivity row);
popqa 150 is an ASSUMPTION (Qwen2.5 / Llama v2 rows of master_table.md: 125-151). Prints the table; changes nothing."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3_gpu_estimate_pilot as P

CONTROL = 200
SEL = {"code": 230, "gsm8k": 419, "trivia": 342, "popqa": 150}
START_S = 100
JUDGE_H = 0.5        # ASSUMPTION: Llama-3.1-8B judge on the new wrong pairs of 4 runs (vLLM, T4 x2) incl. model load


def plan():
    s = P.pilot_spi()
    ratio = {t: s[(t, "cot_nothink")] / P.Q25_COT_SPI[t] for t in ("popqa", "cruxeval", "trivia")}
    lo, hi = min(ratio.values()), max(ratio.values())
    cot = {"popqa": (s[("popqa", "cot_nothink")],) * 2, "trivia": (s[("trivia", "cot_nothink")],) * 2,
           "code": (P.Q25_COT_SPI["code"] * lo, P.Q25_COT_SPI["code"] * hi), "gsm8k": (P.Q25_COT_SPI["gsm8k"] * lo, P.Q25_COT_SPI["gsm8k"] * hi)}
    n = lambda t: SEL[t] + CONTROL
    same = lambda label, h: (label, h, h)
    A = [same("popqa terse (all 2000 items)", 2000 * P.TERSE_SPI / 3600),
         same(f"popqa think ({n('popqa')} items)", n("popqa") * s[("popqa", "direct_think")] / 3600),
         same(f"popqa CoT ({n('popqa')} items)", n("popqa") * cot["popqa"][0] / 3600),
         same(f"trivia CoT ({n('trivia')} items)", n("trivia") * cot["trivia"][0] / 3600),
         same("judge (assumed)", JUDGE_H)]
    B = [(f"code CoT ({n('code')} items)", n("code") * cot["code"][0] / 3600, n("code") * cot["code"][1] / 3600),
         (f"gsm8k CoT ({n('gsm8k')} items)", n("gsm8k") * cot["gsm8k"][0] / 3600, n("gsm8k") * cot["gsm8k"][1] / 3600)]
    return {"A": (A, 4), "B": (B, 2)}, cot, ratio


def main():
    sess, cot, ratio = plan()
    print("CoT arm seconds/item used (low, high):", {t: tuple(round(x, 2) for x in v) for t, v in cot.items()})
    grand = [0.0, 0.0]
    for name, (rows, n_stage) in sess.items():
        print(f"\nSESSION {name} (hours):")
        lo = hi = 0.0
        for r, a, b in rows:
            print(f"  {r:34s} {a:5.2f} / {b:5.2f}")
            lo += a
            hi += b
        st = n_stage * START_S / 3600
        print(f"  {n_stage} sampling stages x {START_S}s start-up {st:.2f} h; total {lo + st:.2f} / {hi + st:.2f} h  (limit 11 h)")
        grand[0] += lo + st
        grand[1] += hi + st
    print(f"\nBOTH SESSIONS: {grand[0]:.2f} / {grand[1]:.2f} h")


if __name__ == "__main__":
    main()
