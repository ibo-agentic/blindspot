"""EXPLORATORY (description only; changes no frozen file, label or result). Zero GPU.

Amendment 8 H8 on the FROZEN items: the terse arm (selection on samples 1-8, control on 9-16) keeps the frozen main grader (v2 + judge for trivia / popqa, strict for
code / gsm8k), so the 213 trivia / 242 popqa / 230 code / 419 gsm8k selected items are unchanged. Only the samples of the think and CoT arms are re-graded:
  frozen       : v2 + judge (reproduces RESULTS_QWEN3_THINK_VS_COT.json)
  no judge     : v2 only (every judge-only accept removed) on think / CoT samples
  no abstention: v2 + judge minus the abstention / non-answer accepts flagged in GRADER_CHECKS_EXPLORATORY.json, on think / CoT samples
Code / gsm8k are unchanged in every row. Bootstrap: qwen3_think_vs_cot_analysis.h8_run, 2000 draws, numpy default_rng(1), items resampled by group per task.
Writes H8_JUDGE_REMOVED_EXPLORATORY.md / .json."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen3_think_vs_cot_analysis as QA  # noqa: E402  (frozen, unchanged)
import qwen3_trivia_audit as TA  # noqa: E402  (unchanged)

exp1 = QA.exp1
CACHES = TA._abs(TA.JUDGE_DEFAULT)
ROOTS = TA._abs(TA.ROOTS_DEFAULT)


def jmap(drop=frozenset()):
    jm = {}
    for p in CACHES:
        for q, d in json.load(open(p, encoding="utf-8"))["verdicts"].items():
            jm.setdefault(q, set()).update(a for a, v in d.items() if v == "correct" and (q, a) not in drop)
    return jm


def main():
    flagged = frozenset((r["key"], r["answer"]) for r in json.load(open(os.path.join(HERE, "GRADER_CHECKS_EXPLORATORY.json"), encoding="utf-8"))["flagged_pairs"])
    found = QA.find_runs(ROOTS)
    cells_main, _, _, _ = QA.load_real(ROOTS, CACHES)
    jm, jm_drop = jmap(), jmap(flagged)
    variants = {"frozen (v2+judge)": dict(cells_main), "judge-only accepts removed (v2 on think / CoT)": dict(cells_main),
                "abstention / non-answer accepts removed": dict(cells_main)}
    for t in ("trivia", "popqa"):
        rows, cfg = {}, {}
        for arm in QA.ARM_STYLE:
            d, c = found[(t, arm)]
            rows[arm] = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]
            cfg[arm] = c
        amap = {a: exp1._maybe_alias_map([("", "", cfg[a], rows[a])]) for a in rows}
        k = lambda a, j: exp1._keys_for(rows[a], t, False, amap[a], judge=j)
        terse = k("terse", jm)
        variants["judge-only accepts removed (v2 on think / CoT)"][t] = QA.task_cells(rows, {"terse": terse, "think": k("think", None), "cot": k("cot", None)})
        variants["abstention / non-answer accepts removed"][t] = QA.task_cells(rows, {"terse": terse, "think": k("think", jm_drop), "cot": k("cot", jm_drop)})
        for v in variants.values():
            if not np.array_equal(v[t]["arms"]["think"]["sel"], cells_main[t]["arms"]["think"]["sel"]):
                raise SystemExit(f"STOP: selection of {t} changed")
    S = {name: QA.h8_summary(QA.h8_run(c, QA.BOOT, np.random.default_rng(QA.SEED))) for name, c in variants.items()}
    frozen = json.load(open(os.path.join(HERE, "RESULTS_QWEN3_THINK_VS_COT.json"), encoding="utf-8"))["H8"]
    ok = abs(S["frozen (v2+judge)"]["h8"] - frozen["h8"]) < 1e-9 and np.allclose(S["frozen (v2+judge)"]["h8_ci"], frozen["h8_ci"])
    c = lambda v: f"[{v[0]:+.1f}, {v[1]:+.1f}]"
    L = ["# EXPLORATORY: amendment 8 H8 with judge accepts removed from the think / CoT samples (frozen selection)", "",
         "Description only; the frozen H8 label is unchanged. Terse arm (selection and control) on the frozen main grader; only think / CoT samples re-graded. "
         f"Selected items unchanged: trivia {S['frozen (v2+judge)']['d_t']['trivia']['n_selected']}, popqa {S['frozen (v2+judge)']['d_t']['popqa']['n_selected']}, "
         f"code {S['frozen (v2+judge)']['d_t']['code']['n_selected']}, gsm8k {S['frozen (v2+judge)']['d_t']['gsm8k']['n_selected']}. "
         f"Bootstrap 2000 draws, seed 1. Frozen row reproduces RESULTS_QWEN3_THINK_VS_COT.json: **{ok}**. "
         f"Abstention / non-answer pairs from GRADER_CHECKS_EXPLORATORY.json: {len(flagged)}.", "",
         "| variant | d_trivia [95% CI] | d_popqa [95% CI] | Facts [95% CI] | Computing [95% CI] | H8 [95% CI] |", "|---|---|---|---|---|---|"]
    for name, s in S.items():
        L.append(f"| {name} | {s['d_t']['trivia']['point']:+.1f} {c(s['d_t']['trivia']['ci'])} | {s['d_t']['popqa']['point']:+.1f} {c(s['d_t']['popqa']['ci'])} | "
                 f"{s['facts']:+.1f} {c(s['facts_ci'])} | {s['computing']:+.1f} {c(s['computing_ci'])} | {s['h8']:+.1f} {c(s['h8_ci'])} |")
    md = "\n".join(L) + "\n"
    print(md)
    open(os.path.join(HERE, "H8_JUDGE_REMOVED_EXPLORATORY.md"), "w", encoding="utf-8").write(md)
    json.dump({"reproduces_frozen": bool(ok), "results": S}, open(os.path.join(HERE, "H8_JUDGE_REMOVED_EXPLORATORY.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
