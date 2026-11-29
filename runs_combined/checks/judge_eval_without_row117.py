"""Read-only: judge_eval figures with and without audit row 117 (the vote-tie artefact), same formulas as exp1.cmd_judge_eval."""
import csv, json, sys
sys.path.insert(0, r"c:\projects\blindspot")
import exp1

R = r"c:\projects\blindspot\run-pilot-results\unzipped_S1\judge"
LAB = r"c:\projects\blindspot\runs_combined\phase0\trivia_audit_labeled.csv"
lab = list(csv.DictReader(open(LAB, encoding="utf-8-sig")))
print("labeled rows", len(lab))
r117 = lab[117]
print("row 117 (0-based index = data row 118 = spreadsheet row 119):", {k: r117[k] for k in ("stratum", "model", "item_id", "gold_value", "terse_answer_normalized", "terse_vote_distribution", "hand_label") if k in r117})


def ev(rows):
    out = {}
    for model in (None,) + tuple(sorted({r["model"] for r in rows})):
        g = [r for r in rows if model is None or r["model"] == model]
        h, j = [r["hand_label"].strip().lower() for r in g], [r["llm_judge"].strip().lower() for r in g]
        hb, jb = ["correct" if x == "correct" else "not" for x in h], ["correct" if x == "correct" else "not" for x in j]
        n_inc, n_cor = sum(x == "incorrect" for x in h), sum(x == "correct" for x in h)
        fa = sum(x == "incorrect" and y == "correct" for x, y in zip(h, j))
        fr = sum(x == "correct" and y != "correct" for x, y in zip(h, j))
        out[model or "both"] = dict(n=len(g), agree_bin=sum(x == y for x, y in zip(hb, jb)) / len(g), kappa_bin=exp1._kappa(hb, jb, ("correct", "not")),
                                    agree_3=sum(x == y for x, y in zip(h, j)) / len(g), kappa_3=exp1._kappa(h, j, ("correct", "incorrect", "ambiguous")),
                                    fa=f"{fa}/{n_inc}", fa_rate=fa / max(1, n_inc), fa_ci=exp1._wilson(fa, n_inc),
                                    fr=f"{fr}/{n_cor}", fr_rate=fr / max(1, n_cor), fr_ci=exp1._wilson(fr, n_cor))
    return out


for jm in ("Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"):
    rows = [r for r in csv.DictReader(open(f"{R}\\{jm}_audit_judged.csv", encoding="utf-8-sig")) if (r.get("hand_label") or "").strip() and (r.get("llm_judge") or "").strip()]
    assert [r["item_id"] for r in rows] == [r["item_id"] for r in lab], "row order differs from the labeled audit"
    x = rows[117]
    assert x["item_id"] == r117["item_id"]
    print(f"\n### judge {jm}: row 117 judge verdict = {x['llm_judge']}, hand = {x['hand_label']}, model = {x['model']}")
    for tag, rr in (("WITH row 117 (as reported)", rows), ("WITHOUT row 117", rows[:117] + rows[118:])):
        for k, v in ev(rr).items():
            print(f"  {tag:28s} {k:22s} n={v['n']} binary agree {100*v['agree_bin']:.1f}% kappa {v['kappa_bin']:.3f} | 3-class agree {100*v['agree_3']:.1f}% kappa {v['kappa_3']:.3f} | "
                  f"FA {v['fa']} = {100*v['fa_rate']:.1f}% [{100*v['fa_ci'][0]:.1f}, {100*v['fa_ci'][1]:.1f}] | FR {v['fr']} = {100*v['fr_rate']:.1f}% [{100*v['fr_ci'][0]:.1f}, {100*v['fr_ci'][1]:.1f}]")
