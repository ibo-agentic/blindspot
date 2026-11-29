"""Recognition test analysis: applies DECISION_RULES.md section 1 mechanically (written before any GPU run).
inputs : recognition_items.json (this folder) and the downloaded scores: <scores_root>/<model tag>/recognition_scores.jsonl (from `exp1.py recognition`)
outputs: recognition_results.md / .json next to --out_md
usage  : python runs_combined/mechanism/recognition_analysis.py --scores_root <unzipped runs_RECOG folder> [--out_md recognition_results.md]"""
import argparse, json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SANITY, BAND, CONTRA, BOOT = 0.90, 0.15, 0.75, 10000


def win(sc, a, b):
    if a not in sc or b not in sc:
        return None
    x, y = sc[a]["mean_lp"], sc[b]["mean_lp"]
    return 1.0 if x > y else 0.5 if x == y else 0.0


def load(items_path, scores_root):
    items = {it["key"]: it for it in json.load(open(items_path, encoding="utf-8"))["items"]}
    sc = {}
    for tag in sorted(os.listdir(scores_root)):
        p = os.path.join(scores_root, tag, "recognition_scores.jsonl")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                sc[r["key"]] = r["scores"]
    return items, sc


def blocks(items, sc, sets, tasks, comp=("gold", "foil")):
    """{(set, task, model): array of wins}"""
    out = defaultdict(list)
    for k, it in items.items():
        if it["set"] in sets and it["task"] in tasks and k in sc:
            w = win(sc[k], *comp)
            if w is not None:
                out[(it["set"], it["task"], it["model"])].append(w)
    return {k: np.array(v) for k, v in out.items()}


def pooled(bl):
    return float(np.concatenate(list(bl.values())).mean()) if bl else float("nan")


def boot_gap(bl_a, bl_b, n=BOOT, seed=0):
    """CI of pooled(bl_a) - pooled(bl_b), resampling items within each block."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        ra = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in bl_a.values()]).mean()
        rb = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in bl_b.values()]).mean()
        d.append(ra - rb)
    return np.percentile(d, [2.5, 97.5]).tolist()


def boot_rate(bl, n=BOOT, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile([np.concatenate([v[rng.integers(0, len(v), len(v))] for v in bl.values()]).mean() for _ in range(n)], [2.5, 97.5]).tolist()


def decide(items, sc):
    ac = blocks(items, sc, {"always_correct"}, {"trivia", "popqa"})
    pu = blocks(items, sc, {"selected_unrepaired"}, {"popqa"})
    tr = blocks(items, sc, {"selected_repaired"}, {"trivia"})
    r_ac, r_pu, r_tr = pooled(ac), pooled(pu), pooled(tr)
    gap = r_tr - r_pu
    gap_ci = boot_gap(tr, pu) if tr and pu else [float("nan")] * 2
    if not (r_ac >= SANITY):
        verdict = "NOT INTERPRETED (sanity failed: always-correct gold-vs-foil win rate < 90%)"
    elif r_pu >= CONTRA:
        verdict = "CONTRADICTS 'missing knowledge' (PopQA-unrepaired win rate >= 75%)"
    elif abs(r_pu - 0.5) <= BAND and gap_ci[0] > 0:
        verdict = "SUPPORTS 'missing knowledge' (PopQA-unrepaired within 15 pp of 50% and below trivia-repaired, gap CI > 0)"
    else:
        verdict = "INCONCLUSIVE (reported as is)"
    return {"verdict": verdict, "always_correct": r_ac, "popqa_unrepaired": r_pu, "trivia_repaired": r_tr, "gap": gap, "gap_ci": gap_ci,
            "n": {"always_correct": int(sum(len(v) for v in ac.values())), "popqa_unrepaired": int(sum(len(v) for v in pu.values())),
                  "trivia_repaired": int(sum(len(v) for v in tr.values()))},
            "reported_only": reported_checks(items, sc)}


CONFOUND_PP = 0.10      # AMENDMENT 3


def amendment3(ro):
    """AMENDMENT 3 (interpretation only; the section-1 decision is unchanged): if the always-correct gold-vs-foil win rate on trivia exceeds PopQA by
    > 10 pp with a 95% CI above 0, the trivia-based decision is confounded by foil difficulty and the within-PopQA contrast (unrepaired vs
    always-correct) is the main recognition evidence. Returns (confounded, verdict line)."""
    d = ro["sanity_trivia_minus_popqa"]
    c = ro["popqa_unrepaired_minus_always_correct"]
    contrast = f"within-PopQA contrast unrepaired - always-correct {100 * c['diff']:+.1f} pp [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}]"
    foil = f"foil difficulty trivia - PopQA (always-correct) {100 * d['diff']:+.1f} pp [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"
    confounded = bool(d["diff"] > CONFOUND_PP and d["ci"][0] > 0)
    if confounded:
        line = (f"AMENDMENT 3: the trivia-based decision is CONFOUNDED BY FOIL DIFFICULTY ({foil} > 10 pp, CI above 0); "
                f"main recognition evidence = {contrast}")
    else:
        line = f"AMENDMENT 3: no foil-difficulty confound ({foil}; needs > 10 pp with CI above 0); the section-1 decision stands as the main result ({contrast}, reported)"
    return confounded, line


def by_type(items, sc):
    """AMENDMENT 2, reported only: gold-vs-foil wins per (task, answer type), split into the always-correct set and the selected items."""
    out = defaultdict(lambda: {"always_correct": [], "selected": []})
    for k, it in items.items():
        if k in sc and it.get("answer_type"):
            w = win(sc[k], "gold", "foil")
            if w is not None:
                out[(it["task"], it["answer_type"])]["always_correct" if it["set"] == "always_correct" else "selected"].append(w)
    return dict(out)


def reported_checks(items, sc):
    """AMENDMENT 1, reported only (not part of the decision):
    (a) foil difficulty: gold-vs-foil win rate on the always-correct (sanity) set per task, and trivia - PopQA;
    (b) within PopQA: win rate of the unrepaired selected items vs the always-correct items (unrepaired - always-correct)."""
    out = {}
    ac_t = blocks(items, sc, {"always_correct"}, {"trivia"})
    ac_p = blocks(items, sc, {"always_correct"}, {"popqa"})
    pu = blocks(items, sc, {"selected_unrepaired"}, {"popqa"})
    for name, bl in (("sanity_trivia", ac_t), ("sanity_popqa", ac_p), ("popqa_unrepaired", pu)):
        out[name] = {"rate": pooled(bl), "ci": boot_rate(bl) if bl else [float("nan")] * 2, "n": int(sum(len(v) for v in bl.values()))}
    out["sanity_trivia_minus_popqa"] = {"diff": pooled(ac_t) - pooled(ac_p), "ci": boot_gap(ac_t, ac_p) if ac_t and ac_p else [float("nan")] * 2}
    out["popqa_unrepaired_minus_always_correct"] = {"diff": pooled(pu) - pooled(ac_p), "ci": boot_gap(pu, ac_p) if pu and ac_p else [float("nan")] * 2}
    return out


def report(items, sc):
    dec = decide(items, sc)
    dec["amendment3_confounded"], dec["amendment3_line"] = amendment3(dec["reported_only"])
    L = ["# Recognition test: results", "", f"**Decision (DECISION_RULES.md section 1): {dec['verdict']}**", "",
         f"**{dec['amendment3_line']}**", "",
         f"* sanity: always-correct gold-vs-foil win rate {100 * dec['always_correct']:.1f}% (n {dec['n']['always_correct']}; needs >= 90%)",
         f"* PopQA-unrepaired win rate {100 * dec['popqa_unrepaired']:.1f}% (n {dec['n']['popqa_unrepaired']}); trivia-repaired {100 * dec['trivia_repaired']:.1f}% (n {dec['n']['trivia_repaired']})",
         f"* gap trivia-repaired - PopQA-unrepaired {100 * dec['gap']:+.1f} pp [{100 * dec['gap_ci'][0]:+.1f}, {100 * dec['gap_ci'][1]:+.1f}]", "",
         "## Reported-only checks (DECISION_RULES_AMENDMENT_1.md; not part of the decision)", ""]
    ro = dec["reported_only"]
    pc = lambda x: f"{100 * x['rate']:.1f}% [{100 * x['ci'][0]:.1f}, {100 * x['ci'][1]:.1f}] (n {x['n']})"
    pd_ = lambda x: f"{100 * x['diff']:+.1f} pp [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]"
    L += [f"* foil difficulty, gold-vs-foil win rate on the always-correct (sanity) set: trivia {pc(ro['sanity_trivia'])}, PopQA {pc(ro['sanity_popqa'])}; "
          f"trivia - PopQA {pd_(ro['sanity_trivia_minus_popqa'])} (a large positive gap means the trivia foils are easier than the PopQA foils)",
          f"* within PopQA: unrepaired {pc(ro['popqa_unrepaired'])} vs always-correct {pc(ro['sanity_popqa'])}; unrepaired - always-correct {pd_(ro['popqa_unrepaired_minus_always_correct'])}", "",
         "## Win rates by set, task and model (95% item-bootstrap CI)", "",
         "| set | task | model | n | gold > foil (decision) | gold > own wrong answer (reported only) |", "|---|---|---|---|---|---|"]
    gf = blocks(items, sc, {"always_correct", "selected_repaired", "selected_unrepaired"}, {"trivia", "popqa"})
    gw = blocks(items, sc, {"selected_repaired", "selected_unrepaired"}, {"trivia", "popqa"}, ("gold", "wrong"))
    for k in sorted(gf):
        ci = boot_rate({k: gf[k]}, 2000)
        w = gw.get(k)
        L.append(f"| {k[0]} | {k[1]} | {k[2].split('/')[-1]} | {len(gf[k])} | {100 * gf[k].mean():.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] | "
                 + (f"{100 * w.mean():.1f}%" if w is not None else "–") + " |")
    L += ["", "## PopQA-unrepaired by popularity bin (gold > foil, both models)", "", "| bin | n | win rate |", "|---|---|---|"]
    for b in range(5):
        v = [win(sc[k], "gold", "foil") for k, it in items.items() if it["set"] == "selected_unrepaired" and it["task"] == "popqa" and it.get("pop_bin") == b and k in sc]
        v = [x for x in v if x is not None]
        L.append(f"| {b} | {len(v)} | {100 * np.mean(v):.1f}% |" if v else f"| {b} | 0 | – |")
    L += ["", "## Gold-vs-foil win rate by answer type (AMENDMENT 2; reported only, not part of the decision)", "",
          "| task | answer type | always-correct (sanity): win rate (n) | selected items: win rate (n) |", "|---|---|---|---|"]
    for (task, typ), v in sorted(by_type(items, sc).items()):
        f = lambda x: f"{100 * np.mean(x):.1f}% ({len(x)})" if x else "–"
        L.append(f"| {task} | {typ} | {f(v['always_correct'])} | {f(v['selected'])} |")
    n_items = len(items)
    n_scored = sum(1 for k in items if k in sc)
    L += ["", f"Scored items: {n_scored} of {n_items}." + (" **Some items are missing scores; the decision uses the scored items only.**" if n_scored < n_items else "")]
    return dec, "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_root", required=True)
    ap.add_argument("--items", default=os.path.join(HERE, "recognition_items.json"))
    ap.add_argument("--out_md", default=os.path.join(HERE, "recognition_results.md"))
    a = ap.parse_args()
    items, sc = load(a.items, a.scores_root)
    dec, md = report(items, sc)
    open(a.out_md, "w", encoding="utf-8").write(md)
    json.dump(dec, open(a.out_md.replace(".md", ".json"), "w"), indent=1)
    print(md)
