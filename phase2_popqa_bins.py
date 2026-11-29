"""PopQA by popularity bin (0 = rarest ... 4 = most famous), STRICT and LENIENT parsing side by side.
Per model and bin: items, low-valid %, vote accuracy (usable steps, ties excluded), unanimous-wrong % (of all items), and the cot effect with the split-half control
(select unanimous-wrong items on terse samples 1-8; control = terse 9-16, cot = cot 9-16; effect = cot - control, group-bootstrap 95% CI).
usage: python phase2_popqa_bins.py [out_dir]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run-pilot-results", "unzipped_S3", "runs_S3", "p2d")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_combined", "phase2")
PAIRS = [("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct__popqa", "Qwen2.5-7B-Instruct__popqa__cot"),
         ("Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct__popqa__direct", "Llama-3.1-8B-Instruct__popqa__cot")]
BINS = ["0 rare", "1", "2", "3", "4 famous"]
FATES = exp1.FATES


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def one(rows_t, rows_c, lenient, sel_bins):
    kt, kc = exp1._keys_for(rows_t, "popqa", lenient, None), exp1._keys_for(rows_c, "popqa", lenient, None)
    out = {}
    by_id_c = {r["id"]: r for r in rows_c}
    for b in sel_bins:
        ids = [r["id"] for r in rows_t if (b is None or r["meta"]["pop_bin"] == b) and r["id"] in by_id_c]
        truth = {r["id"]: r["truth"] for r in rows_t}
        labs_t = {i: exp1.label_step(kt[i], truth[i], 12) for i in ids}
        labs_c = {i: exp1.label_step(kc[i], truth[i], 12) for i in ids}
        n = len(ids)

        def stats(labs):
            use = [l for l in labs.values() if l["category"] != "low_valid" and not l.get("tie")]
            uw = sum(l["category"] == "unan_wrong" for l in labs.values())
            lv = sum(l["category"] == "low_valid" for l in labs.values())
            va = sum(bool(l["majority_correct"]) for l in use)
            return {"n": n, "low_valid_pct": pct(lv, n), "vote_acc": va / max(1, len(use)), "n_usable": len(use), "unan_wrong": uw, "unan_wrong_pct": pct(uw, n),
                    "unan_wrong_ci": wilson(uw, n), "unan_wrong_of_usable_pct": pct(uw, len(use))}
        rec = {"terse": stats(labs_t), "cot": stats(labs_c)}
        if n >= 20:
            grp = np.arange(n)
            sel, ctrl, cot = exp1.split_half_arrays(kt, kc, truth, ids, "b")
            gi = np.unique([r for r in grp], return_inverse=True)[1]
            rec["split_half"] = exp1.regress_stats(sel, ctrl, cot, gi, n_boot=1000)
        out[b] = rec
    return out


def main():
    res = {}
    lines = []
    for model, dt, dc in PAIRS:
        rows_t, rows_c = exp1.load_samples(os.path.join(R, dt)), exp1.load_samples(os.path.join(R, dc))
        for lenient in (False, True):
            res[(model, "lenient" if lenient else "strict")] = one(rows_t, rows_c, lenient, [None, 0, 1, 2, 3, 4])
    json.dump({f"{k[0]}|{k[1]}": {("all" if b is None else str(b)): v for b, v in d.items()} for k, d in res.items()}, open(os.path.join(OUT, "popqa_bins.json"), "w"), indent=1, default=float)
    hdr = (f"{'model':10s} {'parse':8s} {'bin':9s} {'n':>5s} | {'TERSE low-val%':>14s} {'vote acc':>8s} {'unan-wrong % [95% CI]':>24s} | {'COT low-val%':>12s} {'vote acc':>8s} {'unan-wrong %':>12s} | "
           f"{'n_sel':>5s} {'ctrl STILL':>10s} {'cot STILL':>9s} {'cot lowval':>10s} {'d STILL [95% CI]':>24s} {'d maj-ok [95% CI]':>24s}")
    print(hdr)
    lines.append(hdr)
    for model, _, _ in PAIRS:
        for mode in ("strict", "lenient"):
            for b in [None, 0, 1, 2, 3, 4]:
                r = res[(model, mode)][b]
                t, c, sh = r["terse"], r["cot"], r.get("split_half")
                ci = t["unan_wrong_ci"]
                sp = ""
                if sh:
                    e1, e2 = sh["effect"]["still_uw"], sh["effect"]["maj_correct"]
                    c1, c2 = sh["effect_ci"]["still_uw"], sh["effect_ci"]["maj_correct"]
                    sp = (f"{sh['n_selected']:5d} {100 * sh['control']['still_uw']:9.0f}% {100 * sh['cot']['still_uw']:8.0f}% {100 * sh['cot']['low_valid']:9.0f}% "
                          f"{100 * e1:+7.0f}pp [{100 * c1[0]:+4.0f},{100 * c1[1]:+4.0f}] {100 * e2:+7.0f}pp [{100 * c2[0]:+4.0f},{100 * c2[1]:+4.0f}]")
                line = (f"{model[:10]:10s} {mode:8s} {'ALL' if b is None else BINS[b]:9s} {t['n']:5d} | {t['low_valid_pct']:13.1f}% {t['vote_acc']:8.3f} "
                        f"{t['unan_wrong']:4d} ({t['unan_wrong_pct']:4.1f}% [{ci[0]:4.1f},{ci[1]:4.1f}]) | {c['low_valid_pct']:11.1f}% {c['vote_acc']:8.3f} {c['unan_wrong_pct']:11.1f}% | {sp}")
                print(line)
                lines.append(line)
    open(os.path.join(OUT, "popqa_bins.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
