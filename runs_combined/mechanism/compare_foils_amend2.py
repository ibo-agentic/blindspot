"""Amendment 2 vs amendment 1 foils: share of trivia foils that changed, answer-type distribution and 'other' fall-backs, PopQA foils identical.
usage: python runs_combined/mechanism/compare_foils_amend2.py <amendment-1 recognition_items.json copy>  -> foil_amend2_report.txt"""
import json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
old = {i["key"]: i for i in json.load(open(sys.argv[1], encoding="utf-8"))["items"]}
new = {i["key"]: i for i in json.load(open(os.path.join(HERE, "recognition_items.json"), encoding="utf-8"))["items"]}
assert old.keys() == new.keys()
L = []
for t in ("trivia", "popqa"):
    ks = [k for k in new if new[k]["task"] == t]
    ch = [k for k in ks if old[k]["candidates"]["foil"] != new[k]["candidates"]["foil"]]
    L.append(f"{t}: {len(ch)} of {len(ks)} foils changed vs amendment 1 ({100 * len(ch) / len(ks):.1f}%)")
same_other = all(old[k]["candidates"]["gold"] == new[k]["candidates"]["gold"] and old[k]["candidates"]["wrong"] == new[k]["candidates"]["wrong"]
                 and old[k]["user"] == new[k]["user"] and old[k]["system"] == new[k]["system"] for k in new)
pop_identical = all(json.dumps(old[k]["candidates"], sort_keys=True) == json.dumps(new[k]["candidates"], sort_keys=True) and old[k]["foil_item_id"] == new[k]["foil_item_id"]
                    for k in new if new[k]["task"] == "popqa")
L.append(f"golds, wrong answers and prompts unchanged for all items: {same_other}")
L.append(f"PopQA candidates (gold, foil, wrong) and foil item ids byte-identical to amendment 1: {pop_identical}")
for t in ("trivia", "popqa"):
    its = {new[k]["item_id"]: new[k] for k in new if new[k]["task"] == t}.values()
    c = Counter(i["answer_type"] for i in its)
    src = Counter(i["answer_type_source"] for i in its)
    n = sum(c.values())
    L.append(f"{t} answer types over the {n} distinct items: " + ", ".join(f"{k} {v} ({100 * v / n:.0f}%)" for k, v in c.most_common()))
    L.append(f"{t} type source: " + ", ".join(f"{k} {v}" for k, v in src.most_common()) + f"; fell back to 'other': {c['other']} ({100 * c['other'] / n:.1f}%)")
tr = [i for i in new.values() if i["task"] == "trivia"]
L.append(f"trivia foils of the same answer type as the gold: {sum(i['answer_type'] == i['foil_answer_type'] for i in tr)} of {len(tr)}")
sims = sorted(i["foil_question_similarity"] for i in tr)
L.append(f"trivia foil question similarity: median {sims[len(sims) // 2]:.2f}, 10th pct {sims[len(sims) // 10]:.2f}, 90th pct {sims[9 * len(sims) // 10]:.2f}")
open(os.path.join(HERE, "foil_amend2_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
