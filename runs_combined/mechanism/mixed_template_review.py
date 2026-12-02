"""Review of the single-hop templates of the mixed task (CPU only; changes nothing). Prints (to mixed_template_review.txt when run as below):
  1. how many hop-1 / hop-2 questions the disambiguator rule changes (whole pool of 6,778 items and the N = 2,000 draw), by disambiguator kind and status;
  2. the 20 review items of the earlier review (same seed 20261202) with both single-hop questions;
  3. 10 random items whose question names a disambiguator (seed 20261203), old vs new hop-1 question;
  4. the leak-guard cases (a disambiguator that would give the hop-1 answer away is never shown).
usage: py -3.14 -X utf8 runs_combined/mechanism/mixed_template_review.py > runs_combined/mechanism/mixed_template_review.txt"""
import collections, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
os.environ.setdefault("MIXED_POOL", os.path.join(PROJ, "kaggle_upload", "blindspot-mixed", "mixed_pool.json"))
import exp1

q_of = lambda s: re.search(r"Question:\s*(.*?)\n\s*\n", s["user"], re.S).group(1)
pool = exp1._mixed_usable()


def kind(d):
    if d is None:
        return "no disambiguator"
    l = d.lower()
    if re.match(r"^(?:\d{3,4}\s+)?(?:.+?\s+)?film$", l):
        return "film"
    if l == "song" or l.endswith(" song"):
        return "song"
    if re.fullmatch(r"\d{3,4}\s*[–-]\s*\d{3,4}", l):
        return "birth-death years"
    if re.fullmatch(r"(born|died)\s+\d{1,4}", l):
        return "born / died year"
    return "other (" + ("work / role / title noun" if re.sub(r"^\d{3,4}\s+", "", l) in (exp1._DIS_WORK | exp1._DIS_ROLE | exp1._DIS_TITLE) else "free text") + ")"


def hop1(it):
    h1 = it["h1"]
    subj = exp1.clean_subject(h1["subj"])
    ok = subj.casefold() in " ".join(it["question"].split()).casefold()
    dis = exp1.mixed_disambiguator(it["question"], subj) if ok else None
    old = exp1.MIXED_HOP1_TEMPLATES[h1["rel"]].format(s=subj)
    new, status = exp1.sub_question_ex(1, h1["rel"], subj, dis, [h1["obj"], *h1["obj_aliases"]])
    return dis, old, new, status


def hop2(it):
    h1, h2 = it["h1"], it["h2"]
    old = exp1.MIXED_HOP2_TEMPLATES[h2["rel"]].format(s=exp1.clean_subject(h1["obj"]))
    new = exp1.sub_question(2, h2["rel"], h1["obj"])
    return old, new


def stats(items, label):
    c, st, ch1, ch2 = collections.Counter(), collections.Counter(), 0, 0
    for it in items:
        dis, old, new, status = hop1(it)
        o2, n2 = hop2(it)
        ch1 += old != new
        ch2 += o2 != n2
        if dis:
            c[kind(dis)] += 1
            st[status] += 1
    n = len(items)
    print(f"{label}: {n} items -> {n} hop-1 and {n} hop-2 questions")
    print(f"  hop-1 questions whose text CHANGES: {ch1} ({100 * ch1 / n:.1f}%)    hop-2 questions that change: {ch2}")
    print(f"  items whose question gives the hop-1 entity a disambiguator: {sum(c.values())}; by kind: {dict(c.most_common())}")
    print(f"  status of those: {dict(st.most_common())}  (applied = shown in natural words; generic_only = qualifier would leak the answer, only the noun kept; dropped_leak = disambiguator not shown)")
    same = sum(st.values()) - ch1
    print(f"  disambiguator present but the text is unchanged: {same} (e.g. '(Film)' for the director template already says 'the film'; leak-dropped ones)")
    return c, st


print("== 1. How many questions change ==\n")
stats(pool, "whole pool")
mixed = exp1.build_mixed(2000, 0)
by_id = {it["id"]: it for it in pool}
draw = [by_id[s["meta"]["qid"]] for s in mixed]
print()
stats(draw, "N = 2,000 draw (seed 0)")
print("\n  hop 2 asks about the gold bridge entity by its bare title; no bridge entity in the pool carries a '(...)', so hop-2 questions never change.")

print("\n== 2. The 20 review items of the earlier review (same seed 20261202) ==\n")
hops = {h["id"]: h for h in exp1.build_mixedhop(4000, 0)}
for n, i in enumerate(random.Random(20261202).sample(range(len(mixed)), 20), 1):
    s = mixed[i]
    qid = s["meta"]["qid"]
    h1, h2 = hops[f"mixedhop_{qid}_h1"], hops[f"mixedhop_{qid}_h2"]
    print(f"{n:2d}. [{s['meta']['type']}; {s['meta']['hop1_relation']} -> {s['meta']['hop2_relation']}; disambiguator: {h1['meta']['disambiguator'] or '-'} ({h1['meta']['disambiguator_status']})]")
    print(f"    ITEM : {q_of(s)}   -> {s['meta']['value']}")
    print(f"    HOP 1: {q_of(h1)}   -> {h1['meta']['value']}")
    print(f"    HOP 2: {q_of(h2)}   -> {h2['meta']['value']}")

print("\n== 3. 10 random items of the N = 2,000 draw whose question names a disambiguator (seed 20261203): old vs new hop-1 question ==\n")
withdis = [it for it in draw if hop1(it)[0]]
for n, it in enumerate(random.Random(20261203).sample(withdis, 10), 1):
    dis, old, new, status = hop1(it)
    o2, n2 = hop2(it)
    print(f"{n:2d}. [{it['type']}; {it['h1']['rel']} -> {it['h2']['rel']}; disambiguator '{dis}' -> {status}]")
    print(f"    ITEM : {it['question']}   -> {it['answer']}")
    print(f"    HOP 1 old: {old}")
    print(f"    HOP 1 new: {new}   -> {it['h1']['obj']}")
    print(f"    HOP 2    : {n2}   -> {it['answer']}")

print("\n== 4. Leak-guard cases (all in the pool; the disambiguator names the hop-1 answer, so it is NOT shown) ==\n")
leaks = [it for it in pool if hop1(it)[3] in ("generic_only", "dropped_leak")]
print(f"{len(leaks)} items in the pool; 6 random ones (seed 20261203):")
for n, it in enumerate(random.Random(20261203).sample(leaks, min(6, len(leaks))), 1):
    dis, old, new, status = hop1(it)
    print(f"{n}. disambiguator '{dis}' ({status}); hop-1 gold: {it['h1']['obj']}\n    old: {old}\n    new: {new}")
