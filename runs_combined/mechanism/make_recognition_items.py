"""Build recognition_items.json for the recognition test (DECISION_RULES.md section 1). CPU only; reads the stored runs and gold_presence_items.csv.

Per model (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct) x task (trivia, PopQA):
  selected_repaired / selected_unrepaired = the master-table split-half selection (v2+judge) and its repair status (gold_presence_items.csv);
      Qwen2.5 trivia: the `direct` cell plus items selected only in the `default` cell, each with its own cell's terse prompt.
  always_correct = 200 items (seed 0) whose 16 terse samples are all valid and all correct (v2+judge), from the same terse run
      (Qwen2.5 trivia: the `direct` run).
Candidates: gold = meta.value; foil = meta.value of another item whose normalized form is not an accepted form of the item's gold and not the
model's wrong answer: PopQA = a random item (seed 0) with the same property; trivia (AMENDMENT 1, DECISION_RULES_AMENDMENT_1.md) = the MOST
SIMILAR other trivia question by TF-IDF cosine on the question text, of the same numeric / non-numeric kind;
wrong = the model's unanimous terse answer (answer line of terse sample 1; selected items only; reported, not used for the decision).
usage: python runs_combined/mechanism/make_recognition_items.py  -> recognition_items.json (+ printed counts)"""
import csv, json, os, random, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1  # noqa: E402

R = os.path.join(PROJ, "run-pilot-results")
CELLS = {"Llama trivia direct": ("meta-llama/Llama-3.1-8B-Instruct", "trivia", "direct", "unzipped_knowledgefull/runs_knowledgefull/Llama-3.1-8B-Instruct__trivia__direct"),
         "Qwen2.5 trivia direct": ("Qwen/Qwen2.5-7B-Instruct", "trivia", "direct", "unzipped_S1/runs_S1/p2a/Qwen2.5-7B-Instruct__trivia__direct"),
         "Qwen2.5 trivia default": ("Qwen/Qwen2.5-7B-Instruct", "trivia", "default", "unzipped_knowledgefull/runs_knowledgefull/Qwen2.5-7B-Instruct__trivia"),
         "Llama popqa direct": ("meta-llama/Llama-3.1-8B-Instruct", "popqa", "direct", "unzipped_S3/runs_S3/p2d/Llama-3.1-8B-Instruct__popqa__direct"),
         "Qwen2.5 popqa default": ("Qwen/Qwen2.5-7B-Instruct", "popqa", "default", "unzipped_S3/runs_S3/p2d/Qwen2.5-7B-Instruct__popqa")}
ALWAYS_FROM = ["Llama trivia direct", "Qwen2.5 trivia direct", "Llama popqa direct", "Qwen2.5 popqa default"]
N_ALWAYS, SEED = 200, 0
NUMWORDS = set(("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
                "thirty forty fifty sixty seventy eighty ninety hundred thousand million billion and first second third fourth fifth sixth seventh eighth "
                "ninth tenth half quarter dozen").split())


def numeric_form(f):
    toks = f.split()
    return bool(toks) and all(re.fullmatch(r"\d+(st|nd|rd|th|s)?", t) or t in NUMWORDS for t in toks) and any(t != "and" for t in toks)


def forms(r):
    return {exp1.normalize_answer(r["meta"]["value"]), *r["meta"].get("aliases_norm", [])} - {""}


def kind(task, r):
    if task == "popqa":
        return r["meta"].get("prop", "")
    return "numeric" if all(numeric_form(f) for f in forms(r)) else "text"


jc = json.load(open(os.path.join(R, "runs_JUDGE_unz/runs_JUDGE/llama/judge_cache.json"), encoding="utf-8"))
JM = {q: {a for a, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
gp = [x for x in csv.DictReader(open(os.path.join(HERE, "gold_presence_items.csv"), encoding="utf-8")) if x["cell"] in CELLS]
rows, keys = {}, {}
for cell, (model, task, style, d) in CELLS.items():
    rr = exp1.load_samples(os.path.join(R, d))
    rows[cell] = {r["id"]: r for r in rr}
    keys[cell] = exp1._keys_for(rr, task, False, None, judge=JM)

rng = random.Random(SEED)
items, seen = [], set()


def question_of(r):
    return r["user"].split("\n")[0].replace("Question:", "").strip()


# ---- AMENDMENT 2 (DECISION_RULES_AMENDMENT_2.md): answer type of every gold, spaCy en_core_web_sm NER with year / number regex fallback ----
TYPE_OF_LABEL = {"PERSON": "PERSON", "GPE": "GPE/LOC", "LOC": "GPE/LOC", "ORG": "ORG", "DATE": "DATE", "CARDINAL": "CARDINAL/QUANTITY",
                 "QUANTITY": "CARDINAL/QUANTITY", "NORP": "NORP", "WORK_OF_ART": "WORK_OF_ART", "EVENT": "EVENT"}
_YEAR = re.compile(r"^(?:c\.?\s*)?(1\d{3}|20\d{2})s?$|^\d{1,2}(st|nd|rd|th)? century$")
_TYPE = {}
_NLP = None


def tag_types(golds):
    """Tag each gold string: the NER label (mapped by TYPE_OF_LABEL) of the entity covering the most characters of the gold; all-uppercase golds
    are title-cased first (TriviaQA writes many golds in capitals). No mapped entity -> regex fallback: a year / decade / century -> DATE; digits or
    number words only -> CARDINAL/QUANTITY; else 'other'. Fills _TYPE[gold] = (type, source), source 'ner' | 'regex' | 'none'."""
    global _NLP
    import spacy
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    todo = sorted({g for g in golds if g not in _TYPE})
    texts = [g.title() if g.isupper() else g for g in todo]
    for g, doc in zip(todo, _NLP.pipe(texts, batch_size=256)):
        ents = [e for e in doc.ents if e.label_ in TYPE_OF_LABEL]
        if ents:
            _TYPE[g] = (TYPE_OF_LABEL[max(ents, key=lambda e: (len(e.text), -e.start_char)).label_], "ner")
            continue
        n = exp1.normalize_answer(g)
        if _YEAR.match(g.strip().lower()) or _YEAR.match(n):
            _TYPE[g] = ("DATE", "regex")
        elif numeric_form(n):
            _TYPE[g] = ("CARDINAL/QUANTITY", "regex")
        else:
            _TYPE[g] = ("other", "none")


def atype(r):
    return _TYPE[r["meta"]["value"]][0]


_SIM = {}


def trivia_neighbours(cell):
    """AMENDMENT 1 (DECISION_RULES_AMENDMENT_1.md): TF-IDF cosine similarity between the question texts of all items of the cell's item list.
    TfidfVectorizer(stop_words='english') with default settings otherwise; rows are L2-normalized, so cosine = dot product. Returns (ids, sim matrix)."""
    if cell not in _SIM:
        from sklearn.feature_extraction.text import TfidfVectorizer
        ids = sorted(rows[cell])
        X = TfidfVectorizer(stop_words="english").fit_transform([question_of(rows[cell][i]) for i in ids])
        _SIM[cell] = (ids, {i: n for n, i in enumerate(ids)}, (X @ X.T).toarray())
    return _SIM[cell]


def foil_for(cell, r, wrong_key):
    """PopQA: a random other item with the same property (unchanged; byte-identical foils). Trivia (AMENDMENT 1 + 2): the gold of the MOST SIMILAR
    other trivia question (TF-IDF cosine on the question text; ties broken by item id) whose normalized gold is not an accepted form of this item's
    gold, not the model's wrong answer, and of the SAME ANSWER TYPE (amendment 2, tag_types; replaces amendment 1's numeric / text kind).
    Returns (foil, same_type, similarity or None, foil item id)."""
    model, task = CELLS[cell][0], CELLS[cell][1]
    k = kind(task, r)
    bad = forms(r) | ({wrong_key} if wrong_key else set())
    if task == "trivia":
        # consume the same random draw as the original (pre-amendment) random trivia foil, so every PopQA foil stays exactly as before
        old_pool = [x for x in rows[cell].values() if x["id"] != r["id"] and kind(task, x) == k and exp1.normalize_answer(x["meta"]["value"]) not in bad]
        rng.choice(sorted(old_pool, key=lambda x: x["id"]))
        ids, pos, S = trivia_neighbours(cell)
        sims = S[pos[r["id"]]]
        for j in sorted(range(len(ids)), key=lambda j: (-sims[j], ids[j])):
            x = rows[cell][ids[j]]
            if x["id"] != r["id"] and atype(x) == atype(r) and exp1.normalize_answer(x["meta"]["value"]) not in bad:     # AMENDMENT 2: same answer type
                return x["meta"]["value"], True, float(sims[j]), x["id"]
        raise RuntimeError(f"no trivia foil for {r['id']}")
    pool = [x for x in rows[cell].values() if x["id"] != r["id"] and kind(task, x) == k and exp1.normalize_answer(x["meta"]["value"]) not in bad]
    same = True
    if not pool:
        pool = [x for x in rows[cell].values() if x["id"] != r["id"] and exp1.normalize_answer(x["meta"]["value"]) not in bad]
        same = False
    x = rng.choice(sorted(pool, key=lambda x: x["id"]))
    return x["meta"]["value"], same, None, x["id"]


def add(cell, iid, set_name, wrong_text, wrong_key):
    model, task, style, _ = CELLS[cell]
    if (model, task, iid, set_name) in seen:
        return
    seen.add((model, task, iid, set_name))
    r = rows[cell][iid]
    foil, same, sim, foil_id = foil_for(cell, r, wrong_key)
    items.append({"answer_type": _TYPE[r["meta"]["value"]][0], "answer_type_source": _TYPE[r["meta"]["value"]][1],
                  "foil_answer_type": _TYPE[rows[cell][foil_id]["meta"]["value"]][0], "key": f"{model.split('/')[-1]}|{task}|{style}|{iid}|{set_name}", "model": model, "task": task, "terse_style": style, "cell": cell,
                  "item_id": iid, "set": set_name, "pop_bin": r["meta"].get("pop_bin"), "system": r["system"], "user": r["user"], "thinking": None,
                  "candidates": {"gold": r["meta"]["value"], "foil": foil, "wrong": wrong_text}, "foil_same_type": same,
                  "foil_item_id": foil_id, "foil_question_similarity": sim})


# tag every trivia and PopQA gold of the item lists (amendment 2) before any foil is drawn
tag_types([r["meta"]["value"] for cell in CELLS for r in rows[cell].values()])

# selected items: Qwen trivia direct first, then default-only items
order = ["Llama trivia direct", "Qwen2.5 trivia direct", "Qwen2.5 trivia default", "Llama popqa direct", "Qwen2.5 popqa default"]
sel_seen = set()
for cell in order:
    model, task = CELLS[cell][0], CELLS[cell][1]
    for x in [x for x in gp if x["cell"] == cell]:
        if (model, task, x["item_id"]) in sel_seen:
            continue
        sel_seen.add((model, task, x["item_id"]))
        r = rows[cell][x["item_id"]]
        add(cell, x["item_id"], "selected_repaired" if x["repaired"] == "1" else "selected_unrepaired", exp1.judge_answer_text(r["samples"][0]["text"]), keys[cell][x["item_id"]][0])
for cell in ALWAYS_FROM:
    task = CELLS[cell][1]
    ok = [iid for iid, r in rows[cell].items() if all(k == r["truth"] for k in keys[cell][iid]) and len(keys[cell][iid]) == 16]
    for iid in random.Random(SEED).sample(sorted(ok), N_ALWAYS):
        add(cell, iid, "always_correct", None, None)

import spacy as _sp
json.dump({"made_by": "runs_combined/mechanism/make_recognition_items.py",
           "rules": "runs_combined/mechanism/DECISION_RULES.md + DECISION_RULES_AMENDMENT_1.md + DECISION_RULES_AMENDMENT_2.md",
           "seed": SEED, "trivia_foil": "most similar question, TF-IDF cosine (amendment 1), same answer type (amendment 2)",
           "answer_types": {"spacy": _sp.__version__, "model": "en_core_web_sm " + _NLP.meta["version"], "labels": TYPE_OF_LABEL}, "items": items},
          open(os.path.join(HERE, "recognition_items.json"), "w", encoding="utf-8"), indent=0)
cnt = defaultdict(int)
for it in items:
    cnt[(it["model"].split("/")[-1], it["task"], it["set"])] += 1
for k, v in sorted(cnt.items()):
    print(k, v)
print("total", len(items), "| foil of another type (fallback):", sum(not it["foil_same_type"] for it in items),
      "| size MB", round(os.path.getsize(os.path.join(HERE, "recognition_items.json")) / 1e6, 2))
# AMENDMENT 2: 25 random trivia (question, gold, type, foil) examples -> foil_examples_v2.txt
# (foil_examples.txt is the amendment-1 record written before this amendment; this script no longer rewrites it.)
ex = ["Trivia foil examples after amendment 2 (25 random trivia items, seed 2): foil = gold of the most similar other question (TF-IDF cosine) with the SAME answer type.", ""]
tpool = sorted({it["item_id"]: it for it in items if it["task"] == "trivia"}.values(), key=lambda it: it["key"])
for it in random.Random(2).sample(tpool, 25):
    fq = question_of(rows[it["cell"]][it["foil_item_id"]])
    ex += [f"Q: {question_of(it)}", f"   gold: {it['candidates']['gold']}  [{it['answer_type']} via {it['answer_type_source']}]   |   foil: {it['candidates']['foil']}  "
           f"[{it['foil_answer_type']}]   (sim {it['foil_question_similarity']:.2f}; foil's question: {fq})", ""]
open(os.path.join(HERE, "foil_examples_v2.txt"), "w", encoding="utf-8").write(chr(10).join(ex) + chr(10))
print("wrote foil_examples_v2.txt")
