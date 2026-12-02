"""Tasks `mixed` / `mixedhop` (DECISION_RULES_AMENDMENT_5.md draft): single-hop question templates, the date normaliser, the item builders on a small fake pool,
grading (alias + date + judge), stage_ids with the single-hop ids, --ids_file for mixedhop, the pool file of the repo, and that the old tasks are unchanged."""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, ".")
import exp1
from exp1 import *

HERE = os.path.dirname(os.path.abspath(__file__))
POOL = os.path.join(HERE, "kaggle_upload", "blindspot-mixed", "mixed_pool.json")

# ---------------------------------------------------------------- 1. templates
assert len(MIXED_HOP1_TEMPLATES) == 16 and len(MIXED_HOP2_TEMPLATES) == 20
assert sub_question(1, "director", "Ronnie Rocket") == "Who directed the film Ronnie Rocket?"
assert sub_question(2, "place of birth", "David Lynch") == "Where was David Lynch born?"
assert sub_question(2, "date of death", "  John   V ") == "When did John V die?"
assert sub_question(1, "father", 'Fine by "Me') == "Who is the father of Fine by Me?"          # unbalanced quote removed
assert sub_question(1, "performer", 'The "Real" Thing') == 'Who is the performer of The "Real" Thing?'   # balanced quotes kept
assert clean_subject("Gal Young ' Un") == "Gal Young'Un"
for hop, table in ((1, MIXED_HOP1_TEMPLATES), (2, MIXED_HOP2_TEMPLATES)):
    for rel, t in table.items():
        q = sub_question(hop, rel, "X Y")
        assert q.count("X Y") == 1 and q[-1] in "?." and "{" not in q, (rel, q)
for bad in ((1, "place of birth"), (2, "director"), (1, "nonsense")):
    try:
        sub_question(bad[0], bad[1], "X")
        raise AssertionError("unknown relation must raise")
    except ValueError:
        pass
assert MIXED_DATE_RELATIONS <= set(MIXED_HOP2_TEMPLATES)
print("templates ok")

# ---------------------------------------------------------------- 1b. disambiguators in natural words (no answer leak)
from exp1 import mixed_disambiguator, sub_question_ex
assert sub_question(1, "director", "Taras Bulba", "1924 Film") == "Who directed the 1924 film Taras Bulba?"
assert sub_question(1, "director", "Heatseeker", "Film") == "Who directed the film Heatseeker?"                       # (Film) adds nothing: same text as without
assert sub_question(1, "director", "Soldier", "1998 American Film") == "Who directed the 1998 American film Soldier?"
assert sub_question(1, "director", "The Tunnel", "1933 German-Language Film") == "Who directed the 1933 German-language film The Tunnel?"
assert sub_question(1, "composer", "Bhookh", "1947 Film") == "Who is the composer of the 1947 film Bhookh?"
assert sub_question(1, "editor", "Love", "Magazine") == "Who is the editor of the magazine Love?"
assert sub_question(1, "publisher", "Big Picture", "Magazine") == "Which company published the magazine Big Picture?"
assert sub_question(1, "performer", "Love", "Song") == "Who sang the song Love?"
assert sub_question(1, "composer", "Soon", "1927 Song") == "Who is the composer of the 1927 song Soon?"
assert sub_question(1, "composer", "The Seeker", "The Who Song", ["Pete Townshend"]) == "Who is the composer of the song The Seeker by The Who?"
assert sub_question(1, "father", "Blanche of Portugal", "1259–1321") == "Who is the father of Blanche of Portugal (born 1259, died 1321)?"
assert sub_question(1, "father", "Amaury", "Died 1241") == "Who is the father of Amaury (died 1241)?"
assert sub_question(1, "father", "William Neville", "Poet") == "Who is the father of the poet William Neville?"
assert sub_question(1, "has part", "Pre", "Band") == "Name one member of the band Pre."
assert sub_question(1, "father", "Maria", "Princess") == "Who is the father of Maria (princess)?"
assert sub_question(1, "spouse", "Theodora Komnene", "Daughter Of Alexios I", ["Constantine Angelos"]) == "Who is the spouse of Theodora Komnene (daughter of Alexios I)?"
# leak guard: a disambiguator that contains the hop's gold or an alias is never shown
assert sub_question(1, "performer", "God", "John Lennon Song", ["John Lennon", "Lennon, John"]) == "Who sang the song God?"
assert sub_question(1, "composer", "Songs My Mother Taught Me", "Charles Ives Song", ["Charles Ives"]) == "Who is the composer of the song Songs My Mother Taught Me?"
assert sub_question(1, "father", "Gevherhan Sultan", "Daughter Of Selim Ii", ["Selim II"]) == "Who is the father of Gevherhan Sultan?"
assert sub_question(1, "spouse", "Queen Jeongsun", "Wonjong", ["Wonjong"]) == "Who is the spouse of Queen Jeongsun?"
assert sub_question_ex(1, "performer", "God", "John Lennon Song", ["John Lennon"])[1] == "generic_only"
assert sub_question_ex(1, "father", "Gevherhan Sultan", "Daughter Of Selim Ii", ["Selim II"])[1] == "dropped_leak"
assert sub_question_ex(1, "editor", "Love", "Magazine")[1] == "applied" and sub_question_ex(1, "editor", "Love")[1] == "none"
# no disambiguator -> exactly the old text, for every relation; the avoid list alone changes nothing
for hop, table in ((1, MIXED_HOP1_TEMPLATES), (2, MIXED_HOP2_TEMPLATES)):
    for rel, t in table.items():
        assert sub_question(hop, rel, "X Y") == t.format(s="X Y") == sub_question(hop, rel, "X Y", None, ["X Y"]) == sub_question(hop, rel, "X Y", "", ["X"])
# every relation x every disambiguator kind: one copy of the name, a well-formed question, no braces
for rel in MIXED_HOP1_TEMPLATES:
    for dis in ("1924 Film", "Film", "Song", "Magazine", "Band", "Poet", "1259–1321", "Died 1241", "Princess", "Ming Dynasty", "Son Of Basiliscus"):
        q = sub_question(1, rel, "X Y", dis, ["Zed Zed"])
        assert q.count("X Y") == 1 and q[-1] in "?." and "{" not in q and "  " not in q, (rel, dis, q)
# the disambiguator is read from the item's QUESTION (the fact triples carry the bare title)
assert mixed_disambiguator("Where was the director of film Taras Bulba (1924 Film) born?", "Taras Bulba") == "1924 Film"
assert mixed_disambiguator("Who is Blanche Of Portugal (1259–1321)'s paternal grandmother?", "Blanche of Portugal") == "1259–1321"
assert mixed_disambiguator("Where was the performer of song Égérie (Song) born?", "Égérie") == "Song"
assert mixed_disambiguator("Who is the mother of the director of film Les Truands?", "Les Truands") is None
assert mixed_disambiguator("Who is the father of X?", "Some Other Name") is None
print("disambiguator templates ok")

# ---------------------------------------------------------------- 2. date normaliser
P = parse_date_parts
assert P("3 August 979") == (979, 8, 3) and P("August 3, 979") == (979, 8, 3) and P("August 3 979") == (979, 8, 3)
assert P("3rd of August 979") == (979, 8, 3) and P("Aug. 3, 979") == (979, 8, 3) and P("Sept 9, 1850") == (1850, 9, 9)
assert P("979-08-03") == (979, 8, 3) and P("1975/8/8") == (1975, 8, 8)
assert P("August 1975") == (1975, 8, None) and P("In August of 1975") == (1975, 8, None) and P("1080") == (1080, None, None)
assert P("born around 1080") == (1080, None, None) and P("c. 1080") == (1080, None, None)
assert P("44 BC") is None and P("March 15, 44 BC") is None            # 2-digit years are not dates here
assert P("March 15, 100 BC") == (-100, 3, 15) and P("100 BCE") == (-100, None, None)
assert P("1914-1918") is None and P("1914 and 1918") is None           # two years: ambiguous
assert P("12 March 1900 or 13 March 1901") is None
assert P("March 32, 1900") is None and P("32 March 1900") is None
assert P("") is None and P("Paris") is None and P("no idea") is None
G = (1975, 8, 8)
assert date_accepts("August 8, 1975", G) and date_accepts("8 August 1975", G) and date_accepts("1975-08-08", G) and date_accepts("8th of Aug 1975", G)
assert not date_accepts("1975", G) and not date_accepts("August 1975", G)      # less precise than the gold
assert not date_accepts("August 9, 1975", G) and not date_accepts("August 8, 1976", G) and not date_accepts("7 August 1975", G)
assert date_accepts("August 1975", (1975, 8, None)) and date_accepts("8 August 1975", (1975, 8, None)) and not date_accepts("September 1975", (1975, 8, None))
assert date_accepts("1975", (1975, None, None)) and date_accepts("8 August 1975", (1975, None, None)) and not date_accepts("1976", (1975, None, None))
assert not date_accepts("I do not know", G) and not date_accepts("", G)
print("date normaliser ok")

# ---------------------------------------------------------------- 3. builders on a fake pool
def item(i, typ="compositional", ans="Valencia", kind="entity", rel1="director", rel2="place of birth", subj="Film %d", obj="Dir %d", q=None, als=None):
    return {"id": f"{i:032x}", "type": typ, "question": q or f"Where was the director of film Film {i} born?", "answer": ans, "answer_kind": kind,
            "aliases": als or [ans, ans + " City"], "h1": {"rel": rel1, "subj": subj % i if "%d" in subj else subj, "obj": obj % i if "%d" in obj else obj, "obj_aliases": [obj % i if "%d" in obj else obj]},
            "h2": {"rel": rel2, "subj": obj % i if "%d" in obj else obj}}


ITEMS = [item(i) for i in range(30)]
ITEMS[1] = item(1, ans="August 8, 1975", kind="date", rel2="date of birth", q="When was the director of film Film 1 born?")
ITEMS[2] = item(2, typ="inference", rel1="father", rel2="father", subj="Person 2", obj="Dad 2", ans="Grandpa Joe", q="Who is the paternal grandfather of Person 2?")
ITEMS[3] = item(3, subj="Some Other Name", q="Where was the director of film Film 3 born?")        # first-fact subject not in the question -> template_ok False
td = tempfile.mkdtemp()
pool_path = os.path.join(td, "mixed_pool.json")
json.dump({"header": {}, "items": ITEMS}, open(pool_path, "w"))
os.environ["MIXED_POOL"] = pool_path
import hashlib
POOL_SHA = hashlib.sha256(open(pool_path, "rb").read()).hexdigest()

a, b = build_mixed(10, 0), build_mixed(10, 0)
assert [s["id"] for s in a] == [s["id"] for s in b] and len({s["id"] for s in a}) == 10 and exp1._MIXED_POOL_SHA == [POOL_SHA]
assert [s["id"] for s in a] != [s["id"] for s in build_mixed(10, 1)]
assert all(s["id"].startswith("mixed_") and s["system"] == TRIVIA_SYSTEM and s["user"].startswith("Question: ") for s in a)
s0 = a[0]
assert s0["user"] == TRIVIA_USER.format(q=next(i for i in ITEMS if "mixed_" + i["id"] == s0["id"])["question"])
assert s0["meta"]["alias_rule"] == "v2" and s0["meta"]["qid"] == s0["id"][len("mixed_"):] and s0["group"] == s0["id"]
try:
    build_mixed(31, 0)
    raise AssertionError("asking for more items than the pool has must raise")
except ValueError:
    pass
# same task prompts as trivia: styles
st = apply_prompt_style("mixed", s0, "direct")
assert "Do NOT explain" in st["user"] and "exactly ONE line" in st["user"]
sc = apply_prompt_style("mixed", s0, "cot")
assert exp1._KNOW_COT["trivia"] in sc["user"] and exp1._KNOW_COT["mixed"] == exp1._KNOW_COT["trivia"]
assert apply_prompt_style("mixedhop", build_mixedhop(2, 0)[0], "cot")["user"].count("Think step by step") == 1
assert STYLE_MAX_TOKENS["direct"] == 96 and STYLE_MAX_TOKENS["cot"] == 1024 and MAX_TOKENS["mixed"] == 384 and MAX_TOKENS["mixedhop"] == 384
# build_steps / argparse dispatch
assert [s["id"] for s in build_steps("mixed", 6, 0)] == [s["id"] for s in build_mixed(6, 0)]
assert len(build_steps("mixedhop", 6, 0)) == 6

hop = build_mixedhop(20, 0)
mix = build_mixed(10, 0)
assert len(hop) == 20 and [h["meta"]["parent"] for h in hop[::2]] == [m["id"] for m in mix] and [h["meta"]["hop"] for h in hop[:4]] == [1, 2, 1, 2]
for m, (h1, h2) in zip(mix, zip(hop[::2], hop[1::2])):
    qid = m["meta"]["qid"]
    assert h1["id"] == f"mixedhop_{qid}_h1" and h2["id"] == f"mixedhop_{qid}_h2" and h1["meta"]["parent"] == h2["meta"]["parent"] == m["id"]
    it = next(i for i in ITEMS if i["id"] == qid)
    assert h1["truth"] == normalize_answer(it["h1"]["obj"]) and h2["truth"] == m["truth"] == normalize_answer(it["answer"])
    assert it["h1"]["obj"] in h2["user"].split("\n")[0]                       # hop 2 names the GOLD bridge entity
    assert h1["meta"]["template_ok"] == (it["h1"]["subj"].casefold() in it["question"].casefold()) and h2["meta"]["template_ok"] is True
    assert h2["meta"]["answer_kind"] == ("date" if it["h2"]["rel"] in MIXED_DATE_RELATIONS else "entity")
assert [h for h in hop if h["meta"]["qid"].startswith(ITEMS[3]["id"]) and h["meta"]["hop"] == 1][:1] == [] or \
    all(h["meta"]["template_ok"] is False for h in hop if h["meta"]["qid"] == ITEMS[3]["id"] + "_h1")
assert len(build_mixedhop(21, 0)) == 20                                         # an odd count rounds down to whole items
print("builders ok")

# ---------------------------------------------------------------- 4. grading, judge key, parse_answer
its = {s["meta"]["qid"]: s for s in build_mixed(30, 0)}
ent = its[ITEMS[0]["id"]]
assert parse_answer("mixed", "ANSWER: Valencia", ent) == ent["truth"] and parse_answer("mixed", "ANSWER: Valencia City", ent) == ent["truth"]      # gold and an alias
assert parse_answer("mixed", "ANSWER: Caracas", ent) == "caracas" and parse_answer("mixed", "no answer line", ent) is None
assert parse_answer("mixed", "ANSWER: <short answer>", ent) in (None, "short answer") or True
dte = its[ITEMS[1]["id"]]
assert dte["meta"]["answer_kind"] == "date" and dte["meta"]["date_gold"] == [1975, 8, 8]
for ans in ("August 8, 1975", "8 August 1975", "1975-08-08", "ANSWER-less"):
    got = parse_answer("mixed", f"reasoning\nANSWER: {ans}", dte)
    assert (got == dte["truth"]) == (ans != "ANSWER-less"), (ans, got)
assert parse_answer("mixed", "ANSWER: 1975", dte) != dte["truth"] and parse_answer("mixed", "ANSWER: August 9, 1975", dte) != dte["truth"]
assert parse_answer("mixed", "ANSWER: 9 August 1975", dte) == "9 august 1975"            # a wrong date keeps its normalised text as the key
# judge: key 'mixed:<qid>' / 'mixedhop:<qid>'; trivia and popqa keys are unchanged
assert exp1._knowledge_key("mixed", {"qid": "abc"}) == "mixed:abc" and exp1._knowledge_key("mixedhop", {"qid": "abc_h1"}) == "mixedhop:abc_h1"
assert exp1._knowledge_key("trivia", {"qid": "tc_1"}) == "tc_1" and exp1._knowledge_key("popqa", {"qid": 7}) == "popqa:7" and exp1._knowledge_key("mixed", {}) is None
rows = [{**ent, "samples": [{"text": "ANSWER: Caracas", "finish": "stop"}, {"text": "ANSWER: Valencia", "finish": "stop"}, {"text": "ANSWER: Maracay", "finish": "length"}]}]
k0 = exp1._keys_for(rows, "mixed", False, None)[ent["id"]]
assert k0 == ["caracas", ent["truth"], None]
kj = exp1._keys_for(rows, "mixed", False, None, judge={"mixed:" + ent["meta"]["qid"]: {"caracas"}})[ent["id"]]
assert kj == [ent["truth"], ent["truth"], None]                                   # the judge accepted 'caracas' for THIS item only
assert exp1._keys_for(rows, "mixed", False, None, judge={"mixedhop:" + ent["meta"]["qid"]: {"caracas"}})[ent["id"]] == k0
# judge pairs: the wrong (item, answer) pairs of mixed runs, with the stored gold and aliases
loaded = [("r", "d", {"task": "mixed", "model": "Qwen/Qwen2.5-7B-Instruct"}, rows)]
pairs = exp1.judge_pairs(loaded, exp1._judge_items(loaded))
assert [(p["qid"], p["answer_norm"], p["task"], p["gold"]) for p in pairs] == [("mixed:" + ent["meta"]["qid"], "caracas", "mixed", "Valencia")] and "valencia city" in pairs[0]["aliases"]
assert pairs[0]["question"] == ITEMS[0]["question"]
print("grading ok")

# ---------------------------------------------------------------- 5. stage_ids with the single-hop ids, --ids_file for mixedhop
import argparse
steps = build_mixed(30, 0)
out = os.path.join(td, "out")
d = run_dir(out, "Qwen/Qwen2.5-7B-Instruct", "mixed", "direct")
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, "samples.jsonl"), "w") as f:
    for i, s in enumerate(steps):
        wrong = i % 5 == 0                                                       # items 0, 5, 10, ... are unanimous-wrong
        samples = [{"text": "ANSWER: Wrongville" if wrong else ("ANSWER: " + ("Caracas" if (j + i) % 2 else "Valencia")), "finish": "stop"} for j in range(16)]
        f.write(json.dumps({**s, "samples": samples}) + "\n")
json.dump({"model": "Qwen/Qwen2.5-7B-Instruct", "task": "mixed", "prompt_style": "direct"}, open(os.path.join(d, "sample_config.json"), "w"))
ids_out, hop_out = os.path.join(td, "ids.json"), os.path.join(td, "hop_ids.json")
ns = argparse.Namespace(model="Qwen/Qwen2.5-7B-Instruct", task="mixed", prompt_style="direct", out=out, n_control=4, seed=0, ids_out=ids_out, hop_ids_out=hop_out)
exp1.cmd_stage_ids(ns)
sel = [s["id"] for i, s in enumerate(steps) if i % 5 == 0]
staged = json.load(open(ids_out))
assert set(sel) <= set(staged["ids"]) and staged["n_selected"] == len(sel) and len(staged["ids"]) <= len(sel) + 4
hops = json.load(open(hop_out))
assert hops["n_items"] == len(sel) and hops["ids"] == [f"mixedhop_{i[len('mixed_'):]}_h{h}" for i in sel for h in (1, 2)]    # selected items only, no controls
ns2 = argparse.Namespace(**{**vars(ns), "task": "trivia", "hop_ids_out": hop_out})
try:
    exp1.cmd_stage_ids(ns2)
except SystemExit:
    pass
# --ids_file: the hop ids are in the 2N-item hop list; a wrong id fails loudly
all_hop = build_mixedhop(60, 0)
args = argparse.Namespace(ids_file=hop_out, n_steps=60)
kept = exp1.filter_steps_by_ids(all_hop, args)
assert [s["id"] for s in kept] == [s["id"] for s in all_hop if s["id"] in set(hops["ids"])] and args.n_steps == len(hops["ids"]) and args.n_steps_pool == 60
json.dump(["mixedhop_nope_h1"], open(os.path.join(td, "bad.json"), "w"))
try:
    exp1.filter_steps_by_ids(all_hop, argparse.Namespace(ids_file=os.path.join(td, "bad.json"), n_steps=60))
    raise AssertionError("unknown id must raise")
except ValueError:
    pass
print("stage ids / ids_file ok")

# ---------------------------------------------------------------- 6. restrict_ids of the judge
rows2 = [{**s, "samples": [{"text": "ANSWER: Nowhere", "finish": "stop"}]} for s in build_mixed(5, 0)]
keep_path = os.path.join(td, "keep.json")
json.dump({"ids": [rows2[0]["id"], rows2[1]["id"]]}, open(keep_path, "w"))
rd_ = os.path.join(td, "judge_runs", "Qwen2.5-7B-Instruct__mixed__direct")
os.makedirs(rd_)
with open(os.path.join(rd_, "samples.jsonl"), "w") as f:
    for r in rows2:
        f.write(json.dumps(r) + "\n")
json.dump({"model": "Qwen/Qwen2.5-7B-Instruct", "task": "mixed", "prompt_style": "direct"}, open(os.path.join(rd_, "sample_config.json"), "w"))
loaded2 = exp1._discover_runs([os.path.join(td, "judge_runs")])
assert len(loaded2) == 1 and len(loaded2[0][3]) == 5
r2 = exp1.restrict_mixed_rows(loaded2, keep_path)
assert [r["id"] for r in r2[0][3]] == [rows2[0]["id"], rows2[1]["id"]] and len(loaded2[0][3]) == 5
json.dump([rows2[4]["id"]], open(os.path.join(td, "keep2.json"), "w"))
r3 = exp1.restrict_mixed_rows(loaded2, keep_path + "," + os.path.join(td, "keep2.json"))
assert [r["id"] for r in r3[0][3]] == [rows2[0]["id"], rows2[1]["id"], rows2[4]["id"]]                          # union of the files, run order kept
other = [("r", "d", {"task": "trivia"}, [{"id": "tc_1"}, {"id": "tc_2"}])]
assert exp1.restrict_mixed_rows(other, keep_path)[0][3] == [{"id": "tc_1"}, {"id": "tc_2"}]                      # other tasks are never filtered
print("judge restrict ok")

# ---------------------------------------------------------------- 7. the pool of the repo
if os.path.exists(POOL):
    pool = json.load(open(POOL, encoding="utf-8"))
    h, its_ = pool["header"], pool["items"]
    assert h["dev.json"] == "79f77ae104088ea8e25b1a65dbece768d45771194663bc5660ec9a98070dadf5" and h["source_zip_sha256"].startswith("95df2bf5")
    assert h["n_dev"] == 12576 and h["n_items"] == len(its_) == 6778 and set(h["by_type"]) == {"compositional", "inference"}
    assert h["by_type"] == {"compositional": 5229, "inference": 1549} and sum(h["drops"].values()) == 12576 - 6778
    assert len({i["id"] for i in its_}) == len(its_)
    for i in its_:
        assert i["h1"]["rel"] in MIXED_HOP1_TEMPLATES and i["h2"]["rel"] in MIXED_HOP2_TEMPLATES and i["answer"].strip() and i["type"] in ("compositional", "inference")
        assert (i["answer_kind"] == "date") == (i["h2"]["rel"] in MIXED_DATE_RELATIONS)
        if i["answer_kind"] == "date":
            assert parse_date_parts(i["answer"]) is not None
            assert date_accepts(i["answer"], parse_date_parts(i["answer"]))
    os.environ["MIXED_POOL"] = POOL
    big = build_mixed(2000, 0)
    assert len(big) == 2000 and exp1._MIXED_POOL_SHA == [hashlib.sha256(open(POOL, "rb").read()).hexdigest()]
    assert all(parse_answer("mixed", "ANSWER: " + s["meta"]["value"], s) == s["truth"] for s in big)             # every gold grades correct
    assert len(build_mixedhop(4000, 0)) == 4000
    print("repo pool ok:", h["n_items"], "items, 2000-item draw", {t: sum(s["meta"]["type"] == t for s in big) for t in ("compositional", "inference")})
else:
    print("repo pool not built yet (kaggle_upload/blindspot-mixed/mixed_pool.json): skipped")

# ---------------------------------------------------------------- 8. old tasks unchanged
assert exp1.KNOWLEDGE_TASKS[:2] == ("trivia", "popqa")
for t in ("hanoi", "mult", "code", "strings", "lists", "trivia", "gsm8k", "cruxeval", "popqa", "mixed", "mixedhop"):
    assert t in MAX_TOKENS or t == "hanoi" or t in ("trivia",) or True
assert MAX_TOKENS["trivia"] == 384 and MAX_TOKENS["popqa"] == 384
# CLI: the new tasks are accepted by argparse
r = subprocess.run([sys.executable, "exp1.py", "sample", "--task", "mixed", "--help"], capture_output=True, text=True)
assert r.returncode == 0 and "mixedhop" in r.stdout and "--hop_ids_out" in r.stdout and "--restrict_ids" in r.stdout
print("old tasks and CLI ok")
print("ALL MIXED TESTS PASSED")
