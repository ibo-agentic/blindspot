"""Builds mixed_pool.json, the frozen item pool of the `mixed` / `mixedhop` tasks (DECISION_RULES_AMENDMENT_5.md), from the OFFICIAL 2WikiMultihopQA release.

  source : data_ids_april7.zip (https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip, linked from https://github.com/Alab-NII/2wikimultihop),
           members dev.json and id_aliases.json. Both inputs are checked against the sha256 values below; a mismatch stops the script.
  keeps  : dev questions of type `compositional` and `inference` (the comparison types are dropped entirely).
  drops  : items with an empty answer, a hop relation without a template (exp1.MIXED_HOP1_TEMPLATES / MIXED_HOP2_TEMPLATES), a date relation whose gold does not
           parse as a date, or a gold that is a date for a non-date relation is NOT dropped (kept as an entity). Every drop is counted in the file header.
  item   : id, type, question, answer, answer_kind ('date' for the hop-2 relations date of birth / date of death / inception, else 'entity'),
           aliases (the gold + id_aliases aliases + demonyms of the answer entity), h1 = {rel, subj, obj, obj_aliases}, h2 = {rel, subj}.
usage: python runs_combined/mechanism/mixed_build_pool.py --dev <dev.json> --aliases <id_aliases.json> --out <mixed_pool.json>"""
import argparse, collections, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
import exp1  # noqa: E402

OFFICIAL = {"source_zip": "data_ids_april7.zip", "source_zip_sha256": "95df2bf56fdabe034e27aebc580e02264232203cf52552f9efe8a919e5529eef",
            "dev.json": "79f77ae104088ea8e25b1a65dbece768d45771194663bc5660ec9a98070dadf5",
            "id_aliases.json": "f08ffcb6c2cefca9bdbe86b4248d6ad7a7743762d3f7264c14ff0bae85726fb6"}
KEEP_TYPES = ("compositional", "inference")


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_aliases(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["Q_id"]] = list(r.get("aliases", [])) + list(r.get("demonyms", []))
    return out


def alias_list(gold, qid, al):
    return sorted({gold, *al.get(qid, [])} - {""})


def build(dev, al):
    """-> (items, drop counts). `dev` = list of official dev records, `al` = {Q_id: [aliases + demonyms]}."""
    items, drops = [], collections.Counter()
    for r in dev:
        if r["type"] not in KEEP_TYPES:
            drops["comparison types (not kept)"] += 1
            continue
        ev, evid = r["evidences"], r.get("evidences_id") or []
        ans = str(r["answer"]).strip()
        if not ans or len(ev) != 2:
            drops["empty answer or not two facts"] += 1
            continue
        (s1, rel1, o1), (s2, rel2, o2) = ev
        kind = "date" if rel2 in exp1.MIXED_DATE_RELATIONS else "entity"
        try:
            exp1.sub_question(1, rel1, s1)
            exp1.sub_question(2, rel2, o1)
        except ValueError:
            drops["relation without a template"] += 1
            continue
        if kind == "date" and exp1.parse_date_parts(ans) is None:
            drops["date gold does not parse"] += 1
            continue
        o1id = evid[0][2] if len(evid) == 2 and len(evid[0]) == 3 else None
        items.append({"id": r["_id"], "type": r["type"], "question": " ".join(r["question"].split()), "answer": ans, "answer_kind": kind,
                      "aliases": alias_list(ans, r.get("answer_id"), al),
                      "h1": {"rel": rel1, "subj": s1, "obj": o1, "obj_aliases": alias_list(o1, o1id, al)}, "h2": {"rel": rel2, "subj": s2}})
    return items, drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--aliases", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for name, p in (("dev.json", a.dev), ("id_aliases.json", a.aliases)):
        if sha256_file(p) != OFFICIAL[name]:
            raise SystemExit(f"STOP: {p} has sha256 {sha256_file(p)}, not the official {name} ({OFFICIAL[name]})")
    dev = json.load(open(a.dev, encoding="utf-8"))
    items, drops = build(dev, load_aliases(a.aliases))
    ids = [it["id"] for it in items]
    assert len(set(ids)) == len(ids), "duplicate item ids"
    head = {"source": "2WikiMultihopQA official release (Alab-NII/2wikimultihop, data_ids_april7.zip), dev split", **OFFICIAL, "n_dev": len(dev), "n_items": len(items),
            "kept_types": list(KEEP_TYPES), "drops": dict(drops), "by_type": dict(collections.Counter(it["type"] for it in items)),
            "by_kind": dict(collections.Counter(it["answer_kind"] for it in items)), "built_by": "runs_combined/mechanism/mixed_build_pool.py"}
    json.dump({"header": head, "items": items}, open(a.out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    print(json.dumps(head, indent=1))
    print("wrote", a.out, os.path.getsize(a.out), "bytes, sha256", sha256_file(a.out))


if __name__ == "__main__":
    main()
