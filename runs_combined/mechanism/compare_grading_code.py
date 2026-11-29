"""Compare the grading / selection code of the current exp1.py with the copy that produced the Phase 2 runs (exp1_sha256 e7be16abb1...,
run-pilot-results/unzipped_S1/exp1.py), ignoring line endings. Every function and module-level constant the grading depends on is compared
as its exact source segment (ast). Writes compare_grading_code.txt.
usage: python runs_combined/mechanism/compare_grading_code.py"""
import ast, difflib, hashlib, os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
OLD = os.path.join(PROJ, "run-pilot-results", "unzipped_S1", "exp1.py")
NEW = os.path.join(PROJ, "exp1.py")
# requested names + every helper they call for grading (parsers, normalization, alias rules, placeholders, number parsing)
NAMES = ["parse_answer", "_answer_line", "_keys_for", "trivia_parse", "normalize_answer", "trivia_alias_set", "trivia_v3_accepts", "year_ranges",
         "_selected", "_fate", "label_step", "lenient_text", "_is_placeholder", "int_parse", "literal_parse", "py_canon", "gsm8k_parse", "_num_canon",
         "cruxeval_parse", "crux_exec", "hanoi_parse", "_knowledge_key", "_maybe_alias_map", "split_half_arrays", "regress_stats", "item_vote",
         "ALIAS_RULE", "ALIAS_PREFIXES", "_PAREN_RE", "_PUNCT", "_ARTICLE_RE", "_SEP_RE", "_PLACEHOLDER", "_ANS_LINE", "_CLEAN_INT", "_NUM_TOKEN",
         "_RANGE_RE", "_YEAR_RE", "FATES", "_CRUX_RUNNER"]


def segments(path):
    src = open(path, encoding="utf-8").read().replace("\r\n", "\n")
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.get_source_segment(src, node)
    return out, hashlib.sha256(open(path, "rb").read()).hexdigest()


old, h_old = segments(OLD)
new, h_new = segments(NEW)
L = [f"old: {os.path.relpath(OLD, PROJ)}  sha256 {h_old}", f"new: exp1.py  sha256 {h_new}", "comparison: exact source text of each definition, line endings normalized", ""]
diff_names = []
for n in NAMES:
    a, b = old.get(n), new.get(n)
    if a is None or b is None:
        L.append(f"{n:22s} MISSING in {'old' if a is None else 'new'}")
        diff_names.append(n)
    elif a == b:
        L.append(f"{n:22s} identical  (sha256 {hashlib.sha256(a.encode()).hexdigest()[:12]})")
    else:
        L.append(f"{n:22s} DIFFERENT")
        diff_names.append(n)
        L += ["    " + x for x in difflib.unified_diff(a.splitlines(), b.splitlines(), "old", "new", lineterm="", n=1)]
L += ["", "RESULT: " + ("all identical" if not diff_names else "differences in: " + ", ".join(diff_names))]
added = sorted(set(new) - set(old))
changed = sorted(n for n in set(new) & set(old) if new[n] != old[n])
L += ["", f"For information, all top-level definitions added since the old copy ({len(added)}): " + ", ".join(added),
      f"and changed ({len(changed)}): " + ", ".join(changed)]
open(os.path.join(HERE, "compare_grading_code.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
