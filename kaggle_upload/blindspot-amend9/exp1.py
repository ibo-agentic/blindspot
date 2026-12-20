"""
Experiment 1: anatomy of consensus errors in long multi-step execution.

Question: when every sampled answer for one step agrees and is WRONG (a unanimous
error), can a probe on the model's hidden states tell? Errors the probe catches
are "Type A" (knows but doesn't say); errors it misses are "Type B" (relative to
this model and this probe class). How does the Type A share change with model size?

Three subcommands, each meant to run in its own process (frees GPU memory):
  python exp1.py sample  --model M --task T --out DIR   # draw K samples per step
  python exp1.py hidden  --model M --task T --out DIR   # hidden states (pre/post)
  python exp1.py analyze --model M --task T --out DIR   # probes + baselines
  python exp1.py report  --out DIR                      # table + plot over models

Tasks (every step is given the CORRECT prior state, so each error is fresh, not inherited):
  hanoi : one Towers of Hanoi move + next state (MAKER prompt, Appendix C)
  mult  : one long-multiplication step (add A*d*10^k to the running total)
  code  : one Python statement on known variable values (truth = real execution)
"""

import argparse
import ast
import gc
import json
import math
import os
import random
import re
import time
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------

MODEL_SIZES_B = {
    "Qwen/Qwen2.5-0.5B-Instruct": 0.5,
    "Qwen/Qwen2.5-1.5B-Instruct": 1.5,
    "Qwen/Qwen2.5-3B-Instruct": 3.0,
    "Qwen/Qwen2.5-7B-Instruct": 7.0,
    "meta-llama/Llama-3.2-3B-Instruct": 3.2,
    "meta-llama/Llama-3.1-8B-Instruct": 8.0,
    "Qwen/Qwen3-8B": 8.2,
    "mistralai/Mistral-7B-Instruct-v0.3": 7.2,          # third model family (mechanism/DECISION_RULES.md), first choice
    "ibm-granite/granite-3.1-8b-instruct": 8.2,          # third model family, fallback
}
GATED_PREFIXES = ("meta-llama/", "mistralai/")
CHAT_DATE = "26 Jul 2024"  # pinned: the Llama-3.2 chat template otherwise inserts TODAY's date into every prompt

MAX_TOKENS = {"hanoi": 768, "mult": 384, "code": 384, "strings": 384, "lists": 384, "trivia": 384, "gsm8k": 384, "cruxeval": 384, "popqa": 384, "mixed": 384, "mixedhop": 384}  # MAKER red-flag cutoff was 750


DETERMINISTIC_EXIT = 3


class DeterministicError(RuntimeError):
    """An error that the same input will always raise again (bad configuration, canary failure, too few items...). `main` turns it into exit code
    DETERMINISTIC_EXIT so that the Kaggle run loop does not waste GPU time retrying it."""


def model_tag(model):
    return model.rstrip("/").split("/")[-1]


def model_size(model):
    """Size in billions: known table first, else parse '7B' / '0.5B' from the name, else None."""
    if model in MODEL_SIZES_B:
        return MODEL_SIZES_B[model]
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_tag(model).replace("-", " "))
    return float(m.group(1)) if m else None


def model_family(model):
    m = model.lower()
    return "Qwen" if "qwen" in m else "Llama" if "llama" in m else model_tag(model).split("-")[0]


def check_gated_access(model):
    """Fail early and clearly if a gated model (Llama) cannot be downloaded. Never prints the token."""
    if not model.startswith(GATED_PREFIXES) or os.path.isdir(model):
        return
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = get_token()
        except Exception:
            tok = None
    if not tok:
        raise SystemExit(
            f"{model} is a GATED model and no Hugging Face token was found.\n"
            f"  Kaggle: Add-ons -> Secrets -> add a secret named HF_TOKEN (a *read* token from "
            f"huggingface.co/settings/tokens), attach it to this notebook, and accept the model license on its HF page.\n"
            f"  Local: set the HF_TOKEN environment variable or run `huggingface-cli login`.")
    try:  # one tiny request: confirms the token really has access (license accepted)
        from huggingface_hub import hf_hub_download
        hf_hub_download(model, "config.json", token=tok)
    except Exception as e:
        raise SystemExit(f"HF_TOKEN is set but cannot access {model} ({type(e).__name__}). Accept the license on the "
                         f"model's Hugging Face page with the same account and check the token has read access.")


def run_dir(out, model, task, style="default"):
    """Run folder. The default prompt keeps the original name; variants get a suffix, e.g. Qwen2.5-7B-Instruct__code__cot."""
    d = os.path.join(out, f"{model_tag(model)}__{task}" + ("" if style == "default" else f"__{style}"))
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Task 1: Towers of Hanoi (MAKER, Meyerson et al. 2025, Appendix C)
# ---------------------------------------------------------------------------

HANOI_SYSTEM = """You are a helpful assistant. Solve this puzzle for me.

There are three pegs and n disks of different sizes stacked on the first peg. The disks are numbered from 1 (smallest) to n (largest). Disk moves in this puzzle should follow:
1. Only one disk can be moved at a time.
2. Each move consists of taking the upper disk from one stack and placing it on top of another stack.
3. A larger disk may not be placed on top of a smaller disk.
The goal is to move the entire stack to the third peg.

Example: With 3 disks numbered 1 (smallest), 2, and 3 (largest), the initial state is [[3, 2, 1], [], []], and a solution might be:
moves = [[1, 0, 2], [2, 0, 1], [1, 2, 1], [3, 0, 2], [1, 1, 0], [2, 1, 2], [1, 0, 2]]
This means: Move disk 1 from peg 0 to peg 2, then move disk 2 from peg 0 to peg 1, and so on.

Requirements:
- The positions are 0-indexed (the leftmost peg is 0).
- Ensure your answer includes a single next move in this EXACT FORMAT:
```move = [disk id, from peg, to peg]```
- Ensure your answer includes the next state resulting from applying the move to the current state in this EXACT FORMAT:
```next_state = [[...], [...], [...]]```
"""

HANOI_USER = """Rules:
- Only one disk can be moved at a time.
- Only the top disk from any stack can be moved.
- A larger disk may not be placed on top of a smaller disk.

For all moves, follow the standard Tower of Hanoi procedure:
If the previous move did not move disk 1, move disk 1 clockwise one peg (0 -> 1 -> 2 -> 0).
If the previous move did move disk 1, make the only legal move that does not involve moving disk1.
Use these clear steps to find the next move given the previous move and current state.

Previous move: {previous_move}

Current State: {current_state}

Based on the previous move and current state, find the single next move that follows the procedure and the resulting next state.
"""


def hanoi_solution(n):
    """Simulate MAKER's procedure. Returns list of (prev_move, state_before, move, state_after).
    Pegs are lists bottom -> top. Works for even n (ends on peg 2)."""
    pegs = [list(range(n, 0, -1)), [], []]
    prev = None
    steps = []
    for _ in range(2 ** n - 1):
        before = [p[:] for p in pegs]
        if prev is None or prev[0] != 1:
            src = next(i for i in range(3) if pegs[i] and pegs[i][-1] == 1)
            dst = (src + 1) % 3
        else:
            others = [i for i in range(3) if not (pegs[i] and pegs[i][-1] == 1)]
            a, b = others
            if not pegs[a]:
                src, dst = b, a
            elif not pegs[b]:
                src, dst = a, b
            elif pegs[a][-1] < pegs[b][-1]:
                src, dst = a, b
            else:
                src, dst = b, a
        disk = pegs[src].pop()
        assert not pegs[dst] or pegs[dst][-1] > disk, "illegal move generated"
        pegs[dst].append(disk)
        move = [disk, src, dst]
        steps.append((prev, before, move, [p[:] for p in pegs]))
        prev = move
    assert pegs[2] == list(range(n, 0, -1)), "procedure did not solve the puzzle"
    return steps


_MOVE_PAT = re.compile(r"(?is)\bmove\b\s*=\s*(\[[^\[\]]*\])")
_STATE_PAT = re.compile(
    r"(?is)\bnext_state\b\s*=\s*(\[\s*\[[^\[\]]*\]\s*,\s*\[[^\[\]]*\]\s*,\s*\[[^\[\]]*\]\s*\])"
)


def hanoi_parse(text, n):
    """MAKER red-flagging parser: strict format, last match wins. Returns canonical key or None."""
    try:
        m = list(_MOVE_PAT.finditer(text))
        s = list(_STATE_PAT.finditer(text))
        if not m or not s:
            return None
        move = ast.literal_eval(m[-1].group(1))
        state = ast.literal_eval(s[-1].group(1))
        if not (isinstance(move, list) and len(move) == 3 and all(type(x) is int for x in move)):
            return None
        if not (isinstance(state, list) and len(state) == 3 and all(isinstance(t, list) for t in state)):
            return None
        flat = [x for t in state for x in t]
        if not all(type(x) is int for x in flat):
            return None
        if len(flat) != n or set(flat) != set(range(1, n + 1)):
            return None
        return json.dumps([move, state], separators=(",", ":"))
    except Exception:
        return None


def build_hanoi(n_steps, seed, disks=(8, 10, 12, 14)):
    rng = random.Random(seed)
    per = math.ceil(n_steps / len(disks))
    out = []
    for n in disks:
        sol = hanoi_solution(n)
        idx = rng.sample(range(1, len(sol)), min(per, len(sol) - 1))  # skip step 0 (no previous move)
        for t in idx:
            prev, before, move, after = sol[t]
            out.append({
                "id": f"hanoi_n{n}_t{t}",
                # group = disk count + block of 1024 steps: neighbours share most of the state
                "group": f"hanoi_n{n}_b{t // 1024}",
                "group_n": f"hanoi_n{n}",  # coarser grouping (disk count only) for the sensitivity analysis
                "system": HANOI_SYSTEM,
                "user": HANOI_USER.format(previous_move=str(prev), current_state=str(before)),
                "truth": json.dumps([move, after], separators=(",", ":")),
                "meta": {"n": n, "t": t},
            })
    rng.shuffle(out)
    return out[:n_steps]


# ---------------------------------------------------------------------------
# Task 2: one long-multiplication step
# ---------------------------------------------------------------------------

ANSWER_FORMAT = "End your response with a final line in this EXACT format:\nANSWER: <integer>"

MULT_SYSTEM = "You are a careful calculator. Follow the instruction exactly."
MULT_USER = """We are multiplying A = {A} by B = {B} using long multiplication, one digit of B at a time, starting from the rightmost digit.

Running total so far: S = {S}
Current step: the digit of B at position {k} (position 0 is the rightmost digit) is {d}, so add A x {d} x 10^{k} to S.

Compute the new running total S. You may show brief work. """ + ANSWER_FORMAT

_ANS_LINE = re.compile(r"(?i)ANSWER\s*:[ \t]*([^\n]*)")
_CLEAN_INT = re.compile(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)")


def int_parse(text):
    """Strict: the LAST 'ANSWER:' line must hold a clean integer (commas in thousands groups,
    markdown bold and one trailing period allowed). Decimals, expressions, placeholders -> None."""
    m = list(_ANS_LINE.finditer(text))
    if not m:
        return None
    v = m[-1].group(1).strip().strip("*").strip()
    if v.endswith("."):
        v = v[:-1].strip()
    if not _CLEAN_INT.fullmatch(v):
        return None
    return str(int(v.replace(",", "")))


def build_mult(n_steps, seed, a_digits=8, b_digits=6):
    rng = random.Random(seed)
    out = []
    pid = 0
    while len(out) < n_steps:
        A = rng.randint(10 ** (a_digits - 1), 10 ** a_digits - 1)
        B = rng.randint(10 ** (b_digits - 1), 10 ** b_digits - 1)
        for k in range(b_digits):
            d = (B // 10 ** k) % 10
            S = A * (B % 10 ** k)
            out.append({
                "id": f"mult_p{pid}_k{k}",
                "group": f"mult_p{pid}",
                "group_n": f"mult_p{pid}",
                "system": MULT_SYSTEM,
                "user": MULT_USER.format(A=A, B=B, S=S, k=k, d=d),
                "truth": str(S + A * d * 10 ** k),
                "meta": {"A": A, "B": B, "k": k, "d": d},
            })
        pid += 1
    rng.shuffle(out)
    return out[:n_steps]


# ---------------------------------------------------------------------------
# Task 3: one Python statement (truth comes from actually running it)
# ---------------------------------------------------------------------------

CODE_SYSTEM = "You are a precise Python interpreter. Follow the instruction exactly."
CODE_USER = """Current variable values (Python ints):
{vals}

Execute exactly this one Python statement:
{line}

What is the new value of `{target}`? Use exact Python semantics (// is floor division, % takes the sign of the divisor). You may show brief work. """ + ANSWER_FORMAT

_CODE_TEMPLATES = [
    "{x} + {y}", "{x} - {y}", "{x} * {k}", "({x} + {y}) % {m}", "{x} * {y} - {z}",
    "({x} - {y}) // {m}", "{x} % {m} + {y}", "max({x}, {y}) - min({y}, {z})",
    "({x} * {k} - {y}) // {m}", "-{x} % {m} - {y}", "abs({x} - {z}) + {y} * {k}",
]
_VARS = ["a", "b", "c", "d", "e"]


def build_code(n_steps, seed, n_lines=8, bound=10000):
    rng = random.Random(seed)
    out = []
    pid = 0
    while len(out) < n_steps:
        env = {v: rng.randint(-30, 30) for v in _VARS}
        for li in range(n_lines):
            for _ in range(100):
                tmpl = rng.choice(_CODE_TEMPLATES)
                x, y, z = rng.sample(_VARS, 3)
                expr = tmpl.format(x=x, y=y, z=z, k=rng.randint(2, 9), m=rng.randint(3, 11))
                target = rng.choice(_VARS)
                val = eval(expr, {"__builtins__": {"max": max, "min": min, "abs": abs}}, dict(env))
                if abs(val) <= bound:
                    break
            vals = "\n".join(f"{v} = {env[v]}" for v in _VARS)
            line = f"{target} = {expr}"
            out.append({
                "id": f"code_p{pid}_l{li}",
                "group": f"code_p{pid}",
                "group_n": f"code_p{pid}",
                "system": CODE_SYSTEM,
                "user": CODE_USER.format(vals=vals, line=line, target=target),
                "truth": str(val),
                "meta": {"line": line, "env": dict(env)},
            })
            env[target] = val
        pid += 1
    rng.shuffle(out)
    return out[:n_steps]


# ---------------------------------------------------------------------------
# Tasks 4 and 5: one Python string / list+dict operation (truth = really executing the statement)
# Answer: "ANSWER: <python literal>", parsed with ast.literal_eval and compared EXACTLY (type-sensitive;
# dict key order and quote style do not matter, 1 vs 1.0 vs True do).
# ---------------------------------------------------------------------------

PY_SYSTEM = "You are a precise Python interpreter. Follow the instruction exactly."
PY_ANSWER_FORMAT = ("End your response with a final line in this EXACT format:\nANSWER: <python literal>\n"
                    "Write the value exactly as Python's repr would print it (strings in quotes, lists in square "
                    "brackets, dicts in braces).")
PY_USER = """Current variable values (Python objects, shown with repr):
{vals}

Execute exactly this one Python statement:
{line}

What is the new value of `{target}`? Use exact Python semantics. You may show brief work. """ + PY_ANSWER_FORMAT

_PY_BUILTINS = {"sum": sum, "sorted": sorted, "abs": abs, "len": len, "min": min, "max": max}


def py_canon(v):
    """Canonical, type-exact text of a Python value (dict items sorted, so key order does not matter)."""
    if isinstance(v, dict):
        return "{" + ", ".join(f"{py_canon(k)}: {py_canon(x)}"
                               for k, x in sorted(v.items(), key=lambda kv: repr(kv[0]))) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(py_canon(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(py_canon(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    return repr(v)


def literal_parse(text):
    """Strict: last 'ANSWER:' line must be exactly one Python literal. Returns py_canon(value) or None."""
    m = list(_ANS_LINE.finditer(text))
    if not m:
        return None
    v = m[-1].group(1).strip()
    if len(v) >= 2 and v.startswith("`") and v.endswith("`"):
        v = v.strip("`").strip()
    elif len(v) >= 4 and v.startswith("**") and v.endswith("**"):
        v = v[2:-2].strip()
    if not v or len(v) > 2000:
        return None
    try:
        return py_canon(ast.literal_eval(v))
    except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
        return None


def run_statement(line, env):
    """Really execute one statement on a DEEP COPY of env and return the new env."""
    import copy
    e = copy.deepcopy(env)
    exec(line, {"__builtins__": _PY_BUILTINS}, e)
    return e


def _vals_text(env, order):
    return "\n".join(f"{v} = {env[v]!r}" for v in order)


# ---- strings ----
_STR_VARS = ["s", "t", "u"]
_STR_ORDER = ["s", "t", "u", "n", "w"]


def _rand_chunks(rng):
    return ["".join(rng.choice("abcdeflmn") for _ in range(rng.randint(2, 4))) for _ in range(rng.randint(2, 4))]


def _rand_str(rng):
    return rng.choice([",", "-", " ", "_", ":"]).join(_rand_chunks(rng))


def _strings_stmt(rng, env):
    x, y = rng.sample(_STR_VARS, 2)
    sx = env[x]
    L = max(1, len(sx))
    i, j, st = rng.randint(-L, L - 1), rng.randint(-L, L), rng.choice([-3, -2, -1, 2, 3])
    a = rng.choice(sx) if sx else "a"
    b = rng.choice("xyz")
    c = next((ch for ch in sx if not ch.isalpha()), a)   # a separator that really occurs when there is one
    d = rng.choice(["-", "+", "|", "/", "."])
    k = rng.randint(0, 2)
    T = [
        f"{x}[{i}:{j}]", f"{x}[::{st}]", f"{x}[{i}::{st}]", f"{x}[{i}:{j}:{st}]",
        f"{x}.replace('{a}', '{b}')", f"{x}.replace('{a}', '{b}', 1)", f"{x}[::-1].replace('{a}', '{b}')",
        f"{x}.find('{a}')", f"{x}.find('{a}', {i})", f"{x}.rfind('{a}')", f"{x}.count('{a}')",
        f"{x}.upper()", f"{x}.lower()", f"{x}.upper() + {y}.lower()", f"{x}[{i}:{j}].upper()",
        f"{x}.split('{c}')", f"'{d}'.join({x}.split('{c}'))", f"{x}.split('{c}')[{k}]", f"{x} + {y}[{i}:{j}]",
        f"'{d}'.join(w)", f"'{d}'.join(w)[{i}:{j}]", f"w[{k}] + {x}[{i}:{j}:{st}]",
    ]
    return T[rng.randrange(len(T))]


def build_strings(n_steps, seed, n_lines=8):
    rng = random.Random(seed)
    out, pid = [], 0
    while len(out) < n_steps:
        env = {"s": _rand_str(rng), "t": _rand_str(rng), "u": _rand_str(rng), "n": rng.randint(0, 5),
               "w": _rand_chunks(rng)}
        for li in range(n_lines):
            for _ in range(200):
                expr = _strings_stmt(rng, env)
                try:
                    val = run_statement(f"r = {expr}", env)["r"]
                except Exception:
                    continue
                if isinstance(val, str) and len(val) <= 40:
                    target = rng.choice(_STR_VARS)
                elif isinstance(val, int) and not isinstance(val, bool):
                    target = "n"
                elif isinstance(val, list) and len(val) <= 8 and all(isinstance(q, str) for q in val):
                    target = "w"
                else:
                    continue
                break
            else:
                raise RuntimeError("could not generate a valid strings step")
            line = f"{target} = {expr}"
            after = run_statement(line, env)
            out.append({
                "id": f"strings_p{pid}_l{li}", "group": f"strings_p{pid}", "group_n": f"strings_p{pid}",
                "system": PY_SYSTEM,
                "user": PY_USER.format(vals=_vals_text(env, _STR_ORDER), line=line, target=target),
                "truth": py_canon(after[target]),
                "meta": {"line": line, "target": target, "env": env},
            })
            env = after
        pid += 1
    rng.shuffle(out)
    return out[:n_steps]


# ---- lists / dicts ----
_LIST_ORDER = ["xs", "ys", "d", "v"]


def _lists_stmt(rng, env):
    xs = env["xs"]
    n = max(1, len(xs))
    i, j, st = rng.randint(-n, n - 1), rng.randint(-n - 1, n + 1), rng.choice([-3, -2, -1, 2, 3])
    x, y, m, c = rng.randint(-9, 20), rng.randint(-9, 20), rng.randint(2, 5), rng.randint(-5, 15)
    k1, k2 = rng.choice("abcde"), rng.choice("abcde")
    x0 = rng.choice(xs) if xs else 0
    opts = [
        ("xs", f"xs.append({x})"), ("xs", f"xs.insert({i}, {x})"), ("xs", f"xs.pop({i})"), ("v", f"v = xs.pop({i})"),
        ("ys", f"ys = xs[{i}:{j}]"), ("ys", f"ys = xs[::{st}]"), ("ys", f"ys = xs[{i}:{j}:{st}]"),
        ("ys", "ys = sorted(xs, key=lambda e: -e)"), ("ys", f"ys = sorted(xs, key=lambda e: e % {m})"),
        ("ys", f"ys = sorted(xs, key=lambda e: abs(e - {c}))"),
        ("ys", f"ys = sorted(xs, key=lambda e: (e % {m}, -e))"),
        ("ys", f"ys = sorted(xs, key=lambda e: e % {m}, reverse=True)"),
        ("xs", f"xs.sort(key=lambda e: abs(e - {c}))"), ("xs", f"xs.extend(ys[{i}:{j}])"), ("xs", "xs.reverse()"),
        ("d", f"d.update({{'{k1}': {x}}})"), ("d", f"d.update({{'{k1}': {x}, '{k2}': {y}}})"),
        ("v", f"v = d.get('{k1}', {x})"), ("v", f"v = d.get('{k1}', {x}) + sum(xs[{i}:{j}])"),
        ("v", f"v = sum(xs[{i}:{j}])"), ("v", f"v = xs.count({x0})"), ("v", f"v = xs.index({x0})"),
    ]
    return opts[rng.randrange(len(opts))]


def build_lists(n_steps, seed, n_lines=8):
    rng = random.Random(seed)
    out, pid = [], 0
    while len(out) < n_steps:
        env = {"xs": [rng.randint(-9, 20) for _ in range(rng.randint(4, 7))],
               "ys": [rng.randint(-9, 20) for _ in range(rng.randint(3, 6))],
               "d": {k: rng.randint(-9, 20) for k in rng.sample("abcde", rng.randint(2, 4))},
               "v": rng.randint(-9, 20)}
        for li in range(n_lines):
            for _ in range(200):
                target, line = _lists_stmt(rng, env)
                try:
                    after = run_statement(line, env)
                except Exception:
                    continue
                if (1 <= len(after["xs"]) <= 10 and len(after["ys"]) <= 10 and len(after["d"]) <= 6
                        and isinstance(after["v"], int) and abs(after["v"]) <= 1000):
                    break
            else:
                raise RuntimeError("could not generate a valid lists step")
            out.append({
                "id": f"lists_p{pid}_l{li}", "group": f"lists_p{pid}", "group_n": f"lists_p{pid}",
                "system": PY_SYSTEM,
                "user": PY_USER.format(vals=_vals_text(env, _LIST_ORDER), line=line, target=target),
                "truth": py_canon(after[target]),
                "meta": {"line": line, "target": target, "env": env},
            })
            env = after
        pid += 1
    rng.shuffle(out)
    return out[:n_steps]


def build_steps(task, n_steps, seed):
    return {"hanoi": build_hanoi, "mult": build_mult, "code": build_code,
            "strings": build_strings, "lists": build_lists, "trivia": build_trivia,
            "gsm8k": build_gsm8k, "cruxeval": build_cruxeval, "popqa": build_popqa,
            "mixed": lambda n, sd: build_mixed(n, sd), "mixedhop": lambda n, sd: build_mixedhop(n, sd),
            "lcbexec": lambda n, sd: build_lcbexec(n, sd)}[task](n_steps, seed)


def parse_answer(task, text, step, lenient=False):
    if task == "hanoi":
        return hanoi_parse(text, step["meta"]["n"])
    if "<think>" in text or "</think>" in text:      # Qwen3 thinking: only what follows the LAST </think> is the answer; an unclosed block is invalid
        if "</think>" not in text:
            return None
        text = text.rsplit("</think>", 1)[1]
    if lenient:
        text = lenient_text(text)
    if task in ("strings", "lists"):
        return literal_parse(text)
    if task in ("trivia", "popqa"):
        return trivia_parse(text, step)
    if task in ("mixed", "mixedhop"):
        return mixed_parse(text, step)
    if task == "cruxeval":
        return cruxeval_parse(text, step)
    if task == "lcbexec":
        return lcbexec_parse(text, step)
    if task == "gsm8k":
        return gsm8k_parse(text)
    return int_parse(text)


PROMPT_STYLES = ("default", "cot", "direct", "direct_nothink", "direct_think", "recall", "stepback", "pad")
STYLE_MAX_TOKENS = {"cot": 1024, "recall": 1024, "stepback": 1024, "direct": 96, "direct_nothink": 96, "direct_think": 2048, "pad": 1024}   # direct_think (Qwen3 thinking ON): thinking + answer share a 2048-token cap; cot: reasoning must not be truncated; direct: room for long list/dict answers, too short to reason
_BRIEF = "You may show brief work. "
_FORMAT_LEAD = "End your response with a final line in this EXACT format:"
_STYLE_EDITS = {
    "cot": {_BRIEF: "Think step by step: work through the computation carefully and show your reasoning, "
                    "then give the final answer. "},
    "direct": {_BRIEF: "Do NOT explain and do NOT show any work. ",
               _FORMAT_LEAD: "Your entire response must be exactly ONE line in this format:"},
}


# ---------------------------------------------------------------------------
# Tasks 6 and 7: knowledge vs execution. "trivia" (TriviaQA, rc.nocontext validation) and "gsm8k" (test split).
# Fixed seeded subsets of a public dataset; every item is its own group. Same items under every prompt style (paired).
#   trivia: answer graded by NORMALIZED ALIAS MATCH (accents folded, case, articles, punctuation); a sample that matches
#           any alias gets the item's canonical answer as its key, so spelling variants of the right answer agree.
#   gsm8k:  the ANSWER line must hold exactly ONE number; key = its exact value; compared with the "####" gold answer.
# ---------------------------------------------------------------------------
import string as _string
import unicodedata as _unicodedata
from fractions import Fraction as _Fraction

_PUNCT = set(_string.punctuation) | set("‘’“”«»…´`")
_ARTICLE_RE = re.compile(r"\b(?:a|an|the)\b")
_SEP_RE = re.compile(r"[-/_‐-―]")


def normalize_answer(s):
    """TriviaQA-style answer normalization (SQuAD recipe) plus accent folding: 'The Beatles' == 'beatles',
    'U.S.A.' == 'USA', 'Zurich' == 'Zürich', 'Jean-Paul' == 'Jean Paul', 'Marks & Spencer' == 'marks and spencer'."""
    s = _unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not _unicodedata.combining(c)).lower().replace("&", " and ")
    s = _SEP_RE.sub(" ", s)                                   # hyphens / slashes separate words
    s = "".join(c for c in s if c not in _PUNCT)              # apostrophes, periods, ... are dropped (U.S.A. -> usa)
    return " ".join(_ARTICLE_RE.sub(" ", s).split())


_PLACEHOLDER = re.compile(r"<[^<>]{1,40}>")


def _is_placeholder(v):
    """The format template echoed back ('ANSWER: <short answer>', '<number>', '<python literal>') is NOT an answer."""
    return bool(_PLACEHOLDER.fullmatch(v.strip()))


def _answer_line(text):
    """Content of the LAST 'ANSWER:' line with markdown/quote wrappers removed, or None (also None for an echoed placeholder)."""
    m = list(_ANS_LINE.finditer(text))
    if not m:
        return None
    v = m[-1].group(1).strip()
    if _is_placeholder(v):
        return None
    for _ in range(3):
        if len(v) >= 4 and v.startswith("**") and v.endswith("**"):
            v = v[2:-2].strip()
        elif len(v) >= 2 and v[0] == v[-1] and v[0] in "`\"'":
            v = v[1:-1].strip()
    return v or None


# ALIAS RULE v2 (declared; applied to every trivia run): a normalized answer is accepted if it equals ANY of
#   (a) the normalized gold value or any gold alias,                       (d) TriviaQA's own normalized_aliases / normalized_value,
#   (b) the same with parenthetical qualifiers removed:  "Apple (computers)" -> "apple",
#   (c) the same without a leading vessel prefix or honorific (HMS Endurance -> endurance; Sir Isaac Newton -> isaac newton),
#       provided at least 4 characters remain (so "Dr No" does not make a bare "no" correct).
ALIAS_RULE = "v2"
ALIAS_PREFIXES = frozenset("hms hmas hmcs hmnzs uss uscgc ss rms mv sir dame dr mr mrs miss lord lady prof professor".split())
_PAREN_RE = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")


def trivia_alias_set(value, aliases, norm_aliases=(), rule="v2"):
    """rule 'v1' = the ORIGINAL exact-match rule: the normalized gold value and gold aliases only. 'v2' (default, the main grader) adds the items above.
    ('v3' uses the v2 alias set and widens the ANSWER side, see trivia_v3_accepts.)"""
    if rule == "v1":
        return sorted({normalize_answer(a) for a in [value, *aliases]} - {""})
    forms = set()
    for raw in [value, *aliases]:
        for r in (raw, _PAREN_RE.sub("", raw)):
            forms.add(normalize_answer(r))
    forms |= {normalize_answer(a) for a in norm_aliases}
    for f in list(forms):
        w = f.split()
        if len(w) > 1 and w[0] in ALIAS_PREFIXES and len(" ".join(w[1:])) >= 4:
            forms.add(" ".join(w[1:]))
    return sorted(forms - {""})


# GRADER v3 (proposal, NOT the main grader): v2, plus (a) the normalized gold or any alias appears as WHOLE WORDS inside the (longer) answer
# ('Operation Dynamo' for 'Dynamo', 'HMS Royal Oak' for 'Royal Oak'; aliases shorter than 3 characters are ignored), and (b) a year inside a gold year range
# ('1916' for '1914-1918').
_RANGE_RE = re.compile(r"(?<!\d)(\d{4})\s*(?:-|\u2013|\u2014|to|until)\s*(\d{2,4})(?!\d)")
_YEAR_RE = re.compile(r"(?<!\d)(1\d{3}|20\d{2})(?!\d)")


def year_ranges(raws):
    out = set()
    for raw in raws:
        for a, b in _RANGE_RE.findall(str(raw)):
            a_, b_ = int(a), (int(b) if len(b) == 4 else (int(a) // 100) * 100 + int(b))
            if a_ < b_ <= a_ + 200:
                out.add((a_, b_))
    return sorted(out)


def trivia_v3_accepts(answer_norm, aliases_norm, ranges=()):
    padded = f" {answer_norm} "
    if any(len(a) >= 3 and f" {a} " in padded for a in aliases_norm):
        return True
    return any(lo <= int(y) <= hi for y in _YEAR_RE.findall(answer_norm) for lo, hi in ranges)


# questions whose gold answer depends on WHEN the question is asked ('current', 'this year', 'who is the ...'): strong = explicit time words, weak = 'who is (the)'
_TIME_STRONG = re.compile(r"\b(current(?:ly)?|this year|today|nowadays|these days|at present|presently|incumbent|reigning|latest|most recent|recent(?:ly)?|as of|so far|to date)\b", re.I)
_TIME_WEAK = re.compile(r"\b(who is the|who is|who are the|who's the)\b", re.I)


def time_dependent(question):
    """'strong' / 'weak' / '' flag for questions that may have a time-dependent gold answer (to exclude in a sensitivity check)."""
    return "strong" if _TIME_STRONG.search(question) else "weak" if _TIME_WEAK.search(question) else ""


def lenient_text(text):
    """Sensitivity option ('lenient' labelling): rewrite a reply that lacks a usable ANSWER line so the strict parsers can read it.
    (1) a bare ONE-line reply becomes 'ANSWER: <line>';  (2) an EMPTY final 'ANSWER:' or an echoed placeholder ('Ankle ANSWER: <short answer>') takes the
    text before it (the same line first, else the line before).
    Anything else (several lines and no ANSWER line, truncated replies) is left alone, i.e. still invalid."""
    m = list(_ANS_LINE.finditer(text))
    if m and m[-1].group(1).strip() and not _is_placeholder(m[-1].group(1)):
        return text
    if m:
        before = [l for l in text[:m[-1].start()].strip().splitlines() if l.strip()]
        return "ANSWER: " + before[-1].strip() if before else text
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return "ANSWER: " + lines[0].strip() if len(lines) == 1 else text


def trivia_parse(text, step):
    """Normalized answer; an answer that matches any alias returns the item's canonical key (step['truth']). step['meta']['grader_rule'] = 'v3' also applies
    the answer-side containment / year-range rule (default 'v2' = alias set only)."""
    v = _answer_line(text)
    if v is None or len(v) > 200:
        return None
    n = normalize_answer(v)
    if not n:
        return None
    meta = step["meta"]
    al = set(meta["aliases_norm"])
    if n in al or n in meta.get("judge_ok", ()) or n[:120] in meta.get("judge_ok", ()) or (meta.get("grader_rule") == "v3" and trivia_v3_accepts(n, al, meta.get("year_ranges", ()))):
        return step["truth"]
    return n[:120]


_NUM_TOKEN = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?|-?\.\d+")


def _num_canon(tok):
    """'1,250.50' -> '1250.5'; '6/3' -> '2'; '3/4' -> '0.75'. None if it is not a number."""
    try:
        t = tok.replace(",", "")
        v = _Fraction(_Fraction(t.split("/")[0]), int(t.split("/")[1])) if "/" in t else _Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None
    return str(v.numerator) if v.denominator == 1 else repr(float(v))


def gsm8k_parse(text):
    """Strict: the last ANSWER line must contain exactly ONE number (currency signs, %, thousands commas and unit words are
    ignored). '2 + 3', '5 or 6', '1,5', '3 1/2' or no number at all are invalid (None = red flag)."""
    v = _answer_line(text)
    if v is None or len(v) > 100:
        return None
    v = v.replace("−", "-")
    for ch in "$€£%*`":
        v = v.replace(ch, "")
    toks = _NUM_TOKEN.findall(v)
    return _num_canon(toks[0]) if len(toks) == 1 else None


_TRIVIA_MARK = "Answer directly from your own knowledge. "
_GSM_MARK = "Give the final answer directly, without showing your work. "
TRIVIA_SYSTEM = "You are a knowledgeable assistant answering trivia questions."
TRIVIA_USER = ("Question: {q}\n\n" + _TRIVIA_MARK + _FORMAT_LEAD +
               "\nANSWER: <short answer>\nGive just the name, term, date or number, not a full sentence.")
GSM_SYSTEM = "You are a careful assistant solving grade-school math word problems."
GSM_USER = ("Problem: {q}\n\n" + _GSM_MARK + _FORMAT_LEAD +
            "\nANSWER: <number>\nWrite just the number (no units, no thousands separators).")
_KNOW_MARK = {"trivia": _TRIVIA_MARK, "gsm8k": _GSM_MARK}
_KNOW_COT = {"trivia": "Think step by step: recall what you know about the question and reason it through, then give the final answer. ",
             "gsm8k": "Think step by step: work through the problem carefully and show your reasoning, then give the final answer. "}


def _load_trivia_items():
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation").select_columns(["question_id", "question", "answer"])
    return [{"qid": r["question_id"], "question": r["question"], "value": r["answer"]["value"],
             "aliases": list(r["answer"]["aliases"]),
             "norm_aliases": list(r["answer"]["normalized_aliases"]) + [r["answer"]["normalized_value"]]} for r in ds]


def _load_gsm8k_items():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"idx": i, "question": r["question"], "answer": r["answer"]} for i, r in enumerate(ds)]


_DATASET_LOADERS = {"trivia": _load_trivia_items, "gsm8k": _load_gsm8k_items}   # tests replace these with in-memory items


def _pick(items, n_steps, seed, task):
    if n_steps > len(items):
        raise ValueError(f"{task}: only {len(items)} usable items, asked for {n_steps}")
    return [items[i] for i in random.Random(seed).sample(range(len(items)), n_steps)]


def build_trivia(n_steps, seed):
    usable, seen = [], set()
    for it in _DATASET_LOADERS["trivia"]():
        if it["qid"] in seen:        # rc.nocontext has one row per evidence document: 17,944 rows but only 9,960 questions
            continue
        seen.add(it["qid"])
        truth = normalize_answer(it["value"])
        if truth and len(it["question"]) <= 600:
            usable.append((it, truth, trivia_alias_set(it["value"], it["aliases"], it.get("norm_aliases", ()))))
    out = []
    for it, truth, norm in _pick(usable, n_steps, seed, "trivia"):
        sid = f"trivia_{it['qid']}"
        out.append({"id": sid, "group": sid, "group_n": sid, "system": TRIVIA_SYSTEM,
                    "user": TRIVIA_USER.format(q=it["question"].strip()), "truth": truth,
                    "meta": {"qid": it["qid"], "value": it["value"], "aliases_norm": norm, "alias_rule": ALIAS_RULE}})
    return out


def build_gsm8k(n_steps, seed):
    usable = []
    for it in _DATASET_LOADERS["gsm8k"]():
        truth = _num_canon(it["answer"].split("####")[-1].strip().replace("$", "")) if "####" in it["answer"] else None
        if truth is not None:
            usable.append((it, truth))
    out = []
    for it, truth in _pick(usable, n_steps, seed, "gsm8k"):
        sid = f"gsm8k_test{it['idx']}"
        out.append({"id": sid, "group": sid, "group_n": sid, "system": GSM_SYSTEM,
                    "user": GSM_USER.format(q=it["question"].strip()), "truth": truth, "meta": {"idx": it["idx"]}})
    return out


# ---------------------------------------------------------------------------
# Tasks 8 and 9 (TACL pilot): "cruxeval" (CRUXEval-O: given a function and an input, predict the output; graded by EXECUTING
# `f(input) == predicted` in a sandbox) and "popqa" (PopQA: long-tail factual questions graded by alias match, popularity kept).
# ---------------------------------------------------------------------------
CRUX_SYSTEM = "You are a precise Python interpreter. Follow the instruction exactly."
CRUX_USER = ("Here is a Python function and an input.\n\n```python\n{code}\n```\n\nThe function is called as:\nf({inp})\n\n"
             "What does it return? Use exact Python semantics. " + _BRIEF + PY_ANSWER_FORMAT)

# Sandbox for executing the benchmark's own function (a trusted dataset) and comparing it with the model's predicted literal.
# The model's text is NEVER executed: it is only ast.literal_eval'ed. Defence in depth anyway: separate process (python -I), wall-clock
# timeout, rlimits on Linux, no open()/input()/exec()/eval() for the sandboxed code, imports limited to a whitelist (no os/socket/subprocess).
_CRUX_RUNNER = r"""
import sys, json, builtins, ast
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (6, 6)); resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass
req = json.loads(sys.stdin.read())
ALLOWED = {"math", "re", "string", "collections", "itertools", "functools", "heapq", "bisect", "operator", "copy", "textwrap", "decimal", "fractions",
           "statistics", "typing", "datetime", "random"}
real_import = builtins.__import__
def safe_import(name, *a, **k):
    if name.split(".")[0] not in ALLOWED:
        raise ImportError("import of %r is blocked in the sandbox" % name)
    return real_import(name, *a, **k)
BLOCK = {"open", "input", "breakpoint", "help", "exit", "quit", "compile", "eval", "exec", "memoryview", "__loader__", "__spec__"}
safe = {k: getattr(builtins, k) for k in dir(builtins) if k not in BLOCK}
safe["__import__"] = safe_import
g = {"__builtins__": safe, "__name__": "sandbox"}
try:
    exec(req["code"], g)
    val = eval("f(" + req["inp"] + ")", g)
    if req.get("pred") is None:
        print(json.dumps({"repr": repr(val)}))
    else:
        print(json.dumps({"ok": bool(val == ast.literal_eval(req["pred"]))}))
except BaseException as e:
    print(json.dumps({"error": type(e).__name__ + ": " + str(e)[:200]}))
"""


def crux_exec(code, inp, pred=None, timeout=5.0):
    """Run `f(inp)` in the sandbox. pred=None -> {'repr': repr(result)}; pred=<python literal source> -> {'ok': f(inp) == literal}. Errors -> {'error': ...}."""
    import subprocess, sys
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _CRUX_RUNNER], input=json.dumps({"code": code, "inp": inp, "pred": pred}),
                           capture_output=True, text=True, timeout=timeout)
        return json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"error": "no output: " + p.stderr[-200:]}
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


_CRUX_CACHE = {}


def cruxeval_parse(text, step):
    """Canonical literal of the predicted output; if it differs textually from the truth, it is graded by EXECUTING
    `f(input) == predicted` in the sandbox (so 1 == 1.0 == True count as equal, exactly as the assertion would). Correct -> the item's truth key."""
    key = literal_parse(text)
    if key is None or key == step["truth"]:
        return key
    ck = (step["id"], key)
    if ck not in _CRUX_CACHE:
        _CRUX_CACHE[ck] = crux_exec(step["meta"]["code"], step["meta"]["input"], pred=key).get("ok", False)
    return step["truth"] if _CRUX_CACHE[ck] else key


def _load_cruxeval_items():
    from datasets import load_dataset
    return [dict(r) for r in load_dataset("cruxeval-org/cruxeval", split="test")]


def build_cruxeval(n_steps, seed):
    """Seeded subset of CRUXEval-O; every item is VERIFIED by executing f(input) in the sandbox against the benchmark's recorded output."""
    items = _DATASET_LOADERS["cruxeval"]()
    out = []
    for i in random.Random(seed).sample(range(len(items)), len(items)):
        it = items[i]
        try:
            truth = py_canon(ast.literal_eval(it["output"]))
        except (ValueError, SyntaxError):
            continue
        if not crux_exec(it["code"], it["input"], pred=truth).get("ok", False):
            continue                                                  # recorded output does not reproduce: drop the item
        sid = f"cruxeval_{it['id']}"
        out.append({"id": sid, "group": sid, "group_n": sid, "system": CRUX_SYSTEM, "user": CRUX_USER.format(code=it["code"].strip(), inp=it["input"]),
                    "truth": truth, "meta": {"code": it["code"], "input": it["input"], "crux_id": it["id"]}})
        if len(out) == n_steps:
            return out
    raise ValueError(f"cruxeval: only {len(out)} verified items, asked for {n_steps}")


def _parse_possible_answers(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            v = [v]
    return [str(a) for a in v if str(a).strip()]


def _load_popqa_items():
    from datasets import load_dataset
    return [{"id": r["id"], "question": r["question"], "possible_answers": _parse_possible_answers(r["possible_answers"]), "s_pop": r["s_pop"],
             "prop": r["prop"], "subj": r["subj"], "obj": r["obj"]} for r in load_dataset("akariasai/PopQA", split="test")]


POPQA_BINS = 5


def build_popqa(n_steps, seed):
    """Seeded subset stratified by SUBJECT popularity (s_pop): the items are split into POPQA_BINS equal-size bins of log10(s_pop) over the whole
    dataset and every bin contributes n_steps / POPQA_BINS items. meta keeps s_pop, the bin, the property and the aliases."""
    items = [it for it in _DATASET_LOADERS["popqa"]() if it["possible_answers"] and normalize_answer(it["possible_answers"][0])]
    lp = np.log10(np.array([max(1, it["s_pop"]) for it in items], dtype=float))
    edges = np.quantile(lp, np.linspace(0, 1, POPQA_BINS + 1))
    bins = np.minimum(np.searchsorted(edges, lp, side="right") - 1, POPQA_BINS - 1)
    rng = random.Random(seed)
    per = [n_steps // POPQA_BINS + (1 if b < n_steps % POPQA_BINS else 0) for b in range(POPQA_BINS)]
    out = []
    for b in range(POPQA_BINS):
        pool = [i for i in range(len(items)) if bins[i] == b]
        if len(pool) < per[b]:
            raise ValueError(f"popqa: bin {b} has only {len(pool)} items, asked for {per[b]}")
        for i in rng.sample(pool, per[b]):
            it = items[i]
            sid = f"popqa_{it['id']}"
            out.append({"id": sid, "group": sid, "group_n": sid, "system": TRIVIA_SYSTEM, "user": TRIVIA_USER.format(q=it["question"].strip()),
                        "truth": normalize_answer(it["possible_answers"][0]),
                        "meta": {"qid": it["id"], "value": it["possible_answers"][0], "aliases_norm": trivia_alias_set(it["possible_answers"][0], it["possible_answers"]),
                                 "alias_rule": ALIAS_RULE, "s_pop": it["s_pop"], "pop_bin": int(b), "prop": it["prop"]}})
    rng.shuffle(out)
    return out


_DATASET_LOADERS.update({"cruxeval": _load_cruxeval_items, "popqa": _load_popqa_items})
_KNOW_MARK["popqa"] = _TRIVIA_MARK
_KNOW_COT["popqa"] = _KNOW_COT["trivia"]


# ---------------------------------------------------------------------------
# Tasks "mixed" and "mixedhop" (DECISION_RULES_AMENDMENT_5.md): 2WikiMultihopQA dev, compositional + inference questions (recall two facts AND combine them).
#   mixed    : the full two-hop question, graded like trivia / PopQA (v2 alias set, optional Llama judge); a date gold is graded by `date_accepts`.
#   mixedhop : the two SINGLE-hop questions of the same items, built from the item's two fact triples with fixed templates (no LLM): hop 1 asks the first
#              fact, hop 2 asks the second fact about the GOLD bridge entity, so each fact is tested alone. Used only to tag an item as "both facts known" or not.
# The items come from a frozen pool file (mixed_pool.json, built by runs_combined/mechanism/mixed_build_pool.py from the official release; its sha256 is recorded
# in sample_config.json): the draw of n items is `_pick` (seed), as for trivia. Nothing here changes any other task.
# ---------------------------------------------------------------------------
MIXED_HOP1_TEMPLATES = {          # relation of the FIRST fact -> question about its subject {s}   (16 relations of the dev compositional + inference items)
    "father": "Who is the father of {s}?", "director": "Who directed the film {s}?", "spouse": "Who is the spouse of {s}?",
    "mother": "Who is the mother of {s}?", "performer": "Who is the performer of {s}?", "composer": "Who is the composer of {s}?",
    "founded by": "Who founded {s}?", "child": "Who is a child of {s}?", "publisher": "Which company published {s}?",
    "sibling": "Who is a sibling of {s}?", "creator": "Who created {s}?", "has part": "Name one member of {s}.",
    "editor": "Who is the editor of {s}?", "presenter": "Who is the presenter of {s}?", "manufacturer": "Which company manufactured {s}?",
    "doctoral advisor": "Who was the doctoral advisor of {s}?"}
MIXED_HOP2_TEMPLATES = {          # relation of the SECOND fact -> question about the bridge entity {s}   (20 relations)
    "place of birth": "Where was {s} born?", "place of death": "Where did {s} die?", "father": "Who is the father of {s}?",
    "country of citizenship": "What is the country of citizenship of {s}?", "mother": "Who is the mother of {s}?", "date of death": "When did {s} die?",
    "spouse": "Who is the spouse of {s}?", "date of birth": "When was {s} born?", "educated at": "Where did {s} study?",
    "place of burial": "Where was {s} buried?", "employer": "Where does {s} work?", "award received": "Name an award received by {s}.",
    "cause of death": "What was the cause of death of {s}?", "sibling": "Who is a sibling of {s}?", "child": "Who is a child of {s}?",
    "inception": "When was {s} founded?", "country": "Which country is {s} from?", "founded by": "Who founded {s}?",
    "student of": "Who was the teacher of {s}?", "place of detention": "Where was {s} detained?"}
MIXED_DATE_RELATIONS = frozenset({"date of birth", "date of death", "inception"})      # the gold of these hop-2 relations is a date
MIXED_MULTIVALUED = frozenset({"child", "sibling", "has part", "educated at", "award received", "employer", "spouse"})   # several true answers exist: the gold is one of them


def clean_subject(subject):
    """Entity name for a question: whitespace folded, an UNBALANCED double quote removed (the release has names like '"Fine by Me'), ' ' ' -> "'"."""
    t = " ".join(str(subject).replace(" ' ", "'").split())
    return t.replace('"', "").strip() if t.count('"') % 2 else t


def mixed_disambiguator(question, subject):
    """The '(...)' that the item's QUESTION puts right after the entity name (e.g. 'Taras Bulba (1924 Film)' -> '1924 Film'); None if there is none. The fact triples carry
    only the bare title, so this is the only place the disambiguator survives."""
    s = " ".join(str(subject).split())
    q = " ".join(str(question).split())
    i = q.casefold().find(s.casefold()) if s else -1
    if i < 0:
        return None
    m = re.match(r"\s*\(([^()]*)\)", q[i + len(s):])
    return m.group(1).strip() or None if m else None


_DIS_WORK = frozenset({"magazine", "band", "serial", "journal", "tv series", "talk show", "english band", "newspaper", "novel", "album"})          # "the <noun> X"
_DIS_ROLE = frozenset({"poet", "bishop", "singer", "writer", "mp", "architect", "astrologer", "philosopher", "lawyer", "ironmaster", "computer scientist", "cricketer"})   # "the <noun> X"
_DIS_TITLE = frozenset({"princess", "empress", "saint", "emperor", "noble"})                                                                       # "X (<noun>)"
_DIS_CASE = {"mp": "MP", "tv": "TV", "english": "English"}


def _dis_words(x):
    return " ".join(_DIS_CASE.get(w, w) for w in x.lower().split())


def _dis_leaks(dis, avoid):
    """True iff the disambiguator text contains the hop's gold (or an alias) as whole words, i.e. it would give the answer away ('John Lennon Song' for the performer of 'God')."""
    d = f" {normalize_answer(dis)} "
    return any(len(a) >= 3 and f" {a} " in d for a in (normalize_answer(x) for x in avoid))


def _disambiguated_np(s, dis, avoid):
    """(noun phrase for the entity with its disambiguator in natural words, status). status: 'applied' (disambiguator kept), 'generic_only' (qualifier dropped because it would
    leak the answer, generic noun kept), 'dropped_leak' (nothing kept, the bare title as before)."""
    d = " ".join(dis.split())
    low = d.lower()
    leak = _dis_leaks(d, avoid)
    m = re.match(r"^(?:(\d{3,4})\s+)?(?:(.+?)\s+)?film$", low)
    if m:                                                                      # "(1924 Film)", "(Film)", "(1998 American Film)": the 1924 film X
        mid = re.sub(r"(?<=-)\w", lambda t: t.group(0).lower(), d[len(m.group(1) or "") :].strip()[: -len("film")].strip()) if m.group(2) else ""
        if leak:
            return f"the film {s}", "generic_only"
        return "the " + " ".join(x for x in (m.group(1), mid, "film") if x) + f" {s}", "applied"
    m = re.match(r"^(?:(.+?)\s+)?song$", low)
    if m:                                                                      # "(Song)", "(1927 Song)", "(Tina Turner Song)"
        q = d[: -len("song")].strip()
        if not q:
            return f"the song {s}", "applied"
        if re.fullmatch(r"\d{3,4}", q):
            return f"the {q} song {s}", "applied"
        return (f"the song {s}", "generic_only") if leak else (f"the song {s} by {q}", "applied")
    if leak:
        return s, "dropped_leak"
    m = re.fullmatch(r"(\d{3,4})\s*[–-]\s*(\d{3,4})", low)
    if m:
        return f"{s} (born {m.group(1)}, died {m.group(2)})", "applied"
    m = re.fullmatch(r"(born|died)\s+(\d{1,4})", low)
    if m:
        return f"{s} ({m.group(1)} {m.group(2)})", "applied"
    m = re.fullmatch(r"(?:(\d{3,4})\s+)?(.+)", low)
    noun = m.group(2)
    if noun in _DIS_WORK or noun in _DIS_ROLE:
        return "the " + " ".join(x for x in (m.group(1), _dis_words(noun)) if x) + f" {s}", "applied"
    if noun in _DIS_TITLE and not m.group(1):
        return f"{s} ({noun})", "applied"
    d = re.sub(r"^(Son|Daughter|Wife|Husband|Sister|Brother)\s+Of\b", lambda t: t.group(0).lower(), d)
    return f"{s} ({d})", "applied"


def sub_question_ex(hop, relation, subject, disambiguator=None, avoid=()):
    """(question, status). Without a disambiguator the text is exactly the template (status 'none'); with one, the entity is written as 'the 1924 film X' / 'the magazine X' /
    'the song X by Y' / 'X (born 1259, died 1321)' etc. (see `_disambiguated_np`); a disambiguator that contains the hop's gold or an alias (`avoid`) is never shown."""
    table = {1: MIXED_HOP1_TEMPLATES, 2: MIXED_HOP2_TEMPLATES}[hop]
    if relation not in table:
        raise ValueError(f"no hop-{hop} template for relation {relation!r}")
    s = clean_subject(subject)
    if not disambiguator:
        return table[relation].format(s=s), "none"
    np_, status = _disambiguated_np(s, disambiguator, avoid)
    if np_ == s:
        return table[relation].format(s=s), status
    if relation == "performer" and np_.startswith("the song "):
        return f"Who sang {np_}?", status
    t = table[relation]
    t = t.replace("the film {s}", "{np}") if "the film {s}" in t else t.replace("{s}", "{np}")
    return t.format(np=np_), status


def sub_question(hop, relation, subject, disambiguator=None, avoid=()):
    """The single-hop question text for hop 1 or 2. An unknown relation is an error (ValueError), never a guess."""
    return sub_question_ex(hop, relation, subject, disambiguator, avoid)[0]


_MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
           "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_D_ISO = re.compile(r"(?<!\d)(\d{3,4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_D_DMY = re.compile(rf"(?<!\d)(\d{{1,2}})\s+(?:of\s+)?({_MON})\s+(\d{{3,4}})(?!\d)")
_D_MDY = re.compile(rf"\b({_MON})\s+(\d{{1,2}})\s+(\d{{3,4}})(?!\d)")
_D_MY = re.compile(rf"\b({_MON})\s+(?:of\s+)?(\d{{3,4}})(?!\d)")
_D_Y = re.compile(r"(?<!\d)(\d{3,4})(?!\d)")


def parse_date_parts(text):
    """(year, month, day) of the ONE date written in `text` (month / day None when absent), or None if there is none or it is ambiguous (two different years,
    a range). Handles '3 August 979', 'August 3, 979', '3rd of August 979', 'Aug. 3 979', '979-08-03', 'August 979', '1080'; a 'BC' / 'BCE' marker negates the year."""
    t = " ".join(re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", str(text).lower()).replace(",", " ").replace(".", " ").split())
    bc = bool(re.search(r"\b(bc|bce|b c)\b", t))
    for rx, order in ((_D_ISO, "ymd"), (_D_DMY, "dmy"), (_D_MDY, "mdy"), (_D_MY, "my")):
        m = rx.search(t)
        if m:
            g = m.groups()
            mo = lambda s: int(s) if s.isdigit() else _MONTHS[s]
            if order == "ymd":
                y, mon, day = g[0], mo(g[1]), g[2]
            elif order == "dmy":
                y, mon, day = g[2], mo(g[1]), g[0]
            elif order == "mdy":
                y, mon, day = g[2], mo(g[0]), g[1]
            else:
                y, mon, day = g[1], mo(g[0]), None
            rest = t[:m.start()] + " " + t[m.end():]
            if _D_Y.search(rest):
                return None
            day = None if day is None else int(day)
            if not 1 <= mon <= 12 or (day is not None and not 1 <= day <= 31):
                return None
            return (-int(y) if bc else int(y), mon, day)
    ys = _D_Y.findall(t)
    return (-int(ys[0]) if bc else int(ys[0]), None, None) if len(set(ys)) == 1 else None


def date_accepts(answer, gold):
    """True iff the date in `answer` has the gold's year and every part the gold states (month, day); a year-only gold accepts any date of that year; an answer that
    is LESS precise than the gold (year only for a full-date gold) is rejected."""
    p = parse_date_parts(answer)
    g = tuple(gold)
    return p is not None and p[0] == g[0] and (g[1] is None or p[1] == g[1]) and (g[2] is None or p[2] == g[2])


_MIXED_POOL_SHA = []


def _mixed_pool_path():
    for p in (os.environ.get("MIXED_POOL", ""), "mixed_pool.json", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mixed_pool.json")):
        if p and os.path.exists(p):
            return p
    raise ValueError("mixed_pool.json not found (set MIXED_POOL or put it beside exp1.py)")


def _load_mixed_items():
    import hashlib as _hl
    p = _mixed_pool_path()
    raw = open(p, "rb").read()
    _MIXED_POOL_SHA[:] = [_hl.sha256(raw).hexdigest()]
    return json.loads(raw.decode("utf-8"))["items"]


_DATASET_LOADERS["mixed"] = _load_mixed_items
_DATASET_LOADERS["mixedhop"] = _load_mixed_items
for _t in ("mixed", "mixedhop"):
    _KNOW_MARK[_t] = _TRIVIA_MARK
    _KNOW_COT[_t] = _KNOW_COT["trivia"]        # the cot sentence trivia and PopQA use, unchanged
KNOWLEDGE_TASKS = ("trivia", "popqa", "mixed", "mixedhop")      # tasks graded by alias match (+ judge); the order of the first two is the historical one


def _mixed_meta(it, kind, value, aliases, qid, **extra):
    gold = parse_date_parts(value) if kind == "date" else None
    if kind == "date" and gold is None:
        raise ValueError(f"date gold {value!r} of item {qid} does not parse")
    return {"qid": qid, "value": value, "aliases_norm": trivia_alias_set(value, aliases), "alias_rule": ALIAS_RULE, "answer_kind": kind,
            "date_gold": list(gold) if gold else None, "type": it["type"], "hop1_relation": it["h1"]["rel"], "hop2_relation": it["h2"]["rel"], **extra}


def _mixed_usable():
    out = []
    for it in _DATASET_LOADERS["mixed"]():
        if normalize_answer(it["answer"]) and len(it["question"]) <= 600:
            out.append(it)
    return out


def build_mixed(n_steps, seed):
    out = []
    for it in _pick(_mixed_usable(), n_steps, seed, "mixed"):
        sid = f"mixed_{it['id']}"
        out.append({"id": sid, "group": sid, "group_n": sid, "system": TRIVIA_SYSTEM, "user": TRIVIA_USER.format(q=it["question"].strip()),
                    "truth": normalize_answer(it["answer"]), "meta": _mixed_meta(it, it["answer_kind"], it["answer"], it["aliases"], it["id"])})
    return out


def build_mixedhop(n_steps, seed):
    """n_steps single-hop questions = the two hops of the first n_steps // 2 items of the seed-`seed` draw of the `mixed` list (hop 1 then hop 2 of each item)."""
    by_id = {it["id"]: it for it in _mixed_usable()}
    out = []
    for st in build_mixed(n_steps // 2, seed):
        it = by_id[st["meta"]["qid"]]
        h1, h2 = it["h1"], it["h2"]
        subj1 = clean_subject(h1["subj"])
        ok = subj1.casefold() in " ".join(it["question"].split()).casefold()      # the first fact's subject really is the entity the question names
        for hop, rel, subj, val, als, kind in ((1, h1["rel"], subj1, h1["obj"], h1["obj_aliases"], "entity"),
                                               (2, h2["rel"], h1["obj"], it["answer"], it["aliases"], "date" if h2["rel"] in MIXED_DATE_RELATIONS else "entity")):
            sid = f"mixedhop_{it['id']}_h{hop}"
            # hop 1 keeps the disambiguator the item's question gives the entity ("the 1924 film X", "the magazine X"); hop 2 asks about the gold bridge entity, whose title carries none
            dis = mixed_disambiguator(it["question"], subj) if hop == 1 and ok else None
            q, dstatus = sub_question_ex(hop, rel, subj, dis, [val, *als])
            out.append({"id": sid, "group": st["id"], "group_n": st["id"], "system": TRIVIA_SYSTEM, "user": TRIVIA_USER.format(q=q), "truth": normalize_answer(val),
                        "meta": _mixed_meta(it, kind, val, als, f"{it['id']}_h{hop}", parent=st["id"], hop=hop, relation=rel, template_ok=bool(ok or hop == 2),
                                            multivalued=rel in MIXED_MULTIVALUED, disambiguator=dis or "", disambiguator_status=dstatus)})
    return out


def mixed_parse(text, step):
    """trivia_parse, except that a DATE gold is accepted by `date_accepts` (year, and month / day when the gold has them), whatever the written format."""
    meta = step["meta"]
    if meta.get("answer_kind") == "date":
        v = _answer_line(text)
        if v is None or len(v) > 200:
            return None
        if date_accepts(v, meta["date_gold"]):
            return step["truth"]
    return trivia_parse(text, step)
# ---------------------------------------------------------------------------
# Task "lcbexec" (DECISION_RULES_AMENDMENT_6.md, DRAFT): LiveCodeBench code execution, `livecodebench/execution-v2` pinned at commit LCB_COMMIT: a LeetCode-contest function and a call
# of it; predict the returned value. Same answer format ("ANSWER: <python literal>"), terse / cot instructions (`_BRIEF` edits) and grading logic as CRUXEval: `literal_parse`, and a
# prediction whose text differs from the gold is graded by EXECUTING `call == predicted literal` in a sandbox (the model's text is never executed, only ast.literal_eval'ed).
# Differences from CRUXEval: the call is the item's own expression (function name and keyword arguments, not `f(<input>)`), the sandbox variant below (implicit imports, its own
# allow-list), and the bootstrap group is the PROBLEM (question_id), because the items of one problem are not independent. The items come from a frozen pool file (lcb_pool.json,
# built by runs_combined/mechanism/lcb_build_pool.py from the pinned parquet; its sha256 is recorded in sample_config.json). Nothing here changes any other task.
# ---------------------------------------------------------------------------
LCB_DATASET = "livecodebench/execution-v2"
LCB_COMMIT = "ff6ea0e2a638001006ddcc41259eff23a4283fb2"
LCB_PARQUET = "data/test-00000-of-00001.parquet"
LCB_PARQUET_SHA256 = "c54e4377642f689758c2ee8664457af1b95ba95813a18208003c7a5a1efa410f"
MAX_TOKENS["lcbexec"] = 384
# The lcbexec sandbox allow-list (this task only; the CRUXEval list is untouched). EXACTLY these modules, because the 479 pinned items import or use no others (static analysis of
# the pool by lcb_build_pool.py, recorded in the pool header): typing, math, collections, heapq, itertools, functools, operator are imported explicitly by 9 / 7 / 5 / 1 / 1 / 1 / 1
# items; numpy by 1 item (sample_441); bisect is used as `bisect.<f>` WITHOUT an import by 2 items (the benchmark's harness imports it implicitly).
LCB_ALLOWED = ("bisect", "collections", "functools", "heapq", "itertools", "math", "numpy", "operator", "typing")
# The names the benchmark's harness provides implicitly, restricted to those the 479 items use without importing them: List (318 items), Counter / defaultdict / deque, inf / gcd /
# prod / comb, cache / lru_cache / reduce, accumulate / pairwise / islice, heapify / heappop / heappush, and the modules collections / math / bisect (`collections.Counter(...)`).
# No `import *` of math / functools / itertools (it would shadow the builtin `pow`).
LCB_PREAMBLE = ("from typing import *\nfrom collections import Counter, defaultdict, deque\nfrom math import inf, gcd, prod, comb\nfrom functools import cache, lru_cache, reduce\n"
                "from itertools import accumulate, pairwise, islice\nfrom heapq import heapify, heappop, heappush\nimport collections, math, bisect\n")
LCB_SYSTEM = CRUX_SYSTEM
LCB_USER = ("Here is a Python function and a call of it.\n\n```python\n{code}\n```\n\nThe function is called as:\n{call}\n\nWhat does it return? Use exact Python semantics. "
            + _BRIEF + PY_ANSWER_FORMAT)
_LCB_RUNNER = r"""
import sys, json, builtins, ast
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (6, 6)); resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass
req = json.loads(sys.stdin.read())
for p in req.get("extra_paths", []):          # the site directory of the parent's numpy (python -I hides user site-packages)
    sys.path.append(p)
ALLOWED = set(req["allowed"])
real_import = builtins.__import__
def safe_import(name, *a, **k):
    if name.split(".")[0] not in ALLOWED:
        raise ImportError("import of %r is blocked in the sandbox" % name)
    return real_import(name, *a, **k)
BLOCK = {"open", "input", "breakpoint", "help", "exit", "quit", "compile", "eval", "exec", "memoryview", "__loader__", "__spec__"}
safe = {k: getattr(builtins, k) for k in dir(builtins) if k not in BLOCK}
safe["__import__"] = safe_import
g = {"__builtins__": safe, "__name__": "sandbox"}
try:
    exec(req["pre"] + "\n" + req["code"], g)
    val = eval(req["call"], g)
    if req.get("pred") is None:
        print(json.dumps({"repr": repr(val)}))
    else:
        print(json.dumps({"ok": bool(val == ast.literal_eval(req["pred"]))}))
except BaseException as e:
    print(json.dumps({"error": type(e).__name__ + ": " + str(e)[:200]}))
"""


def _lcb_extra_paths():
    """Directories holding the allowed third-party modules (numpy) for the sandbox process, which runs with `python -I`."""
    import importlib.util
    out = []
    for m in ("numpy",):
        try:
            spec = importlib.util.find_spec(m)
        except Exception:
            spec = None
        if spec and spec.origin:
            out.append(os.path.dirname(os.path.dirname(spec.origin)))
    return out


def lcb_exec(code, call, pred=None, timeout=10.0):
    """Run `call` against `code` in the lcbexec sandbox. pred=None -> {'repr': repr(result)}; pred=<python literal source> -> {'ok': call == literal}. Errors -> {'error': ...}."""
    import subprocess, sys
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _LCB_RUNNER], input=json.dumps({"code": code, "call": call, "pred": pred, "pre": LCB_PREAMBLE, "allowed": sorted(LCB_ALLOWED),
                                                                                       "extra_paths": _lcb_extra_paths()}), capture_output=True, text=True, timeout=timeout)
        return json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"error": "no output: " + p.stderr[-200:]}
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


_LCB_CACHE = {}
_LCB_POOL_SHA = []


def lcbexec_parse(text, step):
    """Canonical literal of the predicted output; if it differs textually from the truth it is graded by EXECUTING `call == predicted` in the lcbexec sandbox (so 1 == 1.0 == True
    count as equal, exactly as for CRUXEval). Correct -> the item's truth key."""
    key = literal_parse(text)
    if key is None or key == step["truth"]:
        return key
    ck = (step["id"], key)
    if ck not in _LCB_CACHE:
        _LCB_CACHE[ck] = lcb_exec(step["meta"]["code"], step["meta"]["call"], pred=key).get("ok", False)
    return step["truth"] if _LCB_CACHE[ck] else key


def _lcb_pool_path():
    for p in (os.environ.get("LCB_POOL", ""), "lcb_pool.json", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lcb_pool.json")):
        if p and os.path.exists(p):
            return p
    raise ValueError("lcb_pool.json not found (set LCB_POOL or put it beside exp1.py)")


def _load_lcb_items():
    import hashlib as _hl
    raw = open(_lcb_pool_path(), "rb").read()
    _LCB_POOL_SHA[:] = [_hl.sha256(raw).hexdigest()]
    pool = json.loads(raw.decode("utf-8"))
    hd = pool["header"]
    if hd["dataset"] != LCB_DATASET or hd["commit"] != LCB_COMMIT or hd["parquet_sha256"] != LCB_PARQUET_SHA256:
        raise ValueError(f"lcb_pool.json was not built from {LCB_DATASET}@{LCB_COMMIT[:8]} (parquet sha256 {LCB_PARQUET_SHA256[:12]})")
    return pool["items"]


_DATASET_LOADERS["lcbexec"] = _load_lcb_items


def build_lcbexec(n_steps, seed):
    """n_steps items of the seed-`seed` order of the 479 pinned items (n_steps = 479 -> all of them, none dropped)."""
    out = []
    for it in _pick(_DATASET_LOADERS["lcbexec"](), n_steps, seed, "lcbexec"):
        sid, grp = f"lcbexec_{it['id']}", f"lcbexec_q{it['question_id']}"
        out.append({"id": sid, "group": grp, "group_n": grp, "system": LCB_SYSTEM, "user": LCB_USER.format(code=it["code"].strip(), call=it["input"]),
                    "truth": py_canon(ast.literal_eval(it["output"])),
                    "meta": {"code": it["code"], "call": it["input"], "function_name": it["function_name"], "question_id": it["question_id"], "difficulty": it["difficulty"],
                             "contest_id": it["contest_id"], "contest_date": it["contest_date"], "numsteps": it["numsteps"],
                             "answer_type": type(ast.literal_eval(it["output"])).__name__}})
    return out


def lcb_gold_check(workers=8, seed=20261203):
    """Gate G2 of amendment 6: every one of the 479 gold outputs must be ACCEPTED by the grader (the sandbox comparison `call == gold literal` AND the parse of "ANSWER: <gold>"),
    and a CONTROL must be REJECTED: each item's call paired with a wrong output (the gold output of another item, chosen by a seeded shuffle with a different value under `==`).
    Runs the sandbox 2 x 479 times (the dataset's own code; a model's text is never executed). Returns a dict; G2 passes iff gold_rejected == [] and control_accepted == []."""
    from concurrent.futures import ThreadPoolExecutor
    steps = build_lcbexec(len(_DATASET_LOADERS["lcbexec"]()), 0)
    steps.sort(key=lambda s: s["id"])
    raw = {it["id"]: it["output"] for it in _DATASET_LOADERS["lcbexec"]()}
    val = {s["id"]: ast.literal_eval(raw[s["id"][len("lcbexec_"):]]) for s in steps}
    order = list(range(len(steps)))
    random.Random(seed).shuffle(order)
    wrong = {}
    for k, s in enumerate(steps):
        for j in order[k:] + order[:k]:
            o = steps[j]
            if o["id"] != s["id"] and val[o["id"]] != val[s["id"]]:
                wrong[s["id"]] = raw[o["id"][len("lcbexec_"):]]
                break
        else:
            raise ValueError("no wrong control output for " + s["id"])

    def gold(s):
        g = lcb_exec(s["meta"]["code"], s["meta"]["call"], pred=s["truth"])
        return s["id"], bool(g.get("ok")) and lcbexec_parse("ANSWER: " + raw[s["id"][len("lcbexec_"):]], s) == s["truth"], g.get("error", "")

    def control(s):
        w = py_canon(ast.literal_eval(wrong[s["id"]]))
        g = lcb_exec(s["meta"]["code"], s["meta"]["call"], pred=w)
        return s["id"], bool(g.get("ok")) or lcbexec_parse("ANSWER: " + wrong[s["id"]], s) == s["truth"], g.get("error", "")

    with ThreadPoolExecutor(workers) as ex:
        G, C = list(ex.map(gold, steps)), list(ex.map(control, steps))
    return {"n_items": len(steps), "gold_accepted": sum(ok for _, ok, _ in G), "gold_rejected": [(i, e) for i, ok, e in G if not ok],
            "control_n": len(C), "control_accepted": [i for i, ok, _ in C if ok], "control_rejected": sum(not ok for _, ok, _ in C),
            "control_errors": sorted({e.split(":")[0] for _, ok, e in C if e}), "seed": seed, "allowed": list(LCB_ALLOWED), "pool_sha256": (_LCB_POOL_SHA or [None])[0],
            "passed": not [1 for _, ok, _ in G if not ok] and not [1 for _, ok, _ in C if ok]}


# Structured "thinking" prompts for the KNOWLEDGE tasks only (prompt test): they replace the same instruction sentence as cot; system prompt, question and ANSWER format are unchanged.
_KNOW_STYLE_TEXT = {
    "recall": "Before answering, write down the key facts you remember about the people, places, dates or things in the question, in 2-5 short lines. "
              "Then use those facts to reason to the answer. ",
    "stepback": "First ask yourself a more general background question about this topic and answer it. "
                "Then use that background to answer the original question. ",      # Step-Back prompting (Zheng et al., 2023)
}


def apply_prompt_style(task, step, style):
    """Return the step with a prompt variant. 'default' returns the step unchanged. Only the instruction sentences
    change; the task, the variable values and the ANSWER format are identical, so steps are paired across styles."""
    if style == "default":
        return step
    if style == "pad":      # amendment 9: the instruction sentence of the DEFAULT prompt is replaced by the PAD sentence; the default answer-format lead is kept
        _mark = _KNOW_MARK.get(task, _BRIEF)
        assert _mark in step["user"], f"prompt template changed: {_mark!r} not found"
        return {**step, "user": step["user"].replace(_mark, 'Before answering, copy the question out exactly, word for word, three times. Do not explain or work anything out.' + " "), "prompt_style": style}
    thinking = {"direct_think": True, "direct_nothink": False}.get(style)    # Qwen3: same one-line `direct` user prompt, template switch on/off
    base = "direct" if thinking is not None else style
    if base in _KNOW_STYLE_TEXT:
        if task not in ("trivia", "popqa"):
            raise ValueError(f"prompt_style {style!r} is defined for the knowledge tasks (trivia, popqa) only")
        assert _TRIVIA_MARK in step["user"], f"prompt template changed: {_TRIVIA_MARK!r} not found"
        return {**step, "user": step["user"].replace(_TRIVIA_MARK, _KNOW_STYLE_TEXT[base]), "prompt_style": style}
    if base not in _STYLE_EDITS:
        raise ValueError(f"unknown prompt_style {style!r}")
    if task == "hanoi":
        raise ValueError("prompt styles are defined for the ANSWER:-format tasks, not hanoi")
    u = step["user"]
    edits = _STYLE_EDITS[base]
    if task in _KNOW_MARK:   # trivia / gsm8k / popqa: the default prompt asks for the answer directly; same item text, other instruction sentence
        edits = {_KNOW_MARK[task]: _KNOW_COT[task] if base == "cot" else "Do NOT explain and do NOT show any work. "}
        if base == "direct":
            edits[_FORMAT_LEAD] = "Your entire response must be exactly ONE line in this format:"
    for old, new in edits.items():
        assert old in u, f"prompt template changed: {old!r} not found"
        u = u.replace(old, new)
    return {**step, "user": u, "prompt_style": style, **({} if thinking is None else {"thinking": thinking})}


SYSTEM_IN_USER = {"used": False}     # set when a chat template rejected the system role (recorded in sample_config.json as system_in_user)


def chat_prompt(tok, system, user, thinking=None):
    """Chat-formatted prompt. If the model's chat template REJECTS a system message (it raises), the system text is put at the start of the
    user message instead (system + blank line + user) and this is logged once and recorded (SYSTEM_IN_USER). Templates that accept the
    system role (Qwen, Llama) are unaffected."""
    extra = {} if thinking is None else {"enable_thinking": bool(thinking)}    # Qwen3's official switch; never sent to other models
    kw = dict(tokenize=False, add_generation_prompt=True, date_string=CHAT_DATE, **extra)   # date_string is ignored by Qwen
    try:
        return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)
    except Exception as e:
        try:
            out = tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + user}], **kw)
        except Exception:
            raise e
        if not SYSTEM_IN_USER["used"]:
            print(f"NOTE: the chat template rejected a system message ({type(e).__name__}: {str(e)[:120]}); "
                  f"the system text is put at the start of the user message for every prompt of this run (recorded as system_in_user).", flush=True)
        SYSTEM_IN_USER["used"] = True
        return out


# ---------------------------------------------------------------------------
# Step labels (pure function, no GPU)
# ---------------------------------------------------------------------------

def label_step(keys, truth, min_valid):
    """keys: parsed answers of the K samples (None = invalid / red-flagged)."""
    valid = [k for k in keys if k is not None]
    rec = {"n_samples": len(keys), "n_valid": len(valid)}
    if len(valid) < min_valid:
        rec["category"] = "low_valid"
        return rec
    counts = Counter(valid)
    top = counts.most_common()
    maj, maj_n = top[0]
    rec["tie"] = len(top) > 1 and top[1][1] == maj_n
    rec["majority"] = maj
    rec["majority_share"] = maj_n / len(valid)
    rec["majority_correct"] = maj == truth
    rec["frac_correct"] = counts.get(truth, 0) / len(valid)
    rec["n_distinct"] = len(counts)
    if len(counts) == 1:
        rec["category"] = "unan_correct" if maj == truth else "unan_wrong"
    else:
        rec["category"] = "mixed"
    return rec


# ---------------------------------------------------------------------------
# Subcommand: sample
# ---------------------------------------------------------------------------

PLACEBO_SINGLE_GPU_MAX_B = 3.5  # above this, a random-init fp16 model does not fit ONE T4 -> must be split over >=2 GPUs


def _placebo_plan(size_b, n_gpu):
    """'cpu' (tiny smoke models only), 'single' (one GPU) or 'split' (device_map across GPUs). Pure function."""
    if size_b is None or size_b <= PLACEBO_SINGLE_GPU_MAX_B:
        return "single" if n_gpu >= 1 else "cpu"
    if n_gpu >= 2:
        return "split"
    raise SystemExit(f"placebo for a {size_b}B model needs >= 2 GPUs (found {n_gpu}); fp16 weights alone are ~{2 * size_b:.0f} GB.")


def build_placebo(model, dtype, seed, n_gpu=None):
    """Same architecture, RANDOM weights. Built in CPU RAM (7B fp16 ~ 15 GB, fine on Kaggle's ~29 GB), then
    moved to one GPU, or split across all GPUs with an accelerate device map (what device_map='auto' does)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    n_gpu = torch.cuda.device_count() if n_gpu is None else n_gpu
    plan = _placebo_plan(model_size(model), n_gpu)
    torch.manual_seed(seed)
    lm = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model), torch_dtype=dtype)
    if plan == "cpu":
        return lm
    if plan == "single":
        return lm.to("cuda")
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.utils import get_balanced_memory
    caps = {i: int(torch.cuda.get_device_properties(i).total_memory * 0.85) for i in range(n_gpu)}
    nosplit = getattr(lm, "_no_split_modules", None) or []
    bal = get_balanced_memory(lm, max_memory=caps, no_split_module_classes=nosplit, dtype=dtype)
    dm = infer_auto_device_map(lm, max_memory=bal, no_split_module_classes=nosplit, dtype=dtype)
    if any(v in ("cpu", "disk") for v in dm.values()):
        raise RuntimeError(f"placebo does not fit on {n_gpu} GPU(s) (device map spills to cpu/disk): would OOM. {dm}")
    print("placebo device map:", {k: v for k, v in list(dm.items())[:3]}, "...", flush=True)
    return dispatch_model(lm, device_map=dm)


def _clear_downstream(d):
    """Remove everything derived from samples.jsonl so a re-sample can never leave stale arrays behind."""
    import glob
    for pat in ("*.npy", "*_ids.json", "analysis.json", "sample_config.json"):
        for p in glob.glob(os.path.join(d, pat)):
            os.remove(p)


# CANARY: the independence of the K samples is checked on deliberately OPEN-ENDED prompts, never on the real ones: a confident short answer is SUPPOSED
# to come out identically K times (that is exactly the unanimous-error phenomenon we study). The canary uses the same tokenizer / chat template, temperature,
# engine seed and generation path as the real run; only a broken sampler (identical copies of open-ended text) fails it.
CANARY_SYSTEM = "You are a creative assistant."
CANARY_PROMPTS = ["Write a random 30-word story about any animal.", "List 5 random words, one per line.",
                  "Invent a name for a brand-new colour and describe it in one sentence."]


def distinct_counts(outs):
    """Number of distinct texts among the samples of each prompt."""
    return [len({c.text for c in o.outputs}) for o in outs]


def code_hash():
    """SHA-256 of the exp1.py that produced a run (proof that sessions on different machines used identical code)."""
    import hashlib
    try:
        with open(os.path.abspath(__file__), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def lib_versions():
    """Versions of the libraries that determine the samples (vLLM and torch matter: a vLLM update can change sampling), saved in every sample_config.json."""
    import sys as _sys
    out = {"python": _sys.version.split()[0]}
    try:
        from importlib import metadata
    except Exception:
        return out
    for pkg in ("vllm", "torch", "transformers", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def canary_check(generate, canary_prompts, k):
    """generate(list of vLLM prompt dicts) -> outputs. Raises DeterministicError if the K samples of the open-ended canary prompts are (nearly) identical copies:
    median number of distinct texts < max(2, K/4). Returns the list of distinct counts."""
    nd = distinct_counts(generate([{"prompt_token_ids": ids} for ids in canary_prompts]))
    print(f"canary check: distinct texts among K={k} samples of {len(nd)} open-ended prompts: {nd}", flush=True)
    if float(np.median(nd)) < max(2, k // 4):
        raise DeterministicError(f"canary check failed: the K={k} samples of open-ended prompts are (nearly) identical copies ({nd}); sampling is not independent. "
                                 f"Refusing to continue (real prompts are NOT checked: unanimous answers are expected).")
    return nd


REQUEST_SEED_STRIDE = 1_000_003
CANARY_SEED_OFFSET = 500_000_000


def request_seed(base_seed, index, canary=False):
    """Per-request seed of seed_mode='request': distinct for every real prompt and disjoint from the canary's seeds."""
    return int(base_seed) * REQUEST_SEED_STRIDE + (CANARY_SEED_OFFSET if canary else 0) + int(index)


def _sample_vllm(model, prompt_ids, k, temp, max_tokens, seed, tp, canary_ids=None, seed_mode="engine"):
    """Returns (samples per prompt, sampler_info). sampler_info is saved in sample_config.json (canary counts, seed mode).
    seed_mode='engine' (default; what ALL earlier runs used): only the engine is seeded, so the canary, which runs first, advances the engine's random stream and the real
    samples are valid independent draws that are not bit-identical to a run without the canary.
    seed_mode='request': every real prompt i gets its own seed (seed * 1000003 + i), the canary uses a disjoint set, so the real samples do NOT depend on the canary
    or on batching. Not used for the data so far; its throughput on Kaggle has not been measured."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="half", tensor_parallel_size=tp, seed=seed,
              gpu_memory_utilization=0.90, max_model_len=4096)

    def params(n_prompts, max_tok, canary=False):
        kw = dict(n=k, temperature=temp, top_p=0.95, max_tokens=max_tok, logprobs=0)
        if seed_mode == "request":
            return [SamplingParams(seed=request_seed(seed, i, canary), **kw) for i in range(n_prompts)]
        return SamplingParams(**kw)
    sp = params(len(prompt_ids), max_tokens)
    # Token ids, not text: the chat template already contains BOS for Llama, and vLLM would add a second one.
    prompts = [{"prompt_token_ids": ids} for ids in prompt_ids]
    info = {"seed_mode": seed_mode, "engine_seed": seed, "canary": None}
    if k >= 2 and temp > 0 and canary_ids:
        cmax = max(48, min(max_tokens, 256))
        csp = params(len(canary_ids), cmax, canary=True)
        nd = canary_check(lambda ps: llm.generate(ps, csp), canary_ids, k)
        info["canary"] = {"prompts": CANARY_PROMPTS[:len(canary_ids)], "distinct_counts": nd, "k": k, "max_tokens": cmax,
                          "rule": f"median distinct >= max(2, K/4) = {max(2, k // 4)}", "run_before_real": True}
    outs = llm.generate(prompts, sp)
    if k >= 2:   # information only, NEVER a stop: confident short answers are expected to be identical
        info["real_first5_distinct_counts"] = distinct_counts(outs[:5])
        print(f"info: distinct texts among K={k} samples for the first {min(5, len(outs))} real prompts: {info['real_first5_distinct_counts']} (identical answers = unanimous prompts, expected)", flush=True)
    res = []
    for o in outs:
        samples = []
        for c in o.outputs:
            n_tok = len(c.token_ids)
            lp = c.cumulative_logprob  # populated because logprobs=0; None would be flagged downstream
            samples.append({
                "text": c.text, "n_tokens": n_tok, "finish": c.finish_reason,
                "mean_logprob": (lp / n_tok) if (lp is not None and n_tok) else None,
            })
        res.append(samples)
    return res, info


def _sample_hf(model, prompts, k, temp, max_tokens, seed, seq_chunk=4):
    """Slow fallback / smoke-test path. One prompt at a time, K drawn in chunks of `seq_chunk`
    so the stored per-step score tensors (vocab x tokens x sequences) stay small enough for a T4."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("WARNING: HF backend is slow; use it only for tiny smoke tests or if vLLM cannot be installed.")
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map="auto")
    lm.eval()
    gen_eos = getattr(lm.generation_config, "eos_token_id", None)
    gen_eos = [] if gen_eos is None else ([gen_eos] if isinstance(gen_eos, int) else list(gen_eos))
    eos_ids = set([tok.eos_token_id] + gen_eos)
    res = []
    for i, prompt in enumerate(prompts):
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(lm.device)
        samples = []
        for c0 in range(0, k, seq_chunk):
            nr = min(seq_chunk, k - c0)
            with torch.no_grad():
                g = lm.generate(**enc, do_sample=True, temperature=temp, top_p=0.95,
                                max_new_tokens=max_tokens, num_return_sequences=nr,
                                output_scores=True, return_dict_in_generate=True,
                                pad_token_id=tok.pad_token_id)
            scores = lm.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)
            gen = g.sequences[:, enc["input_ids"].shape[1]:]
            for r in range(nr):
                ids = gen[r].tolist()
                end = next((p for p, t in enumerate(ids) if t in eos_ids), None)
                finish = "stop" if end is not None else "length"
                n_tok = (end + 1) if end is not None else len(ids)
                lp = scores[r, :n_tok].float()
                lp = lp[torch.isfinite(lp)]
                samples.append({
                    "text": tok.decode(ids[:end] if end is not None else ids, skip_special_tokens=True),
                    "n_tokens": n_tok, "finish": finish,
                    # NB: HF scores are after temperature/top-p; vLLM's are raw. Not comparable across backends.
                    "mean_logprob": float(lp.mean()) if lp.numel() else None,
                })
            del g, scores
        res.append(samples)
        print(f"  hf sampled {i + 1}/{len(prompts)}", flush=True)
    return res


def filter_steps_by_ids(steps, args):
    """--ids_file: keep ONLY these item ids (in item-list order) of the n_steps-item list the original runs used; every id must be there (ValueError otherwise, a deterministic
    error). Records n_steps_pool (the list size), n_steps (items actually sampled) and ids_sha256 in args, i.e. in sample_config.json. No --ids_file: steps unchanged."""
    if not getattr(args, "ids_file", ""):
        return steps
    want = json.load(open(args.ids_file))
    want = want["ids"] if isinstance(want, dict) else want
    have = {s["id"] for s in steps}
    miss = [i for i in want if i not in have]
    if miss:
        raise ValueError(f"--ids_file: {len(miss)} of {len(want)} ids are not in the {len(steps)}-item list (e.g. {miss[:3]}); wrong --n_steps / --seed / task?")
    ws = set(want)
    out = [s for s in steps if s["id"] in ws]
    import hashlib as _hl
    args.n_steps_pool, args.n_steps = args.n_steps, len(out)
    args.ids_sha256 = _hl.sha256(json.dumps(sorted(ws)).encode()).hexdigest()
    print(f"--ids_file: sampling {len(out)} items selected from the {args.n_steps_pool}-item list")
    return out


def cmd_sample(args):
    check_gated_access(args.model)
    d = run_dir(args.out, args.model, args.task, getattr(args, "prompt_style", "default"))
    _clear_downstream(d)  # sample_config.json is the done-marker: absent until everything below finished
    # --pool_steps P: take the FIRST n_steps items of the P-item list, so a smaller run is nested in (paired with) the earlier larger run of P items
    try:
        steps = [apply_prompt_style(args.task, st, args.prompt_style) for st in build_steps(args.task, args.pool_steps or args.n_steps, args.seed)[:args.n_steps]]
        steps = filter_steps_by_ids(steps, args)
    except ValueError as e:      # e.g. asking for more items than the dataset has: the same input fails every time
        raise DeterministicError(str(e))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [chat_prompt(tok, s["system"], s["user"], s.get("thinking")) for s in steps]
    max_tokens = args.max_tokens or STYLE_MAX_TOKENS.get(args.prompt_style) or MAX_TOKENS[args.task]
    args.max_tokens_used = max_tokens
    t0 = time.time()
    if args.backend == "vllm":
        prompt_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        thinking = steps[0].get("thinking") if steps else None          # the canary goes through the SAME chat template switch as the real prompts
        canary_ids = [tok(chat_prompt(tok, CANARY_SYSTEM, c, thinking), add_special_tokens=False)["input_ids"] for c in CANARY_PROMPTS]
        res, sampler_info = _sample_vllm(args.model, prompt_ids, args.k, args.temperature, max_tokens, (args.sample_seed if getattr(args, "sample_seed", -1) >= 0 else args.seed), args.tp, canary_ids=canary_ids,
                                         seed_mode=getattr(args, "seed_mode", "engine"))
    else:
        res = _sample_hf(args.model, prompts, args.k, args.temperature, max_tokens, args.seed)
        sampler_info = {"seed_mode": "hf-global-torch-seed", "engine_seed": args.seed, "canary": None}
    secs = time.time() - t0
    print(f"sampling took {secs:.0f}s")
    cat, n_nolp, n_samp = Counter(), 0, 0
    tmp = os.path.join(d, "samples.jsonl.tmp")
    with open(tmp, "w") as f:
        for s, samples in zip(steps, res):
            for x in samples:
                # MAKER red flag: a truncated (over-long) answer is discarded, not repaired
                x["key"] = None if x["finish"] == "length" else parse_answer(args.task, x["text"], s)
                x["key_lenient"] = None if x["finish"] == "length" else parse_answer(args.task, x["text"], s, lenient=True)
                n_samp += 1
                n_nolp += x["mean_logprob"] is None
            lab = label_step([x["key"] for x in samples], s["truth"], args.min_valid)
            cat[lab["category"]] += 1
            lab_l = label_step([x["key_lenient"] for x in samples], s["truth"], args.min_valid)
            f.write(json.dumps({**s, "samples": samples, "label": lab, "label_lenient": lab_l}) + "\n")
    os.replace(tmp, os.path.join(d, "samples.jsonl"))
    if n_nolp:
        print(f"WARNING: {n_nolp}/{n_samp} samples have NO log-prob; the output-log-prob baseline "
              f"will be skipped for this run if any step has none.")
    cfg_tmp = os.path.join(d, "sample_config.json.tmp")
    with open(cfg_tmp, "w") as f:
        json.dump({**vars(args), "sampling_seconds": secs, "n_samples_without_logprob": n_nolp, "sampler": sampler_info,
                   "versions": lib_versions(), "exp1_sha256": code_hash(), "system_in_user": SYSTEM_IN_USER["used"],
                   **({"mixed_pool_sha256": _MIXED_POOL_SHA[0]} if _MIXED_POOL_SHA and args.task in ("mixed", "mixedhop") else {}),
                   **({"lcb_pool_sha256": _LCB_POOL_SHA[0]} if _LCB_POOL_SHA and args.task == "lcbexec" else {})}, f, indent=2)
    os.replace(cfg_tmp, os.path.join(d, "sample_config.json"))  # written last = done-marker
    low = cat["low_valid"] / max(1, sum(cat.values()))
    print(f"[{model_tag(args.model)} / {args.task}] categories: {dict(cat)}  low_valid fraction: {low:.2f}")


# ---------------------------------------------------------------------------
# Subcommand: hidden (pre = last prompt token, post = last token of prompt + majority answer)
# ---------------------------------------------------------------------------

def load_samples(d):
    with open(os.path.join(d, "samples.jsonl")) as f:
        return [json.loads(line) for line in f]


def analysis_rows(rows):
    """Steps usable for probing: enough valid samples and no voting tie."""
    return [r for r in rows if r["label"]["category"] != "low_valid" and not r["label"].get("tie", False)]


def rows_signature(rows):
    """Fingerprint of (step id, majority answer) per row: ties every hidden-state array to these exact samples."""
    import hashlib
    return hashlib.sha1(json.dumps([(r["id"], r["label"]["majority"]) for r in rows]).encode()).hexdigest()


def representative_text(r):
    maj = r["label"]["majority"]
    return next(x["text"] for x in r["samples"] if x["key"] == maj)


def _check_finite(arr, desc):
    bad = ~np.isfinite(arr.astype(np.float32))
    if bad.any():
        r_bad = np.unique(np.where(bad)[0])
        l_bad = np.unique(np.where(bad)[1])
        raise RuntimeError(
            f"{desc}: {int(bad.sum())} non-finite hidden-state values (rows {r_bad[:5].tolist()}..., "
            f"layers {l_bad[:5].tolist()}...). fp16 overflow is the usual cause (T4 has no bf16). "
            f"Not saving: a probe on inf/NaN features would be meaningless.")


def _hidden_states(lm, tok, texts, desc):
    import torch
    n_layers = lm.config.num_hidden_layers + 1
    dim = lm.config.hidden_size
    arr = np.zeros((len(texts), n_layers, dim), dtype=np.float16)
    dev = lm.get_input_embeddings().weight.device
    for i, t in enumerate(texts):
        enc = tok(t, return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.no_grad():
            out = lm(**enc, output_hidden_states=True, use_cache=False)
        arr[i] = torch.stack([h[0, -1].float().cpu() for h in out.hidden_states]).numpy().astype(np.float16)
        if (i + 1) % 200 == 0:
            print(f"  {desc}: {i + 1}/{len(texts)}", flush=True)
    _check_finite(arr, desc)
    return arr


def cmd_hidden(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    check_gated_access(args.model)
    d = run_dir(args.out, args.model, args.task, getattr(args, "prompt_style", "default"))
    if not os.path.exists(os.path.join(d, "sample_config.json")):
        raise SystemExit(f"{d}: sampling not finished (no sample_config.json). Run `sample` first.")
    prefix = "placebo_" if args.placebo else ""
    for name in (f"{prefix}pre_ids.json", f"{prefix}post_ids.json") + (() if args.placebo else ("hidden_ids.json",)):
        p = os.path.join(d, name)
        if os.path.exists(p):
            os.remove(p)  # markers are re-written last
    rows = analysis_rows(load_samples(d))
    ids = [r["id"] for r in rows]
    meta = {"model": args.model, "placebo": bool(args.placebo), "ids": ids, "sig": rows_signature(rows)}
    tok = AutoTokenizer.from_pretrained(args.model)
    pre_texts = [chat_prompt(tok, r["system"], r["user"], r.get("thinking")) for r in rows]   # same template switch as at sampling (Qwen3)
    post_texts = [p + representative_text(r) for p, r in zip(pre_texts, rows)]
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    if args.placebo:
        lm = build_placebo(args.model, dtype, args.seed)   # random weights, split over GPUs if needed
    else:
        lm = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    lm.eval()
    t0 = time.time()

    def save(rep, texts):
        arr = _hidden_states(lm, tok, texts, prefix + rep)
        tmp = os.path.join(d, f"{prefix}{rep}.tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, os.path.join(d, f"{prefix}{rep}.npy"))
        with open(os.path.join(d, f"{prefix}{rep}_ids.json"), "w") as f:  # ids saved next to the array
            json.dump({**meta, "shape": list(arr.shape)}, f)

    save("pre", pre_texts)
    save("post", post_texts)
    if not args.placebo:
        with open(os.path.join(d, "hidden_ids.json"), "w") as f:  # written last = done-marker
            json.dump(meta, f)
    print(f"hidden states ({prefix or 'real'}) took {time.time() - t0:.0f}s for {len(rows)} steps")


def cmd_placebo_check(args):
    """Load the random-init model exactly as `hidden --placebo` would and run one long forward pass.
    Needs only the model CONFIG (no weight download). Prints per-GPU peak memory, or the OOM."""
    import torch
    check_gated_access(args.model)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    t0 = time.time()
    lm = build_placebo(args.model, dtype, args.seed)
    lm.eval()
    dev = lm.get_input_embeddings().weight.device
    ids = torch.randint(0, lm.config.vocab_size, (1, 900)).to(dev)
    with torch.no_grad():
        out = lm(input_ids=ids, output_hidden_states=True, use_cache=False)
    fin = all(bool(torch.isfinite(h).all()) for h in out.hidden_states)
    peaks = [f"cuda:{i}={torch.cuda.max_memory_allocated(i) / 2**30:.1f}GiB" for i in range(torch.cuda.device_count())]
    print(f"placebo_check OK for {args.model}: forward on 900 tokens, finite={fin}, peak mem {peaks}, {time.time() - t0:.0f}s")
    if not fin:
        raise SystemExit("non-finite hidden states in placebo forward")


class HStates:
    """Read-only hidden states [N, L, D], float16 memmap on disk. Hands out ONE layer at a time as float32,
    so peak memory is ~N*D*4 bytes per layer instead of N*L*D*4 for the whole array."""

    def __init__(self, arr, rows=None):
        self.arr = arr
        self.rows = np.arange(arr.shape[0]) if rows is None else np.asarray(rows)

    @property
    def shape(self):
        return (len(self.rows), self.arr.shape[1], self.arr.shape[2])

    def subset(self, idx):
        """View on a subset of rows (bool mask or integer indices); no data is copied."""
        return HStates(self.arr, self.rows[idx])

    def layer(self, l, idx=None):
        rows = self.rows if idx is None else self.rows[idx]
        return np.asarray(self.arr[rows, l, :], dtype=np.float32)


def load_H(d, prefix, rep, ids, sig):
    """Load a hidden-state array only if its saved ids/signature match the current samples exactly."""
    path = os.path.join(d, f"{prefix}{rep}.npy")
    if not os.path.exists(path):
        return None
    idp = os.path.join(d, f"{prefix}{rep}_ids.json")
    if not os.path.exists(idp):
        raise RuntimeError(f"{path} has no ids file (interrupted hidden run). Delete it and rerun `hidden`.")
    meta = json.load(open(idp))
    if meta["sig"] != sig or meta["ids"] != ids:
        raise RuntimeError(f"{path} was computed from different samples than samples.jsonl "
                           f"(stale after a re-sample?). Delete it and rerun `hidden`.")
    H = np.load(path, mmap_mode="r")   # float16 on disk, never loaded whole
    if H.shape[0] != len(ids):
        raise RuntimeError(f"{path}: {H.shape[0]} rows but {len(ids)} analysis steps.")
    for i in range(0, H.shape[0], 128):   # finite check in chunks (no full float32 copy)
        if not np.isfinite(np.asarray(H[i:i + 128], dtype=np.float32)).all():
            raise RuntimeError(f"{path} contains non-finite values.")
    return HStates(H)


# ---------------------------------------------------------------------------
# Subcommand: analyze
# ---------------------------------------------------------------------------

def _probe(kind="linear"):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "linear":
        clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")
    else:
        clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, early_stopping=True,
                            max_iter=500, random_state=0)
    # PCA to at most 128 dims (and never more than samples-1 or the hidden width)
    return lambda n, dim: make_pipeline(
        StandardScaler(), PCA(n_components=max(2, min(128, n - 1, dim)), random_state=0), clf)


def _scalar_probe():
    """1-D logistic regression: learns the SIGN (and scale) of a scalar baseline on training folds only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return lambda n, dim: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))


def group_folds(groups, n_splits, seed):
    """Shuffled-group K-fold: whole groups are assigned to folds (no group in both train and test);
    a different `seed` gives a different group shuffle (used for repeated grouped CV)."""
    uniq = np.unique(groups)
    if len(uniq) < 2:
        raise ValueError("need at least 2 groups for grouped CV")
    n_splits = max(2, min(n_splits, len(uniq)))
    perm = np.random.default_rng(seed).permutation(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_splits)]


def _fit_predict(X, y, tr, te, make_model):
    if len(tr) < 3 or len(np.unique(y[tr])) < 2:
        return np.full(len(te), 0.5)
    dim = X.shape[1] if getattr(X, "ndim", 1) == 2 else None
    m = make_model(len(tr), dim)
    m.fit(X[tr], y[tr])
    return m.predict_proba(X[te])[:, 1]


def oof_scores(X, y, groups, make_model, n_splits=5, fit_mask=None, seed=0):
    """Out-of-fold scores with question-GROUPED folds. fit_mask: optional bool array; only those
    rows are used for fitting (all rows still get scores)."""
    scores = np.full(len(y), np.nan)
    for tr, te in group_folds(groups, n_splits, seed):
        if fit_mask is not None:
            tr = tr[fit_mask[tr]]
        scores[te] = _fit_predict(X, y, tr, te, make_model)
    return scores


def _inner_layer_auroc(Xl, y, groups, unan, fit_mask, inner_folds, seed):
    try:
        s = oof_scores(Xl, y, groups, _probe("linear"), n_splits=inner_folds, fit_mask=fit_mask, seed=seed)
    except ValueError:
        return float("nan")
    return auroc(y[unan], s[unan])


def nested_oof(H, y, groups, unan, fit_unan_only, seed, n_splits=5, inner_folds=3, n_jobs=1, stride=1):
    """Outer grouped folds; inside each, the layer is chosen by INNER grouped CV on the TRAINING rows
    only (criterion: AUROC on the unanimous training rows). The test fold is scored at that layer.
    Returns (oof scores, list of chosen layer per outer fold; -1 = could not select)."""
    from joblib import Parallel, delayed
    n, L, _ = H.shape
    cand = list(range(0, L, stride))
    scores = np.full(n, np.nan)
    chosen = []
    for k, (tr, te) in enumerate(group_folds(groups, n_splits, seed)):
        ytr, gtr, utr = y[tr], groups[tr], unan[tr]
        fm = utr if fit_unan_only else np.ones(len(tr), dtype=bool)
        if len(np.unique(ytr[utr])) < 2 or len(np.unique(gtr)) < 2:
            scores[te] = 0.5
            chosen.append(-1)
            continue
        crit = Parallel(n_jobs=n_jobs)(
            delayed(_inner_layer_auroc)(H.layer(l, tr), ytr, gtr, utr, fm, inner_folds, seed + 1000 + k)
            for l in cand)
        crit = np.array(crit, dtype=float)
        best = cand[len(cand) // 2] if np.all(np.isnan(crit)) else cand[int(np.nanargmax(crit))]
        scores[te] = _fit_predict(H.layer(best), y, tr[fm], te, _probe("linear"))
        chosen.append(int(best))
    return scores, chosen


def layerwise_oof(H, y, groups, layers, seed, n_splits, make_model):
    """Same folds as nested_oof(seed), but each fold uses the layer that nested selection chose for it."""
    scores = np.full(len(y), np.nan)
    for (tr, te), l in zip(group_folds(groups, n_splits, seed), layers):
        if l < 0:
            scores[te] = 0.5
        else:
            scores[te] = _fit_predict(H.layer(l), y, tr, te, make_model)
    return scores


def auroc(y, s):
    """Rank-based (Mann-Whitney) AUROC with average ranks for ties; ~100x faster than sklearn's for bootstraps."""
    from scipy.stats import rankdata
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def tpr_at_fpr(y, s, fpr=0.10, seed=0):
    """Share of positives (unanimous-wrong) flagged when the top-scored items are flagged until `fpr` of
    negatives are flagged. Ties are broken RANDOMLY, so a constant score gives ~fpr, not 0."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    n_neg, n_pos = int((y == 0).sum()), int((y == 1).sum())
    if n_neg == 0 or n_pos == 0:
        return float("nan")
    order = np.lexsort((np.random.default_rng(seed).random(len(s)), -s))
    neg = y[order] == 0
    flagged = np.cumsum(neg) <= int(round(fpr * n_neg))
    return float(np.sum(flagged & ~neg) / n_pos)


def group_bootstrap(y, s, groups, fn, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        v = fn(y[idx], s[idx])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def group_bootstrap_diff(y, s1, s2, groups, fn, n_boot=1000, seed=0):
    """Paired group bootstrap CI of fn(y, s1) - fn(y, s2): both scores are evaluated on the SAME resampled groups."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        v = fn(y[idx], s1[idx]) - fn(y[idx], s2[idx])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def typeA_from_tpr(tpr, fpr=0.10):
    """Chance-corrected Type A share: a random score already 'catches' fpr of positives at that FPR.
    This is a LOWER bound on the true share (a perfect-but-noisy probe has TPR < 1 at 10% FPR)."""
    return float("nan") if math.isnan(tpr) else (tpr - fpr) / (1 - fpr)


def _unan_metrics(name, y_unan, s_unan, g_unan, boot):
    m = {"probe": name, "auroc_unan": auroc(y_unan, s_unan), "tpr10_unan": tpr_at_fpr(y_unan, s_unan)}
    t = typeA_from_tpr(m["tpr10_unan"])
    m["typeA_share_corrected"] = float("nan") if math.isnan(t) else max(0.0, t)
    if boot:
        m["auroc_unan_ci"] = group_bootstrap(y_unan, s_unan, g_unan, auroc)
        lo, hi = group_bootstrap(y_unan, s_unan, g_unan, tpr_at_fpr)
        m["tpr10_unan_ci"] = [lo, hi]
        # typeA is a monotone function of TPR, so its CI is the transformed TPR CI
        m["typeA_share_ci"] = [float("nan")] * 2 if math.isnan(lo) else [max(0.0, typeA_from_tpr(lo)), typeA_from_tpr(hi)]
    return m


def _mode(xs):
    xs = [x for x in xs if x is not None and x >= 0]
    return Counter(xs).most_common(1)[0][0] if xs else None


def headline_probes(name, H, y, groups, unan, args, n_repeats, n_splits, boot=True, tag=""):
    """Nested-layer linear probes, two variants: fit on ALL steps and fit ONLY on unanimous steps.
    Repeat 0 gives the point estimate (+ group bootstrap CI); repeats 0..n-1 give the spread over group shuffles.
    Returns (records, {variant: (oof scores of repeat 0, chosen layers of repeat 0)})."""
    y_u, g_u = y[unan], groups[unan]
    recs, keep = [], {}
    for variant, only_unan in (("all", False), ("unanonly", True)):
        oofs, chosen = [], []
        for r in range(n_repeats):
            s, ch = nested_oof(H, y, groups, unan, only_unan, seed=r, n_splits=n_splits,
                               inner_folds=args.inner_folds, n_jobs=args.n_jobs, stride=args.layer_stride)
            oofs.append(s)
            chosen.append(ch)
        m = _unan_metrics(f"{name}_linear_{variant}{tag}", y_u, oofs[0][unan], g_u, boot)
        per = [(auroc(y_u, s[unan]), tpr_at_fpr(y_u, s[unan])) for s in oofs]
        raw = [typeA_from_tpr(t) for _, t in per]
        m["repeats"] = {"n": n_repeats, "auroc": [a for a, _ in per], "tpr10": [t for _, t in per],
                        "typeA_raw": raw, "typeA_mean": float(np.nanmean(raw)),
                        "typeA_sd": float(np.nanstd(raw))}
        m["chosen_layers"] = chosen
        m["layer"] = _mode(chosen[0])
        m["auroc_all"] = auroc(y, oofs[0])
        recs.append(m)
        keep[variant] = (oofs[0], chosen[0])
    return recs, keep


def logprob_feature(rows):
    """-(mean log-prob) of the majority answer. Returns (values, n_rows_missing). NaN where unavailable: never 0-filled."""
    vals, missing = [], 0
    for r in rows:
        maj = r["label"]["majority"]
        lps = [x["mean_logprob"] for x in r["samples"] if x["key"] == maj and x.get("mean_logprob") is not None]
        if lps:
            vals.append(-float(np.mean(lps)))
        else:
            vals.append(float("nan"))
            missing += 1
    return np.array(vals), missing


PAIRED_KEYS = {"paired_vs_output_combined": "output_len_logprob_{v}",
               "paired_vs_placebo": "placebo_{rep}_linear_{v}",
               "paired_vs_text": "text_{rep}_tfidf_{v}"}


def baseline_oofs(rows, y, groups, unan, folds, reps=("pre", "post"), verbose=False):
    """Out-of-fold scores of the non-hidden-state baselines: answer length, majority-answer log-prob, both together
    (1-D / 2-feature logistic regression, sign learned on training folds), and a char n-gram TF-IDF text model.
    Returns ({name: scores over ALL rows}, n_rows_missing_logprob)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    store = {}

    def add_scalar(name, x):
        X = np.asarray(x, dtype=float)
        X = X.reshape(-1, 1) if X.ndim == 1 else X
        for variant, fm in (("all", None), ("unanonly", unan)):
            store[f"{name}_{variant}"] = oof_scores(X, y, groups, _scalar_probe(), n_splits=folds, fit_mask=fm, seed=0)

    lp, n_missing = logprob_feature(rows)
    if n_missing:
        if verbose:
            print("!" * 70)
            print(f"WARNING: {n_missing}/{len(rows)} steps have no log-prob for the majority answer. "
                  f"output_neg_logprob baseline SKIPPED (not filled with 0).")
            print("!" * 70)
    else:
        add_scalar("output_neg_logprob", lp)
    len_feat = np.array([np.mean([x["n_tokens"] for x in r["samples"] if x["key"] == r["label"]["majority"]]) for r in rows])
    add_scalar("output_length", len_feat)
    if not n_missing:
        # the baseline the probe must beat: answer length + mean log-prob TOGETHER in one logistic regression
        add_scalar("output_len_logprob", np.column_stack([len_feat, lp]))
    # (vote share is constant = 1.0 on every unanimous step by definition, so it is not a baseline here)
    mk = lambda n, dim: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50000),
                                      LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    for rep in reps:
        texts = np.array([r["user"] + ("\n" + r["label"]["majority"] if rep == "post" else "") for r in rows], dtype=object)
        for variant, fm in (("all", None), ("unanonly", unan)):
            store[f"text_{rep}_tfidf_{variant}"] = oof_scores(texts, y, groups, mk, n_splits=folds, fit_mask=fm, seed=0)
    return store, n_missing


def paired_tests(store, y_u, unan, g_u, boot, reps=("pre", "post")):
    """Paired group bootstrap of probe minus baseline on the unanimous steps (the SAME resampled groups for both)."""
    out = {k: {} for k in PAIRED_KEYS}
    for key, pat in PAIRED_KEYS.items():
        for rep in reps:
            for variant in ("all", "unanonly"):
                pn, bn = f"real_{rep}_linear_{variant}", pat.format(rep=rep, v=variant)
                if pn not in store or bn not in store:
                    continue
                s1, s2 = store[pn][unan], store[bn][unan]
                rec = {"baseline": bn, "auroc_diff": auroc(y_u, s1) - auroc(y_u, s2),
                       "typeA_diff": (tpr_at_fpr(y_u, s1) - tpr_at_fpr(y_u, s2)) / 0.9}
                if boot:
                    rec["auroc_diff_ci"] = group_bootstrap_diff(y_u, s1, s2, g_u, auroc)
                    lo, hi = group_bootstrap_diff(y_u, s1, s2, g_u, tpr_at_fpr)
                    rec["typeA_diff_ci"] = [lo / 0.9, hi / 0.9]
                    rec["probe_beats_baseline"] = bool(rec["auroc_diff_ci"][0] > 0 and rec["typeA_diff_ci"][0] > 0)
                out[key][pn] = rec
    return out


def print_paired(summary):
    for key in PAIRED_KEYS:
        for pn, r in (summary.get(key) or {}).items():
            print(f"{key.replace('paired_vs_', 'vs '):24s} {pn} - {r['baseline']}: dAUROC={r['auroc_diff']:+.3f} {r.get('auroc_diff_ci', '')}  "
                  f"dTypeA={r['typeA_diff']:+.3f} {r.get('typeA_diff_ci', '')}"
                  + ("" if "probe_beats_baseline" not in r else f"  beats={r['probe_beats_baseline']}"))


def save_oof(d, ids, sig, y, groups, cat, store):
    """Out-of-fold scores of every probe/baseline on every analysis row: `router` and later paired tests reuse these."""
    np.savez_compressed(os.path.join(d, "oof_scores.npz"), ids=np.array(ids), sig=np.array(sig), y=y, groups=groups,
                        cat=cat, names=np.array(list(store)), **{f"s::{k}": np.asarray(v, dtype=np.float32) for k, v in store.items()})


def load_oof(d, ids=None, sig=None):
    p = os.path.join(d, "oof_scores.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    if ids is not None:
        assert [str(i) for i in z["ids"]] == list(ids) and str(z["sig"]) == sig, f"{p} does not match samples.jsonl (stale?)"
    return {"ids": [str(i) for i in z["ids"]], "y": z["y"], "groups": z["groups"], "cat": z["cat"],
            "scores": {str(n): z[f"s::{n}"].astype(float) for n in z["names"]}}


def cmd_rescore(args):
    """Cheap re-computation for runs analysed BEFORE oof_scores.npz existed: the headline probe (post, both variants,
    nested layer selection, repeat 0), the placebo probe and all baselines, with the SAME seeds/folds as `analyze`.
    Saves oof_scores.npz and adds the paired tests (vs output / placebo / text) to analysis.json."""
    d = run_dir(args.out, args.model, args.task, getattr(args, "prompt_style", "default"))
    rows = analysis_rows(load_samples(d))
    ids = [r["id"] for r in rows]
    sig = rows_signature(rows)
    ap_ = os.path.join(d, "analysis.json")
    summary = json.load(open(ap_))
    y = np.array([0 if r["label"]["majority_correct"] else 1 for r in rows])
    groups = np.array([r["group"] for r in rows])
    cat = np.array([r["label"]["category"] for r in rows])
    unan = np.isin(cat, ["unan_correct", "unan_wrong"])
    y_u, g_u = y[unan], groups[unan]
    store = {}
    for prefix, label in (("", "real"), ("placebo_", "placebo")):
        H = load_H(d, prefix, "post", ids, sig)
        if H is None:
            print(f"no {label} hidden states in {d}")
            continue
        for variant, only_unan in (("all", False), ("unanonly", True)):
            s, ch = nested_oof(H, y, groups, unan, only_unan, seed=0, n_splits=args.folds, inner_folds=args.inner_folds,
                               n_jobs=args.n_jobs, stride=args.layer_stride)
            store[f"{label}_post_linear_{variant}"] = s
        del H
    bstore, n_missing = baseline_oofs(rows, y, groups, unan, args.folds, reps=("post",), verbose=True)
    store.update(bstore)
    # reproducibility check against the saved analysis: the headline numbers must come out identical
    for p in summary.get("probes", []):
        if p["probe"] in store and not p["probe"].startswith("real_pre"):
            a = auroc(y_u, store[p["probe"]][unan])
            if abs(a - p["auroc_unan"]) > 1e-6:
                print(f"!! {p['probe']}: rescored AUROC {a:.6f} != saved {p['auroc_unan']:.6f} (different settings than analyze?)")
            else:
                print(f"reproduces saved analysis: {p['probe']} AUROC {a:.4f}")
    summary.update(paired_tests(store, y_u, unan, g_u, bool(args.boot), reps=("post",)))
    print_paired(summary)
    save_oof(d, ids, sig, y, groups, cat, store)
    json.dump(summary, open(ap_, "w"), indent=2)
    print("wrote", os.path.join(d, "oof_scores.npz"), "and updated", ap_)


def cmd_analyze(args):
    d = run_dir(args.out, args.model, args.task, getattr(args, "prompt_style", "default"))
    rows_all = load_samples(d)
    rows = analysis_rows(rows_all)
    ids = [r["id"] for r in rows]
    sig = rows_signature(rows)
    hid = json.load(open(os.path.join(d, "hidden_ids.json")))
    assert hid["ids"] == ids and hid["sig"] == sig, "hidden_ids.json does not match samples.jsonl (stale?)"
    cfg_path = os.path.join(d, "sample_config.json")
    scfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    backend = scfg.get("backend")

    cats = Counter(r["label"]["category"] for r in rows_all)
    y = np.array([0 if r["label"]["majority_correct"] else 1 for r in rows])  # 1 = voting picks a wrong answer
    groups = np.array([r["group"] for r in rows])
    groups_n = np.array([r.get("group_n", r["group"]) for r in rows])
    cat = np.array([r["label"]["category"] for r in rows])
    unan = np.isin(cat, ["unan_correct", "unan_wrong"])
    all16 = np.array([r["label"]["n_valid"] == r["label"]["n_samples"] for r in rows])
    y_u, g_u = y[unan], groups[unan]
    n_uw, n_uc = int((cat == "unan_wrong").sum()), int((cat == "unan_correct").sum())

    summary = {
        "model": args.model, "size_b": model_size(args.model), "task": args.task, "backend": backend,
        "prompt_style": scfg.get("prompt_style", "default"),
        "categories_all_steps": dict(cats), "n_analysis": int(len(rows)),
        "low_valid_frac": float(cats.get("low_valid", 0) / max(1, len(rows_all))),
        "n_unan_wrong": n_uw, "n_unan_correct": n_uc,
        "per_sample_acc": float(np.mean([r["label"]["frac_correct"] for r in rows])) if rows else float("nan"),
        "vote_acc": float(1 - y.mean()) if rows else float("nan"),
        "share_of_vote_errors_that_are_unanimous": float(n_uw / max(1, y.sum())),
        "enough_unanimous_errors": n_uw >= args.min_unan_wrong,
        "n_all16_valid": int(all16.sum()),
        "probes": [], "layer_curves": {},
    }
    print(json.dumps({k: summary[k] for k in list(summary)[:13]}, indent=1))
    print(f"dropped as low_valid: {summary['low_valid_frac']:.1%} of steps")
    if n_uw < 2 or n_uc < 2:
        print("Not enough unanimous steps of both kinds; skipping probes.")
        json.dump(summary, open(os.path.join(d, "analysis.json"), "w"), indent=2)
        return
    if not summary["enough_unanimous_errors"]:
        print(f"WARNING: only {n_uw} unanimous-wrong steps (< {args.min_unan_wrong}); "
              f"numbers will be noisy (kill-rule check).")

    P = summary["probes"]
    oof_store = {}   # primary out-of-fold scores, for the paired probe-vs-baseline comparison
    folds = args.folds
    lin = _probe("linear")
    for rep in ["pre", "post"]:
        for prefix, label in [("", "real"), ("placebo_", "placebo")]:
            H = load_H(d, prefix, rep, ids, sig)
            if H is None:
                continue
            # descriptive per-layer curves (NOT used to pick the reported layer)
            curve_all, curve_u = [], []
            for L in range(H.shape[1]):
                s = oof_scores(H.layer(L), y, groups, lin, n_splits=folds, seed=0)
                curve_all.append(auroc(y, s))
                curve_u.append(auroc(y_u, s[unan]))
            summary["layer_curves"][f"{label}_{rep}"] = {
                "auroc_all": curve_all, "auroc_unan": curve_u, "descriptive_only": True,
                "argmax_layer_all": int(np.nanargmax(curve_all)), "argmax_layer_unan": int(np.nanargmax(curve_u))}
            recs, keep = headline_probes(f"{label}_{rep}", H, y, groups, unan, args,
                                         n_repeats=args.repeats if label == "real" else 1, n_splits=folds)
            P.extend(recs)
            for variant in ("all", "unanonly"):
                oof_store[f"{label}_{rep}_linear_{variant}"] = keep[variant][0]
            if label == "real":
                # non-linear upper bound, same folds, using the layer nested selection chose for each fold
                sm = layerwise_oof(H, y, groups, keep["all"][1], 0, folds, _probe("mlp"))
                P.append({**_unan_metrics(f"real_{rep}_mlp_all", y_u, sm[unan], g_u, args.boot),
                          "layer": _mode(keep["all"][1])})
                # sensitivity 1: only steps where all K samples are valid (no red-flagged samples at all)
                m16u = unan & all16
                if int((m16u & (y == 1)).sum()) >= 2 and int((m16u & (y == 0)).sum()) >= 2:
                    P.extend(headline_probes(f"real_{rep}", H.subset(all16), y[all16], groups[all16], unan[all16], args,
                                             n_repeats=1, n_splits=folds, boot=bool(args.boot), tag="@all16")[0])
                # sensitivity 2 (hanoi): groups = disk count only, 4 folds
                if args.task == "hanoi" and len(np.unique(groups_n)) >= 3:
                    P.extend(headline_probes(f"real_{rep}", H, y, groups_n, unan, args, n_repeats=1,
                                             n_splits=4, boot=False, tag="@groupN")[0])
            del H

    # Output-only and text-only baselines (shared with `rescore`). Sign of the scalar baselines is LEARNED on training folds.
    base_store, n_missing = baseline_oofs(rows, y, groups, unan, folds, reps=("pre", "post"), verbose=True)
    summary["logprob_rows_missing"] = int(n_missing)
    for name, sc in base_store.items():
        oof_store[name] = sc
        P.append(_unan_metrics(name, y_u, sc[unan], g_u, args.boot))

    # Paired comparisons (same groups resampled): does the hidden-state probe beat (a) the COMBINED output baseline,
    # (b) the random-weight PLACEBO probe, (c) the TEXT-only TF-IDF baseline?
    summary.update(paired_tests(oof_store, y_u, unan, g_u, bool(args.boot)))
    print_paired(summary)
    save_oof(d, ids, sig, y, groups, cat, oof_store)

    json.dump(summary, open(os.path.join(d, "analysis.json"), "w"), indent=2)
    print(f"\n{'probe':40s} {'AUROC_unan':>10s} {'TPR@10%':>8s} {'TypeA':>7s}  {'TypeA 95% CI':>16s}  repeats(mean±sd)")
    for p in P:
        ci = p.get("typeA_share_ci")
        ci_s = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        rp = p.get("repeats")
        rp_s = f"{rp['typeA_mean']:.2f}±{rp['typeA_sd']:.2f} (n={rp['n']})" if rp else ""
        print(f"{p['probe']:40s} {p['auroc_unan']:10.3f} {p['tpr10_unan']:8.3f} {p['typeA_share_corrected']:7.3f}  {ci_s:>16s}  {rp_s}")


# ---------------------------------------------------------------------------
# Subcommand: report
# ---------------------------------------------------------------------------

HEADLINE = "real_post_linear_unanonly"


def cmd_report(args):
    import csv
    rows, runs = [], []
    for name in sorted(os.listdir(args.out)):
        p = os.path.join(args.out, name, "analysis.json")
        if not os.path.exists(p):
            continue
        a = json.load(open(p))
        pm = os.path.join(args.out, name, "probe_metrics.json")
        a["probe_metrics"] = json.load(open(pm))["scores"] if os.path.exists(pm) else {}
        runs.append(a)
    if not runs:
        print("No analysis.json files found.")
        return
    backends = {a.get("backend") for a in runs}
    logprob_ok = len(backends) <= 1
    if not logprob_ok:
        print(f"WARNING: runs used different backends {sorted(map(str, backends))}: "
              f"the output log-prob baseline is NOT COMPARABLE across model sizes.")
    for a in runs:
        a["family"] = model_family(a["model"])
        a.setdefault("prompt_style", "default")
        base = {k: a.get(k) for k in ["model", "family", "prompt_style", "size_b", "task", "backend", "n_analysis", "low_valid_frac",
                                      "n_unan_wrong", "n_unan_correct", "per_sample_acc", "vote_acc",
                                      "share_of_vote_errors_that_are_unanimous"]}
        base["logprob_comparable"] = logprob_ok
        for pr in a.get("probes", []):
            rp = pr.get("repeats") or {}
            rows.append({**base, "probe": pr["probe"], "layer": pr.get("layer"),
                         "auroc_unan": pr["auroc_unan"], "tpr10_unan": pr["tpr10_unan"],
                         "typeA_share_corrected": pr.get("typeA_share_corrected"),
                         "typeA_share_ci": pr.get("typeA_share_ci"),
                         "auroc_unan_ci": pr.get("auroc_unan_ci"), "tpr10_unan_ci": pr.get("tpr10_unan_ci"),
                         "typeA_repeat_mean": rp.get("typeA_mean"), "typeA_repeat_sd": rp.get("typeA_sd")})
        if not a.get("probes"):
            rows.append({**base, "probe": "none"})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(args.out, "report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.join(args.out, 'report.csv')} ({len(rows)} rows)")

    # Headline table: one line per (model, task); unanimous-only probe next to the all-steps probe
    def get(a, name):
        return next((p for p in a.get("probes", []) if p["probe"] == name), None)

    def fmt(p):
        if not p:
            return "      n/a"
        ci = p.get("typeA_share_ci")
        return f"{p['typeA_share_corrected']:.2f}" + (f" [{ci[0]:.2f},{ci[1]:.2f}]" if ci else "")

    def pm_cols(a):
        """Standard probe metrics next to the Type A share: AUROC and TPR at 5 / 10 / 20% FPR of the headline probe (from probe_metrics.json)."""
        h = (a.get("probe_metrics") or {}).get(HEADLINE)
        if not h:
            return {"probe_auroc": "", "probe_tpr05": "", "probe_tpr10": "", "probe_tpr20": ""}
        f = lambda v, ci: f"{v:.2f} [{ci[0]:.2f},{ci[1]:.2f}]"
        return {"probe_auroc": f(h["auroc"], h["auroc_ci"]), "probe_tpr05": f(h["tpr@05"], h["tpr@05_ci"]),
                "probe_tpr10": f(h["tpr@10"], h["tpr@10_ci"]), "probe_tpr20": f(h["tpr@20"], h["tpr@20_ci"])}

    head = []
    for a in sorted(runs, key=lambda a: (a["task"], a["family"], a.get("size_b") or 0)):
        h, al, pl = get(a, HEADLINE), get(a, "real_post_linear_all"), get(a, "placebo_post_linear_unanonly")
        ob = get(a, "output_len_logprob_unanonly")
        pr = (a.get("paired_vs_output_combined") or {}).get(HEADLINE)
        pp = (a.get("paired_vs_placebo") or {}).get(HEADLINE)
        pt = (a.get("paired_vs_text") or {}).get(HEADLINE)
        def dci(k, pr=pr):
            return "n/a" if not pr or k not in pr else (f"{pr[k]:+.2f}" + (f" [{pr[k + '_ci'][0]:+.2f},{pr[k + '_ci'][1]:+.2f}]" if (k + '_ci') in pr else ""))
        def beats(pr):
            return "n/a" if not pr or "probe_beats_baseline" not in pr else str(pr["probe_beats_baseline"])
        head.append({"task": a["task"], "family": a["family"], "prompt_style": a["prompt_style"],
                     "model": a["model"].split("/")[-1],
                     "n_unan_wrong": a["n_unan_wrong"],
                     "low_valid_frac": round(a.get("low_valid_frac") or 0, 3),
                     "auroc_unan": None if not h else round(h["auroc_unan"], 3),
                     "typeA_unanonly": fmt(h), "typeA_allsteps": fmt(al), "typeA_placebo": fmt(pl),
                     "typeA_output_len_logprob": fmt(ob), "dTypeA_vs_output": dci("typeA_diff"),
                     "dAUROC_vs_output": dci("auroc_diff"),
                     **pm_cols(a),
                     "beats_output_baseline": beats(pr),
                     "dTypeA_vs_placebo": dci("typeA_diff", pp), "dAUROC_vs_placebo": dci("auroc_diff", pp), "beats_placebo": beats(pp),
                     "typeA_text_tfidf": fmt(get(a, "text_post_tfidf_unanonly")),
                     "dTypeA_vs_text": dci("typeA_diff", pt), "dAUROC_vs_text": dci("auroc_diff", pt), "beats_text": beats(pt),
                     "noisy": a["n_unan_wrong"] < 30})
    with open(os.path.join(args.out, "headline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(head[0]))
        w.writeheader()
        w.writerows(head)
    print(f"\nHEADLINE (typeA = chance-corrected Type A share, lower bound; headline probe = {HEADLINE})")
    print(f"{'task':6s} {'model':24s} {'n_uw':>5s} {'lowvalid':>8s} {'AUROC':>6s}  {'TypeA unan-only [CI]':>22s}  "
          f"{'TypeA all-steps [CI]':>22s}  {'placebo':>14s}  {'output len+logprob':>20s}  {'dTypeA vs output [CI]':>24s}  beats_out beats_plac beats_text")
    for r in head:
        print(f"{r['task']:6s} {r['model']:24s} {r['n_unan_wrong']:5d} {r['low_valid_frac']:8.2f} "
              f"{r['auroc_unan'] if r['auroc_unan'] is not None else float('nan'):6.3f}  "
              f"{r['typeA_unanonly']:>22s}  {r['typeA_allsteps']:>22s}  {r['typeA_placebo']:>14s}  "
              f"{r['typeA_output_len_logprob']:>20s}  {r['dTypeA_vs_output']:>24s}  {r['beats_output_baseline']:>9s} {r['beats_placebo']:>10s} {r['beats_text']:>10s}"
              + ("   <-- NOISY (<30 unanimous-wrong)" if r["noisy"] else ""))

    # ---- Type A share by TASK TYPE (execution = code / strings / lists / ..., gsm8k, trivia), per model family and prompt style ----
    TTYPE = {"code": "execution", "strings": "execution", "lists": "execution", "hanoi": "execution", "mult": "execution", "gsm8k": "gsm8k", "trivia": "trivia"}
    tt = []
    for a in runs:
        h = get(a, HEADLINE)
        if not h or h.get("typeA_share_corrected") is None:
            continue
        pl, pt = (a.get("paired_vs_placebo") or {}).get(HEADLINE), (a.get("paired_vs_text") or {}).get(HEADLINE)
        po = (a.get("paired_vs_output_combined") or {}).get(HEADLINE)
        ci = h.get("typeA_share_ci") or [float("nan")] * 2
        tt.append({"family": a["family"], "model": a["model"].split("/")[-1], "prompt_style": a["prompt_style"], "task_type": TTYPE.get(a["task"], a["task"]),
                   "task": a["task"], "n_unan_wrong": a["n_unan_wrong"], "typeA": h["typeA_share_corrected"], "ci_lo": ci[0], "ci_hi": ci[1], "auroc": h["auroc_unan"],
                   "placebo_typeA": (get(a, "placebo_post_linear_unanonly") or {}).get("typeA_share_corrected"),
                   "beats_output": (po or {}).get("probe_beats_baseline"), "beats_placebo": (pl or {}).get("probe_beats_baseline"), "beats_text": (pt or {}).get("probe_beats_baseline")})
    if tt:
        tt.sort(key=lambda r: (r["family"], r["prompt_style"], ["execution", "gsm8k", "trivia"].index(r["task_type"]) if r["task_type"] in ("execution", "gsm8k", "trivia") else 9, r["task"]))
        print("\nTYPE A SHARE BY TASK TYPE (headline probe, chance-corrected, lower bound; hypothesis: errors that cot cannot fix, mostly trivia, are less decodable)")
        print(f"  {'model':24s} {'prompt':8s} {'task type':10s} {'task':8s} {'n_uw':>5s} {'AUROC':>6s} {'Type A [95% CI]':>20s} {'placebo':>8s}  beats out/plac/text")
        for r in tt:
            f3 = lambda v: "n/a" if v is None else str(v)[0]
            print(f"  {r['model']:24s} {r['prompt_style']:8s} {r['task_type']:10s} {r['task']:8s} {r['n_unan_wrong']:5d} {r['auroc']:6.3f} "
                  f"{r['typeA']:6.2f} [{r['ci_lo']:4.2f},{r['ci_hi']:4.2f}] {(r['placebo_typeA'] if r['placebo_typeA'] is not None else float('nan')):8.2f}  {f3(r['beats_output'])}/{f3(r['beats_placebo'])}/{f3(r['beats_text'])}")
        print("  unweighted mean Type A over the tasks of a type (per model):")
        for (fam, ps, ty), grp in sorted({(r["model"], r["prompt_style"], r["task_type"]): None for r in tt}.items()):
            g = [r["typeA"] for r in tt if (r["model"], r["prompt_style"], r["task_type"]) == (fam, ps, ty)]
            print(f"    {fam:24s} {ps:8s} {ty:10s} {np.mean(g):.2f}  ({len(g)} task{'s' if len(g) > 1 else ''}: {min(g):.2f}-{max(g):.2f})")
        with open(os.path.join(args.out, "typeA_by_task_type.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tt[0]))
            w.writeheader()
            w.writerows(tt)
    # ---- notes ----
    notes = ["PROBE COVERAGE IS STRICT-ONLY. A step enters the probe analysis only if its samples have a parsable `ANSWER:` line (strict labelling) and no voting tie. "
             "Steps whose replies are bare answers (no `ANSWER:` prefix) or are otherwise unparsable are dropped as low_valid and have NO hidden states, so the probe "
             "never sees them; lenient labelling cannot be probed without re-extracting hidden states on the GPU."]
    for a in runs:
        lv = a.get("low_valid_frac") or 0
        if lv > 0.02:
            notes.append(f"  - {a['model'].split('/')[-1]} / {a['task']} / {a['prompt_style']}: {100 * lv:.0f}% of steps dropped as low_valid before probing ({a.get('n_analysis')} analysis rows).")
    notes.append("GSM8K CONCENTRATION IS ACCURACY-DRIVEN, so do not over-claim it. Under cot, wrong gsm8k answers do collide more often (collision +0.09 Qwen, +0.20 Llama on the same items), "
                 "but at EQUAL accuracy terse and cot errors are equally concentrated (difficulty-matched check A: +0.04 [-0.02, +0.11] for both models, i.e. null). "
                 "What is robust is the opposite direction: on trivia and on the execution toy tasks, cot DISPERSES wrong answers at matched difficulty.")
    notes.append("The 'mixed-set' and 'flip' concentration columns are OUR approximation of the published 'set where diversity can change the outcome'; the abstract does not define it.")
    notes.append("Cross-family comparisons also compare prompt styles: Qwen is graded on its default (terse) prompt, Llama on the `direct` (one-line) prompt.")
    print("\nNOTES")
    for n in notes:
        print("  " + n)
    with open(os.path.join(args.out, "REPORT_NOTES.md"), "w", encoding="utf-8") as fh:
        fh.write("# Report notes" + chr(10) * 2 + (chr(10) * 2).join(n.strip() for n in notes) + chr(10))

    # figures: the TERSE styles only (the original prompt, or `direct` = one answer line, no explanation); cot is never mixed in.
    # A run's family label carries its prompt style, so Llama (direct prompt) is never silently compared to Qwen (default prompt).
    rows = [r for r in rows if r.get("prompt_style", "default") in ("default", "direct")]
    runs = [a for a in runs if a.get("prompt_style", "default") in ("default", "direct")]
    for r in rows + runs:
        r["fam"] = r["family"] + ("" if r.get("prompt_style", "default") == "default" else f" ({r['prompt_style']} prompt)")
    if not rows:
        print("no default/direct-prompt analyses to plot")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    tasks = sorted({r["task"] for r in rows})
    fams = sorted({r["fam"] for r in rows})
    fam_marker = dict(zip(fams, ["o", "s", "^", "D", "v", "P", "X"]))
    # (probe name, legend label, colour, linewidth, linestyle)
    series = [(HEADLINE, "linear probe, post (unanimous-only)", "#1f77b4", 3.0, "-"),
              ("real_post_linear_all", "linear probe, post (all steps)", "#ff7f0e", 1.4, "-"),
              ("real_pre_linear_unanonly", "linear probe, pre-answer", "#2ca02c", 1.4, "-"),
              ("placebo_post_linear_unanonly", "placebo (random weights)", "#8c564b", 1.4, "--"),
              ("text_post_tfidf_unanonly", "text-only (TF-IDF)", "#e377c2", 1.4, "--"),
              ("output_len_logprob_unanonly", "output length + log-prob", "#7f7f7f", 1.4, "--")]
    metrics = [("auroc_unan", "auroc_unan_ci", "AUROC on unanimous steps", 0.5),
               ("typeA_share_corrected", "typeA_share_ci", "Type A share (chance-corrected)", 0.0)]
    fig, axes = plt.subplots(2, len(tasks), figsize=(4.6 * len(tasks), 7.2), squeeze=False)
    for j, t in enumerate(tasks):
        for i, (metric, cik, ylabel, chance) in enumerate(metrics):
            ax = axes[i, j]
            sizes = set()
            for name, _label, colour, lw, ls in series:
                for fam in fams:
                    pts = []
                    for r in rows:
                        v = r.get(metric)
                        if (r["task"] != t or r["fam"] != fam or r["probe"] != name or v is None
                                or r.get("size_b") is None or (isinstance(v, float) and math.isnan(v))):
                            continue
                        ci = r.get(cik) or [v, v]
                        lo = v if (ci[0] is None or math.isnan(ci[0])) else ci[0]
                        hi = v if (ci[1] is None or math.isnan(ci[1])) else ci[1]
                        pts.append((r["size_b"], v, max(0.0, v - lo), max(0.0, hi - v)))
                    if not pts:
                        continue
                    pts.sort()
                    sizes.update(p[0] for p in pts)
                    # 95% whiskers only on the headline probe (all CIs are in report.csv); keeps the figure readable
                    yerr = [[p[2] for p in pts], [p[3] for p in pts]] if name == HEADLINE else None
                    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=yerr,
                                marker=fam_marker[fam], ms=6, capsize=3, lw=lw, ls=ls, color=colour, alpha=0.95)
            ax.axhline(chance, color="grey", lw=0.8)
            if sizes:
                ax.set_xscale("log")
                ax.set_xticks(sorted(sizes))
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.set_xticklabels([f"{x:g}" for x in sorted(sizes)])
            ax.set_xlabel("model size (B params, log scale)")
            ax.set_ylabel(ylabel)
            ax.set_title(t)
            ax.grid(alpha=0.25)
    # ONE legend, outside the plot area (right). Colours = probe, markers = model family.
    probe_handles = []
    for name, label, colour, lw, ls in series:
        if name.startswith("output_") and not logprob_ok:
            label += " (NOT COMPARABLE: mixed backends)"
        probe_handles.append(Line2D([0], [0], color=colour, lw=lw, ls=ls, label=label))
    fam_handles = [Line2D([0], [0], color="black", marker=fam_marker[f], ls="", ms=6, label=f) for f in fams]
    leg1 = fig.legend(handles=probe_handles, loc="upper left", bbox_to_anchor=(1.0, 0.95), fontsize=8,
                      title="probe / baseline", frameon=False)
    fig.add_artist(leg1)
    fig.legend(handles=fam_handles, loc="upper left", bbox_to_anchor=(1.0, 0.55), fontsize=8,
               title="model family", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "type_a_vs_size.png"), dpi=200, bbox_inches="tight")
    print(f"wrote {os.path.join(args.out, 'type_a_vs_size.png')}")

    # descriptive per-layer curves (depth-normalised), unanimous-subset AUROC of the all-steps probe
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.8), squeeze=False)
    for j, t in enumerate(tasks):
        ax = axes[0, j]
        for a in sorted([a for a in runs if a["task"] == t], key=lambda a: (a["family"], a.get("size_b") or 0)):
            c = a.get("layer_curves", {}).get("real_post")
            if c:
                n = len(c["auroc_unan"])
                ax.plot(np.linspace(0, 1, n), c["auroc_unan"], label=a["model"].split("/")[-1] + ("" if a.get("prompt_style", "default") == "default" else f" ({a['prompt_style']})"))
        ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_xlabel("relative depth")
        ax.set_ylabel("AUROC unan (descriptive)")
        ax.set_title(f"{t}: per-layer curve (not used for selection)", fontsize=9)
        ax.grid(alpha=0.25)
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 0.95), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "layer_curves.png"), dpi=150, bbox_inches="tight")
    print(f"wrote {os.path.join(args.out, 'layer_curves.png')}")


# ---------------------------------------------------------------------------
# Subcommand: compare (cost vs consensus errors across prompt styles; CPU only, reads samples.jsonl)
# ---------------------------------------------------------------------------

def _poisson_ci(k, alpha=0.05):
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf(alpha / 2, 2 * k) / 2
    return float(lo), float(chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2)


def _regrade(rows, task, lenient, alias_map, min_valid=12):
    """Labels re-derived from the STORED reply texts with the CURRENT grader: {id: label}. For trivia, runs sampled before alias
    rule v2 get their alias sets rebuilt from the dataset (by question id), so every trivia run is graded by the same rule."""
    out = {}
    for r in rows:
        step = r
        if task == "trivia" and alias_map and r.get("meta", {}).get("alias_rule") != ALIAS_RULE and r.get("meta", {}).get("qid") in alias_map:
            step = {**r, "meta": {**r["meta"], "aliases_norm": alias_map[r["meta"]["qid"]]}}
        keys = [None if x["finish"] == "length" else parse_answer(task, x["text"], step, lenient) for x in r["samples"]]
        out[r["id"]] = label_step(keys, r["truth"], min_valid)
    return out


def cmd_compare(args):
    """Per run: unanimous-wrong share (Poisson 95% CI), vote accuracy, answer length, truncation, GPU time; then, on the SAME items,
    what happens to the terse style's unanimous-wrong items under cot (and default -> direct). Everything is shown twice:
    STRICT (the ANSWER: line is required) and LENIENT (a bare one-line answer, or an answer followed by an empty ANSWER:, is accepted)."""
    import csv
    import glob
    roots = args.roots or [args.out]
    loaded = []
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "samples.jsonl"), recursive=True)):
            d = os.path.dirname(p)
            cfg_p = os.path.join(d, "sample_config.json")
            if os.path.exists(cfg_p):
                loaded.append((root, d, json.load(open(cfg_p)), load_samples(d)))
    if not loaded:
        print("no runs found under", roots)
        return
    alias_map = None
    if any(c["task"] == "trivia" and any(r.get("meta", {}).get("alias_rule") != ALIAS_RULE and r.get("meta", {}).get("qid") for r in rows)
           for _, _, c, rows in loaded):
        try:   # runs sampled before alias rule v2: rebuild their alias sets from the dataset
            alias_map = {it["qid"]: trivia_alias_set(it["value"], it["aliases"], it.get("norm_aliases", ()))
                         for it in _DATASET_LOADERS["trivia"]()}
        except Exception as e:
            print(f"WARNING: could not load the trivia dataset ({type(e).__name__}); older trivia runs keep their original (v1) alias sets")
    recs = []
    for root, d, cfg, rows in loaded:
        S = [x for r in rows for x in r["samples"]]
        toks = sorted(x["n_tokens"] for x in S)
        n = len(rows)
        gpu = cfg.get("sampling_seconds")
        base = {"run": os.path.basename(d), "root": os.path.basename(os.path.normpath(root)), "model": cfg["model"].split("/")[-1],
                "task": cfg["task"], "style": cfg.get("prompt_style") or "default", "steps": n, "k": cfg.get("k"),
                "max_tokens": cfg.get("max_tokens_used") or cfg.get("max_tokens") or MAX_TOKENS.get(cfg["task"]),
                "trunc_pct": 100 * sum(1 for x in S if x["finish"] == "length") / max(1, len(S)),
                "mean_tokens": sum(toks) / max(1, len(toks)), "p95_tokens": toks[int(0.95 * len(toks))] if toks else 0,
                "gpu_s": gpu, "gpu_s_per_step": (gpu / n) if gpu else None,
                "seed_mode": (cfg.get("sampler") or {}).get("seed_mode", "engine (before the canary existed)"),
                "canary_distinct_counts": json.dumps(((cfg.get("sampler") or {}).get("canary") or {}).get("distinct_counts"))}
        for mode in ("strict", "lenient"):
            labs = _regrade(rows, cfg["task"], mode == "lenient", alias_map, cfg.get("min_valid", 12))
            cats = Counter(l["category"] for l in labs.values())
            use = [l for l in labs.values() if l["category"] != "low_valid" and not l.get("tie")]
            k = cats["unan_wrong"]
            lo, hi = _poisson_ci(k)
            recs.append({**base, "labelling": mode, "unan_wrong": k, "pct_unan_wrong": 100 * k / n, "pct_ci": [100 * lo / n, 100 * hi / n],
                         "proj_2000": k * 2000 / n, "unan_correct": cats["unan_correct"], "mixed": cats["mixed"],
                         "low_valid_pct": 100 * cats["low_valid"] / n,
                         "vote_acc": sum(1 for l in use if l["majority_correct"]) / max(1, len(use)),
                         "sample_acc": sum(l["frac_correct"] for l in use) / max(1, len(use)),
                         "gpu_s_per_unan_wrong": (gpu / k) if (gpu and k) else None,
                         "_cat": {i: l["category"] for i, l in labs.items()},
                         "_ok": {i: bool(l.get("majority_correct")) for i, l in labs.items() if l["category"] != "low_valid"}})
    order = {"default": 0, "cot": 1, "direct": 2, "direct_nothink": 3, "direct_think": 4}
    torder = {"code": 0, "strings": 1, "lists": 2, "gsm8k": 3, "trivia": 4, "cruxeval": 5, "popqa": 6}
    recs.sort(key=lambda r: (r["model"], torder.get(r["task"], 9), r["task"], order.get(r["style"], 9), -r["steps"]))
    for mode in ("strict", "lenient"):
        print(f"\n=== {mode.upper()} labelling" + (": the ANSWER: line is required" if mode == "strict" else
              ": a bare one-line answer, or an answer followed by an empty ANSWER:, is accepted (sensitivity check)") + " ===")
        print(f"{'model':22s} {'task':8s} {'style':8s} {'steps':>5s} {'cap':>5s} {'unan_w':>6s} {'%unan_w [95% CI]':>20s} {'@2000':>6s} "
              f"{'vote_acc':>8s} {'lowval%':>7s} {'trunc%':>6s} {'mean_tok':>8s} {'gpu_s':>7s} {'s/step':>6s} {'gpu_s/unan_w':>12s}")
        for r in (x for x in recs if x["labelling"] == mode):
            ci = f"{r['pct_unan_wrong']:4.1f}% [{r['pct_ci'][0]:4.1f},{r['pct_ci'][1]:4.1f}]"
            print(f"{r['model']:22s} {r['task']:8s} {r['style']:8s} {r['steps']:5d} {str(r['max_tokens'] or '-'):>5s} {r['unan_wrong']:6d} {ci:>20s} "
                  f"{r['proj_2000']:6.0f} {r['vote_acc']:8.3f} {r['low_valid_pct']:7.1f} {r['trunc_pct']:6.1f} {r['mean_tokens']:8.0f} "
                  f"{(r['gpu_s'] or float('nan')):7.0f} {(r['gpu_s_per_step'] or float('nan')):6.2f} {(r['gpu_s_per_unan_wrong'] or float('nan')):12.0f}")
        print(f"\nPAIRED ({mode}, same item ids): items that were unanimous-wrong under the first style, and what they became under the second")
        print(f"  {'model':22s} {'task':8s} {'pair':16s} {'common':>6s} {'n_uw':>5s} | {'STILL uw':>8s} {'mixed':>5s} {'unan_corr':>9s} {'low_valid':>9s} | {'vote now correct':>16s} | cat. totals")
        by = {(x["model"], x["task"], x["style"]): x for x in recs if x["labelling"] == mode}
        for (m, t) in sorted({(k[0], k[1]) for k in by}, key=lambda k: (k[0], torder.get(k[1], 9))):
            for s1, s2 in (("default", "cot"), ("direct", "cot"), ("default", "direct"), ("direct_nothink", "direct_think")):   # last: Qwen3 thinking OFF -> ON
                if (m, t, s1) not in by or (m, t, s2) not in by:
                    continue
                b, r = by[(m, t, s1)], by[(m, t, s2)]
                common = [i for i in b["_cat"] if i in r["_cat"]]
                if len(common) < 20:
                    continue
                ids = [i for i in common if b["_cat"][i] == "unan_wrong"]
                into = Counter(r["_cat"][i] for i in ids)
                fixed = sum(1 for i in ids if r["_ok"].get(i, False))
                nr = sum(1 for i in common if r["_cat"][i] == "unan_wrong")
                print(f"  {m:22s} {t:8s} {s1 + '->' + s2:16s} {len(common):6d} {len(ids):5d} | {into['unan_wrong']:8d} {into['mixed']:5d} "
                      f"{into['unan_correct']:9d} {into['low_valid']:9d} | {fixed:8d}/{len(ids):<7d} | unan-wrong {s1}={len(ids)} -> {s2}={nr}")
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "style_comparison.csv")                       # always inside --out, never the working folder
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in recs[0] if not k.startswith("_")])
        w.writeheader()
        for r in recs:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items() if not k.startswith("_")})
    print("\nwrote", out)


def _discover_runs(roots):
    import glob
    loaded = []
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "samples.jsonl"), recursive=True)):
            d = os.path.dirname(p)
            cfg_p = os.path.join(d, "sample_config.json")
            if os.path.exists(cfg_p):
                loaded.append((root, d, json.load(open(cfg_p)), load_samples(d)))
    return loaded


def _maybe_alias_map(loaded):
    """Alias sets rebuilt from the dataset for trivia runs sampled before alias rule v2 (None if not needed or unavailable)."""
    if not any(c["task"] == "trivia" and any(r.get("meta", {}).get("alias_rule") != ALIAS_RULE and r.get("meta", {}).get("qid") for r in rows)
               for _, _, c, rows in loaded):
        return None
    try:
        return {it["qid"]: trivia_alias_set(it["value"], it["aliases"], it.get("norm_aliases", ())) for it in _DATASET_LOADERS["trivia"]()}
    except Exception as e:
        print(f"WARNING: could not load the trivia dataset ({type(e).__name__}); older trivia runs keep their original (v1) alias sets")
        return None


def _trivia_info_map(rule, items=None):
    """{qid: {'aliases_norm', 'year_ranges'}} rebuilt from the dataset for grader `rule` ('v1', 'v2' or 'v3')."""
    items = items if items is not None else {it["qid"]: it for it in _DATASET_LOADERS["trivia"]()}
    return {q: {"aliases_norm": trivia_alias_set(it["value"], it["aliases"], it.get("norm_aliases", ()), rule="v1" if rule == "v1" else "v2"),
                "year_ranges": year_ranges([it["value"], *it["aliases"]])} for q, it in items.items()}


def _knowledge_key(task, meta):
    """Key of an item in alias maps and in the judge cache: the TriviaQA question id, or 'popqa:<id>' (ids of the two datasets must never collide)."""
    q = meta.get("qid")
    return None if q is None else (str(q) if task == "trivia" else f"{task}:{q}")


def _keys_for(rows, task, lenient, alias_map, rule=None, judge=None):
    """{id: [key of each sample]} re-parsed from the STORED texts with the CURRENT grader (None = invalid / truncated).
    rule='v1' / 'v3' (trivia): alias_map must then be _trivia_info_map(rule); rule 'v2' / None uses the stored (v2) aliases."""
    out = {}
    for r in rows:
        step = r
        meta = r.get("meta", {})
        info = alias_map.get(_knowledge_key(task, meta)) if (task in ("trivia", "popqa") and alias_map) else None   # (mixed tasks store their v2 alias sets in meta)
        if info is not None and (rule in ("v1", "v3") or meta.get("alias_rule") != ALIAS_RULE):
            al = info["aliases_norm"] if isinstance(info, dict) else info
            rg = info.get("year_ranges", []) if isinstance(info, dict) else []
            step = {**r, "meta": {**meta, "aliases_norm": al, "year_ranges": rg, "grader_rule": rule or "v2"}}
        jk = _knowledge_key(task, meta)
        if judge and task in KNOWLEDGE_TASKS and jk is not None and judge.get(jk):      # answers an LLM judge accepted for this item (see judge_trivia)
            step = {**step, "meta": {**step["meta"], "judge_ok": frozenset(judge[jk])}}
        out[r["id"]] = [None if x["finish"] == "length" else parse_answer(task, x["text"], step, lenient) for x in r["samples"]]
    return out


# ---------------------------------------------------------------------------
# Subcommand: regress -- regression-to-the-mean control for "what happens to the terse unanimous-wrong items under cot?"
# Select items on terse samples 1-8 only; measure their fate on terse samples 9-16 (control: same style, fresh samples) and on cot
# samples (8 of them, same size). The cot effect is the cot fate minus the control fate.
# ---------------------------------------------------------------------------

FATES = ("still_uw", "mixed_wrong", "maj_correct", "low_valid")


def _fate(keys, truth, min_valid=6):
    """Fate of an item judged on a set of (8) samples: unanimous-wrong / not unanimous and not correct / truth is the strict plurality."""
    valid = [k for k in keys if k is not None]
    if len(valid) < min_valid:
        return "low_valid"
    c = Counter(valid)
    if len(c) == 1 and valid[0] != truth:
        return "still_uw"
    nt = c.get(truth, 0)
    if nt > 0 and all(nt > v for k, v in c.items() if k != truth):
        return "maj_correct"
    return "mixed_wrong"


def _selected(keys8, truth):
    """Unanimous-wrong on the selection half: all 8 samples valid, identical, and wrong."""
    return len(keys8) == 8 and all(k is not None for k in keys8) and len(set(keys8)) == 1 and keys8[0] != truth


def split_half_arrays(keys_t, keys_c, truth, ids, half="b"):
    """Per common item: selected?, control fate (terse samples 9-16), cot fate (cot samples 9-16 if half='b', else 1-8)."""
    sel, ctrl, cot = [], [], []
    for i in ids:
        kt, kc = keys_t[i], keys_c[i]
        sel.append(_selected(kt[:8], truth[i]))
        ctrl.append(FATES.index(_fate(kt[8:16], truth[i])))
        cot.append(FATES.index(_fate(kc[8:16] if half == "b" else kc[:8], truth[i])))
    return np.array(sel), np.array(ctrl), np.array(cot)


def regress_stats(sel, ctrl, cot, group_idx, n_boot=1000, seed=0):
    """Fate shares among the selected items for control and cot, and their difference (cot - control), with group-bootstrap CIs
    (groups resampled with replacement; the selection is re-applied inside each resample, so the CI includes selection noise)."""
    ng = int(group_idx.max()) + 1

    def one(w):
        ws = w * sel
        n = ws.sum()
        if n == 0:
            return None
        c = np.array([(ws * (ctrl == k)).sum() / n for k in range(len(FATES))])
        t = np.array([(ws * (cot == k)).sum() / n for k in range(len(FATES))])
        return n, c, t

    pt = one(np.ones(len(sel)))
    if pt is None:
        return None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, ng, size=ng), minlength=ng)[group_idx].astype(float)
        r = one(w)
        if r is not None:
            draws.append(r)
    out = {"n_selected": int(sel.sum()), "fates": list(FATES)}
    for name, arr, j in (("control", None, 1), ("cot", None, 2)):
        out[name] = {f: float(pt[j][k]) for k, f in enumerate(FATES)}
        out[name + "_ci"] = {f: _ci_pair([d[j][k] for d in draws]) for k, f in enumerate(FATES)}
    out["effect"] = {f: float(pt[2][k] - pt[1][k]) for k, f in enumerate(FATES)}
    out["effect_ci"] = {f: _ci_pair([d[2][k] - d[1][k] for d in draws]) for k, f in enumerate(FATES)}
    return out


def _ci_pair(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    return [float("nan")] * 2 if len(v) == 0 else [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def cmd_regress(args):
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    if not loaded:
        print("no runs found")
        return
    alias_map = _maybe_alias_map(loaded)
    runs = {}
    for root, d, cfg, rows in loaded:
        key = (cfg["model"].split("/")[-1], cfg["task"], cfg.get("prompt_style") or "default")
        if key not in runs and cfg.get("k", 16) >= 16:
            runs[key] = (cfg, rows)
    torder = {"code": 0, "strings": 1, "lists": 2, "gsm8k": 3, "trivia": 4, "cruxeval": 5, "popqa": 6}
    pairs = [("default", "cot"), ("direct", "cot"), ("direct_nothink", "direct_think")]      # terse -> cot, and thinking OFF -> ON (same weights)
    results, table = {}, []
    for mode in ("strict", "lenient"):
        print(f"\n=== SPLIT-HALF CONTROL, {mode.upper()} labelling: select unanimous-wrong items on TERSE samples 1-8; fate judged on 8 samples "
              f"(control = terse 9-16, cot = cot 9-16) ===")
        print(f"{'model':8s} {'task':8s} {'pair':22s} {'n_sel':>5s} | {'control (terse 9-16)':^40s} | {'cot (9-16)':^40s} | {'cot - control [95% CI]':^46s}")
        print(f"{'':8s} {'':8s} {'':22s} {'':>5s} | {'STILL':>9s} {'mixed':>9s} {'maj ok':>9s} {'lowval':>9s} | {'STILL':>9s} {'mixed':>9s} {'maj ok':>9s} {'lowval':>9s} | {'d STILL':>22s} {'d maj-correct':>22s}")
        for (m, t) in sorted({(k[0], k[1]) for k in runs}, key=lambda k: (k[0], torder.get(k[1], 9))):
            for s1, s2 in pairs:
                if (m, t, s1) not in runs or (m, t, s2) not in runs:
                    continue
                (cfg_t, rows_t), (cfg_c, rows_c) = runs[(m, t, s1)], runs[(m, t, s2)]
                kt, kc = _keys_for(rows_t, t, mode == "lenient", alias_map), _keys_for(rows_c, t, mode == "lenient", alias_map)
                truth = {r["id"]: r["truth"] for r in rows_t}
                grp = {r["id"]: r["group"] for r in rows_t}
                ids = [i for i in truth if i in kc]
                if len(ids) < 50:
                    continue
                gi = np.unique([grp[i] for i in ids], return_inverse=True)[1]
                res = {}
                for half in ("b", "a"):
                    sel, ctrl, cot = split_half_arrays(kt, kc, truth, ids, half)
                    res[half] = regress_stats(sel, ctrl, cot, gi, n_boot=args.n_boot)
                R = res["b"]
                if R is None:
                    continue
                results[f"{m}|{t}|{s1}->{s2}|{mode}"] = {"headline_cot_9_16": res["b"], "replicate_cot_1_8": res["a"], "n_items": len(ids)}
                f = lambda d: "".join(f"{100 * d[k]:9.1f}%" for k in FATES)
                e1, e2 = R["effect"]["still_uw"], R["effect"]["maj_correct"]
                c1, c2 = R["effect_ci"]["still_uw"], R["effect_ci"]["maj_correct"]
                print(f"{m[:5]:8s} {t:8s} {(s1 + '->' + s2)[:22]:22s} {R['n_selected']:5d} | {f(R['control'])} | {f(R['cot'])} | "
                      f"{100 * e1:+7.1f}pp [{100 * c1[0]:+6.1f},{100 * c1[1]:+6.1f}] {100 * e2:+7.1f}pp [{100 * c2[0]:+6.1f},{100 * c2[1]:+6.1f}]")
                for cat in FATES:
                    table.append({"labelling": mode, "model": m, "task": t, "pair": f"{s1}->{s2}", "n_selected": R["n_selected"], "fate": cat,
                                  "control": R["control"][cat], "cot": R["cot"][cat], "effect": R["effect"][cat],
                                  "effect_lo": R["effect_ci"][cat][0], "effect_hi": R["effect_ci"][cat][1],
                                  "effect_replicate_cot_1_8": res["a"]["effect"][cat] if res["a"] else None})
    if table:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "regression_control.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        json.dump(results, open(os.path.join(args.out, "regression_control.json"), "w"), indent=1)
        print("\nwrote", os.path.join(args.out, "regression_control.csv"), "and .json (the .json also has the replicate using cot samples 1-8)")


# ---------------------------------------------------------------------------
# Subcommand: concentration -- error-concentration metrics (our operationalisation of the 'reasoning concentrates errors' claim):
#  * wrong-answer collision probability: chance that two DIFFERENT samples that are both wrong give the SAME wrong answer
#      = sum_k n_k (n_k - 1) / (n_w (n_w - 1)) over the wrong answers k of an item (unbiased), per item; needs >= 2 wrong samples
#  * number of distinct answers (all valid / wrong only) and its cot / terse ratio
#  * share of items where the majority can flip: (a) halves: plurality of samples 1-8 != plurality of 9-16 (ties count as unstable);
#    (b) margin: top answer leads the runner-up by <= 2 votes; plus the 'diversity can matter' set = non-unanimous items.
# ---------------------------------------------------------------------------

def item_concentration(keys, truth, min_valid=12):
    valid = [k for k in keys if k is not None]
    usable = len(valid) >= min_valid
    wrong = [k for k in valid if k != truth]
    cw = Counter(wrong)
    nw = len(wrong)
    coll = sum(v * (v - 1) for v in cw.values()) / (nw * (nw - 1)) if nw >= 2 else float("nan")
    ca = Counter(valid)
    top = sorted(ca.values(), reverse=True) + [0, 0]
    def plur(ks):
        c = Counter(k for k in ks if k is not None).most_common(2)
        return None if not c or (len(c) > 1 and c[0][1] == c[1][1]) else c[0][0]
    pa, pb = plur(keys[:8]), plur(keys[8:16])
    return {"usable": usable, "n_w": nw, "coll": coll, "d_all": float(len(ca)), "d_wrong": float(len(cw)) if nw >= 1 else float("nan"),
            "mixed": float(len(ca) >= 2), "margin_flip": float(len(ca) >= 2 and top[0] - top[1] <= 2),
            "half_flip": float(pa is None or pb is None or pa != pb), "acc": (1 - nw / len(valid)) if valid else float("nan")}


_CONC_FIELDS = ("d_all", "d_wrong", "coll", "mixed", "margin_flip", "half_flip", "acc")


def concentration_stats(A, B, group_idx, n_boot=1000, seed=0):
    """A = terse arrays, B = cot arrays ({field: np.array over the common items}); ratios / differences with group-bootstrap CIs."""
    ng = int(group_idx.max()) + 1

    def one(w):
        out = {}
        for f in _CONC_FIELDS:
            ok = ~np.isnan(A[f]) & ~np.isnan(B[f])
            ww = w * ok
            a, b = np.where(ok, A[f], 0.0), np.where(ok, B[f], 0.0)       # NaN * 0 would poison the sums
            out[f] = (float((ww * a).sum() / ww.sum()) if ww.sum() > 0 else float("nan"),
                      float((ww * b).sum() / ww.sum()) if ww.sum() > 0 else float("nan"))
        return out

    pt = one(np.ones(len(group_idx)))
    rng = np.random.default_rng(seed)
    draws = [one(np.bincount(rng.integers(0, ng, size=ng), minlength=ng)[group_idx].astype(float)) for _ in range(n_boot)]
    res = {}
    for f in _CONC_FIELDS:
        a, b = pt[f]
        rec = {"terse": a, "cot": b, "diff": b - a, "ratio_cot_over_terse": b / a if a else float("nan"),
               "fold_terse_over_cot": a / b if b else float("nan")}
        rec["diff_ci"] = _ci_pair([d[f][1] - d[f][0] for d in draws])
        rec["ratio_ci"] = _ci_pair([d[f][1] / d[f][0] if d[f][0] else float("nan") for d in draws])
        rec["fold_ci"] = _ci_pair([d[f][0] / d[f][1] if d[f][1] else float("nan") for d in draws])
        res[f] = rec
    return res


ACC_BANDS = (0.25, 0.5, 0.75)
BAND_NAMES = ("acc<25%", "25-50%", "50-75%", "acc>=75%")


def matched_collision(A, B, group_idx, n_boot=1000, seed=0, min_items=20):
    """Difficulty-matched check of the collision result. A / B = terse / cot item arrays ('acc', 'coll'; NaN coll = fewer than 2 wrong samples).
    Items are banded by their sample accuracy (<25, 25-50, 50-75, >=75%).
    (A) matched on difficulty: mean collision of terse items in band b vs of cot items in band b (each style's OWN accuracy band),
        i.e. 'at equal accuracy, are cot's wrong answers more concentrated?'
    (B) same items, banded by their COT accuracy: paired difference (cot - terse) of the item collision within the band.
    Standardized = mean of the band differences over bands with >= min_items items on BOTH sides, weighted by the smaller side's size."""
    nb = len(BAND_NAMES)
    bt, bc = np.digitize(A["acc"], ACC_BANDS), np.digitize(B["acc"], ACC_BANDS)
    ct0, cc0 = np.nan_to_num(A["coll"]), np.nan_to_num(B["coll"])
    okt, okc = ~np.isnan(A["coll"]), ~np.isnan(B["coll"])
    ng = int(group_idx.max()) + 1

    def one(w):
        bands = []
        for b in range(nb):
            mt, mc, mp = (bt == b) & okt, (bc == b) & okc, (bc == b) & okt & okc
            nt, nc, npr = (w * mt).sum(), (w * mc).sum(), (w * mp).sum()
            ma = (w * mt * ct0).sum() / nt if nt > 0 else float("nan")
            mb = (w * mc * cc0).sum() / nc if nc > 0 else float("nan")
            dp = (w * mp * (cc0 - ct0)).sum() / npr if npr > 0 else float("nan")
            bands.append({"n_terse": nt, "coll_terse": ma, "n_cot": nc, "coll_cot": mb, "diff_A": mb - ma if nt > 0 and nc > 0 else float("nan"),
                          "n_pair": npr, "diff_B": dp})
        wa = [(min(x["n_terse"], x["n_cot"]), x["diff_A"]) for x in bands if x["n_terse"] >= min_items and x["n_cot"] >= min_items]
        wbp = [(x["n_pair"], x["diff_B"]) for x in bands if x["n_pair"] >= min_items]
        sa = sum(a * d for a, d in wa) / sum(a for a, _ in wa) if wa else float("nan")
        sb = sum(a * d for a, d in wbp) / sum(a for a, _ in wbp) if wbp else float("nan")
        return bands, sa, sb

    pb, pa, pbb = one(np.ones(len(group_idx)))
    rng = np.random.default_rng(seed)
    draws = [one(np.bincount(rng.integers(0, ng, size=ng), minlength=ng)[group_idx].astype(float)) for _ in range(n_boot)]
    nan2 = [float("nan")] * 2
    out = {"bands": [], "std_A": pa, "std_A_ci": _ci_pair([d[1] for d in draws]) if not np.isnan(pa) else nan2,       # no CI when the point estimate is undefined
           "std_B": pbb, "std_B_ci": _ci_pair([d[2] for d in draws]) if not np.isnan(pbb) else nan2}
    for b in range(nb):
        out["bands"].append({"band": BAND_NAMES[b], **{k: float(v) for k, v in pb[b].items()},
                             "diff_A_ci": _ci_pair([d[0][b]["diff_A"] for d in draws]) if not np.isnan(pb[b]["diff_A"]) else nan2,
                             "diff_B_ci": _ci_pair([d[0][b]["diff_B"] for d in draws]) if not np.isnan(pb[b]["diff_B"]) else nan2})
    return out


def cmd_concentration(args):
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    if not loaded:
        print("no runs found")
        return
    alias_map = _maybe_alias_map(loaded)
    runs = {}
    for root, d, cfg, rows in loaded:
        key = (cfg["model"].split("/")[-1], cfg["task"], cfg.get("prompt_style") or "default")
        runs.setdefault(key, (cfg, rows))
    torder = {"code": 0, "strings": 1, "lists": 2, "gsm8k": 3, "trivia": 4}
    family = {"code": "execution", "strings": "execution", "lists": "execution", "gsm8k": "gsm8k", "trivia": "trivia", "cruxeval": "cruxeval", "popqa": "popqa"}
    table, out_json = [], {}
    for mode in ("strict", "lenient"):
        print(f"\n=== ERROR CONCENTRATION, {mode.upper()} labelling ===")
        stats = {}                                     # (model, task, style) -> {id: item stats}, groups
        for (m, t, s), (cfg, rows) in runs.items():
            keys = _keys_for(rows, t, mode == "lenient", alias_map)
            stats[(m, t, s)] = ({r["id"]: item_concentration(keys[r["id"]], r["truth"], cfg.get("min_valid", 12)) for r in rows},
                                {r["id"]: r["group"] for r in rows})
        print(f"{'model':8s} {'task':8s} {'style':8s} {'items':>5s} {'acc':>5s} | {'wrong-collision':>16s} {'(n items)':>9s} | {'distinct all':>12s} {'distinct wrong':>14s} | {'mixed%':>7s} {'flip(halves)%':>13s} {'flip(margin<=2)%':>16s}")
        for (m, t, s) in sorted(stats, key=lambda k: (k[0], torder.get(k[1], 9), ["default", "direct", "cot"].index(k[2]) if k[2] in ("default", "direct", "cot") else 9)):
            it = [v for v in stats[(m, t, s)][0].values() if v["usable"]]
            if not it:
                continue
            col = [v["coll"] for v in it if not np.isnan(v["coll"])]
            dw = [v["d_wrong"] for v in it if not np.isnan(v["d_wrong"])]
            print(f"{m[:5]:8s} {t:8s} {s:8s} {len(it):5d} {np.mean([v['acc'] for v in it]):5.2f} | {np.mean(col) if col else float('nan'):16.3f} {len(col):9d} | "
                  f"{np.mean([v['d_all'] for v in it]):12.2f} {np.mean(dw) if dw else float('nan'):14.2f} | {100 * np.mean([v['mixed'] for v in it]):7.1f} "
                  f"{100 * np.mean([v['half_flip'] for v in it]):13.1f} {100 * np.mean([v['margin_flip'] for v in it]):16.1f}")
        print(f"\nPAIRED terse -> cot on the same items ({mode}); wrong-collision / distinct-wrong use items with >=2 / >=1 wrong samples in BOTH styles. "
              f"fold = terse / cot.")
        hdr = (f"{'scope':26s} {'pair':12s} {'items':>5s} | {'d(coll)=cot-terse [CI]':>28s} | {'distinct all cot/terse [CI]':>28s} | {'distinct wrong cot/terse [CI]':>30s} | "
               f"{'mixed-set fold (our approx.)':>30s} | {'flip(halves) terse->cot':>24s}")
        print(hdr)
        groups_for = {}
        for (m, t, s) in stats:
            groups_for.setdefault((m, family[t]), set()).add(t)
        matched_inputs = []
        scopes = [((m, t), [t], f"{m[:5]} {t}") for (m, t) in sorted({(k[0], k[1]) for k in stats}, key=lambda k: (k[0], torder.get(k[1], 9)))]
        scopes += [((m, fam), sorted(ts), f"{m[:5]} {fam} (pooled)") for (m, fam), ts in sorted(groups_for.items()) if len(ts) > 1]
        for (m, tag), ts, label in scopes:
            for s1 in ("default", "direct"):
                present = [t for t in ts if (m, t, s1) in stats and (m, t, "cot") in stats]
                if not present:
                    continue
                A = {f: [] for f in _CONC_FIELDS}
                B = {f: [] for f in _CONC_FIELDS}
                gidx = []
                for t in present:
                    st1, g1 = stats[(m, t, s1)]
                    st2, _ = stats[(m, t, "cot")]
                    for i, v1 in st1.items():
                        v2 = st2.get(i)
                        if v2 is None or not (v1["usable"] and v2["usable"]):
                            continue
                        for f in _CONC_FIELDS:
                            A[f].append(v1[f]); B[f].append(v2[f])
                        gidx.append(f"{t}:{g1[i]}")
                if len(gidx) < 50:
                    continue
                A = {f: np.array(v, dtype=float) for f, v in A.items()}
                B = {f: np.array(v, dtype=float) for f, v in B.items()}
                gi = np.unique(gidx, return_inverse=True)[1]
                R = concentration_stats(A, B, gi, n_boot=args.n_boot)
                matched_inputs.append((label, s1, A, B, gi, m))
                out_json[f"{m}|{label}|{s1}->cot|{mode}"] = {"n_items": len(gidx), **R}
                c, da, dw, mx, fh = R["coll"], R["d_all"], R["d_wrong"], R["mixed"], R["half_flip"]
                print(f"{label:26s} {s1 + '->cot':12s} {len(gidx):5d} | {c['diff']:+7.3f} [{c['diff_ci'][0]:+6.3f},{c['diff_ci'][1]:+6.3f}] ({c['terse']:.2f}->{c['cot']:.2f}) | "
                      f"{da['ratio_cot_over_terse']:6.2f} [{da['ratio_ci'][0]:5.2f},{da['ratio_ci'][1]:5.2f}] | {dw['ratio_cot_over_terse']:7.2f} [{dw['ratio_ci'][0]:5.2f},{dw['ratio_ci'][1]:5.2f}] | "
                      f"{mx['fold_terse_over_cot']:6.2f}x [{mx['fold_ci'][0]:5.2f},{mx['fold_ci'][1]:5.2f}]".rjust(30) + f" | {100 * fh['terse']:9.1f}% -> {100 * fh['cot']:5.1f}%")
                for f in _CONC_FIELDS:
                    table.append({"labelling": mode, "model": m, "scope": label, "pair": f"{s1}->cot", "n_items": len(gidx), "metric": f,
                                  "terse": R[f]["terse"], "cot": R[f]["cot"], "diff": R[f]["diff"], "diff_lo": R[f]["diff_ci"][0], "diff_hi": R[f]["diff_ci"][1],
                                  "ratio_cot_over_terse": R[f]["ratio_cot_over_terse"], "ratio_lo": R[f]["ratio_ci"][0], "ratio_hi": R[f]["ratio_ci"][1],
                                  "fold_terse_over_cot": R[f]["fold_terse_over_cot"], "fold_lo": R[f]["fold_ci"][0], "fold_hi": R[f]["fold_ci"][1],
                                  "definition": "our approximation" if f in ("mixed", "margin_flip", "half_flip") else "as defined in the header comment"})
        print("  'mixed-set fold' = share of non-unanimous items, terse / cot. OUR APPROXIMATION of the 'set where diversity can change the outcome'"
              " (the published abstract does not define that set); the 'flip' columns are our approximation too.")
        print(f"\nDIFFICULTY-MATCHED collision check ({mode}): is cot's concentration just 'the remaining errors are the hardest items'?")
        print("  (A) terse items vs cot items IN THE SAME ACCURACY BAND (each style's own accuracy);  (B) same items, banded by their cot accuracy, paired difference.")
        for label, s1, A, B, gi, m in matched_inputs:
            M = matched_collision(A, B, gi, n_boot=args.n_boot)
            out_json[f"{m}|{label}|{s1}->cot|{mode}|matched"] = M
            print(f"\n  {label}  {s1}->cot")
            print(f"    {'accuracy band':14s} | {'(A) terse n':>11s} {'coll':>6s} | {'cot n':>6s} {'coll':>6s} | {'diff cot-terse [CI]':>26s} | {'(B) paired n':>12s} {'diff [CI]':>26s}")
            for b in M["bands"]:
                fa = f"{b['diff_A']:+.3f} [{b['diff_A_ci'][0]:+.3f},{b['diff_A_ci'][1]:+.3f}]" if b["n_terse"] >= 20 and b["n_cot"] >= 20 else "(<20 items)"
                fb = f"{b['diff_B']:+.3f} [{b['diff_B_ci'][0]:+.3f},{b['diff_B_ci'][1]:+.3f}]" if b["n_pair"] >= 20 else "(<20 items)"
                print(f"    {b['band']:14s} | {b['n_terse']:11.0f} {b['coll_terse']:6.2f} | {b['n_cot']:6.0f} {b['coll_cot']:6.2f} | {fa:>26s} | {b['n_pair']:12.0f} {fb:>26s}")
            def verdict(v, ci):
                return "n/a" if np.isnan(v) else ("cot MORE concentrated at matched difficulty" if ci[0] > 0 else
                                                  "cot LESS concentrated (more dispersed) at matched difficulty" if ci[1] < 0 else "no difference at matched difficulty")
            if np.isnan(M["std_A"]) or np.isnan(M["std_B"]):
                print("    (a standardized estimate is n/a where no accuracy band has >= 20 items on both sides)")
            print(f"    standardized: (A) {M['std_A']:+.3f} [{M['std_A_ci'][0]:+.3f},{M['std_A_ci'][1]:+.3f}] -> {verdict(M['std_A'], M['std_A_ci'])};  "
                  f"(B) {M['std_B']:+.3f} [{M['std_B_ci'][0]:+.3f},{M['std_B_ci'][1]:+.3f}] -> {verdict(M['std_B'], M['std_B_ci'])}")
    if table:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "concentration.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        json.dump(out_json, open(os.path.join(args.out, "concentration.json"), "w"), indent=1)
        print("\nwrote", os.path.join(args.out, "concentration.csv"), "and .json")


# ---------------------------------------------------------------------------
# Subcommand: killer -- does the probe score predict "cot will NOT fix this unanimous error"?
# Population: items that are unanimous-wrong under the TERSE style (and have hidden states / out-of-fold scores).
# Outcome (from the cot run on the SAME items): FIXED = the truth is the strict plurality of the valid cot samples; NOT FIXED = otherwise
# (still unanimous-wrong, or a wrong / tied plurality). Items with < min_valid valid cot samples are excluded (outcome unknown).
# Score: the out-of-fold probe score (and the placebo / text / output-baseline scores as controls). AUROC is for the positive class NOT FIXED:
#   > 0.5: a higher score goes with 'cot will not fix it';  < 0.5: a LOWER score (less decodable error) goes with 'cot will not fix it'.
# ---------------------------------------------------------------------------

KILLER_SCORES = [("probe (unanimous-only fit)", "real_post_linear_unanonly"), ("probe (all-steps fit)", "real_post_linear_all"),
                 ("probe (pre-answer)", "real_pre_linear_unanonly"), ("PLACEBO probe", "placebo_post_linear_unanonly"),
                 ("PLACEBO probe (all-steps fit)", "placebo_post_linear_all"), ("TEXT TF-IDF", "text_post_tfidf_unanonly"),
                 ("OUTPUT length + log-prob", "output_len_logprob_unanonly"), ("OUTPUT answer length", "output_length_unanonly"),
                 ("OUTPUT log-prob", "output_neg_logprob_unanonly")]


def cot_outcome(keys, truth, min_valid=12):
    """'fixed' / 'not_fixed' / None (too few valid cot samples) for one item."""
    valid = [k for k in keys if k is not None]
    if len(valid) < min_valid:
        return None
    c = Counter(valid)
    nt = c.get(truth, 0)
    return "fixed" if nt > 0 and all(nt > v for k, v in c.items() if k != truth) else "not_fixed"


def killer_stats(y, scores, groups, n_boot=1000, min_class=5, ref="probe (unanimous-only fit)"):
    """y = 1 for NOT FIXED. Per score: AUROC (+ group-bootstrap CI) and the paired AUROC difference to `ref`."""
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    out = {"n": int(len(y)), "n_not_fixed": n1, "n_fixed": n0, "scores": {}}
    ok = n1 >= min_class and n0 >= min_class
    for name, s in scores.items():
        rec = {"auroc": auroc(y, s) if ok else float("nan"), "mean_fixed": float(np.mean(s[y == 0])) if n0 else float("nan"),
               "mean_not_fixed": float(np.mean(s[y == 1])) if n1 else float("nan")}
        rec["auroc_ci"] = group_bootstrap(y, s, groups, auroc, n_boot=n_boot) if ok else [float("nan")] * 2
        if ok and ref in scores and name != ref:
            rec["auroc_diff_vs_ref"] = auroc(y, scores[ref]) - rec["auroc"]
            rec["auroc_diff_vs_ref_ci"] = group_bootstrap_diff(y, scores[ref], s, groups, auroc, n_boot=n_boot)
        out["scores"][name] = rec
    return out


def cmd_killer(args):
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    alias_map = _maybe_alias_map(loaded)
    runs = {}
    for root, d, cfg, rows in loaded:
        runs.setdefault((cfg["model"].split("/")[-1], cfg["task"], cfg.get("prompt_style") or "default"), (d, cfg, rows))
    results, table = {}, []
    for (m, t, s1), (d, cfg_t, rows_t) in sorted(runs.items(), key=lambda kv: kv[0]):
        if s1 == "cot" or (m, t, "cot") not in runs:
            continue
        ar = analysis_rows(rows_t)
        oof = load_oof(d, [r["id"] for r in ar], rows_signature(ar))
        if oof is None:
            print(f"{m} {t} {s1}: no oof_scores.npz in {d} -> run `analyze` first")
            continue
        _, cfg_c, rows_c = runs[(m, t, "cot")]
        truth = {r["id"]: r["truth"] for r in rows_c}
        for mode in ("strict", "lenient"):
            keys_c = _keys_for(rows_c, t, mode == "lenient", alias_map)
            idx, y = [], []
            for i, (rid, c) in enumerate(zip(oof["ids"], oof["cat"])):
                if c != "unan_wrong" or rid not in keys_c:
                    continue
                oc = cot_outcome(keys_c[rid], truth[rid], cfg_c.get("min_valid", 12))
                if oc is not None:
                    idx.append(i)
                    y.append(1 if oc == "not_fixed" else 0)
            idx, y = np.array(idx, dtype=int), np.array(y)
            if len(idx) < 10:
                continue
            sc = {name: oof["scores"][key][idx] for name, key in KILLER_SCORES if key in oof["scores"]}
            R = killer_stats(y, sc, oof["groups"][idx], n_boot=args.n_boot)
            results[f"{m}|{t}|{s1}->cot|{mode}"] = R
            for name, r in R["scores"].items():
                table.append({"labelling": mode, "model": m, "task": t, "pair": f"{s1}->cot", "n": R["n"], "n_fixed": R["n_fixed"], "n_not_fixed": R["n_not_fixed"],
                              "score": name, "auroc_not_fixed": r["auroc"], "ci_lo": r["auroc_ci"][0], "ci_hi": r["auroc_ci"][1],
                              "diff_probe_minus_this": r.get("auroc_diff_vs_ref"), "diff_lo": (r.get("auroc_diff_vs_ref_ci") or [None, None])[0],
                              "diff_hi": (r.get("auroc_diff_vs_ref_ci") or [None, None])[1]})
    if not results:
        print("killer: nothing to do (need a terse run with oof_scores.npz and a cot run on the same items)")
        return
    for mode in ("strict", "lenient"):
        print(f"\n=== KILLER TEST ({mode} parsing of the cot samples): among terse-unanimous-wrong items, does the out-of-fold score predict 'cot will NOT fix it'? ===")
        print("AUROC for the positive class NOT FIXED. > 0.5: higher score <-> not fixed;  < 0.5: LOWER score (less decodable) <-> not fixed.  CI = group bootstrap.")
        for key, R in results.items():
            if not key.endswith(mode):
                continue
            m, t, pair, _ = key.split("|")
            print(f"\n  {m} / {t} / {pair}: {R['n']} items, {R['n_fixed']} fixed by cot, {R['n_not_fixed']} NOT fixed ({100 * R['n_not_fixed'] / R['n']:.0f}%)")
            if min(R["n_fixed"], R["n_not_fixed"]) < 5:
                print("    (fewer than 5 items in one class: AUROC not computed)")
                continue
            print(f"    {'score':32s} {'AUROC [95% CI]':>24s} {'probe - this [CI]':>26s}   mean score fixed / not fixed")
            for name, r in R["scores"].items():
                d = r.get("auroc_diff_vs_ref")
                ds = f"{d:+.3f} [{r['auroc_diff_vs_ref_ci'][0]:+.3f},{r['auroc_diff_vs_ref_ci'][1]:+.3f}]" if d is not None else ""
                print(f"    {name:32s} {r['auroc']:.3f} [{r['auroc_ci'][0]:.3f},{r['auroc_ci'][1]:.3f}] {ds:>26s}   {r['mean_fixed']:.3f} / {r['mean_not_fixed']:.3f}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "killer_test.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    json.dump(results, open(os.path.join(args.out, "killer_test.json"), "w"), indent=1)
    print("\nwrote", os.path.join(args.out, "killer_test.csv"), "and .json")


# ===========================================================================
# PHASE 0 commands (CPU, existing data): audit_trivia / grader_sensitivity / judge_trivia, abstain, ksens, taxonomy, probemetrics
# ===========================================================================

def _terse_cot_pairs(loaded):
    """[(model, task, terse_style, (dir, cfg, rows), (dir, cfg, rows))] for every terse run (default / direct) that has a cot run."""
    runs = {}
    for root, d, cfg, rows in loaded:
        runs.setdefault((cfg["model"].split("/")[-1], cfg["task"], cfg.get("prompt_style") or "default"), (d, cfg, rows))
    order = {"code": 0, "strings": 1, "lists": 2, "cruxeval": 3, "gsm8k": 4, "trivia": 5, "popqa": 6}
    return [(m, t, s, runs[(m, t, s)], runs[(m, t, "cot")]) for (m, t, s) in sorted(runs, key=lambda k: (k[0], order.get(k[1], 9), k[2]))
            if s in ("default", "direct") and (m, t, "cot") in runs]


def item_vote(keys, truth):
    """Vote summary of one item's samples: majority key, strict-plurality correctness, margin and normalized entropy of the answer distribution."""
    valid = [k for k in keys if k is not None]
    n = len(valid)
    if n == 0:
        return {"n_valid": 0, "key": None, "share": float("nan"), "margin": float("nan"), "entropy": float("nan"), "correct": False}
    c = Counter(valid).most_common(2) + [(None, 0)]
    top1, top2 = c[0][1], c[1][1]
    ps = np.array(list(Counter(valid).values()), dtype=float) / n
    H = float(-(ps * np.log(ps)).sum() / np.log(n)) if n > 1 else 0.0
    return {"n_valid": n, "key": c[0][0], "share": top1 / n, "margin": (top1 - top2) / n, "entropy": H,
            "correct": bool(c[0][0] == truth and top1 > top2)}


# ---------------- trivia grader audit ----------------

def _wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def _trivia_audit_pool(loaded, alias_map):
    """Per trivia pair: item dicts for the three audit strata (graded WRONG items only)."""
    pool = []
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in _terse_cot_pairs(loaded):
        if t not in ("trivia", "popqa"):
            continue
        kt, kc = _keys_for(rows_t, t, False, alias_map), _keys_for(rows_c, t, False, alias_map)
        byid_c = {r["id"]: r for r in rows_c}
        for r in rows_t:
            if r["id"] not in byid_c:
                continue
            vt, vc = item_vote(kt[r["id"]], r["truth"]), item_vote(kc[r["id"]], r["truth"])
            if vt["n_valid"] < 12 or vt["correct"] or vt["key"] == r["truth"]:
                continue                                              # only items our grader called WRONG (a vote TIE whose displayed answer is the gold is not 'wrong')
            uw = vt["share"] == 1.0
            cot_ok = vc["n_valid"] >= 12
            pool.append({"model": m, "task": t, "terse_style": s1, "row": r, "cot_row": byid_c[r["id"]], "vt": vt, "vc": vc, "keys_t": kt[r["id"]],
                         "terse_uw": uw, "cot_persists": uw and cot_ok and not vc["correct"]})
    return pool


def _example_text(row, key, n=160):
    for x in row["samples"]:
        if x["key"] == key or key is None:
            return " ".join(x["text"].split())[:n]
    return ""


def out_q(r):
    return r["user"].split(chr(10))[0].replace("Question:", "").strip()


def cmd_audit_trivia(args):
    """150 trivia items our grader called WRONG, for hand labelling (correct / incorrect / ambiguous). Strata: terse-unanimous-wrong,
    cot-persisting (terse-unanimous-wrong AND still not majority-correct under cot), random wrong (terse majority wrong)."""
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    alias_map = _maybe_alias_map(loaded)
    raw = {it["qid"]: it for it in _DATASET_LOADERS["trivia"]()} if any(c["task"] == "trivia" for _, _, c, _ in loaded) else {}
    pool = _trivia_audit_pool(loaded, alias_map)
    if not pool:
        print("no trivia pairs found")
        return
    rng = np.random.default_rng(args.seed)
    strata = [("terse_unanimous_wrong", lambda p: p["terse_uw"]), ("cot_persisting", lambda p: p["cot_persists"]), ("random_wrong", lambda p: True)]
    per = args.n_audit // len(strata)
    chosen, seen = [], set()
    models = sorted({p["model"] for p in pool})
    for name, cond in strata:
        got = []
        for mi, m in enumerate(models):
            cand = [p for p in pool if p["model"] == m and cond(p) and (p["model"], p["row"]["id"]) not in seen]
            want = per // len(models) + (per % len(models) if mi == 0 else 0)
            idx = rng.permutation(len(cand))[:want]
            got += [cand[i] for i in idx]
        if len(got) < per:                                            # fill from other models if one is short
            rest = [p for p in pool if cond(p) and (p["model"], p["row"]["id"]) not in seen and p not in got]
            got += [rest[i] for i in rng.permutation(len(rest))[:per - len(got)]]
        for p in got:
            seen.add((p["model"], p["row"]["id"]))
            chosen.append((name, p))
    out_rows = []
    for name, p in chosen:
        r, meta = p["row"], p["row"].get("meta", {})
        it = raw.get(meta.get("qid"), {})
        out_rows.append({"stratum": name, "model": p["model"], "task": p["task"], "item_id": r["id"],
                         "question": r["user"].split(chr(10))[0].replace("Question:", "").strip(),
                         "gold_value": meta.get("value", ""), "gold_aliases_raw": " | ".join(it.get("aliases", [])[:15]),
                         "n_aliases_accepted": len(meta.get("aliases_norm", [])),
                         "terse_answer_example": _example_text(r, p["vt"]["key"]), "terse_answer_normalized": p["vt"]["key"],
                         "terse_vote_share": round(p["vt"]["share"], 3),
                         "terse_vote_distribution": "; ".join(f"{k}: {v}" for k, v in Counter(k for k in p["keys_t"] if k is not None).most_common(4)),
                         "answer_graded_wrong": "yes", "time_dependent": time_dependent(out_q(r)),
                         "cot_majority_normalized": p["vc"]["key"], "cot_vote_share": round(p["vc"]["share"], 3),
                         "cot_answer_example": _example_text(p["cot_row"], p["vc"]["key"], 200), "grader_verdict": "wrong",
                         "hand_label": "", "llm_judge": "", "notes": ""})
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "trivia_audit.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(args.out, "trivia_audit_README.txt"), "w", encoding="utf-8") as fh:
        fh.write("Fill `hand_label` with exactly one of: correct / incorrect / ambiguous.\n"
                 "  correct   = the model's answer IS a right answer to the question although our alias match called it wrong (grader false negative)\n"
                 "  incorrect = the model's answer is wrong\n  ambiguous = defensible either way (too general / too specific / question ill-posed)\n"
                 "Then run:  python exp1.py grader_sensitivity --roots <runs> --labels trivia_audit.csv --out <dir>\n"
                 "Strata: terse_unanimous_wrong, cot_persisting (still not majority-correct under cot), random_wrong (terse majority graded wrong).\n")
    print(f"wrote {path}: {len(out_rows)} items, by stratum {dict(Counter(r['stratum'] for r in out_rows))}, by model {dict(Counter(r['model'] for r in out_rows))}")


def _grader_effect(n_items, n_uw, n_fixed, r):
    """Main trivia numbers if a share r of the terse-unanimous-wrong items were really CORRECT answers (grader false negatives).
    Such items get the same correct answer under cot, so they sit in the 'not fixed' group: they leave the denominator, not the numerator."""
    n_true = n_uw * (1 - r)
    return {"uw_share": n_true / n_items, "fix_rate": n_fixed / n_true if n_true > 0 else float("nan"), "n_true_uw": n_true}


_NUMWORDS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), range(21)))


def _stem(tok):
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("ses", "xes", "ches", "shes")) and len(tok) > 4:
        return tok[:-2]
    return tok[:-1] if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3 else tok


def cheap_variants(answer_norm, aliases_norm):
    """Which cheap word-level rules WOULD accept an answer v3 rejects (information only, none is part of any grader): singular/plural, number words <-> digits,
    answer contained in the gold ('Helen' in 'Helen of Troy', at least 4 characters)."""
    plural = number = reverse = False
    a_words = answer_norm.split()
    for al in aliases_norm:
        l_words = al.split()
        if answer_norm != al:
            plural = plural or [_stem(t) for t in a_words] == [_stem(t) for t in l_words]
            number = number or [str(_NUMWORDS.get(t, t)) for t in a_words] == [str(_NUMWORDS.get(t, t)) for t in l_words]
            reverse = reverse or (len(answer_norm) >= 4 and f" {answer_norm} " in f" {al} ")
    return {"plural": plural, "number": number, "reverse_containment": reverse}


def _audit_verdicts(row, meta_by, infos):
    """Verdict of each grader version on the DISPLAYED answer of an audit row (its normalized key)."""
    run_row = meta_by.get((row["model"], row["item_id"]))
    key = row.get("terse_answer_normalized", "")
    if run_row is None:
        return None
    truth, qid = run_row["truth"], run_row["meta"].get("qid")
    v2set = set(run_row["meta"]["aliases_norm"])
    v1set = set(infos["v1"][qid]["aliases_norm"]) if qid in infos["v1"] else v2set
    rg = infos["v3"].get(qid, {}).get("year_ranges", [])
    return {"v1": key == truth or key in v1set, "v2": key == truth or key in v2set,
            "v3": key == truth or key in v2set or trivia_v3_accepts(key, v2set, rg), "echo": key == "short answer", "truth": truth}


def cmd_grader_sensitivity(args):
    """Grader false negatives. WITH hand labels (--labels CSV): false-negative rate per stratum and per model (Wilson intervals), split into
    (a) vote-tie artefacts (the displayed answer is already accepted: not a grader error), (b) echoed '<short answer>' placeholders (a PARSER issue),
    (c) real matching false negatives; and the verdict of grader versions v1 / v2 / v3 on every labelled row (how many false negatives each fixes, how many truly
    wrong answers each would wrongly accept). WITHOUT labels: how many audit rows v3 would flip, and the effect of an ASSUMED false-negative rate."""
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    alias_map = _maybe_alias_map(loaded)
    items = {it["qid"]: it for it in _DATASET_LOADERS["trivia"]()}
    infos = {r_: _trivia_info_map(r_, items) for r_ in ("v1", "v3")}
    meta_by = {(cfg["model"].split("/")[-1], r["id"]): r for _, _, cfg, rows in loaded if cfg["task"] == "trivia" for r in rows}
    fn, fn_by_model, verdict_rows = {}, {}, []
    lab, elig, cot_fixed_by = [], [], {}
    if args.labels:
        lab = [r for r in csv.DictReader(open(args.labels, encoding="utf-8-sig")) if (r.get("hand_label") or "").strip()]
        print(f"hand labels: {len(lab)} audit rows")
        for r in lab:
            v = _audit_verdicts(r, meta_by, {"v1": infos["v1"], "v3": infos["v3"]})
            r["_v"] = v
            r["_lab"] = r["hand_label"].strip().lower()
            r["_td"] = time_dependent(r.get("question", ""))
            r["_kind"] = "unknown" if v is None else "tie artefact (displayed answer already accepted)" if v["v2"] else "echoed placeholder (parser)" if v["echo"] else "matching"
        print("  rows by kind:", dict(Counter(r["_kind"] for r in lab)))
        elig = [r for r in lab if not r["_kind"].startswith("tie")]
        print(f"  {len(lab) - len(elig)} tie-artefact rows are EXCLUDED from the false-negative rates below (their displayed answer was never graded wrong)")

        def rate(g):
            k, a_ = sum(r["_lab"] == "correct" for r in g), sum(r["_lab"] == "ambiguous" for r in g)
            return {"n": len(g), "fn": k / len(g), "fn_ci": _wilson(k, len(g)), "fn_incl_ambiguous": (k + a_) / len(g), "fn_amb_ci": _wilson(k + a_, len(g)),
                    "n_correct": k, "n_ambiguous": a_, "n_echo": sum(r["_lab"] == "correct" and r["_kind"].startswith("echoed") for r in g),
                    "n_matching": sum(r["_lab"] == "correct" and r["_kind"] == "matching" for r in g)}
        print(f"\n  {'stratum':24s} {'model':22s} {'n':>3s} {'FN rate [95% CI]':>22s} {'incl. ambiguous':>16s} | of the FN: parser (echo) / matching")
        for stratum in sorted({r["stratum"] for r in elig}):
            for model in (None,) + tuple(sorted({r["model"] for r in elig})):
                g = [r for r in elig if r["stratum"] == stratum and (model is None or r["model"] == model)]
                if not g:
                    continue
                q = rate(g)
                (fn if model is None else fn_by_model.setdefault(stratum, {}))[stratum if model is None else model] = q
                print(f"  {stratum:24s} {(model or 'both'):22s} {q['n']:3d} {100 * q['fn']:5.1f}% [{100 * q['fn_ci'][0]:4.1f},{100 * q['fn_ci'][1]:4.1f}] {100 * q['fn_incl_ambiguous']:15.1f}% | {q['n_echo']} / {q['n_matching']}")
        allm = rate(elig)
        print(f"  {'ALL':24s} {'both':22s} {allm['n']:3d} {100 * allm['fn']:5.1f}% [{100 * allm['fn_ci'][0]:4.1f},{100 * allm['fn_ci'][1]:4.1f}]")
        for model in sorted({r["model"] for r in elig}):
            q = rate([r for r in elig if r["model"] == model])
            print(f"  {'ALL':24s} {model:22s} {q['n']:3d} {100 * q['fn']:5.1f}% [{100 * q['fn_ci'][0]:4.1f},{100 * q['fn_ci'][1]:4.1f}]")
        # grader versions on the labelled rows
        print("\n  GRADER VERSIONS on the labelled rows (v1 = original exact match, v2 = main grader, v3 = v2 + whole-word containment + year range):")
        print(f"  {'version':8s} {'fixes (label=correct) of':>26s} {'wrongly accepts (label=incorrect) of':>40s} {'ambiguous accepted':>20s}")
        nc = [r for r in elig if r["_lab"] == "correct"]
        ni = [r for r in elig if r["_lab"] == "incorrect"]
        na = [r for r in elig if r["_lab"] == "ambiguous"]
        ev = {}
        for ver in ("v1", "v2", "v3"):
            fx = [r for r in nc if r["_v"] and r["_v"][ver]]
            wa = [r for r in ni if r["_v"] and r["_v"][ver]]
            am = [r for r in na if r["_v"] and r["_v"][ver]]
            ev[ver] = {"fixes": len(fx), "of_correct": len(nc), "wrongly_accepts": len(wa), "of_incorrect": len(ni), "ambiguous_accepted": len(am)}
            print(f"  {ver:8s} {len(fx):10d} / {len(nc):<14d} {len(wa):22d} / {len(ni):<15d} {len(am):10d} / {len(na)}")
        fx3 = [r for r in nc if r["_v"] and r["_v"]["v3"]]
        wa3 = [r for r in ni if r["_v"] and r["_v"]["v3"]]
        nfx3 = [r for r in nc if not (r["_v"] and r["_v"]["v3"])]
        for title, g in (("v3 WRONGLY ACCEPTS (labelled incorrect)", wa3), ("false negatives v3 still MISSES (labelled correct)", nfx3)):
            print(f"\n  {title}: {len(g)}")
            for r in g[:25]:
                print(f"    [{r['model'][:5]} {r['stratum'][:14]}] {r['question'][:60]} | gold: {r['gold_value']} | answer: {r['terse_answer_example'][:60]}")
        print("\n  v3 by model (fixes of the 'correct' rows / wrongly accepts of the 'incorrect' rows):")
        for model in sorted({r["model"] for r in elig}):
            c_, i_ = [r for r in nc if r["model"] == model], [r for r in ni if r["model"] == model]
            print(f"    {model:22s} fixes {sum(bool(r['_v'] and r['_v']['v3']) for r in c_)}/{len(c_)}   wrongly accepts {sum(bool(r['_v'] and r['_v']['v3']) for r in i_)}/{len(i_)}")
        # residual misses: would any cheap word-level rule catch them, and what would it wrongly accept? (information only)
        def cv(r):
            rr = meta_by.get((r["model"], r["item_id"]))
            return cheap_variants(r["terse_answer_normalized"], rr["meta"]["aliases_norm"]) if rr else {}
        print(f"\n  CHEAP-RULE CANDIDATES on the {len(nfx3)} false negatives v3 still misses (and on the 'incorrect' rows, to price the false accepts):")
        for rule in ("plural", "number", "reverse_containment"):
            caught = sum(bool(cv(r).get(rule)) for r in nfx3)
            wrong = sum(bool(cv(r).get(rule)) for r in ni)
            print(f"    {rule:20s} would catch {caught} of the {len(nfx3)} remaining misses; would wrongly accept {wrong} of the {len(ni)} 'incorrect' rows")
        fn_time = [r for r in elig if r["_td"]]
        print(f"\n  time-dependent questions among the labelled rows: {len(fn_time)}; labelled correct among them: {sum(r['_lab'] == 'correct' for r in fn_time)}")
        verdict_rows = ev
    else:
        rows_ = list(csv.DictReader(open(os.path.join(args.out, "trivia_audit.csv"), encoding="utf-8-sig"))) if os.path.exists(os.path.join(args.out, "trivia_audit.csv")) else []
        flips = Counter()
        for r in rows_:
            v = _audit_verdicts(r, meta_by, {"v1": infos["v1"], "v3": infos["v3"]})
            if v and v["v3"] and not v["v2"]:
                flips[(r["stratum"], r["model"])] += 1
        if rows_:
            print("no labels given: audit rows (all graded wrong by v2) that v3 would ACCEPT:", dict(flips) or "none")
    rows = []
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in _terse_cot_pairs(loaded):
        if t not in ("trivia", "popqa"):
            continue
        kt, kc = _keys_for(rows_t, t, False, alias_map), _keys_for(rows_c, t, False, alias_map)
        cmap = {r["id"]: r for r in rows_c}
        n_items = n_uw = n_fixed = 0
        for r in rows_t:
            if r["id"] not in cmap:
                continue
            vt, vc = item_vote(kt[r["id"]], r["truth"]), item_vote(kc[r["id"]], r["truth"])
            n_items += 1
            cot_fixed_by[(m, r["id"])] = bool(vc["n_valid"] >= 12 and vc["correct"])
            if vt["n_valid"] >= 12 and vt["share"] == 1.0 and not vt["correct"]:
                n_uw += 1
                n_fixed += int(vc["n_valid"] >= 12 and vc["correct"])
        rows.append((m, t, s1, n_items, n_uw, n_fixed))
    print(f"\nEFFECT OF GRADER FALSE NEGATIVES on the main {'(measured rate, per model)' if fn_by_model.get('terse_unanimous_wrong') else '(ASSUMED rates, no hand labels yet)'} trivia numbers")
    print(f"  {'model':24s} {'task':7s} {'terse':8s} {'assumed FN rate among terse-UW':>30s} | {'unan-wrong share':>16s} {'cot fix rate':>13s}")
    for m, t, s1, n_items, n_uw, n_fixed in rows:
        meas = (fn_by_model.get("terse_unanimous_wrong") or {}).get(m)
        for r in ([meas["fn"]] if meas else [0.0, 0.1, 0.2, 0.3]):
            e = _grader_effect(n_items, n_uw, n_fixed, r)
            print(f"  {m:24s} {t:7s} {s1:8s} {100 * r:29.0f}% | {100 * e['uw_share']:15.1f}% {100 * e['fix_rate']:12.1f}%")
    corrected = {}
    if elig and rows:
        rng_ = np.random.default_rng(0)
        print("\nHAND-LABEL-CORRECTED ESTIMATE (no GPU). The terse-unanimous-wrong (UW) items split into those cot fixed and those it did not; a share s_f / s_nf of each group is really "
              "CORRECT (grader false negatives, from the labelled rows of the same model: s_nf from the cot-persisting rows + the not-fixed rows of the terse-UW stratum, s_f from the "
              "fixed rows of the terse-UW stratum). Corrected cot-fix share = f(1-s_f) / [f(1-s_f) + (1-f)(1-s_nf)]; corrected UW rate = observed rate x that denominator. "
              "Intervals: Monte Carlo over Beta posteriors of f, s_f, s_nf and the observed rate (20,000 draws).")
        print(f"  {'model':22s} {'ambiguous counted as':20s} {'n_f (fixed) rows':>16s} {'n_nf rows':>10s} | {'UW rate observed':>17s} {'corrected [95%]':>22s} | {'cot-fix share observed':>22s} {'corrected [95%]':>22s}")
        for amb in (False, True):
            for m, t, s1, n_items, n_uw, n_fixed in rows:
                if t != "trivia":
                    continue
                per = [r for r in elig if r["model"] == m]
                nf_rows = [r for r in per if r["stratum"] == "cot_persisting" or (r["stratum"] == "terse_unanimous_wrong" and not cot_fixed_by.get((m, r["item_id"]), False))]
                f_rows = [r for r in per if r["stratum"] == "terse_unanimous_wrong" and cot_fixed_by.get((m, r["item_id"]), False)]
                isc = lambda r: r["_lab"] == "correct" or (amb and r["_lab"] == "ambiguous")
                k_nf, n_nf, k_f, n_f = sum(isc(r) for r in nf_rows), len(nf_rows), sum(isc(r) for r in f_rows), len(f_rows)
                B = 20000
                f = rng_.beta(n_fixed + .5, n_uw - n_fixed + .5, B)
                u = rng_.beta(n_uw + .5, n_items - n_uw + .5, B)
                sf, snf = rng_.beta(k_f + .5, n_f - k_f + .5, B), rng_.beta(k_nf + .5, n_nf - k_nf + .5, B)
                den = f * (1 - sf) + (1 - f) * (1 - snf)
                uw_c, fix_c = u * den, f * (1 - sf) / den
                q = lambda v: (float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                cu, cf = q(uw_c), q(fix_c)
                corrected[f"{m}|amb_as_{'correct' if amb else 'wrong'}"] = {"uw_rate_obs": n_uw / n_items, "uw_rate": cu, "fix_obs": n_fixed / max(1, n_uw), "fix": cf,
                                                                          "k_nf": k_nf, "n_nf": n_nf, "k_f": k_f, "n_f": n_f}
                print(f"  {m:22s} {'correct' if amb else 'wrong (primary)':20s} {n_f:6d} (s_f {k_f}/{n_f}) {n_nf:5d} ({k_nf}/{n_nf}) | {100 * n_uw / n_items:16.1f}% "
                      f"{100 * cu[0]:6.1f}% [{100 * cu[1]:4.1f},{100 * cu[2]:4.1f}] | {100 * n_fixed / max(1, n_uw):21.1f}% {100 * cf[0]:6.1f}% [{100 * cf[1]:4.1f},{100 * cf[2]:4.1f}]")
        print("  (only false negatives INSIDE the terse-unanimous-wrong set are corrected; false negatives elsewhere, e.g. in mixed items, are not, and the row sample is 25 per model and stratum.)")
    os.makedirs(args.out, exist_ok=True)
    json.dump({"measured": fn, "measured_by_model": fn_by_model, "versions": verdict_rows, "rows": rows, "corrected": corrected}, open(os.path.join(args.out, "grader_sensitivity.json"), "w"), indent=1)


JUDGE_PROMPT_VERSION = "v2"


def build_judge_prompt(question, gold_value, aliases, answer):
    """The long, constant instruction comes FIRST (vLLM's prefix cache then shares it across all prompts), the item and the answer last."""
    return ("You are grading a trivia answer. Count the model answer as CORRECT if it names the same thing as the reference or one of its forms: a synonym, a spelling or plural "
            "variant, a longer or shorter form of the name, or a more specific answer that is true and implies the reference (a place inside the reference place, a date inside the "
            "reference decade or range). It is INCORRECT if it names a different entity or fact, or is too vague to answer the question. Use AMBIGUOUS only if a reasonable person "
            "could go either way." + chr(10) + chr(10) + "Question: " + question + chr(10) + "Reference answer: " + gold_value +
            (chr(10) + "Other accepted forms: " + "; ".join(aliases[:8]) if aliases else "") + chr(10) + "Model answer: " + answer + chr(10) +
            "Is the model answer a correct answer to the question? Reply with exactly one word: CORRECT, INCORRECT or AMBIGUOUS.")


def parse_judge(text):
    t = (text or "").strip().upper()
    for w in ("INCORRECT", "AMBIGUOUS", "CORRECT"):      # INCORRECT first: it contains CORRECT
        if t.startswith(w) or (" " + w) in (" " + t):
            return w.lower()
    return ""


def judge_answer_text(raw):
    """The answer the judge should see: the ANSWER line (lenient: also a bare reply or the text before an echoed placeholder), else the raw reply."""
    t = lenient_text(raw or "")
    v = _answer_line(t)
    return v if v else " ".join((raw or "").split())[:200]


def _judge_generate(prompts, model, backend="hf", tp=1, batch=8, chunk_size=0, on_chunk=None):
    """Greedy, at most 4 new tokens, chat template of the judge model. vLLM backend (Kaggle) or batched Hugging Face generate.
    chunk_size > 0 (vLLM): the prompts go through ONE engine in chunks and `on_chunk(start, texts)` is called after every chunk (checkpointing); if it returns
    False the generation stops and the texts of the finished chunks are returned."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    if backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="half", tensor_parallel_size=tp, max_model_len=2048, gpu_memory_utilization=0.90, enable_prefix_caching=True)
        sp = SamplingParams(temperature=0.0, max_tokens=4)
        res = []
        step = chunk_size if chunk_size and chunk_size > 0 else max(1, len(texts))
        for i in range(0, len(texts), step):
            outs = llm.generate([{"prompt_token_ids": tok(t, add_special_tokens=False)["input_ids"]} for t in texts[i:i + step]], sp)
            part = [o.outputs[0].text for o in outs]
            res += part
            if on_chunk is not None and on_chunk(i, part) is False:
                break
        return res
    from transformers import AutoModelForCausalLM
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")
    res = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        out = lm.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        res += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return res


def _answer_family(model):
    m = model.lower()
    return "Llama" if "llama" in m else "Qwen3" if "qwen3" in m else "Qwen2.5" if "qwen" in m else model.split("/")[-1]


def judge_pairs(loaded, items, subset="all", n_calib=3000, seed=0):
    """The DISTINCT (item, normalized answer) pairs that the main grader (v2, strict) calls wrong, over all trivia AND popqa runs (older trivia runs are re-graded with the
    v2 alias sets, so the pairs match the v2 grader): the only answers an LLM judge needs to look at. `items` = {key: {'value', 'aliases'}} with keys from `_knowledge_key`
    (an item missing there falls back to the gold value and aliases stored in the run). Each pair knows which answering model families produced it.
    subset: 'all' | 'majority' (the answer is the wrong plurality of some usable step) | 'llama_only' (only Llama runs produced it) |
            'crosscheck' (= llama_only plus `n_calib` random pairs that no Llama run produced: calibrates the judge difference on answers that are not the judge's own).
    Returns [{'qid' (= key), 'task', 'answer_norm', 'answer_raw', 'question', 'gold', 'aliases', 'fams', 'maj'}]."""
    alias_map = _maybe_alias_map(loaded)
    seen, out = {}, []
    for root, d, cfg, rows in loaded:
        t = cfg["task"]
        if t not in KNOWLEDGE_TASKS:
            continue
        fam = _answer_family(cfg["model"])
        keys = _keys_for(rows, t, False, alias_map)
        for r in rows:
            meta = r.get("meta", {})
            jk = _knowledge_key(t, meta)
            if jk is None:
                continue
            it = items.get(jk) or {"value": meta.get("value", r["truth"]), "aliases": list(meta.get("aliases_norm", []))}
            for x, k in zip(r["samples"], keys[r["id"]]):
                if k is None or k == r["truth"]:
                    continue
                e = seen.get((jk, k))
                if e is None:
                    e = {"qid": jk, "task": t, "answer_norm": k, "answer_raw": judge_answer_text(x["text"]), "question": out_q(r), "gold": it["value"],
                         "aliases": list(it["aliases"])[:8], "fams": set(), "maj": False}
                    seen[(jk, k)] = e
                    out.append(e)
                e["fams"].add(fam)
            lab = label_step(keys[r["id"]], r["truth"], 12)
            if lab["category"] != "low_valid" and not lab["majority_correct"] and (jk, lab["majority"]) in seen:
                seen[(jk, lab["majority"])]["maj"] = True
    for e in out:
        e["fams"] = sorted(e["fams"])
    if subset == "majority":
        return [e for e in out if e["maj"]]
    if subset in ("llama_only", "crosscheck"):
        lo = [e for e in out if e["fams"] == ["Llama"]]
        if subset == "llama_only":
            return lo
        other = [e for e in out if "Llama" not in e["fams"]]
        rng = random.Random(seed)
        return lo + [other[i] for i in sorted(rng.sample(range(len(other)), min(n_calib, len(other))))]
    return out


def _judge_items(loaded):
    """{key: {'value', 'aliases'}} from the public datasets (needs the Internet / the datasets cache); empty when a dataset cannot be loaded (the pairs then fall back to the
    gold value and normalized aliases stored in the runs)."""
    items = {}
    tasks = {c["task"] for _, _, c, _ in loaded}
    if "trivia" in tasks:
        try:
            for it in _DATASET_LOADERS["trivia"]():
                items[str(it["qid"])] = {"value": it["value"], "aliases": it["aliases"]}
        except Exception as e:
            print(f"WARNING: trivia dataset not available ({type(e).__name__}); using the values stored in the runs")
    if "popqa" in tasks:
        try:
            for it in _DATASET_LOADERS["popqa"]():
                if it["possible_answers"]:
                    items[f"popqa:{it['id']}"] = {"value": it["possible_answers"][0], "aliases": it["possible_answers"]}
        except Exception as e:
            print(f"WARNING: popqa dataset not available ({type(e).__name__}); using the values stored in the runs")
    if tasks & {"mixed", "mixedhop"}:        # the gold values and aliases are stored in every run row (meta), which judge_pairs falls back to: nothing to load
        pass
    return items


def restrict_mixed_rows(loaded, spec):
    """judge_trivia --restrict_ids: keep, in the mixed / mixedhop runs only, the rows whose id is in the union of the comma-separated id files ('ids' of a
    stage_ids file, or a plain list). Other tasks are untouched."""
    keep = set()
    for p_ in spec.split(","):
        w_ = json.load(open(p_))
        keep |= set(w_["ids"] if isinstance(w_, dict) else w_)
    out = [(root, d, cfg, [r for r in rows if r["id"] in keep] if cfg["task"] in ("mixed", "mixedhop") else rows) for root, d, cfg, rows in loaded]
    print(f"--restrict_ids: {len(keep)} item ids; mixed / mixedhop rows kept: {sum(len(rows) for _, _, c, rows in out if c['task'] in ('mixed', 'mixedhop'))}")
    return out


def cmd_judge_trivia(args):
    """LLM-judge grader (a LOCAL model; nothing leaves the machine). Two modes:
    * audit mode (`--labels <audit csv>`): fills the `llm_judge` column of the audit CSV -> <csv>_judged.csv; evaluate it with `judge_eval`.
    * pairs mode (`--roots <runs>`, no --labels): judges every distinct (item, answer) pair that the main grader calls wrong and writes judge_cache.json to --out;
      `graders --judge_cache` then reports the main numbers under 'v2 + judge'.
    --model is the JUDGE model (default of the CLI is a 0.5B model: pass a 7-8B model); --judge_backend vllm is the fast path on Kaggle."""
    import csv
    backend = getattr(args, "judge_backend", "hf")
    if args.labels:
        rows = list(csv.DictReader(open(args.labels, encoding="utf-8-sig")))
        prompts = [build_judge_prompt(r["question"], r["gold_value"], [a for a in r["gold_aliases_raw"].split(" | ") if a], judge_answer_text(r["terse_answer_example"])) for r in rows]
        texts = _judge_generate(prompts, args.model, backend, args.tp)
        for r, t in zip(rows, texts):
            r["llm_judge"] = parse_judge(t)
        out_path = args.labels.replace(".csv", "_judged.csv")
        with open(out_path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"judge {args.model} ({backend}): {Counter(r['llm_judge'] for r in rows)}")
        print("wrote", out_path)
        return
    loaded = _discover_runs(args.roots or [args.out])
    if getattr(args, "restrict_ids", ""):
        loaded = restrict_mixed_rows(loaded, args.restrict_ids)
    subset = getattr(args, "pair_subset", "all")
    pairs = judge_pairs(loaded, _judge_items(loaded), subset=subset, n_calib=getattr(args, "n_calib", 3000), seed=getattr(args, "seed", 0))
    prev = getattr(args, "prev_judge_cache", "")
    if prev:                                                                # judge only NEW pairs: drop every (item, answer) an earlier cache already judged
        pv = json.load(open(prev))
        if pv.get("prompt_version") != JUDGE_PROMPT_VERSION or pv.get("judge_model") != args.model:
            raise SystemExit(f"--prev_judge_cache was made with {pv.get('judge_model')} / prompt {pv.get('prompt_version')}, not {args.model} / {JUDGE_PROMPT_VERSION}")
        known = {(q, a) for q, d in pv["verdicts"].items() for a in d}
        n0 = len(pairs)
        pairs = [p for p in pairs if (p["qid"], p["answer_norm"]) not in known]
        print(f"--prev_judge_cache: {n0 - len(pairs)} of {n0} pairs already judged there; {len(pairs)} new pairs")
    fc = Counter("+".join(p["fams"]) for p in pairs)
    print(f"{len(pairs)} distinct (item, answer) pairs to judge (subset '{subset}'; trivia {sum(p['task'] == 'trivia' for p in pairs)}, popqa {sum(p['task'] == 'popqa' for p in pairs)}, mixed {sum(p['task'] == 'mixed' for p in pairs)}, mixedhop {sum(p['task'] == 'mixedhop' for p in pairs)}); "
          f"answering families: {dict(fc)}")
    os.makedirs(args.out, exist_ok=True)
    part_path = os.path.join(args.out, "judge_partial.jsonl")               # checkpoint: one line per judged pair, appended after every chunk (resume after a crash / timeout)
    done = {}
    if os.path.exists(part_path):
        for line in open(part_path, encoding="utf-8"):
            try:
                rec = json.loads(line)
                done[(rec["k"], rec["a"])] = rec["v"]
            except ValueError:
                pass
        print(f"resuming: {len(done)} pairs already judged in {part_path}")
    todo = [p for p in pairs if (p["qid"], p["answer_norm"]) not in done]
    t0 = time.time()
    max_s = 60.0 * getattr(args, "max_minutes", 0) if getattr(args, "max_minutes", 0) else None
    state = {"n": 0}

    def on_chunk(start, texts):
        with open(part_path, "a", encoding="utf-8") as fh:
            for p, t in zip(todo[start:start + len(texts)], texts):
                v = parse_judge(t)
                done[(p["qid"], p["answer_norm"])] = v
                fh.write(json.dumps({"k": p["qid"], "a": p["answer_norm"], "v": v}) + chr(10))
        state["n"] += len(texts)
        print(f"  judged {len(done)} / {len(pairs)} pairs ({time.time() - t0:.0f} s)", flush=True)
        return not (max_s and time.time() - t0 > max_s)

    if todo:
        prompts = [build_judge_prompt(p["question"], p["gold"], p["aliases"], p["answer_raw"]) for p in todo]
        texts = _judge_generate(prompts, args.model, backend, args.tp, chunk_size=getattr(args, "chunk", 0), on_chunk=on_chunk)
        if not state["n"] and texts:                                      # an engine that does not call back per chunk (hf): everything arrives at once
            on_chunk(0, texts)
    if any((p["qid"], p["answer_norm"]) not in done for p in pairs):
        print(f"INCOMPLETE: {sum((p['qid'], p['answer_norm']) in done for p in pairs)} / {len(pairs)} pairs judged (time guard); run again to resume. No judge_cache.json written.")
        return
    verdicts, fams = {}, {}
    for p in pairs:
        verdicts.setdefault(p["qid"], {})[p["answer_norm"]] = done[(p["qid"], p["answer_norm"])]
        fams.setdefault(p["qid"], {})[p["answer_norm"]] = p["fams"]
    json.dump({"judge_model": args.model, "prompt_version": JUDGE_PROMPT_VERSION, "n_pairs": len(pairs), "subset": subset, "verdicts": verdicts, "fams": fams,
               "n_by_task": dict(Counter(p["task"] for p in pairs))}, open(os.path.join(args.out, "judge_cache.json"), "w"))
    print("verdicts:", dict(Counter(v for d in verdicts.values() for v in d.values())), "-> wrote", os.path.join(args.out, "judge_cache.json"))


def cmd_judge_compare(args):
    """Self-bias of the Llama judge. Reads the main judge's cache (`--judge_cache`, all pairs) and the cross-check cache (`--judge_cache2`, the Llama-only pairs + a calibration
    sample of pairs no Llama run produced). On the Llama-only pairs: how often each judge says 'correct' and how they disagree; on the calibration pairs: the same for answers
    that belong to neither judge. self-bias = (P(Llama correct) - P(Qwen correct)) on Llama's own answers MINUS the same difference on the other answers
    (difference-in-differences: removes the general strictness difference between the two judges), with a pair-bootstrap 95% CI."""
    A, B = json.load(open(args.judge_cache)), json.load(open(args.judge_cache2))
    rows = []
    for q, d in B["verdicts"].items():
        for a, vb in d.items():
            va = A["verdicts"].get(q, {}).get(a)
            if va is None:
                continue
            f = (B.get("fams", {}).get(q, {}) or A.get("fams", {}).get(q, {})).get(a) or []
            rows.append((q, a, va, vb, f))
    own = [r for r in rows if r[4] == ["Llama"]]
    oth = [r for r in rows if r[4] and "Llama" not in r[4]]
    print(f"judge A = {A['judge_model']} (main, {A['n_pairs']} pairs), judge B = {B['judge_model']} (cross-check, {B['n_pairs']} pairs); common pairs {len(rows)}: Llama-only {len(own)}, calibration (no Llama answer) {len(oth)}")

    def rate(rr, j):
        return float(np.mean([r[j] == "correct" for r in rr])) if rr else float("nan")

    def conf(rr):
        c = Counter((r[2], r[3]) for r in rr)
        labs = ("correct", "incorrect", "ambiguous")
        return {f"A={a}": {f"B={b}": c.get((a, b), 0) for b in labs} for a in labs}

    out = {"n_common": len(rows), "n_llama_only": len(own), "n_calibration": len(oth)}
    for name, rr in (("Llama-only pairs", own), ("calibration pairs (no Llama answer)", oth)):
        if not rr:
            continue
        ra, rb = rate(rr, 2), rate(rr, 3)
        agree = float(np.mean([(r[2] == "correct") == (r[3] == "correct") for r in rr]))
        print(f"\n  {name}: A says correct {100 * ra:.1f}%, B says correct {100 * rb:.1f}%, A - B = {100 * (ra - rb):+.1f}pp, correct-vs-rest agreement {100 * agree:.1f}%")
        print("   confusion (rows A, columns B):", conf(rr))
        out[name] = {"A_correct": ra, "B_correct": rb, "diff": ra - rb, "agree": agree, "confusion": conf(rr)}
    if own and oth:
        rng = np.random.default_rng(0)
        xo = np.array([[r[2] == "correct", r[3] == "correct"] for r in own], dtype=float)
        xc = np.array([[r[2] == "correct", r[3] == "correct"] for r in oth], dtype=float)
        dd = (xo[:, 0].mean() - xo[:, 1].mean()) - (xc[:, 0].mean() - xc[:, 1].mean())
        bs = []
        for _ in range(1000):
            a = xo[rng.integers(0, len(xo), len(xo))]
            b = xc[rng.integers(0, len(xc), len(xc))]
            bs.append((a[:, 0].mean() - a[:, 1].mean()) - (b[:, 0].mean() - b[:, 1].mean()))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"\n  SELF-BIAS of judge A (difference-in-differences) = {100 * dd:+.1f}pp [{100 * lo:+.1f}, {100 * hi:+.1f}]  "
              f"(positive = A accepts its own family's answers more often than B does, relative to answers of other models)")
        out["self_bias_pp"] = {"estimate": 100 * dd, "ci": [100 * lo, 100 * hi]}
    allv = Counter(v for d in A["verdicts"].values() for v in d.values())
    print("\n  main judge verdicts over all", A["n_pairs"], "pairs:", dict(allv), "| by task:", A.get("n_by_task"))
    out["main_verdicts"] = dict(allv)
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, "judge_compare.json"), "w"), indent=1)
    print("wrote", os.path.join(args.out, "judge_compare.json"))


def _kappa(a, b, labels):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((sum(x == l for x in a) / n) * (sum(y == l for y in b) / n) for l in labels)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def cmd_judge_eval(args):
    """Validate an LLM judge (the `llm_judge` column) against the hand labels: agreement and Cohen's kappa (3-class and correct-vs-rest), false-accept rate
    (judge says correct, hand label incorrect), false-reject rate (judge not correct, hand label correct); overall and per model."""
    import csv
    rows = [r for r in csv.DictReader(open(args.labels, encoding="utf-8-sig")) if (r.get("hand_label") or "").strip() and (r.get("llm_judge") or "").strip()]
    if not rows:
        print("no rows with both hand_label and llm_judge")
        return
    print(f"{len(rows)} rows with a hand label and a judge verdict")
    res = {}
    for model in (None,) + tuple(sorted({r["model"] for r in rows})):
        g = [r for r in rows if model is None or r["model"] == model]
        h, j = [r["hand_label"].strip().lower() for r in g], [r["llm_judge"].strip().lower() for r in g]
        hb, jb = ["correct" if x == "correct" else "not" for x in h], ["correct" if x == "correct" else "not" for x in j]
        n_inc, n_cor = sum(x == "incorrect" for x in h), sum(x == "correct" for x in h)
        fa = sum(x == "incorrect" and y == "correct" for x, y in zip(h, j))
        fr = sum(x == "correct" and y != "correct" for x, y in zip(h, j))
        rec = {"n": len(g), "agree_3class": sum(x == y for x, y in zip(h, j)) / len(g), "kappa_3class": _kappa(h, j, ("correct", "incorrect", "ambiguous")),
               "agree_binary": sum(x == y for x, y in zip(hb, jb)) / len(g), "kappa_binary": _kappa(hb, jb, ("correct", "not")),
               "false_accept": fa / max(1, n_inc), "false_accept_ci": _wilson(fa, n_inc), "n_hand_incorrect": n_inc,
               "false_reject": fr / max(1, n_cor), "false_reject_ci": _wilson(fr, n_cor), "n_hand_correct": n_cor,
               "confusion": {f"hand={a_}": {f"judge={b_}": sum(x == a_ and y == b_ for x, y in zip(h, j)) for b_ in ("correct", "incorrect", "ambiguous")} for a_ in ("correct", "incorrect", "ambiguous")}}
        res[model or "both"] = rec
        print(f"\n  {model or 'both models'}: n={rec['n']}  3-class agreement {100 * rec['agree_3class']:.1f}% (kappa {rec['kappa_3class']:.2f}) | correct-vs-rest agreement {100 * rec['agree_binary']:.1f}% (kappa {rec['kappa_binary']:.2f})")
        print(f"    false-accept rate (judge 'correct' | hand 'incorrect'): {fa}/{n_inc} = {100 * rec['false_accept']:.1f}% [{100 * rec['false_accept_ci'][0]:.1f}, {100 * rec['false_accept_ci'][1]:.1f}]")
        print(f"    false-reject rate (judge not 'correct' | hand 'correct'): {fr}/{n_cor} = {100 * rec['false_reject']:.1f}% [{100 * rec['false_reject_ci'][0]:.1f}, {100 * rec['false_reject_ci'][1]:.1f}]")
        print("    confusion (rows = hand label, columns = judge):", {k: list(v.values()) for k, v in rec["confusion"].items()}, "order: correct / incorrect / ambiguous")
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "judge_eval.json"), "w"), indent=1)


# ---------------- abstention (selective prediction) ----------------

def selective_acc_curve(conf, correct, noise):
    """Accuracy among the k most-confident items, k = 1..n (ties broken by `noise`)."""
    order = np.lexsort((noise, -np.asarray(conf, dtype=float)))
    return np.cumsum(np.asarray(correct, dtype=float)[order]) / np.arange(1, len(order) + 1)


def selective_metrics(conf, correct, uw, noise):
    acc = selective_acc_curve(conf, correct, noise)
    n = len(acc)
    out = {"aucc": float(acc.mean()), "acc@50": float(acc[max(0, int(round(0.5 * n)) - 1)]), "acc@80": float(acc[max(0, int(round(0.8 * n)) - 1)])}
    k = int(round(0.2 * n))
    order = np.lexsort((noise, np.asarray(conf, dtype=float)))          # ascending confidence = abstain first
    out["uw_recall@20"] = float(np.asarray(uw)[order[:k]].sum() / uw.sum()) if uw.sum() > 0 else float("nan")
    return out


ABSTAIN_SCORES = [("terse vote margin", "a"), ("cot vote margin", "b"), ("cot answer entropy (1-H)", "c"), ("terse/cot answers agree", "d")]


def cmd_abstain(args):
    """Selective prediction (coverage vs accuracy). Prediction = the TERSE majority answer (cheap) or the COT majority answer. Confidence from
    (a) terse vote margin, (b) cot vote margin, (c) cot answer disagreement (1 - normalized entropy of the cot answers), (d) terse and cot majority answers agree.
    Key question: does cot disagreement catch the knowledge errors that terse unanimity hides (terse-unanimous-wrong items, margin = 1)?"""
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    alias_map = _maybe_alias_map(loaded)
    res, table = {}, []
    plots = []
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in _terse_cot_pairs(loaded):
        kt, kc = _keys_for(rows_t, t, False, alias_map), _keys_for(rows_c, t, False, alias_map)
        cmap = {r["id"]: r for r in rows_c}
        V = []
        for r in rows_t:
            if r["id"] in cmap:
                vt, vc = item_vote(kt[r["id"]], r["truth"]), item_vote(kc[r["id"]], r["truth"])
                if vt["n_valid"] >= 12 and vc["n_valid"] >= 12:
                    V.append((r["group"], vt, vc))
        if len(V) < 50:
            continue
        g = np.unique([v[0] for v in V], return_inverse=True)[1]
        ok_t, ok_c = np.array([v[1]["correct"] for v in V]), np.array([v[2]["correct"] for v in V])
        uw = np.array([v[1]["share"] == 1.0 and not v[1]["correct"] for v in V])
        conf = {"a": np.array([v[1]["margin"] for v in V]), "b": np.array([v[2]["margin"] for v in V]),
                "c": np.array([1 - v[2]["entropy"] for v in V]), "d": np.array([float(v[1]["key"] == v[2]["key"]) for v in V])}
        noise = np.random.default_rng(0).random(len(V))
        key = f"{m}|{t}|{s1}"
        res[key] = {"n": len(V), "terse_acc": float(ok_t.mean()), "cot_acc": float(ok_c.mean()), "n_terse_uw": int(uw.sum())}
        print(f"\n  {m} / {t} / {s1}->cot: {len(V)} items; terse accuracy {ok_t.mean():.3f}, cot accuracy {ok_c.mean():.3f}; terse-unanimous-wrong items {int(uw.sum())}")
        print(f"    {'prediction':10s} {'confidence score':28s} {'AUCC [95% CI]':>22s} {'acc@80% cov [CI]':>22s} {'UW caught @20% abstain [CI]':>30s}")
        rng = np.random.default_rng(1)
        uniq = np.unique(g)
        idx_by = {u: np.where(g == u)[0] for u in uniq}
        draws = [np.concatenate([idx_by[u] for u in rng.choice(uniq, size=len(uniq))]) for _ in range(args.n_boot)]
        for pred, ok, names in (("terse", ok_t, ABSTAIN_SCORES), ("cot", ok_c, ABSTAIN_SCORES[1:])):
            base = {}
            for name, c in names:
                pt = selective_metrics(conf[c], ok, uw, noise)
                bs = [selective_metrics(conf[c][ix], ok[ix], uw[ix], noise[ix]) for ix in draws]
                ci = lambda k: _ci_pair([b[k] for b in bs])
                cis = {k: ci(k) for k in pt}
                res[key][f"{pred}|{name}"] = {**pt, **{k + "_ci": v for k, v in cis.items()}}
                print(f"    {pred:10s} {name:28s} {pt['aucc']:.3f} [{cis['aucc'][0]:.3f},{cis['aucc'][1]:.3f}] {pt['acc@80']:.3f} [{cis['acc@80'][0]:.3f},{cis['acc@80'][1]:.3f}] "
                      f"{100 * pt['uw_recall@20']:11.0f}% [{100 * cis['uw_recall@20'][0]:.0f},{100 * cis['uw_recall@20'][1]:.0f}]")
                table.append({"model": m, "task": t, "terse_style": s1, "prediction": pred, "score": name, "n": len(V), **pt,
                              **{k + "_lo": v[0] for k, v in cis.items()}, **{k + "_hi": v[1] for k, v in cis.items()}})
            rnd = float(ok.mean())
            print(f"    {pred:10s} {'(random abstention)':28s} {rnd:.3f}  (accuracy is flat in coverage)   UW caught @20% abstain: 20%")
        plots.append((m, t, s1, conf, ok_t, ok_c, uw, noise))
    if not table:
        print("abstain: no terse/cot pairs with >= 50 usable items")
        return
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "abstention.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    json.dump(res, open(os.path.join(args.out, "abstention.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncols = min(4, len(plots))
    nrows = -(-len(plots) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols + 2.6, 3.6 * nrows), squeeze=False)
    for ax in axes.flat[len(plots):]:
        ax.axis("off")
    colours = {"a": "#7f7f7f", "b": "#1f77b4", "c": "#d62728", "d": "#2ca02c"}
    for ax, (m, t, s1, conf, ok_t, ok_c, uw, noise) in zip(axes.flat, plots):
        cov = np.arange(1, len(ok_t) + 1) / len(ok_t)
        for name, c in ABSTAIN_SCORES:
            ax.plot(cov, selective_acc_curve(conf[c], ok_t, noise), color=colours[c], lw=1.4, label=name)
        ax.plot(cov, selective_acc_curve(ok_t.astype(float) + 0.001 * noise, ok_t, noise), color="k", ls=":", lw=1, label="oracle")
        ax.axhline(ok_t.mean(), color="0.7", lw=0.8)
        ax.set_title(f"{m[:5]} {t} ({s1} answer)", fontsize=9)
        ax.set_xlabel("coverage")
        ax.set_ylabel("accuracy of answered items")
        ax.grid(alpha=0.3)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=8, title="confidence score")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "abstention_curves.png"), dpi=150, bbox_inches="tight")
    print("\nwrote abstention.csv, abstention.json, abstention_curves.png in", args.out)


# ---------------- K sensitivity ----------------

def _selected_k(keys, truth):
    return len(keys) > 0 and all(k is not None for k in keys) and len(set(keys)) == 1 and keys[0] != truth


def ksens_item(kt, kc, truth, K, rng, draws):
    """Per-item results for sub-sample size K (random subsets of the 16 samples, `draws` times). Rows of the result are per draw."""
    mv, mvh = int(np.ceil(0.75 * K)), int(np.ceil(0.75 * (K // 2)))
    H = K // 2
    out = []
    for _ in range(draws):
        a = [kt[i] for i in rng.permutation(len(kt))[:K]] if K < len(kt) else list(kt)
        b = [kc[i] for i in rng.permutation(len(kc))[:K]] if K < len(kc) else list(kc)
        la = label_step(a, truth, mv)
        lb = label_step(b, truth, mv)
        vb = item_vote(b, truth)
        # split half: select on a[:H], control = a[H:2H], cot = b[K-H:]
        sel = _selected_k(a[:H], truth)
        fc = FATES.index(_fate(a[H:2 * H], truth, mvh))
        fk = FATES.index(_fate(b[K - H:], truth, mvh))
        out.append({"uw": la["category"] == "unan_wrong", "low": la["category"] == "low_valid", "cot_cat": lb["category"], "cot_ok": vb["correct"] and vb["n_valid"] >= mv,
                    "sel": sel, "ctrl": fc, "cot": fk})
    return out


def cmd_ksens(args):
    """Recompute the terse unanimous-wrong share, the paired fate of those items under cot, and the split-half control with K = 4, 8, 16 samples
    (random sub-samples of the 16; 12 draws for K < 16; the bootstrap resamples items with all their draws)."""
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    alias_map = _maybe_alias_map(loaded)
    table = []
    for mode in ("strict", "lenient"):
        print(f"\n=== K SENSITIVITY, {mode.upper()} labelling ===")
        print(f"  {'model':8s} {'task':8s} {'terse':7s} {'K':>3s} | {'terse unan-wrong share':>24s} | {'paired: of terse-UW, cot majority correct':>42s} | {'split-half: n_sel':>17s} {'STILL ctrl->cot':>16s} {'d maj-correct [CI]':>24s}")
        for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in _terse_cot_pairs(loaded):
            kt, kc = _keys_for(rows_t, t, mode == "lenient", alias_map), _keys_for(rows_c, t, mode == "lenient", alias_map)
            cmap = {r["id"]: r for r in rows_c}
            ids = [r["id"] for r in rows_t if r["id"] in cmap]
            rows_by = {r["id"]: r for r in rows_t}
            gi = np.unique([rows_by[i]["group"] for i in ids], return_inverse=True)[1]
            for K in (4, 8, 16):
                R = 12 if K < 16 else 1
                rng = np.random.default_rng(K)
                per = [ksens_item(kt[i], kc[i], rows_by[i]["truth"], K, rng, R) for i in ids]
                A = {f: np.array([[d[f] for d in item] for item in per]) for f in ("uw", "low", "cot_ok", "sel", "ctrl", "cot")}       # (items, draws)
                cat = np.array([[d["cot_cat"] for d in item] for item in per])
                ng = int(gi.max()) + 1
                rng2 = np.random.default_rng(7)

                def stats(w):
                    W = w[:, None]
                    uw = (W * A["uw"]).sum()
                    n = W.sum() * A["uw"].shape[1]
                    fixed = (W * (A["uw"] & A["cot_ok"])).sum() / uw if uw > 0 else float("nan")
                    ssel = (W * A["sel"]).sum()
                    sc = (W * (A["sel"] & (A["ctrl"] == 0))).sum() / ssel if ssel > 0 else float("nan")
                    sk = (W * (A["sel"] & (A["cot"] == 0))).sum() / ssel if ssel > 0 else float("nan")
                    dm = ((W * (A["sel"] & (A["cot"] == 2))).sum() - (W * (A["sel"] & (A["ctrl"] == 2))).sum()) / ssel if ssel > 0 else float("nan")
                    return uw / n, fixed, ssel / A["uw"].shape[1], sc, sk, dm
                pt = stats(np.ones(len(ids)))
                bs = [stats(np.bincount(rng2.integers(0, ng, size=ng), minlength=ng)[gi].astype(float)) for _ in range(args.n_boot)]
                ci = [_ci_pair([b[j] for b in bs]) for j in range(6)]
                print(f"  {m[:5]:8s} {t:8s} {s1:7s} {K:3d} | {100 * pt[0]:6.1f}% [{100 * ci[0][0]:4.1f},{100 * ci[0][1]:4.1f}]".ljust(66) +
                      f" | {100 * pt[1]:6.1f}% [{100 * ci[1][0]:4.1f},{100 * ci[1][1]:4.1f}]".ljust(45) +
                      f" | {pt[2]:10.1f}   {100 * pt[3]:5.1f}% -> {100 * pt[4]:5.1f}%   {100 * pt[5]:+6.1f}pp [{100 * ci[5][0]:+5.1f},{100 * ci[5][1]:+5.1f}]")
                table.append({"labelling": mode, "model": m, "task": t, "terse_style": s1, "K": K, "terse_uw_share": pt[0], "uw_lo": ci[0][0], "uw_hi": ci[0][1],
                              "paired_cot_majority_correct": pt[1], "paired_lo": ci[1][0], "paired_hi": ci[1][1], "split_n_selected": pt[2],
                              "split_control_still": pt[3], "split_cot_still": pt[4], "split_d_majcorrect": pt[5], "split_lo": ci[5][0], "split_hi": ci[5][1]})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "k_sensitivity.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\nwrote", os.path.join(args.out, "k_sensitivity.csv"))


# ---------------- error taxonomy export ----------------

def cmd_taxonomy(args):
    """30 terse-unanimous-wrong examples per (model, task) with their cot outcome (15 fixed / 15 not fixed when available), for qualitative coding."""
    import csv
    loaded = _discover_runs(args.roots or [args.out])
    alias_map = _maybe_alias_map(loaded)
    rng = np.random.default_rng(args.seed)
    out = []
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in _terse_cot_pairs(loaded):
        kt, kc = _keys_for(rows_t, t, False, alias_map), _keys_for(rows_c, t, False, alias_map)
        cmap = {r["id"]: r for r in rows_c}
        fixed, notfixed = [], []
        for r in rows_t:
            if r["id"] not in cmap:
                continue
            vt, vc = item_vote(kt[r["id"]], r["truth"]), item_vote(kc[r["id"]], r["truth"])
            if vt["n_valid"] >= 12 and vt["share"] == 1.0 and not vt["correct"] and vc["n_valid"] >= 12:
                (fixed if vc["correct"] else notfixed).append((r, vt, vc))
        k1 = min(len(fixed), args.n_per // 2)
        k2 = min(len(notfixed), args.n_per - k1)
        k1 = min(len(fixed), args.n_per - k2)
        pick = [fixed[i] for i in rng.permutation(len(fixed))[:k1]] + [notfixed[i] for i in rng.permutation(len(notfixed))[:k2]]
        for r, vt, vc in pick:
            out.append({"task": t, "model": m, "terse_style": s1, "item_id": r["id"], "prompt": " ".join(r["user"].split())[:700], "truth": r["truth"],
                        "terse_answer": vt["key"], "terse_reply_example": _example_text(r, vt["key"], 300),
                        "cot_outcome": "fixed" if vc["correct"] else "not_fixed", "cot_majority": vc["key"], "cot_vote_share": round(vc["share"], 3),
                        "cot_reply_example": _example_text(cmap[r["id"]], vc["key"], 700), "error_type": "", "notes": ""})
        print(f"  {m:24s} {t:8s} {s1:7s}: {len(pick)} examples ({k1} fixed, {k2} not fixed; available {len(fixed)} / {len(notfixed)})")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "error_taxonomy.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote", path, f"({len(out)} rows)")


# ---------------- standard probe metrics ----------------

def cmd_probemetrics(args):
    """AUROC and TPR at 5 / 10 / 20% FPR (with group-bootstrap CIs) for every probe / baseline score in each run's oof_scores.npz, on the
    unanimous steps. Writes probe_metrics.json next to analysis.json (and into --out/<run>/ for the combined report)."""
    import glob
    n_done = 0
    for p in sorted(q for r in (args.roots or [args.out]) for q in glob.glob(os.path.join(r, "*", "oof_scores.npz"))):
        d = os.path.dirname(p)
        z = load_oof(d)
        unan = np.isin(z["cat"], ["unan_correct", "unan_wrong"])
        y, g = z["y"][unan], z["groups"][unan]
        if int(y.sum()) < 5 or int((1 - y).sum()) < 5:
            continue
        res = {}
        keep = ("real_post_linear_unanonly", "real_post_linear_all", "real_pre_linear_unanonly", "placebo_post_linear_unanonly",
                "text_post_tfidf_unanonly", "output_len_logprob_unanonly")
        for name, s in z["scores"].items():
            if name not in keep:
                continue
            su = s[unan]
            rec = {"auroc": auroc(y, su), "auroc_ci": group_bootstrap(y, su, g, auroc, n_boot=args.n_boot)}
            for f in (0.05, 0.10, 0.20):
                fn_ = lambda yy, ss, f=f: tpr_at_fpr(yy, ss, fpr=f)
                rec[f"tpr@{int(f * 100):02d}"] = fn_(y, su)
                rec[f"tpr@{int(f * 100):02d}_ci"] = group_bootstrap(y, su, g, fn_, n_boot=args.n_boot)
            res[name] = rec
        json.dump({"n_unanimous": int(unan.sum()), "n_unanimous_wrong": int(y.sum()), "scores": res}, open(os.path.join(d, "probe_metrics.json"), "w"), indent=1)
        if args.out and args.roots:
            dst = os.path.join(args.out, os.path.basename(d))
            if os.path.isdir(dst):
                json.dump({"n_unanimous": int(unan.sum()), "n_unanimous_wrong": int(y.sum()), "scores": res}, open(os.path.join(dst, "probe_metrics.json"), "w"), indent=1)
        h = res.get("real_post_linear_unanonly", {})
        print(f"  {os.path.basename(d):48s} headline AUROC {h.get('auroc', float('nan')):.3f}  TPR@5% {h.get('tpr@05', float('nan')):.2f}  @10% {h.get('tpr@10', float('nan')):.2f}  @20% {h.get('tpr@20', float('nan')):.2f}")
        n_done += 1
    print(f"probe_metrics.json written for {n_done} runs")


# ---------------------------------------------------------------------------
# Subcommand: power -- is a low Type A (gsm8k) a power / training-size artefact? Re-estimate decodability at EQUAL power:
# per model, every task is down-sampled to the same numbers of unanimous-wrong and unanimous-correct items (the minimum over the
# model's tasks), the headline probe (linear, post, the layer the full analysis chose, grouped 5-fold CV) is RE-FITTED on each balanced
# subsample (so training size is equal too), repeated `n_draws` times; AUROC / Type A with intervals over draws x bootstrap resamples.
# The placebo probe (random weights, its own chosen layer) is re-fitted the same way.
# ---------------------------------------------------------------------------

def _hidden_run_dirs(roots):
    import glob
    need = ("analysis.json", "hidden_ids.json", "sample_config.json", "samples.jsonl", "post.npy")
    return [d for r in roots for d in sorted(glob.glob(os.path.join(r, "*"))) if all(os.path.exists(os.path.join(d, f)) for f in need)]


def _boot_values(y, s, groups, fn, n_boot, rng):
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(uniq))]
    out = []
    for _ in range(n_boot):
        ix = np.concatenate([idx_by[i] for i in rng.integers(0, len(uniq), size=len(uniq))])
        v = fn(y[ix], s[ix])
        if not np.isnan(v):
            out.append(v)
    return out


def cmd_power(args):
    import csv
    runs = []
    for d in _hidden_run_dirs(args.roots):
        cfg, a = json.load(open(os.path.join(d, "sample_config.json"))), json.load(open(os.path.join(d, "analysis.json")))
        rows = analysis_rows(load_samples(d))
        ids, sig = [r["id"] for r in rows], rows_signature(rows)
        cat = np.array([r["label"]["category"] for r in rows])
        unan = np.isin(cat, ["unan_correct", "unan_wrong"])
        pr = {p["probe"]: p for p in a.get("probes", [])}
        if "real_post_linear_unanonly" not in pr:
            continue
        runs.append({"d": d, "model": cfg["model"].split("/")[-1], "task": cfg["task"], "style": cfg.get("prompt_style") or "default", "ids": ids, "sig": sig,
                     "unan_idx": np.where(unan)[0], "y": (cat == "unan_wrong").astype(int), "groups": np.array([r["group"] for r in rows]),
                     "layer": {"real": pr["real_post_linear_unanonly"].get("layer"), "placebo": (pr.get("placebo_post_linear_unanonly") or {}).get("layer")},
                     "full": {"auroc": pr["real_post_linear_unanonly"]["auroc_unan"], "typeA": pr["real_post_linear_unanonly"]["typeA_share_corrected"],
                              "ci": pr["real_post_linear_unanonly"].get("typeA_share_ci"), "auroc_ci": pr["real_post_linear_unanonly"].get("auroc_unan_ci")}})
    if not runs:
        print("power: no analysed runs with hidden states under", args.roots)
        return
    rng = np.random.default_rng(args.seed)
    results, table = {}, []
    for model in sorted({r["model"] for r in runs}):
        mr = [r for r in runs if r["model"] == model]
        n_uw = {r["task"]: int(r["y"][r["unan_idx"]].sum()) for r in mr}
        n_uc = {r["task"]: int(len(r["unan_idx"]) - r["y"][r["unan_idx"]].sum()) for r in mr}
        t_uw, t_uc = min(n_uw.values()), min(n_uc.values())
        print(f"\n=== {model}: EQUAL-POWER decodability. Every task down-sampled to {t_uw} unanimous-wrong + {t_uc} unanimous-correct items "
              f"(minimum over its tasks: unan-wrong {n_uw}, unan-correct {n_uc}); probes RE-FITTED on each of {args.n_draws} balanced subsamples ===")
        print(f"  {'task':8s} {'style':7s} | {'full data: uw/uc':>16s} {'AUROC':>6s} {'Type A [CI]':>18s} | {'BALANCED probe AUROC [95%]':>28s} {'Type A [95%]':>20s} | {'BALANCED placebo AUROC [95%]':>30s}")
        pooled = {}
        for r in sorted(mr, key=lambda r: (["code", "strings", "lists", "gsm8k", "trivia"].index(r["task"]) if r["task"] in ("code", "strings", "lists", "gsm8k", "trivia") else 9)):
            uw_idx = r["unan_idx"][r["y"][r["unan_idx"]] == 1]
            uc_idx = r["unan_idx"][r["y"][r["unan_idx"]] == 0]
            res = {}
            for kind, prefix in (("real", ""), ("placebo", "placebo_")):
                L = r["layer"][kind]
                H = load_H(r["d"], prefix, "post", r["ids"], r["sig"])
                if H is None or L is None:
                    continue
                X = H.layer(int(L))
                aur, ta = [], []
                for k in range(args.n_draws):
                    sub = np.concatenate([rng.choice(uw_idx, t_uw, replace=False), rng.choice(uc_idx, t_uc, replace=False)])
                    y_s, g_s = r["y"][sub], r["groups"][sub]
                    s_s = oof_scores(X[sub], y_s, g_s, _probe("linear"), n_splits=5, seed=k)
                    aur += _boot_values(y_s, s_s, g_s, auroc, args.boot_per_draw, rng)
                    ta += [typeA_from_tpr(v) for v in _boot_values(y_s, s_s, g_s, tpr_at_fpr, args.boot_per_draw, rng)]
                    aur.append(auroc(y_s, s_s))
                res[kind] = {"auroc": float(np.mean(aur)), "auroc_ci": _ci_pair(aur), "typeA": float(np.mean([max(0.0, v) for v in ta])), "typeA_ci": _ci_pair([max(0.0, v) for v in ta]), "_aur": aur}
                del H, X
            pooled[r["task"]] = res
            results[f"{model}|{r['task']}"] = {"n_uw_full": n_uw[r["task"]], "n_uc_full": n_uc[r["task"]], "target": [t_uw, t_uc], "full": r["full"],
                                               **{k: {kk: vv for kk, vv in v.items() if kk != "_aur"} for k, v in res.items()}}
            re_, pl = res.get("real"), res.get("placebo")
            fc = r["full"]["ci"] or [float("nan")] * 2
            print(f"  {r['task']:8s} {r['style']:7s} | {n_uw[r['task']]:7d}/{n_uc[r['task']]:<8d} {r['full']['auroc']:6.3f} {r['full']['typeA']:6.2f} [{fc[0]:4.2f},{fc[1]:4.2f}] | "
                  f"{re_['auroc']:10.3f} [{re_['auroc_ci'][0]:.3f},{re_['auroc_ci'][1]:.3f}] {re_['typeA']:7.2f} [{re_['typeA_ci'][0]:4.2f},{re_['typeA_ci'][1]:4.2f}] | "
                  + (f"{pl['auroc']:12.3f} [{pl['auroc_ci'][0]:.3f},{pl['auroc_ci'][1]:.3f}]" if pl else ""))
            for kind, v in res.items():
                table.append({"model": model, "task": r["task"], "style": r["style"], "kind": kind, "n_uw_full": n_uw[r["task"]], "n_uc_full": n_uc[r["task"]],
                              "n_uw_balanced": t_uw, "n_uc_balanced": t_uc, "auroc": v["auroc"], "auroc_lo": v["auroc_ci"][0], "auroc_hi": v["auroc_ci"][1],
                              "typeA": v["typeA"], "typeA_lo": v["typeA_ci"][0], "typeA_hi": v["typeA_ci"][1]})
        if "gsm8k" in pooled and "real" in pooled["gsm8k"]:
            g = np.array(pooled["gsm8k"]["real"]["_aur"])
            for t, res in pooled.items():
                if t == "gsm8k" or "real" not in res:
                    continue
                o = np.array(res["real"]["_aur"])
                n = min(len(o), len(g))
                diff = o[rng.permutation(len(o))[:n]] - g[rng.permutation(len(g))[:n]]
                ci = _ci_pair(diff)
                results[f"{model}|{t}-minus-gsm8k"] = {"delta_auroc": float(o.mean() - g.mean()), "delta_ci": ci}
                verdict = "gsm8k CLEARLY less decodable" if ci[0] > 0 else "gsm8k CLEARLY more decodable" if ci[1] < 0 else "not distinguishable"
                print(f"    equal-power AUROC difference {t:8s} - gsm8k: {o.mean() - g.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  -> {verdict}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "equal_power.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    json.dump(results, open(os.path.join(args.out, "equal_power.json"), "w"), indent=1)
    print("\nwrote", os.path.join(args.out, "equal_power.csv"), "and .json")


# ---------------------------------------------------------------------------
# Subcommand: trivia_proxy -- within-task variation: do decodability and cot-fixability vary with a proxy of how well-known the answer is?
# Proxies available without a popularity score: accepted-alias count, answer frequency (how many of the dataset's questions share the
# normalized gold answer), question length (words), gold-answer length (words). Items are split into tertiles of each proxy.
# ---------------------------------------------------------------------------

def _tertiles(v):
    r = np.argsort(np.argsort(v, kind="stable"), kind="stable")          # rank-based, so ties never produce empty bins
    return np.minimum(r * 3 // len(v), 2)


def cmd_trivia_proxy(args):
    import csv
    from scipy.stats import spearmanr
    loaded = _discover_runs(args.roots)
    alias_map = _maybe_alias_map(loaded)
    allit = _DATASET_LOADERS["trivia"]()
    uniq = {it["qid"]: it for it in allit}
    gold_cnt = Counter(normalize_answer(it["value"]) for it in uniq.values())
    rng = np.random.default_rng(args.seed)
    table, results = [], {}
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in _terse_cot_pairs(loaded):
        if t != "trivia":
            continue
        ar = analysis_rows(rows_t)
        oof = load_oof(dt, [r["id"] for r in ar], rows_signature(ar))
        sc = dict(zip(oof["ids"], oof["scores"]["real_post_linear_unanonly"])) if oof else {}
        kt, kc = _keys_for(rows_t, t, False, alias_map), _keys_for(rows_c, t, False, alias_map)
        cmap = {r["id"]: r for r in rows_c}
        I = []
        for r in rows_t:
            if r["id"] not in cmap:
                continue
            meta = r.get("meta", {})
            vt, vc = item_vote(kt[r["id"]], r["truth"]), item_vote(kc[r["id"]], r["truth"])
            it = uniq.get(meta.get("qid"), {})
            q = r["user"].split(chr(10))[0].replace("Question:", "").strip()
            I.append({"id": r["id"], "grp": r["group"], "ok": vt["correct"] and vt["n_valid"] >= 12, "usable": vt["n_valid"] >= 12,
                      "uw": vt["n_valid"] >= 12 and vt["share"] == 1.0 and not vt["correct"], "uc": vt["n_valid"] >= 12 and vt["share"] == 1.0 and vt["correct"],
                      "fixed": (vc["n_valid"] >= 12 and vc["correct"]) if vc["n_valid"] >= 12 else None, "score": sc.get(r["id"], float("nan")),
                      "p": {"accepted aliases": len(meta.get("aliases_norm", [])), "answer frequency (log1p)": float(np.log1p(gold_cnt.get(r["truth"], 1))),
                            "question length (words)": len(q.split()), "gold answer length (words)": len(str(meta.get("value", "")).split())}})
        print(f"\n=== {m} / trivia / {s1}->cot: {len(I)} items; terse-unanimous-wrong {sum(i['uw'] for i in I)}, unanimous-correct {sum(i['uc'] for i in I)} ===")
        for pname in I[0]["p"]:
            v = np.array([i["p"][pname] for i in I], dtype=float)
            tb = _tertiles(v)
            rho_acc = spearmanr(v[[i["usable"] for i in I]], np.array([i["ok"] for i in I], dtype=float)[[i["usable"] for i in I]])
            uwm = np.array([i["uw"] for i in I])
            fx = [(v[k], i["fixed"]) for k, i in enumerate(I) if i["uw"] and i["fixed"] is not None]
            rho_fix = spearmanr([a for a, _ in fx], [float(b) for _, b in fx]) if len(fx) > 5 else None
            print(f"  proxy: {pname:28s} | Spearman with terse accuracy {rho_acc[0]:+.3f} (p={rho_acc[1]:.3f})" +
                  (f" | with cot-fixed among terse-UW {rho_fix[0]:+.3f} (p={rho_fix[1]:.3f})" if rho_fix else ""))
            print(f"    {'tertile':8s} {'range':>14s} {'n':>5s} {'terse acc':>9s} {'UW share':>9s} | {'cot fixes UW':>22s} | {'AUROC UW vs UC [95% CI]':>26s} {'Type A':>7s}")
            aur_by = {}
            for b in range(3):
                mk = tb == b
                items = [i for i, k in zip(I, mk) if k]
                us = [i for i in items if (i["uw"] or i["uc"]) and not np.isnan(i["score"])]
                nfix = [i for i in items if i["uw"] and i["fixed"] is not None]
                k1 = sum(i["fixed"] for i in nfix)
                fci = _wilson(k1, len(nfix))
                y = np.array([1 if i["uw"] else 0 for i in us])
                s = np.array([i["score"] for i in us])
                g = np.array([i["grp"] for i in us])
                if len(us) >= 20 and y.sum() >= 5 and (1 - y).sum() >= 5:
                    bv = _boot_values(y, s, g, auroc, args.n_boot, rng)
                    a_, ci = auroc(y, s), _ci_pair(bv)
                    aur_by[b] = (np.array(bv), a_)
                    ta = max(0.0, typeA_from_tpr(tpr_at_fpr(y, s)))
                    astr = f"{a_:.3f} [{ci[0]:.3f},{ci[1]:.3f}]"
                else:
                    a_, ci, ta, astr = float("nan"), [float("nan")] * 2, float("nan"), "(too few items)"
                acc = float(np.mean([i["ok"] for i in items if i["usable"]]))
                print(f"    {['low', 'mid', 'high'][b]:8s} {v[mk].min():6.1f}-{v[mk].max():<6.1f} {len(items):5d} {100 * acc:8.1f}% {100 * np.mean([i['uw'] for i in items]):8.1f}% | "
                      f"{100 * k1 / max(1, len(nfix)):6.1f}% [{100 * fci[0]:4.1f},{100 * fci[1]:4.1f}] n={len(nfix):3d} | {astr:>26s} {ta:7.2f}")
                table.append({"model": m, "proxy": pname, "tertile": ["low", "mid", "high"][b], "n": len(items), "terse_acc": acc, "uw_share": float(np.mean([i["uw"] for i in items])),
                              "n_uw": len(nfix), "cot_fixes": k1 / max(1, len(nfix)), "fix_lo": fci[0], "fix_hi": fci[1], "auroc": a_, "auroc_lo": ci[0], "auroc_hi": ci[1], "typeA": ta,
                              "spearman_acc": rho_acc[0], "spearman_fixed": rho_fix[0] if rho_fix else None})
            if 0 in aur_by and 2 in aur_by:
                d = aur_by[2][1] - aur_by[0][1]
                dci = _ci_pair(aur_by[2][0][rng.permutation(len(aur_by[2][0]))] - aur_by[0][0][rng.permutation(len(aur_by[0][0]))])
                print(f"    decodability high - low tertile (AUROC): {d:+.3f} [{dci[0]:+.3f},{dci[1]:+.3f}]")
            results[f"{m}|{pname}"] = {"spearman_acc": float(rho_acc[0]), "spearman_acc_p": float(rho_acc[1]),
                                       "spearman_fixed": float(rho_fix[0]) if rho_fix else None, "spearman_fixed_p": float(rho_fix[1]) if rho_fix else None}
    if table:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "trivia_proxy.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        json.dump(results, open(os.path.join(args.out, "trivia_proxy.json"), "w"), indent=1)
        print("\nwrote", os.path.join(args.out, "trivia_proxy.csv"), "and .json")


# ---------------------------------------------------------------------------
# Subcommand: graders -- (A) how often the format placeholder is echoed, (B) time-dependent questions, (C) the main trivia numbers side by side under the
# grader versions v1 (original exact match) / v2 (main grader) / v3 (proposal: whole-word containment + year range), each with strict and lenient parsing,
# and (D) excluding time-dependent questions. Type A is re-fitted per grader at the layer the full analysis chose (headline probe, unanimous-only fit).
# ---------------------------------------------------------------------------

def _typeA_for_labels(d, rows_t, keys_t, analysis, seed=0, n_boot=500):
    """Headline-probe AUROC / Type A when the labels come from `keys_t` (another grader). The hidden states are those of the stored analysis rows."""
    pr = {p["probe"]: p for p in analysis.get("probes", [])}
    layer = (pr.get("real_post_linear_unanonly") or {}).get("layer")
    ar = analysis_rows(rows_t)
    ids, sig = [r["id"] for r in ar], rows_signature(ar)
    H = load_H(d, "", "post", ids, sig)
    if H is None or layer is None:
        return None
    labs = [label_step(keys_t[r["id"]], r["truth"], 12) for r in ar]
    cat = np.array([l["category"] for l in labs])
    unan = np.isin(cat, ["unan_correct", "unan_wrong"])
    y = np.array([0 if l.get("majority_correct") else 1 for l in labs])
    yu = (cat == "unan_wrong").astype(int)
    if int(yu[unan].sum()) < 10 or int((1 - yu[unan]).sum()) < 10:
        return None
    groups = np.array([r["group"] for r in ar])
    sc = oof_scores(H.layer(int(layer)), np.where(unan, yu, y), groups, _probe("linear"), n_splits=5, fit_mask=unan, seed=seed)
    yy, ss, gg = yu[unan], sc[unan], groups[unan]
    t = typeA_from_tpr(tpr_at_fpr(yy, ss))
    lo, hi = group_bootstrap(yy, ss, gg, tpr_at_fpr, n_boot=n_boot)
    return {"auroc": auroc(yy, ss), "typeA": max(0.0, t), "typeA_ci": [max(0.0, typeA_from_tpr(lo)), typeA_from_tpr(hi)], "n_uw": int(yy.sum()), "n_uc": int((1 - yy).sum()), "layer": int(layer)}


def _split_half_block(kt, kc, truth, ids, n_boot):
    """Split-half control (select unanimous-wrong items on terse samples 1-8; control = terse 9-16; cot = cot 9-16) for one set of items; None if too few."""
    if len(ids) < 20:
        return None
    sel, ctrl, cot = split_half_arrays(kt, kc, truth, ids, "b")
    return regress_stats(sel, ctrl, cot, np.arange(len(ids)), n_boot=min(n_boot, 500))


def _sh_fields(sh):
    if not sh:
        return {"sh_n_selected": None, "sh_control_still_uw": None, "sh_cot_still_uw": None, "sh_effect_still_uw": None, "sh_effect_lo": None, "sh_effect_hi": None,
                "sh_effect_maj_correct": None, "sh_effect_maj_correct_lo": None, "sh_effect_maj_correct_hi": None}
    return {"sh_n_selected": sh["n_selected"], "sh_control_still_uw": sh["control"]["still_uw"], "sh_cot_still_uw": sh["cot"]["still_uw"],
            "sh_effect_still_uw": sh["effect"]["still_uw"], "sh_effect_lo": sh["effect_ci"]["still_uw"][0], "sh_effect_hi": sh["effect_ci"]["still_uw"][1],
            "sh_effect_maj_correct": sh["effect"]["maj_correct"], "sh_effect_maj_correct_lo": sh["effect_ci"]["maj_correct"][0], "sh_effect_maj_correct_hi": sh["effect_ci"]["maj_correct"][1]}


def _popqa_bin_rows(rule, rows_t, kt, kc, tr, ids, n_boot, table, m, s1):
    """PopQA per popularity bin (0 = rarest ... 4 = most famous) under one grader: accuracy, unanimous-wrong share, cot fixes, split-half control."""
    bin_of = {r["id"]: r["meta"].get("pop_bin") for r in rows_t}
    print(f"  {'':6s} per popularity bin ({rule}, strict): {'bin':>4s} {'items':>6s} | {'terse acc':>9s} {'UW share (n)':>14s} | {'cot fixes UW':>13s} | {'split-half: ctrl still-UW':>26s} {'cot still-UW':>13s} {'effect on majority-correct [95% CI]':>38s}")
    for b in range(5):
        ib = [i for i in ids if bin_of.get(i) == b]
        if not ib:
            continue
        vt = {i: item_vote(kt[i], tr[i]) for i in ib}
        vc = {i: item_vote(kc[i], tr[i]) for i in ib}
        ut = [vt[i]["correct"] for i in ib if vt[i]["n_valid"] >= 12]
        uc = [vc[i]["correct"] for i in ib if vc[i]["n_valid"] >= 12]
        uw = [i for i in ib if vt[i]["n_valid"] >= 12 and vt[i]["share"] == 1.0 and not vt[i]["correct"]]
        fixed = sum(1 for i in uw if vc[i]["n_valid"] >= 12 and vc[i]["correct"])
        sh = _split_half_block(kt, kc, tr, ib, n_boot)
        shs = (f"{100 * sh['control']['still_uw']:25.0f}% {100 * sh['cot']['still_uw']:12.0f}% {100 * sh['effect']['maj_correct']:+8.0f}pp "
               f"[{100 * sh['effect_ci']['maj_correct'][0]:+4.0f},{100 * sh['effect_ci']['maj_correct'][1]:+4.0f}] (n sel {sh['n_selected']})") if sh else "n/a"
        print(f"  {'':6s} {'':26s} {b:>4d} {len(ib):6d} | {np.mean(ut) if ut else float('nan'):9.3f} {100 * len(uw) / len(ib):6.1f}% ({len(uw):3d}) | {100 * fixed / max(1, len(uw)):6.1f}% ({fixed}/{len(uw)}) | {shs}")
        table.append({"task": "popqa", "bin": b, **_sh_fields(sh), "model": m, "terse_style": s1, "grader": rule, "parse": "strict", "excl_time_dependent": False, "items": len(ib),
                      "terse_acc": float(np.mean(ut)) if ut else None, "cot_acc": float(np.mean(uc)) if uc else None, "n_unan_wrong": len(uw), "unan_wrong_share": len(uw) / len(ib),
                      "cot_fixes": fixed / max(1, len(uw))})


def cmd_graders(args):
    import csv
    loaded = _discover_runs(args.roots)
    items = {it["qid"]: it for it in _DATASET_LOADERS["trivia"]()} if any(c["task"] == "trivia" for _, _, c, _ in loaded) else {}
    maps = {"trivia": {r_: _trivia_info_map(r_, items) for r_ in ("v1", "v2", "v3")}}
    if any(c["task"] == "popqa" for _, _, c, _ in loaded):
        pitems = {}
        try:
            for it in _DATASET_LOADERS["popqa"]():
                if it["possible_answers"]:
                    pitems[f"popqa:{it['id']}"] = {"value": it["possible_answers"][0], "aliases": it["possible_answers"], "norm_aliases": ()}
        except Exception as e_:
            print(f"WARNING: popqa dataset not available ({type(e_).__name__}); aliases come from the runs (v3 year ranges only from the gold value)")
        for _, _, c_, rows_ in loaded:                                  # items the dataset does not have: gold value + normalized aliases stored in the run
            if c_["task"] == "popqa":
                for r_ in rows_:
                    k_ = _knowledge_key("popqa", r_["meta"])
                    if k_ not in pitems:
                        pitems[k_] = {"value": r_["meta"].get("value", r_["truth"]), "aliases": [], "norm_aliases": tuple(r_["meta"].get("aliases_norm", ()))}
        maps["popqa"] = {r_: _trivia_info_map(r_, pitems) for r_ in ("v1", "v2", "v3")}
    jmap = None
    if getattr(args, "judge_cache", ""):
        jc = json.load(open(args.judge_cache))
        jmap = {q: {a for a, v in d.items() if v == "correct"} for q, d in jc["verdicts"].items()}
        print(f"judge cache: {jc['judge_model']} (prompt {jc.get('prompt_version')}), {jc['n_pairs']} pairs judged; 'v2+judge' = v2 plus every answer the judge called correct")
    # ---- A: placeholder echo ----
    print("=== A. ECHOED FORMAT PLACEHOLDER ('ANSWER: <short answer>' etc.): samples whose last ANSWER line is a template, not an answer ===")
    print(f"  {'model':24s} {'task':9s} {'style':15s} {'samples':>8s} {'echoes':>7s} {'%':>6s} {'steps with >=1 echo':>20s}")
    echo_rows = []
    for root, d, cfg, rows in sorted(loaded, key=lambda x: (x[2]["model"], x[2]["task"], x[2].get("prompt_style") or "default")):
        n = e = steps = 0
        for r in rows:
            k = 0
            for x in r["samples"]:
                n += 1
                mm = list(_ANS_LINE.finditer(x["text"]))
                if mm and _is_placeholder(mm[-1].group(1)):
                    k += 1
            e += k
            steps += k > 0
        if e:
            print(f"  {cfg['model'].split('/')[-1]:24s} {cfg['task']:9s} {(cfg.get('prompt_style') or 'default'):15s} {n:8d} {e:7d} {100 * e / n:6.2f} {steps:12d} / {len(rows)}")
        echo_rows.append({"model": cfg["model"].split("/")[-1], "task": cfg["task"], "style": cfg.get("prompt_style") or "default", "samples": n, "echoes": e, "steps_with_echo": steps, "steps": len(rows)})
    tot = {}
    for r in echo_rows:
        tot.setdefault((r["model"], r["task"] in ("trivia", "popqa")), [0, 0])
        tot[(r["model"], r["task"] in ("trivia", "popqa"))][0] += r["echoes"]
        tot[(r["model"], r["task"] in ("trivia", "popqa"))][1] += r["samples"]
    for (m, kn), (e, n) in sorted(tot.items()):
        print(f"  total {m:24s} {'knowledge tasks (trivia / popqa)' if kn else 'all other tasks':32s} {e}/{n} samples ({100 * e / max(1, n):.2f}%)")
    # ---- B: time-dependent questions ----
    print("\n=== B. TIME-DEPENDENT QUESTIONS (strong = 'current', 'this year', 'today', ...; weak = 'who is (the)') ===")
    qf = {}
    for root, d, cfg, rows in loaded:
        if cfg["task"] == "trivia" and (cfg.get("prompt_style") or "default") in ("default", "direct"):
            c = Counter(time_dependent(out_q(r)) for r in rows)
            print(f"  {cfg['model'].split('/')[-1]:24s} {len(rows)} items: strong {c['strong']} ({100 * c['strong'] / len(rows):.1f}%), weak {c['weak']} ({100 * c['weak'] / len(rows):.1f}%), flagged total {c['strong'] + c['weak']}")
            qf[cfg["model"].split("/")[-1]] = {r["id"]: time_dependent(out_q(r)) for r in rows}
    # ---- C / D: main numbers side by side ----
    table = []
    for m, t, s1, (dt, cfg_t, rows_t), (dc, cfg_c, rows_c) in _terse_cot_pairs(loaded):
        if t not in ("trivia", "popqa"):
            continue
        ana = json.load(open(os.path.join(dt, "analysis.json"))) if os.path.exists(os.path.join(dt, "analysis.json")) else {}
        cmap = {r["id"]: r for r in rows_c}
        print(f"\n=== C. {m} {t}, {s1} -> cot: main numbers under each grader (items with a cot run: {sum(r['id'] in cmap for r in rows_t)}) ===")
        print(f"  {'grader':6s} {'parse':8s} {'items':>12s} | {'terse acc':>9s} {'cot acc':>8s} {'cot gain':>8s} | {'unan-wrong share (n)':>22s} | {'cot fixes terse-UW [95% CI]':>30s} | {'Type A [95% CI] (AUROC)':>30s}")
        for rule in (("v1",) if t == "trivia" else ()) + ("v2", "v3") + (("v2+judge",) if jmap else ()):
            base = rule.split("+")[0]
            jm = jmap if "judge" in rule else None
            for lenient in (False, True):
                for excl in (False, True):
                    if excl and (rule == "v1" or lenient or t != "trivia"):
                        continue
                    kt = _keys_for(rows_t, t, lenient, maps[t][base], base, judge=jm)
                    kc = _keys_for(rows_c, t, lenient, maps[t][base], base, judge=jm)
                    ids = [r["id"] for r in rows_t if r["id"] in cmap and not (excl and qf.get(m, {}).get(r["id"]))]
                    tr = {r["id"]: r["truth"] for r in rows_t}
                    vt = {i: item_vote(kt[i], tr[i]) for i in ids}
                    vc = {i: item_vote(kc[i], tr[i]) for i in ids}
                    ut = [vt[i]["correct"] for i in ids if vt[i]["n_valid"] >= 12]
                    uc = [vc[i]["correct"] for i in ids if vc[i]["n_valid"] >= 12]
                    uw = [i for i in ids if vt[i]["n_valid"] >= 12 and vt[i]["share"] == 1.0 and not vt[i]["correct"]]
                    fixed = sum(1 for i in uw if vc[i]["n_valid"] >= 12 and vc[i]["correct"])
                    wl = _wilson(fixed, len(uw))
                    ta = None
                    if not lenient and not excl and ana:
                        try:
                            ta = _typeA_for_labels(dt, rows_t, kt, ana, n_boot=args.n_boot)
                        except Exception as e_:
                            print("   (Type A refit failed:", type(e_).__name__, str(e_)[:80], ")")
                    tas = f"{ta['typeA']:.2f} [{ta['typeA_ci'][0]:.2f},{ta['typeA_ci'][1]:.2f}] ({ta['auroc']:.2f})" if ta else "n/a"
                    label = f"{rule}{' excl.time' if excl else ''}"
                    print(f"  {label:6s} {'lenient' if lenient else 'strict':8s} {len(ids):12d} | {np.mean(ut):9.3f} {np.mean(uc):8.3f} {np.mean(uc) - np.mean(ut):+8.3f} | "
                          f"{100 * len(uw) / len(ids):10.1f}% ({len(uw):3d}) {'':5s}| {100 * fixed / max(1, len(uw)):8.1f}% [{100 * wl[0]:4.1f},{100 * wl[1]:4.1f}] ({fixed}/{len(uw)}) {'':3s}| {tas:>30s}")
                    sh = _split_half_block(kt, kc, tr, ids, args.n_boot)
                    if sh:
                        print(f"  {'':6s} {'':8s} {'':12s} |   split-half control (n selected {sh['n_selected']}): terse 9-16 still-UW {100 * sh['control']['still_uw']:.0f}%, cot still-UW {100 * sh['cot']['still_uw']:.0f}%, "
                              f"effect {100 * sh['effect']['still_uw']:+.0f}pp [{100 * sh['effect_ci']['still_uw'][0]:+.0f},{100 * sh['effect_ci']['still_uw'][1]:+.0f}], majority-correct {100 * sh['effect']['maj_correct']:+.0f}pp "
                              f"[{100 * sh['effect_ci']['maj_correct'][0]:+.0f},{100 * sh['effect_ci']['maj_correct'][1]:+.0f}]")
                    if t == "popqa" and not lenient:
                        _popqa_bin_rows(rule, rows_t, kt, kc, tr, ids, args.n_boot, table, m, s1)
                    table.append({"task": t, "bin": None, **_sh_fields(sh), "model": m, "terse_style": s1, "grader": rule, "parse": "lenient" if lenient else "strict", "excl_time_dependent": excl, "items": len(ids),
                                  "terse_acc": float(np.mean(ut)), "cot_acc": float(np.mean(uc)), "cot_gain": float(np.mean(uc) - np.mean(ut)), "n_unan_wrong": len(uw),
                                  "unan_wrong_share": len(uw) / len(ids), "cot_fixes": fixed / max(1, len(uw)), "cot_fixes_lo": wl[0], "cot_fixes_hi": wl[1],
                                  "typeA": ta["typeA"] if ta else None, "typeA_lo": ta["typeA_ci"][0] if ta else None, "typeA_hi": ta["typeA_ci"][1] if ta else None,
                                  "probe_auroc": ta["auroc"] if ta else None, "probe_n_uw": ta["n_uw"] if ta else None, "probe_n_uc": ta["n_uc"] if ta else None})
    if table:
        os.makedirs(args.out, exist_ok=True)
        fields = list(dict.fromkeys(k for r_ in table for k in r_))
        with open(os.path.join(args.out, "trivia_graders.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(table)
        json.dump({"echo": echo_rows, "table": table}, open(os.path.join(args.out, "trivia_graders.json"), "w"), indent=1)
        print("\nwrote", os.path.join(args.out, "trivia_graders.csv"), "and .json")


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Subcommand: router  ("think only when flagged" policy, simulated from saved data)
# ---------------------------------------------------------------------------

ROUTER_TRIGGERS = [  # (label, key in oof_scores.npz, needs hidden states?)
    ("probe (unanimous-only fit)", "real_post_linear_unanonly", True),
    ("probe (all-steps fit)", "real_post_linear_all", True),
    ("placebo probe (all-steps fit)", "placebo_post_linear_all", True),
    ("answer length", "output_length_all", False),
    ("log-prob", "output_neg_logprob_all", False),
    ("length + log-prob", "output_len_logprob_all", False),
    ("text TF-IDF", "text_post_tfidf_all", False),
]
ROUTER_FRACS = (0.1, 0.2, 0.3)


def router_curve(score, gain, acc_t, noise):
    """Accuracy after flagging the top-scored steps (ties broken by `noise`) and re-answering them with the cot majority.
    Returns acc[k] for k = 0..n flagged steps (k = 0: always terse, k = n: always cot)."""
    order = np.lexsort((noise, -np.asarray(score, dtype=float)))
    return acc_t + np.concatenate([[0.0], np.cumsum(gain[order])]) / len(gain)


def router_metrics(acc, acc_cot, thr=0.95, fracs=ROUTER_FRACS):
    """Area under accuracy vs flagged-fraction q (= area under accuracy vs cost, divided by the cost range of the cot calls),
    the smallest flagged fraction reaching `thr` x always-cot accuracy, and accuracy at fixed flagged fractions."""
    n = len(acc) - 1
    q = np.arange(n + 1) / n
    auc = float(np.sum((acc[1:] + acc[:-1]) / 2 * np.diff(q)))
    q95 = float(np.argmax(acc >= thr * acc_cot - 1e-12) / n)
    return {"auc": auc, "q95": q95, **{f"acc@{int(f * 100)}": float(acc[int(round(f * n))]) for f in fracs}}


def router_random(acc_t, acc_c, n, thr=0.95, fracs=ROUTER_FRACS):
    """Random trigger, in expectation: accuracy is linear in the flagged fraction (no sampling noise)."""
    q95 = 0.0 if acc_t >= thr * acc_c - 1e-12 else (thr * acc_c - acc_t) / (acc_c - acc_t)
    return {"auc": (acc_t + acc_c) / 2, "q95": float(q95), **{f"acc@{int(f * 100)}": acc_t + f * (acc_c - acc_t) for f in fracs}}


def router_eval(terse_ok, cot_ok, scores, groups, noise, n_boot=1000, seed=0, thr=0.95):
    """scores: {label: array}. Adds 'random', 'perfect error detector' (flags every wrong terse answer first) and
    'oracle' (knows exactly which steps cot fixes) to the learned triggers. Returns (point metrics, bootstrap draws)."""
    terse_ok, cot_ok = np.asarray(terse_ok, dtype=float), np.asarray(cot_ok, dtype=float)
    gain = cot_ok - terse_ok
    sc = dict(scores)
    sc["perfect error detector"] = 1.0 - terse_ok
    sc["oracle (knows cot helps)"] = gain

    def one(idx, g_noise):
        t, c, gn = terse_ok[idx], cot_ok[idx], gain[idx]
        at, ac = float(t.mean()), float(c.mean())
        m = {"always terse": {"acc": at}, "always cot": {"acc": ac},
             "random": router_random(at, ac, len(idx), thr)}
        for name, s in sc.items():
            m[name] = router_metrics(router_curve(s[idx], gn, at, g_noise[idx]), ac, thr)
        return m, at, ac

    point, _, _ = one(np.arange(len(terse_ok)), noise)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        draws.append(one(idx, noise)[0])
    return point, draws


def _ci(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    return [float("nan")] * 2 if len(v) == 0 else [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def router_summary(point, draws, c_terse, c_cot, overhead, names, ref="probe (unanimous-only fit)"):
    """Adds cost, bootstrap CIs and paired differences to `ref`. cost95 = cost per step at the 95% point =
    c_terse + overhead(trigger) + q95 * c_cot (the always-cot policy costs c_cot per step)."""
    out = {}
    for name in names:
        ovh = overhead.get(name, 0.0)
        rec = dict(point[name])
        if "q95" in rec:
            rec["cost95"] = c_terse + ovh + rec["q95"] * c_cot
            rec["cost95_rel_always_cot"] = rec["cost95"] / c_cot
            bq = [d[name]["q95"] for d in draws]
            rec["q95_ci"] = _ci(bq)
            c95 = [c_terse + ovh + b * c_cot for b in bq]
            rec["cost95_ci"] = _ci(c95)
            rec["auc_ci"] = _ci([d[name]["auc"] for d in draws])
            for f in ROUTER_FRACS:
                k = f"acc@{int(f * 100)}"
                rec[k + "_ci"] = _ci([d[name][k] for d in draws])
            if ref in point and name != ref:
                rec["auc_diff_vs_ref"] = point[ref]["auc"] - point[name]["auc"]
                rec["auc_diff_vs_ref_ci"] = _ci([d[ref]["auc"] - d[name]["auc"] for d in draws])
                rec["cost95_diff_vs_ref"] = (c_terse + overhead.get(ref, 0.0) + point[ref]["q95"] * c_cot) - rec["cost95"]
                rec["cost95_diff_vs_ref_ci"] = _ci([(overhead.get(ref, 0.0) + d[ref]["q95"] * c_cot) - (ovh + d[name]["q95"] * c_cot) for d in draws])
        else:
            rec["acc_ci"] = _ci([d[name]["acc"] for d in draws])
        out[name] = rec
    return out


def _find_runs(roots):
    """{(model, task): {style: dir}} over all run folders under the roots (first folder wins)."""
    found = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            cp = os.path.join(d, "sample_config.json")
            if not (os.path.exists(cp) and os.path.exists(os.path.join(d, "samples.jsonl"))):
                continue
            c = json.load(open(cp))
            style = c.get("prompt_style") or "default"
            found.setdefault((c["model"], c["task"]), {}).setdefault(style, d)
    return found


def _timing_lookup(roots, d, stage, model, task):
    key = f"{stage} {model.split('/')[-1]}/{task}"
    for folder in [os.path.dirname(d)] + list(roots):
        p = os.path.join(folder, "timing.json")
        if os.path.exists(p):
            t = json.load(open(p))
            if key in t:
                return float(t[key])
    return None


def cmd_router(args):
    import csv
    found = _find_runs(args.roots)
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for (model, task), styles in sorted(found.items()):
        if "default" not in styles or "cot" not in styles:
            continue
        if args.model_filter and args.model_filter not in model:
            continue
        dd, dc = styles["default"], styles["cot"]
        rows_d = load_samples(dd)
        rows_c = {r["id"]: r for r in load_samples(dc)}
        ar = analysis_rows(rows_d)
        ids = [r["id"] for r in ar]
        oof = load_oof(dd, ids, rows_signature(ar))
        if oof is None:
            print(f"{model} {task}: {dd} has no oof_scores.npz -> run `analyze` (or `rescore`) on the default run first")
            continue
        keep = []
        for i, r in enumerate(ar):
            c = rows_c.get(r["id"])
            if c is not None and c["label"]["category"] != "low_valid" and not c["label"].get("tie", False):
                keep.append(i)
        keep = np.array(keep, dtype=int)
        print(f"\n== {model.split('/')[-1]} / {task}: {len(keep)} paired steps "
              f"(default analysis rows {len(ar)}, cot rows {len(rows_c)}; dropped low_valid/tied in either style)")
        if len(keep) < 0.9 * min(len(ar), len(rows_c)):
            print(f"   WARNING: only {len(keep)} common usable steps: are the two runs on the same step ids (same seed / n_steps)?")
        if len(keep) < 50:
            print("   too few common steps; skipping")
            continue
        terse_ok = np.array([1.0 if ar[i]["label"]["majority_correct"] else 0.0 for i in keep])
        cot_ok = np.array([1.0 if rows_c[ar[i]["id"]]["label"]["majority_correct"] else 0.0 for i in keep])
        groups = oof["groups"][keep]
        scores = {lab: oof["scores"][key][keep] for lab, key, _ in ROUTER_TRIGGERS if key in oof["scores"]}
        hidden_keys = {lab for lab, _, hid in ROUTER_TRIGGERS if hid}
        sc_d, sc_c = json.load(open(os.path.join(dd, "sample_config.json"))), json.load(open(os.path.join(dc, "sample_config.json")))
        c_terse = max(0.0, sc_d["sampling_seconds"] - args.startup_s) / sc_d["n_steps"]
        c_cot = max(0.0, sc_c["sampling_seconds"] - args.startup_s) / sc_c["n_steps"]
        hid_s = _timing_lookup(args.roots, dd, "hidden", model, task)
        if args.probe_overhead_s is not None:
            ovh_step = args.probe_overhead_s
        elif hid_s is not None:
            ovh_step = hid_s / sc_d["n_steps"]
        else:
            ovh_step = 0.0
            print("   WARNING: no hidden-state timing found; probe overhead assumed 0 (use --probe_overhead_s)")
        overhead = {lab: ovh_step for lab in hidden_keys}
        noise = np.random.default_rng(0).random(len(keep))
        point, draws = router_eval(terse_ok, cot_ok, scores, groups, noise, n_boot=args.n_boot)
        names = ["random"] + list(scores) + ["perfect error detector", "oracle (knows cot helps)"]
        summ = router_summary(point, draws, c_terse, c_cot, overhead, names)
        summ["always terse"] = {**point["always terse"], "acc_ci": _ci([d["always terse"]["acc"] for d in draws]), "cost": c_terse}
        summ["always cot"] = {**point["always cot"], "acc_ci": _ci([d["always cot"]["acc"] for d in draws]), "cost": c_cot}
        # full curves (point estimate) for the plot
        curves = {n: router_curve(scores[n], cot_ok - terse_ok, float(terse_ok.mean()), noise).tolist() for n in scores}
        curves["perfect error detector"] = router_curve(1 - terse_ok, cot_ok - terse_ok, float(terse_ok.mean()), noise).tolist()
        curves["oracle (knows cot helps)"] = router_curve(cot_ok - terse_ok, cot_ok - terse_ok, float(terse_ok.mean()), noise).tolist()
        results[f"{model.split('/')[-1]}__{task}"] = {
            "model": model, "task": task, "n_steps": int(len(keep)), "cost_terse_s_per_step": c_terse, "cost_cot_s_per_step": c_cot,
            "probe_overhead_s_per_step": ovh_step, "startup_s_subtracted": args.startup_s, "threshold": 0.95,
            "triggers": summ, "curves": curves}
        at, ac = summ["always terse"], summ["always cot"]
        print(f"   accuracy: always terse {at['acc']:.3f} [{at['acc_ci'][0]:.3f},{at['acc_ci'][1]:.3f}] | always cot {ac['acc']:.3f} "
              f"[{ac['acc_ci'][0]:.3f},{ac['acc_ci'][1]:.3f}] | cost/step: terse {c_terse:.3f}s, cot {c_cot:.3f}s, probe overhead {ovh_step:.3f}s")
        print(f"   {'trigger':32s} {'AUC':>6s} {'[95% CI]':>15s}  {'q95':>5s} {'cost@95% (s/step)':>18s} {'[95% CI]':>15s}  {'vs always-cot':>13s}  {'acc@10%':>7s} {'acc@30%':>7s}")
        for n in names:
            r = summ[n]
            print(f"   {n:32s} {r['auc']:6.3f} [{r['auc_ci'][0]:.3f},{r['auc_ci'][1]:.3f}]  {r['q95']:5.2f} {r['cost95']:18.3f} "
                  f"[{r['cost95_ci'][0]:.3f},{r['cost95_ci'][1]:.3f}]  {r['cost95_rel_always_cot']:12.2f}x  {r['acc@10']:7.3f} {r['acc@30']:7.3f}")
        if "probe (unanimous-only fit)" in summ:
            for n in names:
                r = summ[n]
                if "auc_diff_vs_ref" in r and n in ("random", "answer length", "log-prob", "length + log-prob", "text TF-IDF", "placebo probe (all-steps fit)"):
                    print(f"   probe(unan-only) minus {n:30s}: dAUC {r['auc_diff_vs_ref']:+.3f} [{r['auc_diff_vs_ref_ci'][0]:+.3f},{r['auc_diff_vs_ref_ci'][1]:+.3f}]"
                          f"   dcost@95% {r['cost95_diff_vs_ref']:+.3f} s/step [{r['cost95_diff_vs_ref_ci'][0]:+.3f},{r['cost95_diff_vs_ref_ci'][1]:+.3f}] (negative = probe cheaper)")
    if not results:
        print("router: no (model, task) with a default run (with oof_scores.npz) AND a cot run on common steps found under", args.roots)
        return
    json.dump(results, open(os.path.join(args.out, "router.json"), "w"), indent=1)
    rows = []
    for key, res in results.items():
        for n, r in res["triggers"].items():
            rows.append({"run": key, "task": res["task"], "trigger": n, "n_steps": res["n_steps"],
                         "auc": r.get("auc"), "auc_lo": (r.get("auc_ci") or [None, None])[0], "auc_hi": (r.get("auc_ci") or [None, None])[1],
                         "q95": r.get("q95"), "cost95_s_per_step": r.get("cost95"), "cost95_lo": (r.get("cost95_ci") or [None, None])[0],
                         "cost95_hi": (r.get("cost95_ci") or [None, None])[1], "cost95_rel_always_cot": r.get("cost95_rel_always_cot"),
                         "accuracy": r.get("acc"), "acc@10": r.get("acc@10"), "acc@20": r.get("acc@20"), "acc@30": r.get("acc@30")})
    with open(os.path.join(args.out, "router_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"random": ("0.55", "--", 1.2), "perfect error detector": ("0.2", ":", 1.4), "oracle (knows cot helps)": ("0.0", ":", 1.4),
             "probe (unanimous-only fit)": ("#1f77b4", "-", 3.0), "probe (all-steps fit)": ("#ff7f0e", "-", 1.8),
             "placebo probe (all-steps fit)": ("#8c564b", "--", 1.4), "answer length": ("#2ca02c", "-.", 1.4),
             "log-prob": ("#d62728", "-.", 1.4), "length + log-prob": ("#9467bd", "-.", 1.4), "text TF-IDF": ("#e377c2", "--", 1.4)}
    keys = list(results)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.8 * len(keys) + 3, 4.6), squeeze=False)
    for ax, key in zip(axes[0], keys):
        res = results[key]
        ct, cc, ovh = res["cost_terse_s_per_step"], res["cost_cot_s_per_step"], res["probe_overhead_s_per_step"]
        n = res["n_steps"]
        q = np.arange(n + 1) / n
        at, ac = res["triggers"]["always terse"]["acc"], res["triggers"]["always cot"]["acc"]
        for name in ["random"] + [t for t in res["curves"]]:
            col, ls, lw = style.get(name, ("k", "-", 1))
            if name == "random":
                yv, o = at + q * (ac - at), 0.0
            else:
                yv, o = np.array(res["curves"][name]), ovh if name in {l for l, _, h in ROUTER_TRIGGERS if h} else 0.0
            ax.plot(ct + o + q * cc, yv, color=col, ls=ls, lw=lw, label=name)
        ax.scatter([ct, cc], [at, ac], marker="*", s=170, color="k", zorder=5, label="always terse / always cot")
        ax.axhline(0.95 * ac, color="0.7", lw=0.8)
        ax.set_title(key.replace("__", " / "))
        ax.set_xlabel("GPU seconds per step"
                      + (" (probe incl. overhead)" if ovh else ""))
        ax.set_ylabel("accuracy of the final answer (vote)")
        ax.grid(alpha=0.3)
    h, l = axes[0][-1].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(0.985, 0.5), frameon=False, fontsize=8, title="trigger")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "router_curves.png"), dpi=150, bbox_inches="tight")
    print(f"\nwrote {os.path.join(args.out, 'router.json')}, router_summary.csv, router_curves.png")


# ---------------------------------------------------------------------------
# Mechanism tests (runs_combined/mechanism/DECISION_RULES.md): recognition scoring, staged cot item lists, third-model smoke check.
# ---------------------------------------------------------------------------

def end_of_turn_text(tok):
    """The text the chat template puts after an assistant message (its end-of-turn marker, e.g. '<|im_end|>', '<|eot_id|>', '</s>')."""
    try:
        s = tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "QQQZZZ"}], tokenize=False, date_string=CHAT_DATE)
        tail = s.split("QQQZZZ", 1)[1].rstrip()
        if tail:
            return tail
    except Exception:
        pass
    return tok.eos_token or ""


def recognition_texts(tok, system, user, cand, thinking=None, eot=None):
    """(prefix, full): the stored terse chat prompt + 'ANSWER:' and the same + ' <cand>' + end-of-turn. Only the continuation is scored."""
    prefix = chat_prompt(tok, system, user, thinking) + "ANSWER:"
    return prefix, prefix + " " + str(cand).strip() + (end_of_turn_text(tok) if eot is None else eot)


def continuation_logprob(lm, tok, prefix, full):
    """Teacher-forced log-probs of the tokens of `full` after `prefix`. Returns {mean_lp, sum_lp, n_tok, boundary_ok}."""
    import torch
    ids_p = tok(prefix, add_special_tokens=False)["input_ids"]
    ids_f = tok(full, add_special_tokens=False)["input_ids"]
    n = len(ids_p)
    ok = ids_f[:n] == ids_p
    if not ok:                                    # tokenization merged across the boundary: score from the first differing token
        n = next((i for i, (a, b) in enumerate(zip(ids_p, ids_f)) if a != b), min(len(ids_p), len(ids_f)))
    n = max(1, min(n, len(ids_f) - 1))
    dev = lm.get_input_embeddings().weight.device
    with torch.no_grad():
        logits = lm(input_ids=torch.tensor([ids_f], device=dev)).logits[0].float()
    lp = torch.log_softmax(logits[n - 1:-1], dim=-1).gather(1, torch.tensor(ids_f[n:], device=dev).unsqueeze(1)).squeeze(1)
    return {"mean_lp": float(lp.mean()), "sum_lp": float(lp.sum()), "n_tok": int(lp.numel()), "boundary_ok": bool(ok)}


def cmd_recognition(args):
    """Score every candidate of every item of `--items` (JSON list; only items whose 'model' == --model) with continuation_logprob.
    Writes <out>/<model tag>/recognition_scores.jsonl (resumable: items already scored are skipped) and recognition_config.json (written last = done)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    check_gated_access(args.model)
    items = json.load(open(args.items))
    items = [it for it in (items["items"] if isinstance(items, dict) else items) if it["model"] == args.model]
    if not items:
        raise DeterministicError(f"--items {args.items}: no items for {args.model}")
    d = os.path.join(args.out, model_tag(args.model))
    os.makedirs(d, exist_ok=True)
    sp, cp = os.path.join(d, "recognition_scores.jsonl"), os.path.join(d, "recognition_config.json")
    if os.path.exists(cp):
        os.remove(cp)
    done = set()
    if os.path.exists(sp):
        for line in open(sp):
            try:
                done.add(json.loads(line)["key"])
            except (ValueError, KeyError):
                pass
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    lm.eval()
    eot = end_of_turn_text(tok)
    print(f"recognition: {len(items)} items for {args.model} ({len(done)} already scored); end-of-turn text {eot!r}", flush=True)
    t0, n_new, n_bad = time.time(), 0, 0
    with open(sp, "a") as f:
        for it in items:
            if it["key"] in done:
                continue
            sc = {}
            for name, cand in it["candidates"].items():
                if cand is None or not str(cand).strip():
                    continue
                pre, full = recognition_texts(tok, it["system"], it["user"], cand, it.get("thinking"), eot)
                sc[name] = continuation_logprob(lm, tok, pre, full)
                n_bad += not sc[name]["boundary_ok"]
            f.write(json.dumps({"key": it["key"], "scores": sc}) + "\n")
            n_new += 1
            if n_new % 100 == 0:
                f.flush()
                print(f"  {n_new} items scored, {time.time() - t0:.0f}s", flush=True)
    json.dump({"model": args.model, "items_file": args.items, "n_items": len(items), "n_scored_this_run": n_new, "n_boundary_merged": n_bad,
               "end_of_turn": eot, "dtype": str(dtype), "system_in_user": SYSTEM_IN_USER["used"], "seconds": time.time() - t0,
               "versions": lib_versions(), "exp1_sha256": code_hash()}, open(cp, "w"), indent=1)
    print(f"recognition done: {n_new} new items in {time.time() - t0:.0f}s; {n_bad} candidate scores with a merged token boundary", flush=True)


def staged_ids(rows, task, n_control, seed):
    """Items for the staged cot run: selected as unanimous-wrong on terse samples 1-8 (strict; v2 aliases for trivia / PopQA) plus `n_control`
    random items (seeded), in item-list order. Returns (ids, n_selected, n_control_drawn, overlap)."""
    keys = _keys_for(rows, task, False, None)
    sel = [r["id"] for r in rows if _selected(keys[r["id"]][:8], r["truth"])]
    ctrl = random.Random(seed).sample([r["id"] for r in rows], min(n_control, len(rows)))
    keep = set(sel) | set(ctrl)
    return [r["id"] for r in rows if r["id"] in keep], len(sel), len(ctrl), len(set(sel) & set(ctrl))


def cmd_stage_ids(args):
    d = run_dir(args.out, args.model, args.task, args.prompt_style)
    if not os.path.exists(os.path.join(d, "sample_config.json")):
        raise SystemExit(f"{d}: terse run not finished (no sample_config.json)")
    ids, n_sel, n_ctl, ov = staged_ids(load_samples(d), args.task, args.n_control, args.seed)
    json.dump({"ids": ids, "n_selected": n_sel, "n_control": n_ctl, "overlap": ov, "terse_run": d, "seed": args.seed}, open(args.ids_out, "w"), indent=1)
    if getattr(args, "hop_ids_out", ""):
        if args.task != "mixed":
            raise SystemExit("--hop_ids_out is only defined for --task mixed")
        rows_ = load_samples(d)
        keys_ = _keys_for(rows_, "mixed", False, None)
        sel_ids = [r["id"] for r in rows_ if _selected(keys_[r["id"]][:8], r["truth"])]
        hop_ids = [f"mixedhop_{i[len('mixed_'):]}_h{h}" for i in sel_ids for h in (1, 2)]
        json.dump({"ids": hop_ids, "n_items": len(sel_ids), "from": args.ids_out}, open(args.hop_ids_out, "w"), indent=1)
        print(f"stage_ids: {len(sel_ids)} selected items -> {len(hop_ids)} single-hop ids -> {args.hop_ids_out}")
    print(f"stage_ids {model_tag(args.model)} {args.task}: {n_sel} selected (terse 1-8, strict/v2) + {n_ctl} controls ({ov} overlap) = {len(ids)} items -> {args.ids_out}")


SMOKE_MIN_VALID = {"terse": 0.90, "cot": 0.80}     # DECISION_RULES.md section 2 (per task)


def smoke_decision(run_cfgs):
    """run_cfgs: {(task, 'terse'|'cot'): (sample_config dict or None, list of sample rows or None)}. Pass iff every run exists, its canary passed,
    and per task >= 90% of terse and >= 80% of cot samples have a parsed key."""
    per, ok = {}, True
    for (task, kind), (cfg, rows) in sorted(run_cfgs.items()):
        if cfg is None or rows is None:
            per[f"{task}|{kind}"] = {"ran": False}
            ok = False
            continue
        can = ((cfg.get("sampler") or {}).get("canary") or {})
        nd = can.get("distinct_counts")
        k = can.get("k", cfg.get("k", 16))
        can_ok = bool(nd) and float(np.median(nd)) >= max(2, k // 4)
        n = sum(len(r["samples"]) for r in rows)
        v = sum(x.get("key") is not None for r in rows for x in r["samples"]) / max(1, n)
        good = can_ok and v >= SMOKE_MIN_VALID[kind]
        per[f"{task}|{kind}"] = {"ran": True, "canary_ok": can_ok, "canary": nd, "valid_share": round(v, 4), "need": SMOKE_MIN_VALID[kind], "pass": good,
                                 "system_in_user": cfg.get("system_in_user")}
        ok &= good
    return ok, per


def cmd_smoke_check(args):
    tasks = ("gsm8k", "cruxeval", "trivia", "popqa")
    rc = {}
    for t in tasks:
        for kind, style in (("terse", "direct"), ("cot", "cot")):
            d = run_dir(args.out, args.model, t, style)
            cp = os.path.join(d, "sample_config.json")
            rc[(t, kind)] = (json.load(open(cp)), load_samples(d)) if os.path.exists(cp) else (None, None)
    ok, per = smoke_decision(rc)
    res = {"model": args.model, "pass": ok, "rule": "canary passes in every run; per task >= 90% valid terse and >= 80% valid cot samples (DECISION_RULES.md section 2)", "per_run": per}
    p = os.path.join(args.out, f"smoke_decision_{model_tag(args.model)}.json")
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"SMOKE {'PASS' if ok else 'FAIL'}: {args.model} -> {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "hidden", "analyze", "rescore", "report", "placebo_check", "compare", "router", "regress", "concentration", "killer", "audit_trivia", "grader_sensitivity", "judge_trivia", "abstain", "ksens", "taxonomy", "probemetrics", "power", "trivia_proxy", "graders", "judge_eval", "judge_compare", "recognition", "stage_ids", "smoke_check"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--task", choices=["hanoi", "mult", "code", "strings", "lists", "trivia", "gsm8k", "cruxeval", "popqa", "mixed", "mixedhop", "lcbexec"], default="mult")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--n_steps", type=int, default=800)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=0, help="0 = task default (384; cot style 1024; direct style 96)")
    ap.add_argument("--prompt_style", choices=PROMPT_STYLES, default="default",
                    help="default = original prompt; cot = think step by step; direct = answer line only")
    ap.add_argument("--roots", nargs="*", default=[], help="compare: folders containing run folders")
    ap.add_argument("--min_valid", type=int, default=12, help="min valid (non-truncated, parsed) samples out of K")
    ap.add_argument("--min_unan_wrong", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample_seed", type=int, default=-1, help="sample (vllm): engine seed of the sampler only (-1 = use --seed); --seed still builds the item list")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--placebo", action="store_true")
    ap.add_argument("--boot", type=int, default=1, help="1 = bootstrap CIs (slower), 0 = skip")
    ap.add_argument("--folds", type=int, default=5, help="outer grouped folds")
    ap.add_argument("--inner_folds", type=int, default=3, help="inner grouped folds for layer selection")
    ap.add_argument("--repeats", type=int, default=5, help="repeated grouped CV (different group shuffles)")
    ap.add_argument("--n_jobs", type=int, default=1, help="parallel workers for inner layer selection")
    ap.add_argument("--layer_stride", type=int, default=1, help="inner selection considers every Nth layer")
    ap.add_argument("--n_boot", type=int, default=1000, help="router: group-bootstrap resamples")
    ap.add_argument("--startup_s", type=float, default=66.0,
                    help="router: vLLM start-up seconds (measured ~66 s) subtracted from each run's sampling_seconds")
    ap.add_argument("--probe_overhead_s", type=float, default=None,
                    help="router: extra GPU seconds per step to compute the probe's hidden states (default: hidden-stage time / n_steps from timing.json)")
    ap.add_argument("--model_filter", default="", help="router: only models whose name contains this")
    ap.add_argument("--seed_mode", choices=["engine", "request"], default="engine",
                    help="sample (vLLM): engine = only the engine is seeded (all data so far); request = every prompt gets its own seed, independent of the canary and of batching")
    ap.add_argument("--pool_steps", type=int, default=0, help="sample: build the item list with this many items and keep the first n_steps (nested subsets)")
    ap.add_argument("--n_audit", type=int, default=150, help="audit_trivia: number of items to export for hand labelling")
    ap.add_argument("--labels", default="", help="grader_sensitivity / judge_trivia: the audit CSV (with hand_label filled in)")
    ap.add_argument("--judge_backend", choices=["hf", "vllm"], default="hf", help="judge_trivia: hf (batched generate) or vllm (fast, Kaggle)")
    ap.add_argument("--judge_cache", default="", help="graders: judge_cache.json from `judge_trivia` (adds the 'v2 + judge' grader); judge_compare: the main judge's cache")
    ap.add_argument("--judge_cache2", default="", help="judge_compare: the cross-check judge's cache")
    ap.add_argument("--pair_subset", choices=["all", "majority", "llama_only", "crosscheck"], default="all", help="judge_trivia pairs mode: which pairs to judge")
    ap.add_argument("--n_calib", type=int, default=3000, help="judge_trivia crosscheck: random pairs without any Llama answer, added as the calibration sample")
    ap.add_argument("--ids_file", default="", help="sample: JSON list (or {'ids': [...]}) of item ids; only these items of the n_steps-item list are sampled")
    ap.add_argument("--prev_judge_cache", default="", help="judge_trivia (pairs mode): skip every (item, answer) pair already judged in this cache (same judge model and prompt)")
    ap.add_argument("--chunk", type=int, default=0, help="judge_trivia (vllm): judge in chunks of this many pairs and checkpoint after each (resumable); 0 = one call")
    ap.add_argument("--max_minutes", type=float, default=0, help="judge_trivia: stop after this many minutes (checkpointed; run again to resume); 0 = no limit")
    ap.add_argument("--n_per", type=int, default=30, help="taxonomy: examples per (model, task)")
    ap.add_argument("--n_draws", type=int, default=20, help="power: balanced sub-samples per run (probes are re-fitted on each)")
    ap.add_argument("--boot_per_draw", type=int, default=40, help="power: bootstrap resamples per balanced draw")
    ap.add_argument("--items", default="", help="recognition: JSON list of items with candidates (runs_combined/mechanism/recognition_items.json)")
    ap.add_argument("--n_control", type=int, default=200, help="stage_ids: random control items added to the selected items")
    ap.add_argument("--ids_out", default="", help="stage_ids: output ids file for `sample --ids_file`")
    ap.add_argument("--hop_ids_out", default="", help="stage_ids (task mixed): also write the ids of the two single-hop questions (task mixedhop) of the SELECTED items (no controls)")
    ap.add_argument("--restrict_ids", default="", help="judge_trivia: comma-separated id files; judge only the answers of these items (mixed / mixedhop runs)")
    args = ap.parse_args()
    import sys
    try:
        _dispatch(args)
    except DeterministicError as e:
        print(f"DETERMINISTIC FAILURE (retrying cannot help): {e}", flush=True)
        sys.exit(DETERMINISTIC_EXIT)
    except SystemExit as e:
        if isinstance(e.code, str):      # our own 'cannot proceed' messages (missing HF token, sampling not finished, ...): same input, same failure
            print(e.code, flush=True)
            sys.exit(DETERMINISTIC_EXIT)
        raise


def _dispatch(args):
    {"sample": cmd_sample, "hidden": cmd_hidden, "analyze": cmd_analyze, "rescore": cmd_rescore, "report": cmd_report,
     "placebo_check": cmd_placebo_check, "compare": cmd_compare, "router": cmd_router, "regress": cmd_regress, "concentration": cmd_concentration, "killer": cmd_killer, "audit_trivia": cmd_audit_trivia, "grader_sensitivity": cmd_grader_sensitivity,
     "judge_trivia": cmd_judge_trivia, "abstain": cmd_abstain, "ksens": cmd_ksens, "taxonomy": cmd_taxonomy, "probemetrics": cmd_probemetrics, "power": cmd_power, "trivia_proxy": cmd_trivia_proxy, "graders": cmd_graders, "judge_eval": cmd_judge_eval, "judge_compare": cmd_judge_compare,
     "recognition": cmd_recognition, "stage_ids": cmd_stage_ids, "smoke_check": cmd_smoke_check}[args.cmd](args)


if __name__ == "__main__":
    main()
