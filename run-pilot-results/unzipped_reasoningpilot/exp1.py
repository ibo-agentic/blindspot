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
}
GATED_PREFIXES = ("meta-llama/",)
CHAT_DATE = "26 Jul 2024"  # pinned: the Llama-3.2 chat template otherwise inserts TODAY's date into every prompt

MAX_TOKENS = {"hanoi": 768, "mult": 384, "code": 384, "strings": 384, "lists": 384}  # MAKER red-flag cutoff was 750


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
            "strings": build_strings, "lists": build_lists}[task](n_steps, seed)


def parse_answer(task, text, step):
    if task == "hanoi":
        return hanoi_parse(text, step["meta"]["n"])
    if task in ("strings", "lists"):
        return literal_parse(text)
    return int_parse(text)


PROMPT_STYLES = ("default", "cot", "direct")
STYLE_MAX_TOKENS = {"cot": 1024, "direct": 96}   # cot: reasoning must not be truncated; direct: room for long list/dict answers, too short to reason
_BRIEF = "You may show brief work. "
_FORMAT_LEAD = "End your response with a final line in this EXACT format:"
_STYLE_EDITS = {
    "cot": {_BRIEF: "Think step by step: work through the computation carefully and show your reasoning, "
                    "then give the final answer. "},
    "direct": {_BRIEF: "Do NOT explain and do NOT show any work. ",
               _FORMAT_LEAD: "Your entire response must be exactly ONE line in this format:"},
}


def apply_prompt_style(task, step, style):
    """Return the step with a prompt variant. 'default' returns the step unchanged. Only the instruction sentences
    change; the task, the variable values and the ANSWER format are identical, so steps are paired across styles."""
    if style == "default":
        return step
    if style not in _STYLE_EDITS:
        raise ValueError(f"unknown prompt_style {style!r}")
    if task == "hanoi":
        raise ValueError("prompt styles are defined for the ANSWER:-format tasks (mult, code, strings, lists), not hanoi")
    u = step["user"]
    for old, new in _STYLE_EDITS[style].items():
        assert old in u, f"prompt template changed: {old!r} not found"
        u = u.replace(old, new)
    return {**step, "user": u, "prompt_style": style}


def chat_prompt(tok, system, user):
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, date_string=CHAT_DATE,  # extra kwarg is ignored by Qwen
    )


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


def _sample_vllm(model, prompt_ids, k, temp, max_tokens, seed, tp):
    from vllm import LLM, SamplingParams
    # Seed only the engine. A per-request seed would give every prompt the same RNG stream
    # (correlated noise across steps) and, in some versions, identical samples within a request.
    llm = LLM(model=model, dtype="half", tensor_parallel_size=tp, seed=seed,
              gpu_memory_utilization=0.90, max_model_len=4096)
    sp = SamplingParams(n=k, temperature=temp, top_p=0.95, max_tokens=max_tokens, logprobs=0)
    # Token ids, not text: the chat template already contains BOS for Llama, and vLLM would add a second one.
    prompts = [{"prompt_token_ids": ids} for ids in prompt_ids]
    if k >= 2:  # smoke check: the K samples of a prompt must not be identical copies
        probe = llm.generate(prompts[:5], sp)
        nd = [len({c.text for c in o.outputs}) for o in probe]
        print(f"smoke check: distinct texts among K={k} samples for first {len(nd)} prompts: {nd}")
        if sum(x > 1 for x in nd) * 2 <= len(nd):
            raise RuntimeError("vLLM smoke check failed: samples are (nearly) identical copies; "
                               "sampling is not independent. Refusing to continue.")
    outs = llm.generate(prompts, sp)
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
    return res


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


def cmd_sample(args):
    check_gated_access(args.model)
    d = run_dir(args.out, args.model, args.task, getattr(args, "prompt_style", "default"))
    _clear_downstream(d)  # sample_config.json is the done-marker: absent until everything below finished
    steps = [apply_prompt_style(args.task, st, args.prompt_style) for st in build_steps(args.task, args.n_steps, args.seed)]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [chat_prompt(tok, s["system"], s["user"]) for s in steps]
    max_tokens = args.max_tokens or STYLE_MAX_TOKENS.get(args.prompt_style) or MAX_TOKENS[args.task]
    args.max_tokens_used = max_tokens
    t0 = time.time()
    if args.backend == "vllm":
        prompt_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        res = _sample_vllm(args.model, prompt_ids, args.k, args.temperature, max_tokens, args.seed, args.tp)
    else:
        res = _sample_hf(args.model, prompts, args.k, args.temperature, max_tokens, args.seed)
    secs = time.time() - t0
    print(f"sampling took {secs:.0f}s")
    cat, n_nolp, n_samp = Counter(), 0, 0
    tmp = os.path.join(d, "samples.jsonl.tmp")
    with open(tmp, "w") as f:
        for s, samples in zip(steps, res):
            for x in samples:
                # MAKER red flag: a truncated (over-long) answer is discarded, not repaired
                x["key"] = None if x["finish"] == "length" else parse_answer(args.task, x["text"], s)
                n_samp += 1
                n_nolp += x["mean_logprob"] is None
            lab = label_step([x["key"] for x in samples], s["truth"], args.min_valid)
            cat[lab["category"]] += 1
            f.write(json.dumps({**s, "samples": samples, "label": lab}) + "\n")
    os.replace(tmp, os.path.join(d, "samples.jsonl"))
    if n_nolp:
        print(f"WARNING: {n_nolp}/{n_samp} samples have NO log-prob; the output-log-prob baseline "
              f"will be skipped for this run if any step has none.")
    cfg_tmp = os.path.join(d, "sample_config.json.tmp")
    with open(cfg_tmp, "w") as f:
        json.dump({**vars(args), "sampling_seconds": secs, "n_samples_without_logprob": n_nolp}, f, indent=2)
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
    pre_texts = [chat_prompt(tok, r["system"], r["user"]) for r in rows]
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
            if label == "real":
                for variant in ("all", "unanonly"):
                    oof_store[f"real_{rep}_linear_{variant}"] = keep[variant][0]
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

    # Output-only baselines (what MAKER-style systems can see without hidden states). Sign is LEARNED on
    # training folds (1-D logistic regression), never flipped after seeing test data.
    def add_scalar_baseline(name, x):
        X = np.asarray(x, dtype=float)
        X = X.reshape(-1, 1) if X.ndim == 1 else X
        for variant, fm in (("all", None), ("unanonly", unan)):
            s = oof_scores(X, y, groups, _scalar_probe(), n_splits=folds, fit_mask=fm, seed=0)
            oof_store[f"{name}_{variant}"] = s
            P.append(_unan_metrics(f"{name}_{variant}", y_u, s[unan], g_u, args.boot))

    lp, n_missing = logprob_feature(rows)
    summary["logprob_rows_missing"] = int(n_missing)
    if n_missing:
        print("!" * 70)
        print(f"WARNING: {n_missing}/{len(rows)} steps have no log-prob for the majority answer. "
              f"output_neg_logprob baseline SKIPPED (not filled with 0).")
        print("!" * 70)
    else:
        add_scalar_baseline("output_neg_logprob", lp)
    len_feat = np.array([np.mean([x["n_tokens"] for x in r["samples"] if x["key"] == r["label"]["majority"]])
                         for r in rows])
    add_scalar_baseline("output_length", len_feat)
    if not n_missing:
        # the baseline the probe must beat: answer length + mean log-prob TOGETHER in one logistic regression
        add_scalar_baseline("output_len_logprob", np.column_stack([len_feat, lp]))
    # (vote share is constant = 1.0 on every unanimous step by definition, so it is not a baseline here)

    # Text-only baseline: char n-grams of prompt (+ majority answer), same grouped folds
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    mk = lambda n, dim: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50000),
                                      LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    for rep in ["pre", "post"]:
        texts = np.array([r["user"] + ("\n" + r["label"]["majority"] if rep == "post" else "") for r in rows], dtype=object)
        for variant, fm in (("all", None), ("unanonly", unan)):
            st = oof_scores(texts, y, groups, mk, n_splits=folds, fit_mask=fm, seed=0)
            P.append(_unan_metrics(f"text_{rep}_tfidf_{variant}", y_u, st[unan], g_u, args.boot))

    # Paired comparison: does the hidden-state probe beat the COMBINED output-only baseline (same groups resampled)?
    paired = {}
    for rep in ("pre", "post"):
        for variant in ("all", "unanonly"):
            pn, bn = f"real_{rep}_linear_{variant}", f"output_len_logprob_{variant}"
            if pn not in oof_store or bn not in oof_store:
                continue
            s1, s2 = oof_store[pn][unan], oof_store[bn][unan]
            rec = {"baseline": bn, "auroc_diff": auroc(y_u, s1) - auroc(y_u, s2),
                   "typeA_diff": (tpr_at_fpr(y_u, s1) - tpr_at_fpr(y_u, s2)) / 0.9}
            if args.boot:
                rec["auroc_diff_ci"] = group_bootstrap_diff(y_u, s1, s2, g_u, auroc)
                lo, hi = group_bootstrap_diff(y_u, s1, s2, g_u, tpr_at_fpr)
                rec["typeA_diff_ci"] = [lo / 0.9, hi / 0.9]
                rec["probe_beats_baseline"] = bool(rec["auroc_diff_ci"][0] > 0 and rec["typeA_diff_ci"][0] > 0)
            paired[pn] = rec
    summary["paired_vs_output_combined"] = paired
    for pn, r in paired.items():
        print(f"paired {pn} - {r['baseline']}: dAUROC={r['auroc_diff']:+.3f} {r.get('auroc_diff_ci', '')}  "
              f"dTypeA={r['typeA_diff']:+.3f} {r.get('typeA_diff_ci', '')}"
              + ("" if "probe_beats_baseline" not in r else f"  beats_baseline={r['probe_beats_baseline']}"))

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
        runs.append(json.load(open(p)))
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

    head = []
    for a in sorted(runs, key=lambda a: (a["task"], a["family"], a.get("size_b") or 0)):
        h, al, pl = get(a, HEADLINE), get(a, "real_post_linear_all"), get(a, "placebo_post_linear_unanonly")
        ob = get(a, "output_len_logprob_unanonly")
        pr = (a.get("paired_vs_output_combined") or {}).get(HEADLINE)
        def dci(k):
            return "n/a" if not pr or k not in pr else (f"{pr[k]:+.2f}" + (f" [{pr[k + '_ci'][0]:+.2f},{pr[k + '_ci'][1]:+.2f}]" if (k + '_ci') in pr else ""))
        head.append({"task": a["task"], "family": a["family"], "prompt_style": a["prompt_style"],
                     "model": a["model"].split("/")[-1],
                     "n_unan_wrong": a["n_unan_wrong"],
                     "low_valid_frac": round(a.get("low_valid_frac") or 0, 3),
                     "auroc_unan": None if not h else round(h["auroc_unan"], 3),
                     "typeA_unanonly": fmt(h), "typeA_allsteps": fmt(al), "typeA_placebo": fmt(pl),
                     "typeA_output_len_logprob": fmt(ob), "dTypeA_vs_output": dci("typeA_diff"),
                     "dAUROC_vs_output": dci("auroc_diff"),
                     "beats_output_baseline": "n/a" if not pr or "probe_beats_baseline" not in pr else str(pr["probe_beats_baseline"]),
                     "noisy": a["n_unan_wrong"] < 30})
    with open(os.path.join(args.out, "headline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(head[0]))
        w.writeheader()
        w.writerows(head)
    print(f"\nHEADLINE (typeA = chance-corrected Type A share, lower bound; headline probe = {HEADLINE})")
    print(f"{'task':6s} {'model':24s} {'n_uw':>5s} {'lowvalid':>8s} {'AUROC':>6s}  {'TypeA unan-only [CI]':>22s}  "
          f"{'TypeA all-steps [CI]':>22s}  {'placebo':>14s}  {'output len+logprob':>20s}  {'dTypeA vs output [CI]':>24s}  beats?")
    for r in head:
        print(f"{r['task']:6s} {r['model']:24s} {r['n_unan_wrong']:5d} {r['low_valid_frac']:8.2f} "
              f"{r['auroc_unan'] if r['auroc_unan'] is not None else float('nan'):6.3f}  "
              f"{r['typeA_unanonly']:>22s}  {r['typeA_allsteps']:>22s}  {r['typeA_placebo']:>14s}  "
              f"{r['typeA_output_len_logprob']:>20s}  {r['dTypeA_vs_output']:>24s}  {r['beats_output_baseline']}"
              + ("   <-- NOISY (<30 unanimous-wrong)" if r["noisy"] else ""))

    rows = [r for r in rows if r.get("prompt_style", "default") == "default"]   # figures: original prompt only
    runs = [a for a in runs if a.get("prompt_style", "default") == "default"]
    if not rows:
        print("no default-prompt analyses to plot")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    tasks = sorted({r["task"] for r in rows})
    fams = sorted({r["family"] for r in rows})
    fam_marker = dict(zip(fams, ["o", "s", "^", "D", "v"]))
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
                        if (r["task"] != t or r["family"] != fam or r["probe"] != name or v is None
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
                ax.plot(np.linspace(0, 1, n), c["auroc_unan"], label=a["model"].split("/")[-1])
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


def cmd_compare(args):
    import csv
    import glob
    roots = args.roots or [args.out]
    recs = []
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "samples.jsonl"), recursive=True)):
            d = os.path.dirname(p)
            cfg_p = os.path.join(d, "sample_config.json")
            if not os.path.exists(cfg_p):
                continue
            cfg = json.load(open(cfg_p))
            rows = load_samples(d)
            S = [x for r in rows for x in r["samples"]]
            cats = Counter(r["label"]["category"] for r in rows)
            use = [r for r in rows if r["label"]["category"] != "low_valid" and not r["label"].get("tie")]
            toks = sorted(x["n_tokens"] for x in S)
            n, k = len(rows), cats["unan_wrong"]
            lo, hi = _poisson_ci(k)
            gpu = cfg.get("sampling_seconds")
            recs.append({
                "run": os.path.basename(d), "root": os.path.basename(os.path.normpath(root)), "model": cfg["model"].split("/")[-1],
                "task": cfg["task"], "style": cfg.get("prompt_style", "default"), "steps": n, "k": cfg.get("k"),
                "max_tokens": cfg.get("max_tokens_used") or cfg.get("max_tokens") or MAX_TOKENS.get(cfg["task"]),
                "unan_wrong": k, "pct_unan_wrong": 100 * k / n, "pct_ci": [100 * lo / n, 100 * hi / n],
                "proj_2000": k * 2000 / n, "unan_correct": cats["unan_correct"], "mixed": cats["mixed"],
                "low_valid_pct": 100 * cats["low_valid"] / n,
                "vote_acc": sum(1 for r in use if r["label"]["majority_correct"]) / max(1, len(use)),
                "sample_acc": sum(r["label"]["frac_correct"] for r in use) / max(1, len(use)),
                "trunc_pct": 100 * sum(1 for x in S if x["finish"] == "length") / max(1, len(S)),
                "mean_tokens": sum(toks) / max(1, len(toks)), "p95_tokens": toks[int(0.95 * len(toks))] if toks else 0,
                "gpu_s": gpu, "gpu_s_per_step": (gpu / n) if gpu else None,
                "gpu_s_per_unan_wrong": (gpu / k) if (gpu and k) else None,
                "_cat": {r["id"]: r["label"]["category"] for r in rows}})
    if not recs:
        print("no runs found under", roots)
        return
    order = {"default": 0, "cot": 1, "direct": 2}
    recs.sort(key=lambda r: (r["model"], r["task"], order.get(r["style"], 9), -r["steps"]))
    print(f"{'model':22s} {'task':8s} {'style':8s} {'steps':>5s} {'cap':>5s} {'unan_w':>6s} {'%unan_w [95% CI]':>20s} {'@2000':>6s} "
          f"{'vote_acc':>8s} {'lowval%':>7s} {'trunc%':>6s} {'mean_tok':>8s} {'gpu_s':>7s} {'s/step':>6s} {'gpu_s/unan_w':>12s}")
    for r in recs:
        ci = f"{r['pct_unan_wrong']:4.1f}% [{r['pct_ci'][0]:4.1f},{r['pct_ci'][1]:4.1f}]"
        print(f"{r['model']:22s} {r['task']:8s} {r['style']:8s} {r['steps']:5d} {str(r['max_tokens'] or '-'):>5s} {r['unan_wrong']:6d} {ci:>20s} "
              f"{r['proj_2000']:6.0f} {r['vote_acc']:8.3f} {r['low_valid_pct']:7.1f} {r['trunc_pct']:6.1f} {r['mean_tokens']:8.0f} "
              f"{(r['gpu_s'] or float('nan')):7.0f} {(r['gpu_s_per_step'] or float('nan')):6.2f} {(r['gpu_s_per_unan_wrong'] or float('nan')):12.0f}")
    # paired view: same steps (same seed/ids) under the default prompt and a variant
    print("\nPAIRED (same step ids): what happens to the steps that were unanimous-wrong under the default prompt?")
    for r in recs:
        if r["style"] == "default":
            continue
        for b in (x for x in recs if x["model"] == r["model"] and x["task"] == r["task"] and x["style"] == "default"):
            common = [i for i in b["_cat"] if i in r["_cat"]]
            if len(common) < 20:
                continue
            into = Counter(r["_cat"][i] for i in common if b["_cat"][i] == "unan_wrong")
            frm = Counter(b["_cat"][i] for i in common if r["_cat"][i] == "unan_wrong")
            nb = sum(1 for i in common if b["_cat"][i] == "unan_wrong")
            nr = sum(1 for i in common if r["_cat"][i] == "unan_wrong")
            print(f"  {r['model']} {r['task']} [{b['root']}:{b['run']} vs {r['run']}] common steps={len(common)}: "
                  f"unan-wrong default={nb} -> {r['style']}={nr};  default-unan-wrong steps became {dict(into)};  "
                  f"{r['style']}-unan-wrong steps were {dict(frm)} under default")
    out = os.path.join(args.out if os.path.isdir(args.out) else ".", "style_comparison.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in recs[0] if k != "_cat"])
        w.writeheader()
        for r in recs:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items() if k != "_cat"})
    print("\nwrote", out)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "hidden", "analyze", "report", "placebo_check", "compare"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--task", choices=["hanoi", "mult", "code", "strings", "lists"], default="mult")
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
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--placebo", action="store_true")
    ap.add_argument("--boot", type=int, default=1, help="1 = bootstrap CIs (slower), 0 = skip")
    ap.add_argument("--folds", type=int, default=5, help="outer grouped folds")
    ap.add_argument("--inner_folds", type=int, default=3, help="inner grouped folds for layer selection")
    ap.add_argument("--repeats", type=int, default=5, help="repeated grouped CV (different group shuffles)")
    ap.add_argument("--n_jobs", type=int, default=1, help="parallel workers for inner layer selection")
    ap.add_argument("--layer_stride", type=int, default=1, help="inner selection considers every Nth layer")
    args = ap.parse_args()
    {"sample": cmd_sample, "hidden": cmd_hidden, "analyze": cmd_analyze, "report": cmd_report,
     "placebo_check": cmd_placebo_check, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
