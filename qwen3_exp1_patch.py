"""Amendment 8 (DRAFT) pilot: derive the exp1.py shipped in kaggle_upload/blindspot-qwen3/ from the repository's exp1.py.

The only change is one NEW prompt style, `cot_nothink` = the ordinary `cot` prompt (the one used for Qwen2.5 / Llama) with the Qwen3 template switch enable_thinking=False,
and a 2048-token cap (the same as direct_think; the Qwen2.5/Llama cot runs used 1024). Every existing style, task, grader and default is untouched, and the repository's exp1.py is NOT modified (so the pinned hashes of the earlier
notebooks and tests stay valid). test_qwen3_pilot.py checks that the derived file differs from exp1.py in exactly these three places and that all old styles give identical steps.
"""
EDITS = [
    ('PROMPT_STYLES = ("default", "cot", "direct", "direct_nothink", "direct_think", "recall", "stepback")',
     'PROMPT_STYLES = ("default", "cot", "direct", "direct_nothink", "direct_think", "recall", "stepback", "cot_nothink")'),
    ('"direct_nothink": 96, "direct_think": 2048}',
     '"direct_nothink": 96, "direct_think": 2048, "cot_nothink": 2048}'),
    ('    thinking = {"direct_think": True, "direct_nothink": False}.get(style)    # Qwen3: same one-line `direct` user prompt, template switch on/off\n'
     '    base = "direct" if thinking is not None else style\n',
     '    thinking = {"direct_think": True, "direct_nothink": False, "cot_nothink": False}.get(style)    # Qwen3: same one-line `direct` user prompt (or, cot_nothink, the cot prompt), template switch on/off\n'
     '    base = {"cot_nothink": "cot"}.get(style, "direct" if thinking is not None else style)\n'),
]


def patch(src: str) -> str:
    for old, new in EDITS:
        if src.count(old) != 1:
            raise SystemExit(f"STOP: expected exactly one occurrence of {old[:70]!r} in exp1.py, found {src.count(old)}")
        src = src.replace(old, new)
    return src
