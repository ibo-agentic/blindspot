"""Amendment 9 (DRAFT): derive the exp1.py shipped in kaggle_upload/blindspot-amend9/ from the repository's exp1.py (which is NOT modified).

Two changes only, both additive:
 1. a NEW prompt style `pad` (the default prompt with its instruction sentence replaced by the PAD sentence; the default answer-format lead is kept), 1024-token cap;
 2. a NEW optional argument `--sample_seed` (default -1 = unchanged behaviour): it sets ONLY the engine seed of the sampler. `--seed` still builds the item list, so a run with `--sample_seed 9` samples the same items as the
    stored runs but with random draws that are independent of the stored seed-0 samples.
test_amend9_pad.py (scripts/exploratory/test_amend9_pad_EXPLORATORY.py) checks that the derived file differs from exp1.py in exactly these places, that every old style gives identical steps, and prints the PAD prompts.
usage: python amend9_exp1_patch.py [out_path]"""
import os, sys
PAD = "Before answering, copy the question out exactly, word for word, three times. Do not explain or work anything out."
EDITS = [
    ('PROMPT_STYLES = ("default", "cot", "direct", "direct_nothink", "direct_think", "recall", "stepback")',
     'PROMPT_STYLES = ("default", "cot", "direct", "direct_nothink", "direct_think", "recall", "stepback", "pad")'),
    ('"direct_nothink": 96, "direct_think": 2048}',
     '"direct_nothink": 96, "direct_think": 2048, "pad": 1024}'),
    ('    if style == "default":\n        return step\n    thinking = {"direct_think": True, "direct_nothink": False}.get(style)',
     '    if style == "default":\n        return step\n'
     '    if style == "pad":      # amendment 9: the instruction sentence of the DEFAULT prompt is replaced by the PAD sentence; the default answer-format lead is kept\n'
     '        _mark = _KNOW_MARK.get(task, _BRIEF)\n'
     '        assert _mark in step["user"], f"prompt template changed: {_mark!r} not found"\n'
     f'        return {{**step, "user": step["user"].replace(_mark, {PAD!r} + " "), "prompt_style": style}}\n'
     '    thinking = {"direct_think": True, "direct_nothink": False}.get(style)'),
    ('args.temperature, max_tokens, args.seed, args.tp, canary_ids=canary_ids,',
     'args.temperature, max_tokens, (args.sample_seed if getattr(args, "sample_seed", -1) >= 0 else args.seed), args.tp, canary_ids=canary_ids,'),
    ('    ap.add_argument("--seed", type=int, default=0)\n',
     '    ap.add_argument("--seed", type=int, default=0)\n'
     '    ap.add_argument("--sample_seed", type=int, default=-1, help="sample (vllm): engine seed of the sampler only (-1 = use --seed); --seed still builds the item list")\n'),
]


def patch(src: str) -> str:
    for old, new in EDITS:
        if src.count(old) != 1:
            raise SystemExit(f"STOP: expected exactly one occurrence of {old[:70]!r} in exp1.py, found {src.count(old)}")
        src = src.replace(old, new)
    return src


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "kaggle_upload", "blindspot-amend9", "exp1.py")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; not overwriting")
    with open(os.path.join(here, "exp1.py"), "rb") as f:
        src = f.read().decode("utf-8")
    new = patch(src)
    with open(out, "wb") as f:
        f.write(new.encode("utf-8"))
    print("wrote", out)
