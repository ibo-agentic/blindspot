"""Amendment 11: writes the DERIVED exp1 file scripts/amend11_exp1.py = the repository exp1.py (sha256 61fce6a6...) + three small hunks in `_sample_vllm` (nothing else):
  1. the wall-clock seconds of the `LLM(...)` construction (weights loading, profiling, graph capture) are measured,
  2. the quantization method that vLLM reports for the engine is read (try / except; None when the attribute does not exist),
  3. both are stored in the sampler info that exp1.py already writes into sample_config.json ("sampler": {..., "engine_startup_seconds": ..., "quantization": ...}).
No sampling parameter, seed, prompt, parser, grader or output format is touched, so the samples drawn are those the repository exp1.py would draw.
The speed rule of the amendment needs (1): the fixed 66 s start-up of Amendment 10 is wrong for a 19 GB checkpoint.
Refuses to overwrite; refuses if a hunk does not match exactly once. Run: py -3.14 scripts/make_amend11_exp1.py [--check]   (--check: compare the existing derived file with a fresh patch)"""
import hashlib, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = os.path.join(R, "exp1.py"), os.path.join(R, "scripts", "amend11_exp1.py")
HUNKS = [
    ("""    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="half", tensor_parallel_size=tp, seed=seed,
              gpu_memory_utilization=0.90, max_model_len=4096)
""", """    from vllm import LLM, SamplingParams
    _t_llm = time.time()                                                     # AMENDMENT 11 (derived file): engine start-up seconds, read by the speed rule
    llm = LLM(model=model, dtype="half", tensor_parallel_size=tp, seed=seed,
              gpu_memory_utilization=0.90, max_model_len=4096)
    _startup_s = round(time.time() - _t_llm, 1)
    try:                                                                     # AMENDMENT 11: the quantization method of the engine (information only)
        _quant = str(getattr(llm.llm_engine.model_config, "quantization", None))
    except Exception:
        _quant = None
"""),
    ("""    info = {"seed_mode": seed_mode, "engine_seed": seed, "canary": None}
""", """    info = {"seed_mode": seed_mode, "engine_seed": seed, "canary": None, "engine_startup_seconds": _startup_s, "quantization": _quant}
"""),
]


def build():
    t = open(SRC, "r", encoding="utf-8", newline="").read()
    for old, new in HUNKS:
        if t.count(old) != 1:
            sys.exit(f"REFUSED: hunk matches {t.count(old)} times (need exactly 1):\n{old}")
        t = t.replace(old, new)
    return t


if __name__ == "__main__":
    sha = lambda b: hashlib.sha256(b).hexdigest()
    if sha(open(SRC, "rb").read()) != "61fce6a66d963a8e5f6132205e26a90742802dc7b8bd3a5546dba5577ae253c4":
        sys.exit("REFUSED: the repository exp1.py is not the frozen one (61fce6a6...)")
    new = build()
    if "--check" in sys.argv:
        print("derived file identical to a fresh patch:", open(DST, "r", encoding="utf-8", newline="").read() == new, sha(new.encode("utf-8")))
        sys.exit(0)
    if os.path.exists(DST):
        sys.exit("refusing to overwrite " + DST)
    open(DST, "w", encoding="utf-8", newline="").write(new)
    print("wrote", DST, "sha256", sha(new.encode("utf-8")))
