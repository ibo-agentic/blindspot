"""Tests of the sampler canary (replaces the old 'real prompts must differ' smoke check) and of the exit code for deterministic failures."""
import contextlib, io, json, os, subprocess, sys, tempfile, types
from types import SimpleNamespace
sys.path.insert(0, ".")
import exp1
from exp1 import canary_check, distinct_counts, DeterministicError

# ---------------- unit: the canary rule ----------------
mk = lambda counts, k: (lambda prompts: [SimpleNamespace(outputs=[SimpleNamespace(text=f"t{j}") for j in range(c)] + [SimpleNamespace(text="t0")] * (k - c)) for c in counts])
assert canary_check(mk([16, 16, 16], 16), [[1], [2], [3]], 16) == [16, 16, 16]
assert canary_check(mk([16, 1, 16], 16), [[1], [2], [3]], 16) == [16, 1, 16]                    # one open-ended prompt may be repetitive: median decides
assert canary_check(mk([4, 5, 9], 16), [[1], [2], [3]], 16) == [4, 5, 9]                          # K/4 = 4 distinct texts is the floor for K = 16
for bad, k in (([1, 1, 1], 16), ([1, 1, 16], 16), ([3, 2, 3], 16), ([1, 1, 1], 4)):
    try:
        canary_check(mk(bad, k), [[1], [2], [3]], k)
        raise SystemExit(f"identical canary {bad} (K={k}) must fail")
    except DeterministicError as e:
        assert "identical copies" in str(e) and "NOT checked" in str(e)
assert canary_check(mk([2, 2, 2], 4), [[1], [2], [3]], 4) == [2, 2, 2]                          # K = 4: needs at least 2 distinct texts
assert len(exp1.CANARY_PROMPTS) >= 3 and all("random" in p.lower() or "invent" in p.lower() for p in exp1.CANARY_PROMPTS)
print("canary rule ok")

# ---------------- integration with a fake vLLM: unanimous REAL prompts + varied canary passes, identical canary fails ----------------
STATE = {"varied": True, "calls": []}


class FakeSP:
    def __init__(self, n, temperature, top_p, max_tokens, logprobs, seed=None):
        self.n, self.temperature, self.max_tokens, self.seed = n, temperature, max_tokens, seed


class FakeLLM:
    def __init__(self, **kw):
        pass

    def generate(self, prompts, sp):
        canary = prompts[0]["prompt_token_ids"][0] == 999
        STATE["calls"].append(("canary" if canary else "real", len(prompts), sp.max_tokens))
        res = []
        for p in prompts:
            ids = p["prompt_token_ids"]
            outs = [SimpleNamespace(text=(f"story {i} {ids[-1]}" if (ids[0] == 999 and STATE["varied"]) else "ANSWER: Paris"), token_ids=[1, 2, 3],
                                    finish_reason="stop", cumulative_logprob=-0.3) for i in range(sp.n)]
            res.append(SimpleNamespace(outputs=outs))
        return res


fake = types.ModuleType("vllm")
fake.LLM, fake.SamplingParams = FakeLLM, FakeSP
sys.modules["vllm"] = fake
real = [[1, 2, 3 + i] for i in range(8)]                    # real prompts: the fake model answers all of them identically ("unanimous")
canary = [[999, 1], [999, 2], [999, 3]]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    res, info = exp1._sample_vllm("m", real, 16, 0.7, 96, 0, 1, canary_ids=canary)
out = buf.getvalue()
assert info["canary"]["distinct_counts"] == [16, 16, 16] and info["seed_mode"] == "engine" and info["real_first5_distinct_counts"] == [1, 1, 1, 1, 1]   # saved in sample_config.json
assert len(res) == 8 and all(len({x["text"] for x in r}) == 1 and len(r) == 16 for r in res)       # every real prompt is unanimous and the run CONTINUES
assert "canary check: distinct texts" in out and "[16, 16, 16]" in out
assert "info: distinct texts among K=16 samples for the first 5 real prompts: [1, 1, 1, 1, 1]" in out        # logged as information only
assert [c[0] for c in STATE["calls"]] == ["canary", "real"] and STATE["calls"][0][2] == 96            # canary first, same cap (>= 48, <= 256) as the real run
# what the OLD check did on exactly this data: it would have stopped the run
old_nd = [1, 1, 1, 1, 1]
assert not (sum(x > 1 for x in old_nd) * 2 > len(old_nd))
# identical canary -> fails BEFORE any real generation
STATE.update(varied=False, calls=[])
try:
    with contextlib.redirect_stdout(io.StringIO()):
        exp1._sample_vllm("m", real, 16, 0.7, 96, 0, 1, canary_ids=canary)
    raise SystemExit("an identical canary must stop the run")
except DeterministicError:
    pass
assert [c[0] for c in STATE["calls"]] == ["canary"], STATE["calls"]                                   # the real prompts were never generated
# greedy decoding (temperature 0) legitimately gives identical copies: no canary
STATE.update(varied=False, calls=[])
with contextlib.redirect_stdout(io.StringIO()):
    exp1._sample_vllm("m", real, 16, 0.0, 96, 0, 1, canary_ids=canary)
assert [c[0] for c in STATE["calls"]] == ["real"]
# K = 1: nothing to compare, no canary
STATE.update(varied=False, calls=[])
with contextlib.redirect_stdout(io.StringIO()):
    exp1._sample_vllm("m", real, 1, 0.7, 96, 0, 1, canary_ids=canary)
assert [c[0] for c in STATE["calls"]] == ["real"]
# the thinking cap: canary max_tokens is bounded by 256 even for a 2048-token run
STATE.update(varied=True, calls=[])
with contextlib.redirect_stdout(io.StringIO()):
    exp1._sample_vllm("m", real, 16, 0.7, 2048, 0, 1, canary_ids=canary)
assert STATE["calls"][0] == ("canary", 3, 256) and STATE["calls"][1][2] == 2048
# ---------------- does the canary change the REAL samples? (a fake engine with a real stateful RNG) ----------------
import random


class RngLLM:
    """Like the real engine: samples come from ONE stateful RNG seeded at construction (engine seed), or from a per-request RNG when a request seed is given."""
    seen_seeds = []

    def __init__(self, seed=0, **kw):
        self.rng = random.Random(seed)

    def generate(self, prompts, sp):
        sps = sp if isinstance(sp, list) else [sp] * len(prompts)
        res = []
        for p, s_ in zip(prompts, sps):
            r = random.Random(s_.seed) if s_.seed is not None else self.rng
            RngLLM.seen_seeds.append((p["prompt_token_ids"][0] == 999, s_.seed))
            res.append(SimpleNamespace(outputs=[SimpleNamespace(text=f"s{int(r.random() * 1e9)}", token_ids=[1], finish_reason="stop", cumulative_logprob=-1.0) for _ in range(s_.n)]))
        return res


fake.LLM = RngLLM
texts = lambda r: [[x["text"] for x in smp] for smp in r]
real6 = [[1, 2, 3 + i] for i in range(6)]
with contextlib.redirect_stdout(io.StringIO()):
    with_c, i1 = exp1._sample_vllm("m", real6, 4, 0.7, 96, 7, 1, canary_ids=canary, seed_mode="engine")
    without_c, i2 = exp1._sample_vllm("m", real6, 4, 0.7, 96, 7, 1, canary_ids=None, seed_mode="engine")
    again, _ = exp1._sample_vllm("m", real6, 4, 0.7, 96, 7, 1, canary_ids=canary, seed_mode="engine")
assert texts(with_c) != texts(without_c)             # ENGINE mode: the canary advances the engine's RNG, so real samples are not bit-identical to a canary-less run ...
assert texts(with_c) == texts(again)                 # ... but the run is reproducible with the canary (same seed, same canary)
assert i1["canary"] is not None and i2["canary"] is None
RngLLM.seen_seeds = []
with contextlib.redirect_stdout(io.StringIO()):
    r_with, j1 = exp1._sample_vllm("m", real6, 4, 0.7, 96, 7, 1, canary_ids=canary, seed_mode="request")
    r_without, j2 = exp1._sample_vllm("m", real6, 4, 0.7, 96, 7, 1, canary_ids=None, seed_mode="request")
assert texts(r_with) == texts(r_without)             # REQUEST mode: every prompt has its own seed, so the real samples do not depend on the canary at all
real_seeds = [s_ for c, s_ in RngLLM.seen_seeds[:9] if not c]
canary_seeds = [s_ for c, s_ in RngLLM.seen_seeds if c]
assert len(set(real_seeds)) == 6 and real_seeds[:6] == [exp1.request_seed(7, i) for i in range(6)]       # distinct seed per real prompt (no shared RNG stream)
assert canary_seeds and not set(canary_seeds) & set(real_seeds) and j1["seed_mode"] == "request"          # canary seeds are disjoint from the real ones
assert len({tuple(x) for x in texts(r_with)}) == 6                                                      # prompts do not share one stream: their samples differ
del sys.modules["vllm"]
print("canary vs real samples ok (engine mode: shifts the stream, reproducible; request mode: independent)")
print("fake-vLLM integration ok")

# ---------------- the canary counts and the seed mode are saved in sample_config.json ----------------
WRAP = """
import sys, types, json
from types import SimpleNamespace as NS
fake = types.ModuleType('vllm')
class SP:
    def __init__(self, n, temperature, top_p, max_tokens, logprobs, seed=None):
        self.n, self.max_tokens, self.seed = n, max_tokens, seed
class LLM:
    def __init__(self, **kw):
        pass
    def generate(self, prompts, sp):
        s = sp[0] if isinstance(sp, list) else sp
        canary = s.max_tokens == 256
        return [NS(outputs=[NS(text=('story %d %d' % (i, len(p['prompt_token_ids'])) if canary else 'ANSWER: 7'), token_ids=[1, 2], finish_reason='stop',
                               cumulative_logprob=-0.2) for i in range(s.n)]) for p in prompts]
fake.LLM, fake.SamplingParams = LLM, SP
sys.modules['vllm'] = fake
sys.path.insert(0, '.')
import exp1
sys.argv = ['exp1.py'] + sys.argv[1:]
exp1.main()
"""
with tempfile.TemporaryDirectory() as td:
    for mode in ("engine", "request"):
        r = subprocess.run([sys.executable, "-c", WRAP, "sample", "--model", "./tiny", "--task", "code", "--out", os.path.join(td, mode), "--backend", "vllm", "--n_steps", "6",
                            "--k", "16", "--min_valid", "12", "--seed_mode", mode], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
        cfgj = json.load(open(os.path.join(td, mode, "tiny__code", "sample_config.json")))
        sm = cfgj["sampler"]
        assert sm["seed_mode"] == mode and sm["canary"]["distinct_counts"] == [16, 16, 16] and sm["canary"]["k"] == 16 and sm["canary"]["run_before_real"] is True
        assert len(sm["canary"]["prompts"]) == 3 and sm["real_first5_distinct_counts"] == [1, 1, 1, 1, 1] and cfgj["seed_mode"] == mode
        rows = [json.loads(l) for l in open(os.path.join(td, mode, "tiny__code", "samples.jsonl"))]
        assert all(len({x["text"] for x in r_["samples"]}) == 1 for r_ in rows)               # unanimous real prompts were NOT blocked
    # the compare CSV carries the canary counts and the seed mode (for the paper)
    # --out is a NEW folder and the working folder is elsewhere: the CSV must land in --out and nowhere else
    outdir, cwd2 = os.path.join(td, "cmp_out"), os.path.join(td, "elsewhere")
    os.makedirs(cwd2)
    r = subprocess.run([sys.executable, os.path.abspath("exp1.py"), "compare", "--roots", os.path.join(td, "engine"), "--out", outdir], capture_output=True, text=True, cwd=cwd2)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-800:]
    assert os.listdir(cwd2) == [] and os.path.exists(os.path.join(outdir, "style_comparison.csv")), (os.listdir(cwd2), os.listdir(outdir))
    import csv
    row = next(csv.DictReader(open(os.path.join(outdir, "style_comparison.csv"))))
    assert row["seed_mode"] == "engine" and json.loads(row["canary_distinct_counts"]) == [16, 16, 16], row
    # library versions are saved in every sample_config.json (vLLM / torch may be absent locally: then null, never missing)
    v = cfgj["versions"]
    assert set(v) == {"python", "vllm", "torch", "transformers", "numpy"} and v["python"] == sys.version.split()[0], v
    assert v["torch"] is None or isinstance(v["torch"], str)
    import hashlib
    assert cfgj["exp1_sha256"] == hashlib.sha256(open("exp1.py", "rb").read()).hexdigest()                  # proof of the code that made the run
print("canary metadata ok")

# ---------------- deterministic failures exit with code 3 (the Kaggle loop does not retry them) ----------------
fake_items = [{"id": f"sample_{i}", "code": f"def f(x):\n    return x + {i}", "input": "10", "output": str(10 + i)} for i in range(10)]
CODE = ("import sys, json; sys.path.insert(0, '.'); import exp1; cp = sys.argv[1]; exp1._DATASET_LOADERS['cruxeval'] = lambda: json.load(open(cp)); "
        "sys.argv = ['exp1.py'] + sys.argv[2:]; exp1.main()")
with tempfile.TemporaryDirectory() as td:
    cp = os.path.join(td, "c.json")
    json.dump(fake_items, open(cp, "w"))
    r = subprocess.run([sys.executable, "-c", CODE, cp, "sample", "--model", "./tiny", "--task", "cruxeval", "--out", td, "--backend", "hf", "--n_steps", "50", "--k", "2"],
                       capture_output=True, text=True)
    assert r.returncode == exp1.DETERMINISTIC_EXIT == 3 and "DETERMINISTIC FAILURE" in r.stdout and "only 10 verified items" in r.stdout, (r.returncode, r.stdout[-400:], r.stderr[-400:])
    r = subprocess.run([sys.executable, "exp1.py", "hidden", "--model", "./tiny", "--task", "code", "--out", td], capture_output=True, text=True)   # sampling not finished
    assert r.returncode == 3 and "sampling not finished" in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-300:])
    r = subprocess.run([sys.executable, "exp1.py", "compare", "--roots", os.path.join(td, "nothing"), "--out", td], capture_output=True, text=True)       # ordinary run still exits 0
    assert r.returncode == 0
print("exit code 3 ok")
print("ALL CANARY TESTS PASSED")
