"""Helpers for checking old notebooks against pinned exp1.py hashes (notebook_exp1_hashes.json) instead of today's exp1.py."""
import glob, hashlib, json, os

PINNED = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "notebook_exp1_hashes.json"), encoding="utf-8"))["notebooks"]


def embedded_sha256(nb_path):
    """SHA-256 of the exp1.py that Kaggle writes from the notebook's `%%writefile /kaggle/working/exp1.py` cell (cell body + trailing newline),
    i.e. the value `exp1.py sample` records as exp1_sha256."""
    nb = json.load(open(nb_path, encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("%%writefile /kaggle/working/exp1.py")]
    assert len(cells) == 1, f"{nb_path}: expected one %%writefile exp1.py cell"
    return hashlib.sha256((cells[0].split("\n", 1)[1] + "\n").encode("utf-8")).hexdigest()


def check_pinned(nb_name):
    """Assert the notebook's embedded exp1.py equals the pinned hash; where the notebook's runs are present locally, also check the recorded run hash
    (run configs' exp1_sha256, or the stored exp1.py copy). Returns the pinned entry."""
    pin = PINNED[nb_name]
    got = embedded_sha256(nb_name)
    assert got == pin["embedded_sha256"], f"{nb_name}: embedded exp1.py {got[:12]} != pinned {pin['embedded_sha256'][:12]}"
    root = pin.get("runs")
    if root and os.path.isdir(root):
        cfg = {json.load(open(p)).get("exp1_sha256") for p in glob.glob(os.path.join(root, "**", "sample_config.json"), recursive=True)} - {None}
        if cfg:
            assert cfg == {pin["run_exp1_sha256"]}, f"{nb_name}: run configs record {sorted(cfg)}, pinned {pin['run_exp1_sha256'][:12]}"
        copy = os.path.join(root, "exp1.py")
        if os.path.exists(copy):
            assert hashlib.sha256(open(copy, "rb").read()).hexdigest() == pin["run_exp1_sha256"], f"{nb_name}: stored exp1.py copy differs from the pinned run hash"
    return pin
