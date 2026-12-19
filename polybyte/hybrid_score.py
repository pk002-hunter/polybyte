"""Score the frozen hybrid. Also replay the original scale split for comparison."""

import json
import sys

from .benchmark import score
from .external import digest
from .hybrid import MODELS, RESULT
from .hybrid_data import DIR
from .model import Codec
from .scale_score import METHODS, OUT, ROOT, checkpoints


def hybrid_models():
    for stage in json.loads((RESULT / "training.json").read_text())["stages"]:
        size = stage["size"]
        path = MODELS / f"hybrid-{size}.json"
        if digest(path) != stage["sha256"]:
            raise ValueError(path)
        yield size, Codec.load(path)


def evaluate(kind):
    replay = kind == "replay"
    if replay:
        path = ROOT / "test.json"
        expected = json.loads((OUT / "data.json").read_text())["test"]
    else:
        path = DIR / "test.json"
        expected = json.loads((RESULT / "sources.json").read_text())["sha256"]
    if digest(path) != expected:
        raise ValueError("Split changed")
    test = json.loads(path.read_text(encoding="utf8"))
    models = checkpoints(kind) if kind in METHODS else hybrid_models()
    counts = {}
    for size, model in models:
        if len(model.pieces) != size:
            raise ValueError(size)
        counts[str(size)] = {ds: score(model, groups)[0] for ds, groups in test.items()}
        print(kind, size, flush=True)
    (RESULT / f"{kind}-counts.json").write_text(json.dumps(counts) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("replay", "hybrid", *METHODS):
        if name not in ("replay", "hybrid", *METHODS):
            raise ValueError(name)
        evaluate(name)
