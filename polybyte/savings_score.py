"""Score matched models once per split and save paired counts."""

import json
import sys

from .benchmark import score
from .external import digest
from .hybrid_score import hybrid_models
from .model import Codec
from .opus import ROOT
from .savings import MODELS, RESULT
from .scale_score import METHODS, checkpoints

REFS = ("frequency", *METHODS)


def saved():
    for item in json.loads((RESULT / "training.json").read_text())["stages"]:
        size = item["size"]
        path = MODELS / f"savings-{size}.json"
        if digest(path) != item["sha256"]:
            raise ValueError(path)
        yield size, Codec.load(path)


def evaluate(kind):
    path = ROOT / "test.json"
    if digest(path) != json.loads((RESULT / "sources.json").read_text())["sha256"]:
        raise ValueError(path)
    data = json.loads(path.read_text(encoding="utf8"))
    counts = {}
    if kind == "savings":
        models = saved()
    elif kind == "frequency":
        models = hybrid_models()
    elif kind in METHODS:
        models = checkpoints(kind)
    else:
        raise ValueError(kind)
    for size, model in models:
        if len(model.pieces) != size:
            raise ValueError(size)
        counts[str(size)] = {ds: score(model, rows)[0] for ds, rows in data.items()}
        print(kind, size, flush=True)
    (RESULT / f"{kind}-counts.json").write_text(json.dumps(counts) + "\n")


from .hybrid import RESULT as OLD
from .hybrid_data import DIR
from .scale_cpu import OUT
from .wiki import ROOT as SCALE_DATA


def replay():
    for label, path, lock, key in (
        ("flores", DIR / "test.json", OLD / "sources.json", "sha256"),
        ("ntrex", SCALE_DATA / "test.json", OUT / "data.json", "test"),
    ):
        if digest(path) != json.loads(lock.read_text())[key]:
            raise ValueError(path)
        data = json.loads(path.read_text(encoding="utf8"))
        counts = {}
        for size, model in saved():
            counts[str(size)] = {ds: score(model, rows)[0] for ds, rows in data.items()}
            print(label, size, flush=True)
        (RESULT / f"{label}-counts.json").write_text(json.dumps(counts) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("savings", *REFS):
        if name == "replay":
            replay()
        else:
            evaluate(name)
