"""Check nested vocabularies and evaluate every fixed-size checkpoint."""

import json
import sys

from tokenizers import Tokenizer

from .benchmark import score
from .external import digest
from .model import ALPHABET, PREFIX, Codec
from .scale_cpu import CHECK, OUT, SIZES
from .wiki import ROOT

METHODS = ("polybyte", "bpe", "wordpiece", "marked", "phrase")


def truncate(data, size):
    model = data["model"]
    vocab = model["vocab"]
    selected = {piece: i for piece, i in vocab.items() if i < size}
    if len(selected) != size or not set(ALPHABET) <= selected.keys():
        raise ValueError("Invalid vocabulary")
    short = {**model, "vocab": selected}
    if model["type"] == "BPE":
        merges = model["merges"][: size - 256]
        if len(merges) != size - 256 or any(
            selected[a + b] != i + 256 for i, (a, b) in enumerate(merges)
        ):
            raise ValueError("Not a merge prefix")
        short["merges"] = merges
    elif not all(PREFIX + c in selected for c in ALPHABET):
        raise ValueError("Incomplete continuation alphabet")
    return Tokenizer.from_str(json.dumps({**data, "model": short}))


def checkpoints(kind):
    if kind == "polybyte":
        for stage in json.loads((OUT / "gpu.json").read_text())["stages"]:
            size = stage["size"]
            path = CHECK / f"polybyte-{size}.json"
            if digest(path) != stage["sha256"]:
                raise ValueError(path)
            yield size, Codec.load(path)
    else:
        path = CHECK / f"{kind}.json"
        if digest(path) != json.loads((OUT / f"{kind}.json").read_text())["sha256"]:
            raise ValueError(path)
        data = json.loads(path.read_text(encoding="utf8"))
        for size in SIZES:
            yield size, Codec(kind, backend=truncate(data, size))


def evaluate(kind):
    path = ROOT / "test.json"
    if digest(path) != json.loads((OUT / "data.json").read_text())["test"]:
        raise ValueError(path)
    test = json.loads(path.read_text(encoding="utf8"))
    counts = {}
    for size, model in checkpoints(kind):
        if len(model.pieces) != size:
            raise ValueError(size)
        counts[str(size)] = {
            name: score(model, groups)[0] for name, groups in test.items()
        }
        print(kind, size, flush=True)
    (OUT / f"{kind}-counts.json").write_text(json.dumps(counts) + "\n")


if __name__ == "__main__":
    for kind in sys.argv[1:] or METHODS:
        evaluate(kind)
