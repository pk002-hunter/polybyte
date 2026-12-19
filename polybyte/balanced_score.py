"""Score Experiment 07 checkpoints on OPUS and FLORES + XL-Sum with exact decode checks."""

import argparse
import json
from pathlib import Path

from .balanced import MODELS, RESULT, VARIANTS, source_root
from .benchmark import score
from .external import digest
from .model import Codec
from .scale_cpu import SIZES


def checkpoints(variant):
    meta = json.loads((RESULT / "training.json").read_text(encoding="utf8"))
    by_size = {
        item["size"]: item
        for item in meta["variants"][variant]
        if item["size"] in SIZES
    }
    for size in SIZES:
        item = by_size[size]
        path = MODELS / f"{variant}-{size}.json"
        if digest(path) != item["sha256"]:
            raise ValueError(path)
        yield size, Codec.load(path)


def load_splits(src):
    src = Path(src)
    opus_path = src / "data/savings/test.json"
    if digest(opus_path) != json.loads(Path("savings/sources.json").read_text())["sha256"]:
        raise ValueError(opus_path)
    fresh_path = src / "data/scale/hybrid/test.json"
    if digest(fresh_path) != json.loads(Path("hybrid/sources.json").read_text())["sha256"]:
        raise ValueError(fresh_path)
    return {
        "opus": json.loads(opus_path.read_text(encoding="utf8")),
        "fresh": json.loads(fresh_path.read_text(encoding="utf8")),
    }


def evaluate(variants=VARIANTS, root=None):
    src = source_root(root)
    splits = load_splits(src)
    RESULT.mkdir(exist_ok=True)
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(variant)
        models = list(checkpoints(variant))
        for split_name, data in splits.items():
            counts = {}
            for size, model in models:
                if len(model.pieces) != size:
                    raise ValueError((variant, size))
                counts[str(size)] = {ds: score(model, rows)[0] for ds, rows in data.items()}
                print(variant, split_name, size, flush=True)
            (RESULT / f"{variant}-{split_name}-counts.json").write_text(
                json.dumps(counts) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--source-root", default=None)
    args = parser.parse_args()
    evaluate(tuple(args.variants), args.source_root)
