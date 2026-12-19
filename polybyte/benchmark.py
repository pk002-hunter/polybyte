"""Run from the project root after python -m polybyte.data."""

import hashlib
import json
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter

import tokenizers

from .data import read_split
from .model import Codec, compact, fit

SIZE = 8192
BASES = ("bpe", "wordpiece", "marked")
MODELS = Path("models")
RESULTS = Path("results")


def score(codec, groups):
    counts = {}
    active = set()
    start = perf_counter()
    for lang, rows in groups.items():
        counts[lang] = []
        for text in rows:
            ids = codec.encode(text)
            if codec.decode(ids) != text:
                raise ValueError(f"Round trip failed: {lang} row {len(counts[lang])}")
            counts[lang].append(len(ids))
            active.update(ids)
    return counts, {"active_ids": len(active), "seconds": perf_counter() - start}


def gain(candidate, baseline):
    return 100 * (1 - mean(sum(candidate[k]) / sum(baseline[k]) for k in baseline))


def train():
    MODELS.mkdir(exist_ok=True)
    seen = set()
    train_rows = read_split("train", seen, 3000)
    rows = [row for group in train_rows.values() for row in group]
    dev = read_split("dev", seen)
    print("Dev sizes", {key: len(v) for key, v in dev.items()}, flush=True)
    metadata = {}
    scores = {}
    marked = None
    for name in (*BASES, "dp1", "dp2", "dp4"):
        start = perf_counter()
        if name in BASES:
            model = fit(rows, SIZE, name)
        else:
            factor = int(name[-1])
            pool = marked if factor == 1 else fit(rows, SIZE * factor, "marked")
            model = compact(pool, rows, SIZE)
        if name == "marked":
            marked = model
        elapsed = perf_counter() - start
        path = MODELS / f"{name}.json"
        model.save(path)
        restored = Codec.load(path)
        if len(restored.pieces) != SIZE:
            raise ValueError(name)
        scores[name], stats = score(restored, dev)
        metadata[name] = dict(
            stats,
            training_seconds=elapsed,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            dev_tokens={k: sum(v) for k, v in scores[name].items()},
            dev_gain=gain(scores[name], scores["bpe"]),
        )
        print(name, metadata[name], flush=True)
    winner = max(("dp1", "dp2", "dp4"), key=lambda n: metadata[n]["dev_gain"])
    RESULTS.mkdir(exist_ok=True)
    info = {
        "selected": winner,
        "models": metadata,
        "size": SIZE,
        "python": platform.python_version(),
        "tokenizers": tokenizers.__version__,
        "train_per_language": 3000,
        "dev_sizes": {key: len(v) for key, v in dev.items()},
    }
    (RESULTS / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Selected", winner)


def evaluate():
    from .report import summarize

    info = json.loads((RESULTS / "selection.json").read_text())
    seen = set()
    read_split("train", seen, 3000)
    read_split("dev", seen)
    test = read_split("test", seen)
    counts, stats = {}, {}
    for name in (*BASES, info["selected"]):
        path = MODELS / f"{name}.json"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != info["models"][name]["sha256"]
        ):
            raise ValueError(f"{name}: model changed after selection")
        counts[name], stats[name] = score(Codec.load(path), test)
    (RESULTS / "counts.json").write_text(json.dumps(counts) + "\n")
    (RESULTS / "timings.json").write_text(json.dumps(stats, indent=2) + "\n")
    summarize(RESULTS)
