"""Store pretoken lengths and byte alphabet indices in bounded batches."""

import json

import numpy as np

from .external import digest
from .model import ALPHABET, MARKS
from .scale_cpu import OUT, TRAIN, rows
from .wiki import ROOT

CACHE = ROOT / "chunks"
TABLE = {ord(c): i for i, c in enumerate(ALPHABET)}


def encode_batch(texts):
    offsets = [0]
    stream = bytearray()
    for text in texts:
        for symbol, _ in MARKS.pre_tokenize_str(text):
            stream.extend(symbol.translate(TABLE).encode("latin1"))
            offsets.append(len(stream))
    return np.frombuffer(stream, dtype=np.uint8), np.asarray(offsets, dtype=np.int32)


def prepare():
    from itertools import islice

    CACHE.mkdir(exist_ok=True)
    assert digest(TRAIN) == json.loads((OUT / "data.json").read_text())["train"]
    total = 0
    chunks = 0
    source = rows()
    for i, group in enumerate(iter(lambda: list(islice(source, 10000)), [])):
        data, offsets = encode_batch(group)
        np.savez(CACHE / f"{i}.npz", data=data, offsets=offsets)
        total += len(group)
        chunks += len(offsets) - 1
        if i % 20 == 0:
            print(total, chunks, flush=True)
    if total != 1000000:
        raise ValueError(total)
    print(total, chunks, flush=True)


if __name__ == "__main__":
    prepare()
