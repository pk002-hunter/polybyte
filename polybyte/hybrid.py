"""CUDA pruning with whole-sentence segmentation on the million-row corpus."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from .external import digest
from .model import ALPHABET, BYTE, Codec
from .pack import TABLE
from .scale_cpu import CHECK, OUT, SIZES, TRAIN, rows
from .scale_gpu import Device

RESULT = Path("hybrid")
MODELS = Path("models/hybrid")
SPACE = BYTE.pre_tokenize_str(" ")[0][0]


def pool():
    pieces = dict.fromkeys(ALPHABET)
    for name in ("phrase", "marked"):
        path = CHECK / f"{name}.json"
        if digest(path) != json.loads((OUT / f"{name}.json").read_text())["sha256"]:
            raise ValueError(name)
        model = Tokenizer.from_file(str(path))
        pieces.update(
            dict.fromkeys(model.id_to_token(i) for i in range(model.get_vocab_size()))
        )
    return list(pieces)


def pack(texts):
    offsets = [0]
    raw = bytearray()
    for text in texts:
        for part, _ in BYTE.pre_tokenize_str(text):
            raw.extend(part.translate(TABLE).encode("latin1"))
        offsets.append(len(raw))
    return np.frombuffer(raw, dtype=np.uint8), np.asarray(offsets, dtype=np.int32)


def corpus():
    from itertools import islice

    if digest(TRAIN) != json.loads((OUT / "data.json").read_text())["train"]:
        raise ValueError("Training data changed")
    source = rows()
    data = [pack(batch) for batch in iter(lambda: list(islice(source, 5000)), [])]
    if sum(len(offsets) - 1 for _, offsets in data) != 1000000:
        raise ValueError("Unexpected corpus size")
    return data


def train():
    gpu = Device()
    vocab = pool()
    print(gpu.name, len(vocab), flush=True)
    data = corpus()
    print("Packed 1M rows", flush=True)
    meta = {"device": gpu.name, "pool": len(vocab), "stages": []}
    MODELS.mkdir(exist_ok=True, parents=True)
    RESULT.mkdir(exist_ok=True)
    for target in reversed(SIZES):
        start = perf_counter()
        model = Codec("hybrid", pieces=vocab)
        sample = [s for i, s in enumerate(rows()) if i % 1000 == 0]
        expected = np.bincount(
            [idx for s in sample for idx in model.encode(s)], minlength=len(vocab)
        )
        np.testing.assert_array_equal(expected, gpu.usage(vocab, [pack(sample)]))
        counts = gpu.usage(vocab, data)
        keep = np.argsort(-counts[256:], kind="stable")[: target - 256] + 256
        vocab = ALPHABET + [vocab[i] for i in keep]
        path = MODELS / f"hybrid-{target}.json"
        Codec("hybrid", pieces=vocab).save(path)
        info = {
            "size": target,
            "before": int(counts.sum()),
            "internal_space": sum(SPACE in s[1:-1] for s in vocab),
            "sha256": digest(path),
            "seconds": perf_counter() - start,
        }
        meta["stages"].append(info)
        print(info, flush=True)
    (RESULT / "training.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    train()
