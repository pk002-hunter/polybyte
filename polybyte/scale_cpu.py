"""Fit each nested reference vocabulary once at maximum capacity."""

import json
import os
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer, models, trainers

from .external import digest
from .model import ALPHABET, BYTE, MARKS, PREFIX, STANDARD
from .wiki import ROOT

SIZES = (8192, 16384, 32768, 65536)
OUT = Path("scale")
CHECK = Path("models/scale")
TRAIN = ROOT / "train.txt"


def rows():
    with TRAIN.open(encoding="utf8") as f:
        for text in f:
            yield text.removesuffix("\n")


def train(kind):
    assert digest(TRAIN) == json.loads((OUT / "data.json").read_text())["train"]
    wp = kind == "wordpiece"
    limit = 131072 if kind == "marked" else max(SIZES)
    tok = Tokenizer(
        models.WordPiece(
            continuing_subword_prefix=PREFIX, max_input_chars_per_word=2**31 - 1
        )
        if wp
        else models.BPE()
    )
    config = {"vocab_size": limit, "initial_alphabet": ALPHABET, "show_progress": False}
    if wp:
        trainer = trainers.WordPieceTrainer(continuing_subword_prefix=PREFIX, **config)

        def batches():
            yield ["a" + c for c in ALPHABET]
            for text in rows():
                yield [s for s, _ in STANDARD.pre_tokenize_str(text)]

        data = batches()
    else:
        tok.pre_tokenizer = {"marked": MARKS, "bpe": STANDARD, "phrase": BYTE}[kind]
        trainer = trainers.BpeTrainer(**config)
        data = rows()
    start = perf_counter()
    print("training", kind, flush=True)
    tok.train_from_iterator(data, trainer, length=1000000)
    tok.pre_tokenizer = None
    if tok.get_vocab_size() != limit:
        raise ValueError(tok.get_vocab_size())
    CHECK.mkdir(exist_ok=True, parents=True)
    model = CHECK / (kind + ".json")
    tok.save(str(model))
    stats = {
        "kind": kind,
        "size": limit,
        "seconds": perf_counter() - start,
        "sha256": digest(model),
    }
    (OUT / (kind + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    import sys

    os.environ.setdefault("RAYON_NUM_THREADS", "5")
    train(sys.argv[1])
