"""Byte-safe baselines and a compact minimum-piece dictionary tokenizer."""

import json
from collections import Counter
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

# The continuation marker must never collide with literal input bytes.
PREFIX = "\ue000"
ALPHABET = sorted(pre_tokenizers.ByteLevel.alphabet())
BYTE = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
STANDARD = pre_tokenizers.ByteLevel(add_prefix_space=False)
MARKS = pre_tokenizers.Sequence(
    [
        pre_tokenizers.Split(
            Regex(
                r"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"
            ),
            behavior="isolated",
        ),
        BYTE,
    ]
)
DECODER = decoders.ByteLevel()


def chunks(rows, marked=False):
    splitter = MARKS if marked else STANDARD
    for text in rows:
        for part, _ in splitter.pre_tokenize_str(text):
            yield part


def fit(rows, size, kind):
    """Train on pre-split reversible byte strings. No normalization or special IDs."""
    wp = kind == "wordpiece"
    if size < (512 if wp else 256):
        raise ValueError("Insufficient vocabulary budget")
    trainer = trainers.WordPieceTrainer if wp else trainers.BpeTrainer
    model = (
        models.WordPiece(
            continuing_subword_prefix=PREFIX, max_input_chars_per_word=2**31 - 1
        )
        if wp
        else models.BPE()
    )
    tok = Tokenizer(model)
    parts = list(chunks(rows, kind == "marked"))
    if wp:
        # Force every continuation byte into the alphabet, even on tiny corpora.
        parts.extend("a" + symbol for symbol in ALPHABET)
    tok.train_from_iterator(
        parts,
        trainer(
            **({"continuing_subword_prefix": PREFIX} if wp else {}),
            vocab_size=size,
            initial_alphabet=ALPHABET,
            show_progress=False,
        ),
    )
    vocab = tok.get_vocab()
    required = ALPHABET + ([PREFIX + c for c in ALPHABET] if wp else [])
    if not set(required).issubset(vocab) or len(vocab) != size:
        raise ValueError(
            f"{kind}: requested {size}, obtained {len(vocab)}; check corpus size"
        )
    return Codec(kind, backend=tok)


class Codec:
    def __init__(self, kind, backend=None, pieces=None):
        self.kind = kind
        self.backend = backend
        if backend is not None:
            pieces = [backend.id_to_token(i) for i in range(backend.get_vocab_size())]
            if kind == "wordpiece":
                pieces = [s.removeprefix(PREFIX) for s in pieces]
        self.pieces = pieces
        if kind in ("polybyte", "hybrid"):
            self.root = {}
            for idx, word in enumerate(pieces):
                node = self.root
                for char in word:
                    node = node.setdefault(char, {})
                node[None] = idx

    def shortest(self, part):
        # A trie enumerates outgoing edges from each byte offset. Each edge costs one.
        n = len(part)
        costs = [0] + [n + 1] * n
        back = [None] * (n + 1)
        for i in range(n):
            node = self.root
            for j in range(i, n):
                node = node.get(part[j])
                if node is None:
                    break
                if None in node and costs[i] + 1 < costs[j + 1]:
                    costs[j + 1] = costs[i] + 1
                    back[j + 1] = (i, node[None])
        ids = []
        while n:
            n, idx = back[n]
            ids.append(idx)
        return ids[::-1]

    def encode(self, text):
        result = []
        parts = (
            [part for part, _ in BYTE.pre_tokenize_str(text)]
            if self.kind in ("phrase", "hybrid")
            else chunks([text], self.kind in ("marked", "polybyte"))
        )
        for part in parts:
            if self.backend is None:
                result.extend(self.shortest(part))
            else:
                result.extend(t.id for t in self.backend.model.tokenize(part))
        return result

    def decode(self, ids):
        if any(type(i) is not int or not 0 <= i < len(self.pieces) for i in ids):
            raise ValueError("Invalid token ID")
        return DECODER.decode([self.pieces[i] for i in ids])

    def save(self, path):
        obj = {"kind": self.kind}
        if self.backend is None:
            obj["pieces"] = self.pieces
        else:
            obj["backend"] = json.loads(self.backend.to_str())
        Path(path).write_text(json.dumps(obj, sort_keys=True), encoding="utf8")

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf8"))
        if "backend" in obj:
            obj["backend"] = Tokenizer.from_str(json.dumps(obj["backend"]))
        return cls(**obj)


def compact(pool, rows, size):
    """Retain byte coverage plus frequent final pieces, dropping intermediate merges."""
    if not 256 <= size <= len(pool.pieces):
        raise ValueError("Budget outside pool")
    usage = Counter(idx for text in rows for idx in pool.encode(text))
    learned = [i for i, word in enumerate(pool.pieces) if len(word) > 1]
    learned.sort(key=lambda i: (-usage[i], i))
    return Codec(
        "polybyte", pieces=ALPHABET + [pool.pieces[i] for i in learned[: size - 256]]
    )
