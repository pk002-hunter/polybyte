"""Full factorial morphology, Unigram and cross-word experiment."""

import json
import unicodedata
from collections import Counter
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer, models, trainers

from .adaptive import checked
from .benchmark import MODELS, SIZE, gain, score
from .data import read_split
from .external import digest
from .model import ALPHABET, BYTE, DECODER, Codec, chunks

OUT = Path("factorial")
CELLS = ("M", "U", "P", "MU", "MP", "UP", "MUP")
REFS = ("bpe", "wordpiece", "marked", "unweighted", "adaptive")
SPACE = BYTE.pre_tokenize_str(" ")[0][0]


def splits(word, words):
    """Candidate edge affixes, requiring an independently attested stem."""
    if len(word) < 4 or not all(unicodedata.category(c)[0] in "LM" for c in word):
        return
    for n in range(1, min(5, len(word) - 2)):
        for side, index in (("prefix", n), ("suffix", len(word) - n)):
            if unicodedata.category(word[index]).startswith("M"):
                continue
            left, right = word[:index], word[index:]
            affix, stem = (left, right) if side == "prefix" else (right, left)
            if words.get(stem, 0) >= 2:
                yield (side, affix), stem, index


def boundaries(parts):
    words = Counter(
        DECODER.decode([part]).removeprefix(" ") for row in parts for part in row
    )
    support = Counter(key for word in words for key, _, _ in splits(word, words))
    cuts = {}
    for word in words:
        candidates = [
            (support[key] * words[stem], i)
            for key, stem, i in splits(word, words)
            if support[key] >= 8
        ]
        if candidates:
            index = max(candidates)[1]
            cuts[word] = len(word[:index].encode("utf8"))
    return cuts


def training_parts(row, cuts, phrase):
    pending = ""
    for part in row:
        if cuts:
            word = DECODER.decode([part]).removeprefix(" ")
            if word in cuts:
                i = cuts[word] + int(part.startswith(SPACE))
                yield pending + part[:i]
                pending = part[i:]
            else:
                pending += part
        else:
            pending += part
        if not phrase:
            yield pending
            pending = ""
    if pending:
        yield pending


def train_cell(name, parts, cuts):
    unigram = "U" in name
    phrase = "P" in name
    model = Tokenizer(models.Unigram() if unigram else models.BPE())
    config = {"vocab_size": SIZE, "initial_alphabet": ALPHABET, "show_progress": False}
    trainer = (
        trainers.UnigramTrainer(**config, max_piece_length=32)
        if unigram
        else trainers.BpeTrainer(**config)
    )
    data = (
        chunk
        for row in parts
        for chunk in training_parts(row, cuts if "M" in name else {}, phrase)
    )
    model.train_from_iterator(data, trainer)
    vocab = model.get_vocab()
    if len(vocab) != SIZE or not set(ALPHABET) <= vocab.keys():
        raise ValueError(
            f"{name}: {len(vocab)} entries, {len(set(ALPHABET) - vocab.keys())} missing bytes"
        )
    return Codec("phrase" if phrase else "marked", backend=model)


def select():
    OUT.mkdir(exist_ok=True)
    seen = set()
    train = read_split("train", seen, 3000)
    dev = read_split("dev", seen)
    rows = [text for group in train.values() for text in group]
    parts = [list(chunks([text], True)) for text in rows]
    cuts = boundaries(parts)
    print("Training word types with induced boundaries", len(cuts), flush=True)
    previous = json.loads(Path("adaptive/selection.json").read_text())["hashes"]
    hashes = {k: previous[k] for k in REFS}
    dev_counts = {k: score(checked(k, h), dev)[0] for k, h in hashes.items()}
    stats = {}
    for name in CELLS:
        start = perf_counter()
        codec = train_cell(name, parts, cuts)
        path = MODELS / f"cell-{name}.json"
        codec.save(path)
        hashes["cell-" + name] = digest(path)
        model = checked("cell-" + name, hashes["cell-" + name])
        counts, _ = score(model, dev)
        stats[name] = {
            "seconds_including_dev": perf_counter() - start,
            "multiword_candidates": sum(SPACE in piece[1:-1] for piece in model.pieces),
            "bpe": gain(counts, dev_counts["bpe"]),
            "wordpiece": gain(counts, dev_counts["wordpiece"]),
        }
        print(name, stats[name], flush=True)
    winner = max(CELLS, key=lambda k: min(stats[k]["bpe"], stats[k]["wordpiece"]))
    info = {
        "selected": winner,
        "split_types": len(cuts),
        "dev": stats,
        "hashes": hashes,
    }
    (OUT / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    select()
