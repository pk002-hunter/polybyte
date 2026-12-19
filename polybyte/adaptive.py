"""Shared vocabulary allocation. No language labels required at inference."""

import json
from collections import Counter
from pathlib import Path

from .benchmark import MODELS, SIZE, gain, score
from .data import read_split
from .external import digest
from .model import ALPHABET, Codec, chunks, fit

# Training strata are script profiles of the source corpora. Mixed text and
# shared pieces may contribute to several strata. Latin combines en and es.
PROFILES = {
    "en_ewt": "Latin",
    "es_ancora": "Latin",
    "ar_padt": "Arabic",
    "hi_hdtb": "Devanagari",
    "ja_gsd": "Japanese",
    "zh_gsd": "Han",
}
RESULT = Path("adaptive")
BASES = ("bpe", "wordpiece", "marked", "dp2")


def allocate(pool, usage, budgets, power, size):
    """Rank by demand per unit of script traffic with fractional normalization."""
    if not len(ALPHABET) <= size <= len(pool):
        raise ValueError("Invalid allocation budget")
    weights = {
        group: (sum(budgets.values()) / n) ** power for group, n in budgets.items()
    }
    learned = [word for word in pool if len(word) > 1]

    def priority(word):
        return sum(counts[word] * weights[group] for group, counts in usage.items())

    learned.sort(key=priority, reverse=True)
    return ALPHABET + learned[: size - len(ALPHABET)]


def demand(model, parts):
    result = {}
    for group, counts in parts.items():
        usage = Counter()
        for part, n in counts.items():
            for i in model.shortest(part):
                usage[model.pieces[i]] += n
        result[group] = usage
    return result


def owners(model, parts, budgets):
    uses = demand(model, parts)
    result = Counter()
    for piece in model.pieces[256:]:
        traffic = {
            group: counts[piece] / budgets[group] for group, counts in uses.items()
        }
        result[
            max(traffic, key=traffic.get) if any(traffic.values()) else "unused"
        ] += 1
    return dict(result)


def checked(name, expected):
    path = MODELS / f"{name}.json"
    if digest(path) != expected:
        raise ValueError(f"{name}: checkpoint mismatch")
    model = Codec.load(path)
    if (
        len(model.pieces) != SIZE
        or len(set(model.pieces)) != SIZE
        and name != "wordpiece"
    ):
        raise ValueError(name)
    return model


def select():
    seen = set()
    train = read_split("train", seen, 3000)
    dev = read_split("dev", seen)
    info = json.loads(Path("results/selection.json").read_text())
    hashes = {name: info["models"][name]["sha256"] for name in BASES}
    controls = {name: checked(name, hashes[name]) for name in BASES}
    ref, _ = score(controls["bpe"], dev)
    traffic, _ = score(controls["bpe"], train)
    budgets = Counter()
    parts = {}
    for key, rows in train.items():
        group = PROFILES[key]
        budgets[group] += sum(traffic[key])
        parts.setdefault(group, Counter()).update(chunks(rows, True))
    pool = fit([s for rows in train.values() for s in rows], SIZE * 2, "marked")
    usage = {}
    for key, rows in train.items():
        counts = usage.setdefault(PROFILES[key], Counter())
        for row in rows:
            counts.update(pool.pieces[i] for i in pool.encode(row))
    dev_scores = {}
    candidates = {}
    for iterative in (False, True):
        for power in (0, 0.5, 1, 1.5):
            label = ("gradual" if iterative else "direct") + str(power)
            current = pool.pieces
            counts = usage
            for target in [13312, 10752, SIZE] if iterative else [SIZE]:
                current = allocate(current, counts, budgets, power, target)
                model = Codec("polybyte", pieces=current)
                if target != SIZE:
                    counts = demand(model, parts)
            if label == "direct0" and current != controls["dp2"].pieces:
                raise ValueError("Unweighted control diverged from original Polybyte")
            candidates[label] = model
            dev_scores[label] = gain(score(model, dev)[0], ref)
            print(label, dev_scores[label], flush=True)
    winner = max((k for k in candidates if not k.endswith("0")), key=dev_scores.get)
    control = "gradual0" if winner.startswith("gradual") else "direct0"
    audit = {}
    for name, label in (("adaptive", winner), ("unweighted", control)):
        model = candidates[label]
        path = MODELS / f"{name}.json"
        model.save(path)
        hashes[name] = digest(path)
        audit[name] = owners(model, parts, budgets)
    output = {
        "winner": winner,
        "control": control,
        "dev_gain": dev_scores,
        "train_bpe_tokens": dict(budgets),
        "slots": audit,
        "hashes": hashes,
    }
    RESULT.mkdir(exist_ok=True)
    (RESULT / "selection.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output, flush=True)


if __name__ == "__main__":
    select()
