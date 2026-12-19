"""Evaluate the seven combinations and report paired, equal-language comparisons."""

import argparse
import json
import random
from statistics import mean, quantiles

from .adaptive import checked
from .benchmark import score
from .factorial import CELLS, OUT
from .heldout import load

LABELS = {
    "marked": "All off (mark-aware BPE)",
    "M": "Morphology",
    "U": "Unigram",
    "P": "Cross-word",
    "MU": "Morphology + Unigram",
    "MP": "Morphology + cross-word",
    "UP": "Unigram + cross-word",
    "MUP": "All three",
}


def evaluate(selection):
    models = {k: checked(k, h) for k, h in selection["hashes"].items()}
    counts = {}
    for corpus, groups in load().items():
        counts[corpus] = {}
        for key, model in models.items():
            name = key.removeprefix("cell-")
            counts[corpus][name], _ = score(model, groups)
            print(corpus, name, flush=True)
    (OUT / "counts.json").write_text(json.dumps(counts) + "\n")


def gains(counts, model, ref):
    by_corpus = {}
    for corpus, data in counts.items():
        by_corpus[corpus] = {
            lang: 100 * (1 - sum(row) / sum(data[ref][lang]))
            for lang, row in data[model].items()
        }
    avg = mean(mean(v.values()) for v in by_corpus.values())
    return {"macro": avg, "languages": by_corpus}


def bootstrap(counts, winner, n=2000):
    # Sample one row index across every language and model in the same corpus.
    rng = random.Random(1729)
    refs = ("bpe", "wordpiece")
    matrices = []
    for data in counts.values():
        columns = [
            data[name][lang] for lang in data[winner] for name in (winner, *refs)
        ]
        matrices.append(list(zip(*columns, strict=True)))
    draws = {k: [] for k in refs}
    for _ in range(n):
        ratios = {k: [] for k in refs}
        for rows in matrices:
            totals = list(map(sum, zip(*rng.choices(rows, k=len(rows)))))
            for i in range(0, len(totals), 3):
                for j, ref in enumerate(refs, 1):
                    ratios[ref].append(totals[i] / totals[i + j])
        for ref in refs:
            draws[ref].append(100 * (1 - mean(ratios[ref])))
    cuts = {k: quantiles(v, n=40, method="inclusive") for k, v in draws.items()}
    return {k: [v[0], v[-1]] for k, v in cuts.items()}


def report(selection):
    counts = json.loads((OUT / "counts.json").read_text())
    refs = ("bpe", "wordpiece", "marked", "adaptive", "unweighted")
    metrics = {name: {ref: gains(counts, name, ref) for ref in refs} for name in LABELS}
    winner = selection["selected"]
    ci = bootstrap(counts, winner)
    total = sum(
        len(values) for data in counts.values() for values in data[winner].values()
    )
    lines = [
        "# Factorial results",
        "",
        f"Development pick **{LABELS[winner]}**. All 12 models reconstructed all {total:,} sentences exactly. Each model has 8,192 IDs. Positive means fewer tokens.",
        "",
        "| Method | vs BPE | vs byte WordPiece | vs all off | vs adaptive | vs gradual |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, results in metrics.items():
        row = [LABELS[name]] + [f"{results[k]['macro']:+.2f}%" for k in refs]
        lines.append("| " + " | ".join(row) + " |")
    passed = [
        LABELS[name]
        for name in CELLS
        if all(metrics[name][r]["macro"] >= 15 for r in ci)
    ]
    lines.extend(
        [
            "",
            "Methods meeting both 15% thresholds – "
            + (", ".join(passed) or "none")
            + ".",
            "",
            "## Development pick, paired 95% intervals",
            "",
        ]
    )
    for key, (lo, hi) in ci.items():
        lines.append(f"* {key} – {lo:.2f}% to {hi:.2f}%")
    for ref in ("bpe", "wordpiece"):
        lines.extend(
            [
                "",
                f"## Token reduction relative to {ref}",
                "",
                "| Method | Belebele | MASSIVE | English | Hindi | Arabic | Chinese | Spanish | Japanese |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, results in metrics.items():
            values = results[ref]["languages"]
            numbers = [mean(values[k].values()) for k in ("belebele", "massive")]
            for lang in (
                "en_ewt",
                "hi_hdtb",
                "ar_padt",
                "zh_gsd",
                "es_ancora",
                "ja_gsd",
            ):
                numbers.append(mean(d[lang] for d in values.values()))
            lines.append(
                "| "
                + " | ".join([LABELS[name]] + [f"{x:+.2f}%" for x in numbers])
                + " |"
            )
    lines.extend(
        [
            "",
            "The first two columns average languages within each dataset. Language columns average both datasets. See the [protocol](../FACTORIAL.md).",
        ]
    )
    (OUT / "metrics.json").write_text(
        json.dumps({"results": metrics, "intervals": ci}, indent=2) + "\n"
    )
    text = "\n".join(lines) + "\n"
    (OUT / "REPORT.md").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    selection = json.loads((OUT / "selection.json").read_text())
    if parser.parse_args().score:
        evaluate(selection)
    report(selection)
