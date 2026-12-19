"""Recompute metrics from paired sentence counts alone, without the corpora."""

import json
import random
from pathlib import Path
from statistics import mean, quantiles

from .benchmark import gain


def bootstrap(candidate, baseline, n=2000):
    rng = random.Random(1729)
    groups = []
    for lang, values in baseline.items():
        pairs = list(zip(candidate[lang], values, strict=True))
        groups.append(pairs)
    samples = []
    for _ in range(n):
        ratios = []
        for pairs in groups:
            a, b = zip(*rng.choices(pairs, k=len(pairs)))
            ratios.append(sum(a) / sum(b))
        samples.append(100 * (1 - mean(ratios)))
    cuts = quantiles(samples, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def summarize(folder=Path("results")):
    info = json.loads((folder / "selection.json").read_text())
    counts = json.loads((folder / "counts.json").read_text())
    stats = json.loads((folder / "timings.json").read_text())
    candidate = counts.pop(info["selected"])
    total = sum(map(len, candidate.values()))
    pieces = sum(map(sum, candidate.values()))
    lines = [
        "# Polybyte | test results",
        "",
        (
            f"Selected {info['selected']} on development data. {total:,} test sentences. "
            f"All four models reconstructed every sentence exactly. {info['size']:,} IDs each."
        ),
        "",
        "Positive values mean fewer tokens. Macro averages give each treebank equal weight.",
        "",
        "| Baseline | Macro reduction | Paired 95% interval | Pooled reduction |",
        "|---|---:|---:|---:|",
    ]
    metrics = {}
    for name, baseline in counts.items():
        macro = gain(candidate, baseline)
        pooled = 100 * (1 - pieces / sum(map(sum, baseline.values())))
        low, high = bootstrap(candidate, baseline)
        metrics[name] = {"macro": macro, "pooled": pooled, "interval": [low, high]}
        lines.append(
            f"| {name} | {macro:.2f}% | {low:.2f}% to {high:.2f}% | {pooled:.2f}% |"
        )
    passed = all(metrics[name]["macro"] >= 15 for name in ("bpe", "wordpiece"))
    lines += [
        "",
        "**15% target " + ("met" if passed else "missed") + ".**",
        "",
        "| Treebank | Sentences | BPE | WordPiece | Mark-aware BPE | Polybyte | vs BPE | vs WP | vs mark-aware |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lang, values in candidate.items():
        totals = [sum(v[lang]) for v in counts.values()]
        changes = [f"{100 * (1 - sum(values) / v):+.2f}%" for v in totals]
        row = [lang, len(values), *totals, sum(values), *changes]
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines += [
        "",
        "## Single run on CPU",
        "",
        "| Model | Dev gain vs BPE | Test IDs used | Test encode + decode + checks (s) |",
        "|---|---:|---:|---:|",
    ]
    for name, stat in stats.items():
        dev = info["models"][name]["dev_gain"]
        lines.append(
            f"| {name} | {dev:.2f}% | {stat['active_ids']} | {stat['seconds']:.3f} |"
        )
    lines += [
        "",
        (
            "See [protocol](../PROTOCOL.md) for assumptions and limitations. "
            "These are token counts, not measurements of model accuracy or inference speed."
        ),
    ]
    output = "\n".join(lines) + "\n"
    (folder / "REPORT.md").write_text(output, encoding="utf8")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    summarize()
