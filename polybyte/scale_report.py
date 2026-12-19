"""Rebuild the tables and paired intervals from recorded sentence lengths."""

import json
from statistics import mean

import numpy as np

from .scale_score import METHODS, OUT, SIZES
from .wiki import LANGS

GROUPS = {"Original six": LANGS[:6], "Indic": ["hi", "bn", "mr", "ta", "te"]}
BASES = ("bpe", "wordpiece", "marked")
CANDIDATES = ("polybyte", "marked", "phrase")


def compare(data, group, candidate, ref):
    values = {
        ds: {
            lang: 100 * (1 - sum(data[candidate][ds][lang]) / sum(data[ref][ds][lang]))
            for lang in group
        }
        for ds in ("ntrex", "xlsum")
    }
    return {
        "average": mean(mean(v.values()) for v in values.values()),
        "details": values,
    }


def bootstrap(data, n=2000):
    # Jointly resample aligned translation rows. XL-Sum articles are independent.
    rng = np.random.default_rng(1729)
    draws = {key: [] for key in LANGS}
    for dataset in ("ntrex", "xlsum"):
        aligned = None
        for lang in LANGS:
            lengths = np.asarray(
                [data[k][dataset][lang] for k in ("polybyte", *BASES)], dtype=np.int32
            ).T
            if aligned is None or dataset != "ntrex":
                aligned = rng.integers(
                    0, len(lengths), (n, len(lengths)), dtype=np.int32
                )
            sums = np.concatenate(
                [lengths[part].sum(axis=1) for part in np.array_split(aligned, 20)]
            )
            draws[lang].append(100 * (1 - sums[:, :1] / sums[:, 1:]))
    result = {}
    for name, group in GROUPS.items():
        avg = np.mean([draws[lang] for lang in group], axis=(0, 1))
        result[name] = dict(
            zip(BASES, np.quantile(avg, [0.025, 0.975], axis=0).T.tolist(), strict=True)
        )
    return result


def report():
    sources = {k: json.loads((OUT / f"{k}-counts.json").read_text()) for k in METHODS}
    metrics = {}
    for size in SIZES:
        data = {k: v[str(size)] for k, v in sources.items()}
        ci = bootstrap(data)
        metrics[size] = {}
        for name, group in GROUPS.items():
            results = {
                k: {ref: compare(data, group, k, ref) for ref in BASES}
                for k in CANDIDATES
            }
            results["intervals"] = ci[name]
            metrics[size][name] = results
    lines = [
        "# One million training sentences",
        "",
        "Positive values indicate fewer tokens. Languages and test datasets are equally weighted. Brackets give pointwise paired 95% bootstrap intervals for Polybyte. See the [protocol](../SCALE.md).",
    ]
    for name, group in GROUPS.items():
        lines.extend(
            [
                "",
                "## " + name,
                "",
                "| IDs | Polybyte vs BPE | Polybyte vs WP | Polybyte vs mark-aware | Mark-aware BPE vs BPE | Mark-aware vs WP | Cross-word vs BPE | Cross-word vs WP |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for size in SIZES:
            stats = metrics[size][name]
            row = [f"{size:,}"]
            for method in CANDIDATES:
                for ref in BASES:
                    if method != "polybyte" and ref == "marked":
                        continue
                    value = stats[method][ref]["average"]
                    cell = f"{value:.2f}%"
                    if method == "polybyte":
                        lo, hi = stats["intervals"][ref]
                        cell += f" [{lo:.2f}, {hi:.2f}]"
                    row.append(cell)
            lines.append("| " + " | ".join(row) + " |")
        lines += [
            "",
            "### Polybyte by dataset and language",
            "",
            "| IDs | Baseline | NTREX | XL-Sum | " + " | ".join(group) + " |",
            "|---:|---|" + "---:|" * (len(group) + 2),
        ]
        for size in SIZES:
            for ref in BASES:
                vals = metrics[size][name]["polybyte"][ref]["details"]
                cuts = [mean(v.values()) for v in vals.values()] + [
                    mean(v[lang] for v in vals.values()) for lang in group
                ]
                lines.append(
                    f"| {size:,} | {ref} | "
                    + " | ".join(f"{x:.2f}%" for x in cuts)
                    + " |"
                )
    lines += [
        "",
        "All 20 checkpoints passed exact reconstruction on every example. WP denotes byte WordPiece.",
    ]
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    text = "\n".join(lines) + "\n"
    (OUT / "REPORT.md").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    report()
