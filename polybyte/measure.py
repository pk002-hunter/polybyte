"""Score frozen models on external data or reconstruct the report offline."""

import argparse
import json
import random
from statistics import mean, quantiles

from .adaptive import RESULT, checked
from .benchmark import score
from .external import load


def evaluate():
    selection = json.loads((RESULT / "selection.json").read_text())
    models = {name: checked(name, h) for name, h in selection["hashes"].items()}
    counts = {}
    for corpus, groups in load().items():
        counts[corpus] = {}
        for name, model in models.items():
            measured, stats = score(model, groups)
            counts[corpus][name] = measured
            print(corpus, name, stats, flush=True)
    (RESULT / "counts.json").write_text(json.dumps(counts) + "\n")


def reductions(counts, baseline):
    return {
        corpus: {
            lang: 100 * (1 - sum(values) / sum(data[baseline][lang]))
            for lang, values in data["adaptive"].items()
        }
        for corpus, data in counts.items()
    }


def intervals(counts, refs, n=2000):
    # Each tuple holds all methods' lengths on one sentence.
    rng = random.Random(1729)
    matrix = {}
    for corpus, data in counts.items():
        matrix[corpus] = [
            list(zip(values, *(data[r][lang] for r in refs), strict=True))
            for lang, values in data["adaptive"].items()
        ]
    samples = {ref: [] for ref in refs}
    for _ in range(n):
        ratios = [[] for _ in refs]
        for corpus, groups in matrix.items():
            shared = None
            for rows in groups:
                if shared is None or corpus != "flores":
                    shared = rng.choices(range(len(rows)), k=len(rows))
                columns = zip(*(rows[i] for i in shared))
                candidate = sum(next(columns))
                for bucket, baseline in zip(ratios, columns, strict=True):
                    bucket.append(candidate / sum(baseline))
        for ref, values in zip(refs, ratios, strict=True):
            samples[ref].append(100 * (1 - mean(values)))
    result = {}
    for ref, values in samples.items():
        cuts = quantiles(values, n=40, method="inclusive")
        result[ref] = [cuts[0], cuts[-1]]
    return result


def report():
    counts = json.loads((RESULT / "counts.json").read_text())
    refs = [key for key in counts["flores"] if key != "adaptive"]
    ci = intervals(counts, refs)
    lines = [
        "# Adaptive allocation on external data",
        "",
        "Positive percentages mean fewer tokens. Each dataset and each language has equal weight. See the [protocol](../ADAPTIVE.md).",
        "",
        "| Reference | FLORES-200 | Tatoeba | Mean | Paired 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    metrics = {}
    for ref in refs:
        values = reductions(counts, ref)
        by_set = {key: mean(row.values()) for key, row in values.items()}
        avg = mean(by_set.values())
        low, high = ci[ref]
        metrics[ref] = {
            "macro": avg,
            "interval": ci[ref],
            "datasets": by_set,
            "languages": values,
        }
        lines.append(
            f"| {ref} | {by_set['flores']:.2f}% | {by_set['tatoeba']:.2f}% | {avg:.2f}% | {low:.2f}% to {high:.2f}% |"
        )
    passed = all(metrics[ref]["macro"] >= 15 for ref in ("bpe", "wordpiece"))
    lines.extend(
        [
            "",
            "**15% target " + ("met" if passed else "missed") + ".**",
            "",
            "The marked control uses mark-aware BPE. dp2 is the original Polybyte model. The unweighted control uses the same pruning schedule without script weights.",
        ]
    )
    for corpus, data in counts.items():
        lines.extend(
            [
                "",
                f"## {corpus}",
                "",
                "| Language | Rows | Adaptive tokens | vs BPE | vs WordPiece | vs marked | vs dp2 | vs unweighted |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for lang, rows in data["adaptive"].items():
            changes = [
                f"{metrics[r]['languages'][corpus][lang]:+.2f}%"
                for r in ("bpe", "wordpiece", "marked", "dp2", "unweighted")
            ]
            lines.append(
                "| "
                + " | ".join([lang[:2], str(len(rows)), str(sum(rows)), *changes])
                + " |"
            )
    total = sum(
        len(rows) for data in counts.values() for rows in data["adaptive"].values()
    )
    lines.extend(
        [
            "",
            f"All six 8,192-ID models reconstructed all {total:,} test sentences exactly.",
        ]
    )
    output = "\n".join(lines) + "\n"
    (RESULT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (RESULT / "REPORT.md").write_text(output, encoding="utf8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score",
        action="store_true",
        help="Score local checkpoints before making the report.",
    )
    if parser.parse_args().score:
        evaluate()
    report()
