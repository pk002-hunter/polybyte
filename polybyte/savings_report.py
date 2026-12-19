"""Recompute dashboard evidence from paired counts, without training or downloads."""

import json
from statistics import mean

from .hybrid_report import paired_intervals, read
from .savings import RESULT
from .savings_score import REFS
from .scale_cpu import SIZES
from .scale_report import GROUPS
from .wiki import LANGS


def gain(matrix, keys, ref):
    return mean(
        100 * (1 - g[k]["savings"] / g[k][ref]) for k in keys for g in matrix.values()
    )


def build():
    models = ("savings", *REFS)
    counts = {name: read(RESULT, name) for name in models}
    totals = {}
    intervals = {}
    for size in map(str, SIZES):
        samples = [counts[name][size] for name in models]
        matrix = {}
        for ds, n in (("ted", 1200), ("gnome", 450)):
            matrix[ds] = {}
            for k in LANGS:
                row = {"rows": n}
                for model, data in zip(models, samples, strict=True):
                    values = data[ds][k]
                    if len(values) != n or min(values) < 1:
                        raise ValueError((model, size, k))
                    row[model] = sum(values)
                matrix[ds][k] = row
        totals[size] = matrix
        intervals[size] = paired_intervals(samples, REFS, ("ted", "gnome"), set(), 2000)
    payload = {"groups": GROUPS, "totals": totals, "ci": intervals}
    (RESULT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# GPU pruning by token savings",
        "",
        "Positive means fewer tokens with savings pruning. Datasets and languages have equal weight. Brackets give paired 95% bootstrap intervals. [Method](../SAVINGS.md)",
    ]
    for group, keys in GROUPS.items():
        lines += [
            "",
            f"## {group}",
            "",
            "| IDs | vs byte BPE | vs byte WordPiece | vs Unicode-aware BPE | vs frequency pruning | vs cross-word BPE | vs word-constrained GPU |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for size, matrix in totals.items():
            row = [f"{int(size):,}"]
            for ref in (
                "bpe",
                "wordpiece",
                "marked",
                "frequency",
                "phrase",
                "polybyte",
            ):
                val = gain(matrix, keys, ref)
                low, high = intervals[size][group][ref]
                row.append(f"{val:.2f}% [{low:.2f}, {high:.2f}]")
            lines.append("| " + " | ".join(row) + " |")
        lines += [
            "",
            "| IDs | Reference | TED2020 | GNOME | " + " | ".join(keys) + " |",
            "|---:|---|" + "---:|" * (len(keys) + 2),
        ]
        for size, matrix in totals.items():
            for ref in (
                ("bpe", "wordpiece", "frequency")
                if group == "Original six"
                else ("marked", "frequency")
            ):
                changes = [gain({ds: v}, keys, ref) for ds, v in matrix.items()] + [
                    gain(matrix, [k], ref) for k in keys
                ]
                lines.append(
                    f"| {int(size):,} | {ref} | "
                    + " | ".join(f"{v:+.2f}%" for v in changes)
                    + " |"
                )
    text = "\n".join(lines) + "\n"
    (RESULT / "REPORT.md").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    build()
