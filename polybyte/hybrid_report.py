"""Generate an offline dashboard, exact totals, report and paired intervals."""

import json
from statistics import mean

import numpy as np

from .hybrid import RESULT
from .scale_report import GROUPS
from .scale_score import METHODS, OUT, SIZES
from .wiki import LANGS


def read(folder, name):
    return json.loads((folder / f"{name}-counts.json").read_text())


def summarize(fresh):
    refs = {m: read(RESULT if fresh else OUT, m) for m in METHODS}
    hybrid = read(RESULT, "hybrid" if fresh else "replay")
    matrix = {}
    for size in map(str, SIZES):
        totals = {}
        for ds, groups in hybrid[size].items():
            totals[ds] = {}
            for lang, values in groups.items():
                entry = {"hybrid": sum(values), "rows": len(values)}
                for ref, data in refs.items():
                    rows = data[size][ds][lang]
                    if len(rows) != len(values) or min(rows) <= 0 or min(values) <= 0:
                        raise ValueError("Nonpaired results")
                    entry[ref] = sum(rows)
                totals[ds][lang] = entry
        matrix[size] = totals
    return matrix


def intervals(size, n=2000):
    models = [read(RESULT, name)[size] for name in ("hybrid", *METHODS)]
    return paired_intervals(models, METHODS, ("flores", "xlsum"), {"flores"}, n)


def paired_intervals(models, refs, datasets, aligned, n):
    rng = np.random.default_rng(1729)
    samples = {k: [] for k in LANGS}
    for ds in datasets:
        shared = None
        for k in LANGS:
            columns = np.asarray([model[ds][k] for model in models], dtype=np.int32).T
            if ds not in aligned or shared is None:
                shared = rng.integers(
                    0, len(columns), (n, len(columns)), dtype=np.int32
                )
            sums = np.concatenate(
                [columns[b].sum(axis=1) for b in np.array_split(shared, 20)]
            )
            samples[k].append(100 * (1 - sums[:, :1] / sums[:, 1:]))
    return {
        group: dict(
            zip(
                refs,
                np.quantile(
                    np.mean([samples[k] for k in keys], axis=(0, 1)),
                    [0.025, 0.975],
                    axis=0,
                ).T.tolist(),
                strict=True,
            )
        )
        for group, keys in GROUPS.items()
    }


def reduction(matrix, keys, ref):
    return mean(
        100 * (1 - ds[k]["hybrid"] / ds[k][ref]) for k in keys for ds in matrix.values()
    )


def build():
    totals = {"fresh": summarize(True), "repeat": summarize(False)}
    ci = {str(s): intervals(str(s)) for s in SIZES}
    payload = {"totals": totals, "groups": GROUPS, "ci": ci}
    (RESULT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Cross-word GPU results",
        "",
        "Positive values mean fewer tokens. Each corpus and language has equal weight. Brackets show paired 95% intervals for the fresh comparison. [Protocol](../HYBRID.md)",
    ]
    for split, label in (
        ("fresh", "Fresh splits"),
        ("repeat", "Previous scale splits"),
    ):
        for group, keys in GROUPS.items():
            lines += [
                "",
                f"## {label} · {group}",
                "",
                "| IDs | vs BPE | vs byte WordPiece | vs mark-aware | vs previous GPU | vs cross-word |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
            for size, matrix in totals[split].items():
                row = [f"{int(size):,}"]
                for ref in ("bpe", "wordpiece", "marked", "polybyte", "phrase"):
                    value = reduction(matrix, keys, ref)
                    cell = f"{value:.2f}%"
                    if split == "fresh":
                        lo, hi = ci[size][group][ref]
                        cell += f" [{lo:.2f}, {hi:.2f}]"
                    row.append(cell)
                lines.append("| " + " | ".join(row) + " |")
    (RESULT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines[:22]))


if __name__ == "__main__":
    build()
