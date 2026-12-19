"""Recompute Experiment 07 summary, paired 95% bootstrap intervals, and report."""

import json
from statistics import mean

from .balanced import RESULT, VARIANTS
from .hybrid import RESULT as HYBRID
from .hybrid_report import paired_intervals, read
from .savings import RESULT as SAVINGS
from .scale_cpu import SIZES
from .scale_report import GROUPS
from .scale_score import METHODS
from .wiki import LANGS

REFS = ("frequency", "savings", *METHODS)
SPLIT_CONFIG = {
    "opus": ("OPUS · TED2020 + GNOME", ("ted", "gnome"), set()),
    "fresh": ("FLORES + XL-Sum", ("flores", "xlsum"), {"flores"}),
}


def gain(matrix, keys, cand, ref):
    return mean(
        100 * (1 - g[k][cand] / g[k][ref]) for k in keys for g in matrix.values()
    )


def ref_counts(split_name):
    if split_name == "opus":
        return {name: read(SAVINGS, name) for name in REFS}
    counts = {
        name: read(HYBRID, "hybrid" if name == "frequency" else name)
        for name in ("frequency", *METHODS)
    }
    counts["savings"] = read(SAVINGS, "flores")
    return counts


def build():
    refs_by_split = {sp: ref_counts(sp) for sp in SPLIT_CONFIG}
    totals = {}
    ci = {}
    for variant in VARIANTS:
        totals[variant] = {}
        ci[variant] = {}
        for split_name, (_, datasets, aligned) in SPLIT_CONFIG.items():
            cand_counts = read(RESULT, f"{variant}-{split_name}")
            refs = refs_by_split[split_name]
            split_totals = {}
            split_ci = {}
            for size in map(str, SIZES):
                samples = [cand_counts[size]] + [refs[r][size] for r in REFS]
                matrix = {}
                for ds in datasets:
                    matrix[ds] = {}
                    for lang in LANGS:
                        vals = cand_counts[size][ds][lang]
                        if min(vals) < 1:
                            raise ValueError((variant, split_name, size, ds, lang))
                        row = {"rows": len(vals), variant: sum(vals)}
                        for r in REFS:
                            rvals = refs[r][size][ds][lang]
                            if len(rvals) != len(vals) or min(rvals) < 1:
                                raise ValueError((r, split_name, size, ds, lang))
                            row[r] = sum(rvals)
                        matrix[ds][lang] = row
                split_totals[size] = matrix
                split_ci[size] = paired_intervals(
                    samples, REFS, datasets, aligned, 2000
                )
            totals[variant][split_name] = split_totals
            ci[variant][split_name] = split_ci

    payload = {"groups": GROUPS, "variants": list(VARIANTS), "totals": totals, "ci": ci}
    (RESULT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Experiment 07: Language-balanced and iterative GPU pruning",
        "",
        "Positive means fewer tokens than the reference. Datasets and languages carry equal weight. Brackets give paired 95% bootstrap intervals (2,000 draws). [Method](../BALANCED.md)",
    ]
    for split_name, (label, _, _) in SPLIT_CONFIG.items():
        lines += ["", f"## {label}"]
        for group, keys in GROUPS.items():
            lines += [
                "",
                f"### {group}",
                "",
                "| Variant | IDs | vs Exp 05 (freq) | vs Exp 06 (savings) | vs byte BPE | vs byte WordPiece | vs Unicode-aware BPE |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for variant in VARIANTS:
                for size, matrix in totals[variant][split_name].items():
                    row = [variant, f"{int(size):,}"]
                    for ref in ("frequency", "savings", "bpe", "wordpiece", "marked"):
                        val = gain(matrix, keys, variant, ref)
                        lo, hi = ci[variant][split_name][size][group][ref]
                        row.append(f"{val:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
                    lines.append("| " + " | ".join(row) + " |")

        lines += [
            "",
            f"### Per-language at 65,536 IDs ({label})",
            "",
            "| Variant | Reference | " + " | ".join(LANGS) + " |",
            "|---|---|" + "---:|" * len(LANGS),
        ]
        for variant in VARIANTS:
            matrix = totals[variant][split_name]["65536"]
            for ref in ("frequency", "savings", "bpe", "marked"):
                vals = [gain(matrix, [k], variant, ref) for k in LANGS]
                lines.append(
                    f"| {variant} | {ref} | "
                    + " | ".join(f"{v:+.2f}%" for v in vals)
                    + " |"
                )

    text = "\n".join(lines) + "\n"
    (RESULT / "REPORT.md").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    build()
