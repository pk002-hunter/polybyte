import json
from pathlib import Path

from .balanced import RESULT as BALANCED
from .hybrid import RESULT as HYBRID
from .hybrid_report import paired_intervals, read
from .savings import RESULT as SAVINGS
from .scale_cpu import SIZES
from .scale_score import METHODS


def merge_replay(base_totals, replay_counts):
    merged = {}
    for size, corpora in base_totals.items():
        merged[size] = {}
        for ds, languages in corpora.items():
            merged[size][ds] = {}
            for lang, row in languages.items():
                values = replay_counts[size][ds][lang]
                if len(values) != row["rows"] or min(values) < 1:
                    raise ValueError((size, ds, lang))
                entry = dict(row)
                entry["frequency"] = row["hybrid"]
                entry["savings"] = sum(values)
                merged[size][ds][lang] = entry
    return merged


def build():
    folder = Path("dashboard")
    hybrid = json.loads((HYBRID / "summary.json").read_text(encoding="utf8"))
    savings = json.loads((SAVINGS / "summary.json").read_text(encoding="utf8"))
    training = json.loads((SAVINGS / "training.json").read_text(encoding="utf8"))
    flores_counts = read(SAVINGS, "flores")
    ntrex_counts = read(SAVINGS, "ntrex")

    # Preserve hybrid/summary.json serialization in results.js.
    script = "const BENCHMARK=" + json.dumps(hybrid, separators=(",", ":")) + ";\n"
    (folder / "results.js").write_text(script, encoding="utf8")

    # Compute paired 95% CIs for frequency pruning on OPUS and savings pruning on FLORES+XL-Sum.
    opus_freq_refs = ("savings", *METHODS)
    opus_counts = {
        name: read(SAVINGS, name) for name in ("frequency", "savings", *METHODS)
    }
    opus_freq_ci = {
        str(s): paired_intervals(
            [opus_counts["frequency"][str(s)], *(opus_counts[r][str(s)] for r in opus_freq_refs)],
            opus_freq_refs,
            ("ted", "gnome"),
            set(),
            2000,
        )
        for s in SIZES
    }

    fresh_sav_refs = ("frequency", *METHODS)
    fresh_ref_counts = {
        name: read(HYBRID, "hybrid" if name == "frequency" else name)
        for name in fresh_sav_refs
    }
    fresh_sav_ci = {
        str(s): paired_intervals(
            [flores_counts[str(s)], *(fresh_ref_counts[r][str(s)] for r in fresh_sav_refs)],
            fresh_sav_refs,
            ("flores", "xlsum"),
            {"flores"},
            2000,
        )
        for s in SIZES
    }
    fresh_freq_ci = {}
    for s in map(str, SIZES):
        pair_ci = paired_intervals(
            [fresh_ref_counts["frequency"][s], flores_counts[s]],
            ("savings",),
            ("flores", "xlsum"),
            {"flores"},
            2000,
        )
        fresh_freq_ci[s] = {
            group: {**refs, "savings": pair_ci[group]["savings"]}
            for group, refs in hybrid["ci"][s].items()
        }

    payload = {
        "groups": savings["groups"],
        "training": training,
        "splits": {
            "opus": {
                "label": "OPUS · TED2020 + GNOME",
                "datasets": {"ted": "TED2020", "gnome": "GNOME"},
                "totals": savings["totals"],
                "ci": {"savings": savings["ci"], "frequency": opus_freq_ci},
            },
            "fresh": {
                "label": "FLORES + XL-Sum",
                "datasets": {"flores": "FLORES", "xlsum": "XL-Sum"},
                "totals": merge_replay(hybrid["totals"]["fresh"], flores_counts),
                "ci": {"savings": fresh_sav_ci, "frequency": fresh_freq_ci},
            },
            "repeat": {
                "label": "NTREX + XL-Sum",
                "datasets": {"ntrex": "NTREX", "xlsum": "XL-Sum"},
                "totals": merge_replay(hybrid["totals"]["repeat"], ntrex_counts),
                "ci": None,
            },
        },
    }
    (folder / "savings.js").write_text(
        "const SAVINGS=" + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf8",
    )

    balanced_summary = json.loads((BALANCED / "summary.json").read_text(encoding="utf8"))
    balanced_training = json.loads((BALANCED / "training.json").read_text(encoding="utf8"))
    balanced_payload = {
        "variants": balanced_summary["variants"],
        "totals": balanced_summary["totals"],
        "ci": balanced_summary["ci"],
        "training": balanced_training,
    }
    (folder / "balanced.js").write_text(
        "const BALANCED=" + json.dumps(balanced_payload, separators=(",", ":")) + ";\n",
        encoding="utf8",
    )

    html = (folder / "index.html").read_text(encoding="utf8")
    html = html.replace(
        '<link rel="stylesheet" href="style.css">',
        "<style>" + (folder / "style.css").read_text(encoding="utf8") + "</style>",
    )
    for name in ("results.js", "savings.js", "balanced.js", "app.js"):
        html = html.replace(
            f'<script src="{name}"></script>',
            "<script>" + (folder / name).read_text(encoding="utf8") + "</script>",
        )
    Path("dist").mkdir(exist_ok=True)
    Path("dist/Polybyte.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build()
