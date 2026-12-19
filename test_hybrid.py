import json
import unittest
from pathlib import Path
from statistics import mean

from polybyte.model import ALPHABET, BYTE, Codec


class HybridTests(unittest.TestCase):
    def test_phrase_and_fallback(self):
        text = "hello world"
        piece = BYTE.pre_tokenize_str(text)[0][0]
        model = Codec("hybrid", pieces=ALPHABET + [piece])
        self.assertEqual(model.encode(text), [256])
        for sample in ["", text, "हिंदी · 日本語", "తెలుగు தமிழ் \r\n👩‍💻", "##  مرحبا"]:
            self.assertEqual(model.decode(model.encode(sample)), sample)

    def test_all_dashboard_totals(self):
        folder = Path("hybrid")
        summary = json.loads((folder / "summary.json").read_text())
        script = Path("dashboard/results.js").read_text().strip()
        self.assertEqual(
            json.loads(script.removeprefix("const BENCHMARK=").removesuffix(";")),
            summary,
        )
        for split, grid in summary["totals"].items():
            for name in ("hybrid", "bpe", "marked", "wordpiece", "phrase", "polybyte"):
                root = folder if split == "fresh" or name == "hybrid" else Path("scale")
                key = "replay" if name == "hybrid" and split == "repeat" else name
                counts = json.loads((root / f"{key}-counts.json").read_text())
                for size, corpora in grid.items():
                    for ds, languages in corpora.items():
                        self.assertEqual(len(languages), 10)
                        for lang, row in languages.items():
                            seq = counts[size][ds][lang]
                            self.assertEqual(len(seq), row["rows"])
                            self.assertEqual(sum(seq), row[name])
                            self.assertGreater(min(seq), 0)

    def test_target_intervals(self):
        summary = json.loads(Path("hybrid/summary.json").read_text())
        for size, corpora in summary["totals"]["fresh"].items():
            for group, keys in summary["groups"].items():
                for ref, (low, high) in summary["ci"][size][group].items():
                    pct = 100 * (
                        1
                        - mean(
                            ds[k]["hybrid"] / ds[k][ref]
                            for ds in corpora.values()
                            for k in keys
                        )
                    )
                    self.assertLessEqual(low, pct)
                    self.assertGreaterEqual(high, pct)
