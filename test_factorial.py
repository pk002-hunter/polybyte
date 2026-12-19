import json
import random
import tempfile
import unittest
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from polybyte.compare import bootstrap, gains
from polybyte.factorial import CELLS, OUT, boundaries, train_cell, training_parts
from polybyte.heldout import aligned
from polybyte.model import DECODER, Codec, chunks


class FactorialTests(unittest.TestCase):
    def test_productive_affixes(self):
        stems = ["bark", "talk", "walk", "cook", "look", "play", "jump", "mark"]
        texts = stems * 2 + [s + "ing" for s in stems] + ["talked"]
        cuts = boundaries([list(chunks([text], True)) for text in texts])
        self.assertEqual(cuts, {s + "ing": len(s) for s in stems})

    def test_byte_boundaries_and_phrases(self):
        text = "read पढ़ना now"
        row = list(chunks([text], True))
        cuts = {"पढ़ना": len("पढ़".encode())}
        self.assertEqual(
            [DECODER.decode([p]) for p in training_parts(row, cuts, True)],
            ["read पढ़", "ना now"],
        )
        self.assertEqual(list(training_parts(row, {}, False)), row)

    def test_saved_cells_round_trip(self):
        rng = random.Random(1729)
        rows = [
            list(chunks(["hello " + "".join(rng.choices("abcdefghijk", k=18))], True))
            for _ in range(150)
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("polybyte.factorial.SIZE", 280),
        ):
            path = Path(tmp) / "model.json"
            for name in CELLS:
                codec = train_cell(name, rows, {"hello": 3})
                codec.save(path)
                model = Codec.load(path)
                for text in ["hello world", "", "##\t\u0301\n👩‍💻  हिंदी  مرحبا 你好"]:
                    self.assertEqual(model.decode(model.encode(text)), text)

    def test_alignment_and_overlap(self):
        rows = {"x": {1: "a", 2: "b", 3: "c"}, "y": {3: "f", 1: "d", 2: "e"}}
        self.assertEqual(aligned(rows, {"e"}), {"x": ["a", "c"], "y": ["d", "f"]})
        del rows["x"][1]
        with self.assertRaises(ValueError):
            aligned(rows, set())

    def test_paired_intervals(self):
        sample = {"P": {"x": [3, 1]}, "bpe": {"x": [6, 2]}, "wordpiece": {"x": [3, 1]}}
        self.assertEqual(
            bootstrap({"a": sample, "b": sample}, "P", 100),
            {"bpe": [50, 50], "wordpiece": [0, 0]},
        )

    def test_published_factorial(self):
        counts = json.loads((OUT / "counts.json").read_text())
        metrics = json.loads((OUT / "metrics.json").read_text())["results"]
        selection = json.loads((OUT / "selection.json").read_text())
        self.assertEqual(set(CELLS), {"M", "U", "P", "MP", "MU", "UP", "MUP"})
        self.assertEqual(
            selection["selected"],
            max(
                CELLS,
                key=lambda k: min(selection["dev"][k][r] for r in ("bpe", "wordpiece")),
            ),
        )
        for data in counts.values():
            self.assertEqual(len(data), 12)
            self.assertEqual(
                len({len(row) for groups in data.values() for row in groups.values()}),
                1,
            )
        for cell, ref_data in metrics.items():
            for ref, item in ref_data.items():
                self.assertEqual(gains(counts, cell, ref), item)
                self.assertAlmostEqual(
                    item["macro"],
                    mean(
                        v
                        for group in item["languages"].values()
                        for v in group.values()
                    ),
                )
