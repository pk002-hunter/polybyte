import json
import random
import tempfile
import unittest
from pathlib import Path

from polybyte.benchmark import gain, score
from polybyte.model import ALPHABET, Codec, chunks, compact, fit
from polybyte.report import bootstrap


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(53)
        rows = ["".join(rng.choices("abcdeefghijklmnop", k=20)) for _ in range(300)]
        cls.models = [fit(rows, 640, k) for k in ("bpe", "wordpiece", "marked")]
        cls.models.append(compact(cls.models[-1], rows, 512))

    def test_roundtrip_and_persistence(self):
        inputs = [
            "",
            "नमस्ते दुनिया",
            "𐍈 🇮🇳 👩🏿‍💻",
            "\ufeff\0\n\t  ",
            "e\u0301 ≠ é",
            "你好",
            "مرحبًا",
            "##[UNK]#abc",
            "a" * 500,
            "".join(map(chr, range(256))),
            "x = 1\r\n  print(x)",
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            for model in self.models:
                model.save(path)
                restored = Codec.load(path)
                for text in inputs:
                    ids = restored.encode(text)
                    self.assertEqual(ids, model.encode(text))
                    self.assertEqual(restored.decode(ids), text)

    def test_id_validation(self):
        for bad in [-1, 512, True, 0.3]:
            with self.assertRaises(ValueError):
                self.models[-1].decode([bad])

    def test_boundary(self):
        self.assertEqual(len(list(chunks(["हिंदी"], True))), 1)
        self.assertGreater(len(list(chunks(["हिंदी"]))), 1)

    def test_shortest_beats_longest_prefix(self):
        model = Codec("polybyte", pieces=ALPHABET + ["ab", "abc", "cdef"])
        self.assertEqual(model.encode("abcdef"), [256, 258])

    def test_dp_never_worse_same_dictionary(self):
        base = self.models[2]
        dp = Codec("polybyte", pieces=base.pieces)
        for text in ["abcde fghi", "hello", "क्षेत्र", "abc" * 50]:
            self.assertLessEqual(len(dp.encode(text)), len(base.encode(text)))

    def test_bad_budget(self):
        with self.assertRaises(ValueError):
            fit(["hi"], 300, "wordpiece")
        with self.assertRaises(ValueError):
            fit(["hi"], 500, "bpe")

    def test_macro_and_bootstrap(self):
        ref = {"a": [10, 20], "b": [1000]}
        alt = {"a": [5, 10], "b": [1000]}
        self.assertAlmostEqual(gain(alt, ref), 25)
        self.assertEqual(bootstrap(alt, ref, 100), (25, 25))
        with self.assertRaises(ValueError):
            bootstrap({"a": [10], "b": [1]}, ref, 100)

    def test_lossy_model_fails(self):
        class Lossy:
            def encode(self, text):
                return []

            def decode(self, ids):
                return ""

        with self.assertRaises(ValueError):
            score(Lossy(), {"a": ["text"]})

    def test_published_counts(self):
        result = Path("results")
        counts = json.loads((result / "counts.json").read_text())
        metrics = json.loads((result / "metrics.json").read_text())
        winner = json.loads((result / "selection.json").read_text())["selected"]
        for name, metric in metrics.items():
            self.assertAlmostEqual(gain(counts[winner], counts[name]), metric["macro"])
            for lang, values in counts[name].items():
                self.assertEqual(len(values), len(counts[winner][lang]))
                self.assertTrue(all(n > 0 for n in values))


if __name__ == "__main__":
    unittest.main()
