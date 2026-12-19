import importlib.util
import json
import unittest
from pathlib import Path

from polybyte.model import ALPHABET, Codec
from polybyte.scale_score import METHODS, SIZES
from polybyte.wiki import LANGS


class ScaleTests(unittest.TestCase):
    def test_sentence_counts_and_macro(self):
        folder = Path("scale")
        metrics = json.loads((folder / "metrics.json").read_text())
        counts = {
            m: json.loads((folder / f"{m}-counts.json").read_text()) for m in METHODS
        }
        for size in map(str, SIZES):
            for method in METHODS:
                for ds, n in (("ntrex", 1993), ("xlsum", 800)):
                    rows = counts[method][size][ds]
                    self.assertEqual(list(rows), LANGS)
                    for seq in rows.values():
                        self.assertEqual(len(seq), n)
                        self.assertTrue(all(x > 0 for x in seq))
            for name, group in (
                ("Original six", LANGS[:6]),
                ("Indic", ["hi", "bn", "mr", "ta", "te"]),
            ):
                for ref in ("bpe", "wordpiece", "marked"):
                    ratios = [
                        sum(counts["polybyte"][size][ds][k])
                        / sum(counts[ref][size][ds][k])
                        for k in group
                        for ds in ("ntrex", "xlsum")
                    ]
                    self.assertAlmostEqual(
                        100 * (1 - sum(ratios) / len(ratios)),
                        metrics[size][name]["polybyte"][ref]["average"],
                    )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "install scale extra")
    def test_packing_and_trie(self):
        from polybyte.pack import encode_batch
        from polybyte.scale_gpu import trie_arrays

        vocab = ALPHABET + ["hello"]
        texts = ["hello हिंदी 👋", "\t مرحبا 世界", "தமிழ் తెలుగు", "বাংলা"]
        data, offsets = encode_batch(texts)
        self.assertEqual(offsets[-1], len(data))
        self.assertEqual(
            Codec("polybyte", pieces=vocab).decode(data.tolist()), "".join(texts)
        )
        table, ids = trie_arrays(vocab)
        node = 0
        for char in "hello":
            node = table[node, ALPHABET.index(char)]
        self.assertEqual(ids[node], 256)
        with self.assertRaises(ValueError):
            trie_arrays(vocab + ["hello"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "install scale extra")
    def test_bootstrap_alignment(self):
        from polybyte.scale_report import bootstrap

        data = {
            model: {
                ds: {k: [1 * m, 2 * m, 4 * m] for k in LANGS}
                for ds in ("ntrex", "xlsum")
            }
            for model, m in {
                "polybyte": 1,
                "bpe": 2,
                "wordpiece": 4,
                "marked": 1,
            }.items()
        }
        self.assertEqual(bootstrap(data, 100)["Indic"]["bpe"], [50, 50])
        self.assertEqual(bootstrap(data, 100)["Original six"]["wordpiece"], [75, 75])
