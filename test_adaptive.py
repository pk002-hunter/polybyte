import json
import unittest
from collections import Counter
from statistics import mean

from polybyte.adaptive import RESULT, allocate, demand
from polybyte.measure import intervals, reductions
from polybyte.model import ALPHABET, Codec


class AllocationTests(unittest.TestCase):
    def test_inverse_volume_changes_rank(self):
        pool = ALPHABET + ["ab", "bc"]
        usage = {"a": Counter(ab=10), "b": Counter(bc=4)}
        volumes = {"a": 100, "b": 10}
        self.assertEqual(allocate(pool, usage, volumes, 0, 257), ALPHABET + ["ab"])
        self.assertEqual(allocate(pool, usage, volumes, 0.5, 257), ALPHABET + ["bc"])
        with self.assertRaises(ValueError):
            allocate(pool, usage, volumes, 1, 259)

    def test_demand_recomputed_after_pruning(self):
        parts = {"profile": Counter(abab=4)}
        full = Codec("polybyte", pieces=ALPHABET + ["ab", "abab"])
        pruned = Codec("polybyte", pieces=ALPHABET + ["ab"])
        self.assertEqual(demand(full, parts)["profile"], Counter(abab=4))
        self.assertEqual(demand(pruned, parts)["profile"], Counter(ab=8))

    def test_paired_interval(self):
        groups = {
            "adaptive": {"x": [1, 3], "y": [4, 2]},
            "bpe": {"x": [2, 6], "y": [8, 4]},
        }
        self.assertEqual(
            intervals({"flores": groups, "tatoeba": groups}, ["bpe"], 100)["bpe"],
            [50, 50],
        )
        groups["bpe"]["x"].pop()
        with self.assertRaises(ValueError):
            intervals({"flores": groups}, ["bpe"], 100)

    def test_external_evidence(self):
        selection = json.loads((RESULT / "selection.json").read_text())
        for usage in selection["slots"].values():
            self.assertEqual(sum(usage.values()), 8192 - 256)
        data = json.loads((RESULT / "counts.json").read_text())
        metrics = json.loads((RESULT / "metrics.json").read_text())
        for name, values in metrics.items():
            changes = reductions(data, name)
            self.assertEqual(changes, values["languages"])
            self.assertAlmostEqual(
                mean(mean(row.values()) for row in changes.values()), values["macro"]
            )
            for corpus, models in data.items():
                self.assertEqual(len(models[name]), 6)
                if corpus == "flores":
                    self.assertEqual(len(set(map(len, models[name].values()))), 1)
                for key, rows in models[name].items():
                    self.assertEqual(len(rows), len(models["adaptive"][key]))
                    self.assertTrue(all(x > 0 for x in rows))
