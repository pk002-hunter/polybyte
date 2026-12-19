import json
import unittest
from pathlib import Path

import numpy as np

from polybyte.hybrid import pack
from polybyte.model import ALPHABET, BYTE, Codec
from polybyte.savings import LOSS_KERNEL, cpu_losses
from polybyte.savings_report import gain
from polybyte.scale_gpu import Device


def make_vocab(*words):
    return ALPHABET + [BYTE.pre_tokenize_str(w)[0][0] for w in words]


class SavingsTests(unittest.TestCase):
    def test_repeated_ids_counted_once_and_blocked_everywhere(self):
        vocab = make_vocab("ab")
        # Baseline [256, 256] (len 2) -> blocking 256 everywhere gives ['a','b','a','b'] (len 4): loss = 2.
        # Baseline [256, 256, 256] (len 3) -> blocking 256 everywhere gives len 6: loss = 3.
        losses = cpu_losses(vocab, ["abab", "ababab"])
        self.assertEqual(int(losses[256]), 5)
        self.assertTrue(np.all(losses[:256] == 0))

    def test_equal_cost_alternative_paths(self):
        # "abc" has two 2-token shortest paths: ["ab", "c"] and ["a", "bc"].
        # Removing whichever piece sits on the chosen path still leaves cost 2 -> loss 0.
        vocab = make_vocab("ab", "bc")
        self.assertEqual(cpu_losses(vocab, ["abc"])[256:].tolist(), [0, 0])

        # "abcd" shortest path is ["ab", "cd"] (cost 2). Removing "ab" falls back to
        # ["a", "bc", "d"] (cost 3, loss 1) rather than 4 single-byte tokens.
        vocab3 = make_vocab("ab", "bc", "cd")
        self.assertEqual(cpu_losses(vocab3, ["abcd"])[256:].tolist(), [1, 0, 1])

    def test_gpu_kernel_matches_cpu_on_repeated_and_unicode_cases(self):
        try:
            gpu = Device(LOSS_KERNEL)
        except RuntimeError as exc:
            self.skipTest(f"CUDA unavailable: {exc}")
        vocab = make_vocab("ab", "bc", "cd", "नम", "स्ते", "👋🏾")
        texts = ["abab", "abc", "abcd", "नमस्ते नमस्ते", "👋🏾👋🏾", ""]
        expected = cpu_losses(vocab, texts)
        actual = gpu.usage(vocab, [pack(texts)])
        np.testing.assert_array_equal(actual, expected)

    def test_savings_summary_and_replay_totals(self):
        folder = Path("savings")
        summary = json.loads((folder / "summary.json").read_text())
        self.assertEqual(list(summary["totals"]), ["8192", "16384", "32768", "65536"])

        models = ("savings", "frequency", "polybyte", "bpe", "wordpiece", "marked", "phrase")
        counts = {m: json.loads((folder / f"{m}-counts.json").read_text()) for m in models}
        for size, corpora in summary["totals"].items():
            self.assertEqual(set(corpora), {"ted", "gnome"})
            for ds, languages in corpora.items():
                self.assertEqual(len(languages), 10)
                for lang, row in languages.items():
                    for m in models:
                        seq = counts[m][size][ds][lang]
                        self.assertEqual(len(seq), row["rows"])
                        self.assertEqual(sum(seq), row[m])
                        self.assertGreater(min(seq), 0)

        for size, corpora in summary["totals"].items():
            for group, keys in summary["groups"].items():
                for ref, (low, high) in summary["ci"][size][group].items():
                    pct = gain(corpora, keys, ref)
                    self.assertLessEqual(low, pct)
                    self.assertGreaterEqual(high, pct)

    def test_dashboard_artifacts_include_savings_and_preserve_hybrid(self):
        hybrid = json.loads(Path("hybrid/summary.json").read_text())
        savings = json.loads(Path("savings/summary.json").read_text())
        flores = json.loads(Path("savings/flores-counts.json").read_text())
        ntrex = json.loads(Path("savings/ntrex-counts.json").read_text())

        results_js = Path("dashboard/results.js").read_text(encoding="utf8").strip()
        self.assertEqual(
            json.loads(results_js.removeprefix("const BENCHMARK=").removesuffix(";")),
            hybrid,
        )

        savings_js = Path("dashboard/savings.js").read_text(encoding="utf8").strip()
        payload = json.loads(savings_js.removeprefix("const SAVINGS=").removesuffix(";"))
        self.assertEqual(set(payload["splits"]), {"opus", "fresh", "repeat"})
        self.assertEqual(payload["splits"]["opus"]["totals"], savings["totals"])
        self.assertEqual(payload["splits"]["opus"]["ci"]["savings"], savings["ci"])

        for split, replay_counts in (("fresh", flores), ("repeat", ntrex)):
            for size, corpora in payload["splits"][split]["totals"].items():
                for ds, languages in corpora.items():
                    for lang, row in languages.items():
                        self.assertEqual(row["savings"], sum(replay_counts[size][ds][lang]))
                        self.assertEqual(
                            row["frequency"],
                            hybrid["totals"][split][size][ds][lang]["hybrid"],
                        )

        dist_html = Path("dist/Polybyte.html").read_text(encoding="utf8")
        self.assertIn("const BENCHMARK=", dist_html)
        self.assertIn("const SAVINGS=", dist_html)
        self.assertNotIn('<script src="', dist_html)
        self.assertNotIn('<link rel="stylesheet"', dist_html)
        # Ensure Codec stays valid on Unicode edge cases alongside savings.
        tiny = Codec("hybrid", pieces=make_vocab("नम", "स्ते"))
        self.assertEqual(tiny.decode(tiny.encode("नमस्ते")), "नमस्ते")
