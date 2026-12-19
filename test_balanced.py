import json
import unittest
from pathlib import Path

import numpy as np

from polybyte.balanced import (
    SCHEDULES,
    VARIANTS,
    cpu_langnorm_scores,
    gpu_scores,
    prune_vocab,
)
from polybyte.balanced_report import gain
from polybyte.hybrid import pack
from polybyte.model import ALPHABET, BYTE, Codec
from polybyte.savings import LOSS_KERNEL
from polybyte.scale_gpu import KERNEL, Device


def make_vocab(*words):
    return ALPHABET + [BYTE.pre_tokenize_str(w)[0][0] for w in words]


class BalancedTests(unittest.TestCase):
    def test_language_normalization_gives_equal_weight_to_unequal_volumes(self):
        # Language 1 has 4 copies of "ab" (baseline 4 tokens when "ab" exists).
        # Removing "ab" increases Lang 1 tokens from 4 -> 8 (delta +4, relative +1.0).
        # Language 2 has 1 copy of "cd" (baseline 1 token when "cd" exists).
        # Removing "cd" increases Lang 2 tokens from 1 -> 2 (delta +1, relative +1.0).
        # Raw deletion loss favors "ab" (4 vs 1); language-normalized ties them (1.0 == 1.0).
        vocab = make_vocab("ab", "cd")
        scores = cpu_langnorm_scores(vocab, [["ab ab ab ab"], ["cd"]])
        self.assertAlmostEqual(scores[256], 4.0 / 7.0, places=9)
        self.assertAlmostEqual(scores[257], 1.0, places=9)

        # Clean isolated sentence without spaces: Lang 1 = 4 tokens, Lang 2 = 1 token.
        scores_exact = cpu_langnorm_scores(vocab, [["ab", "ab", "ab", "ab"], ["cd"]])
        self.assertAlmostEqual(scores_exact[256], 1.0, places=9)
        self.assertAlmostEqual(scores_exact[257], 1.0, places=9)

    def test_prune_vocab_preserves_bytes_and_tie_breaks_by_id(self):
        vocab = make_vocab("ab", "cd", "ef")
        scores = np.zeros(len(vocab), dtype=np.float64)
        scores[256] = 1.0
        scores[257] = 2.0
        scores[258] = 1.0  # Ties with 256; lower ID (256) must win under stable sort.
        pruned, cutoff = prune_vocab(vocab, scores, 258)
        self.assertEqual(len(pruned), 258)
        self.assertEqual(pruned[:256], ALPHABET)
        self.assertEqual(pruned[256:], [vocab[257], vocab[256]])
        self.assertEqual(cutoff, 1.0)

    def test_schedules_hit_all_four_target_budgets(self):
        for variant in VARIANTS:
            sched = SCHEDULES[variant]
            self.assertEqual(list(sched), sorted(sched, reverse=True))
            for size in (65536, 32768, 16384, 8192):
                self.assertIn(size, sched)

    def test_gpu_langnorm_matches_cpu_on_unicode_groups(self):
        try:
            freq_gpu = Device(KERNEL)
            loss_gpu = Device(LOSS_KERNEL)
        except RuntimeError as exc:
            self.skipTest(f"CUDA unavailable: {exc}")
        vocab = make_vocab("ab", "bc", "cd", "नम", "स्ते", "👋🏾")
        groups = [
            ["abab", "abc", "abcd", "ab"],
            ["नमस्ते नमस्ते", "👋🏾👋🏾", "नमस्ते"],
        ]
        expected = cpu_langnorm_scores(vocab, groups)
        actual, baselines = gpu_scores(
            vocab,
            [("g1", [pack(groups[0])]), ("g2", [pack(groups[1])])],
            freq_gpu,
            loss_gpu,
            normalized=True,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(set(baselines), {"g1", "g2"})

        tiny = Codec("hybrid", pieces=vocab)
        for text in groups[0] + groups[1]:
            self.assertEqual(tiny.decode(tiny.encode(text)), text)

    def test_balanced_summary_and_dashboard_artifacts(self):
        summary = json.loads(Path("balanced/summary.json").read_text(encoding="utf8"))
        self.assertEqual(list(summary["variants"]), list(VARIANTS))
        for variant in VARIANTS:
            for split_name in ("opus", "fresh"):
                counts = json.loads(
                    Path(f"balanced/{variant}-{split_name}-counts.json").read_text(
                        encoding="utf8"
                    )
                )
                for size, corpora in summary["totals"][variant][split_name].items():
                    for ds, langs in corpora.items():
                        for lang, row in langs.items():
                            seq = counts[size][ds][lang]
                            self.assertEqual(len(seq), row["rows"])
                            self.assertEqual(sum(seq), row[variant])
                    for group, keys in summary["groups"].items():
                        for ref, (lo, hi) in summary["ci"][variant][split_name][size][
                            group
                        ].items():
                            pct = gain(corpora, keys, variant, ref)
                            self.assertLessEqual(lo, pct)
                            self.assertGreaterEqual(hi, pct)

        balanced_js = Path("dashboard/balanced.js").read_text(encoding="utf8").strip()
        payload = json.loads(
            balanced_js.removeprefix("const BALANCED=").removesuffix(";")
        )
        self.assertEqual(payload["variants"], list(VARIANTS))
        self.assertEqual(payload["totals"], summary["totals"])

        dist_html = Path("dist/Polybyte.html").read_text(encoding="utf8")
        self.assertIn("const BALANCED=", dist_html)
        self.assertNotIn('<script src="', dist_html)
