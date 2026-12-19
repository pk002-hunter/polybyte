"""Language-balanced and iterative GPU deletion-cost pruning (Experiment 07)."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from .external import digest
from .hybrid import pack
from .model import ALPHABET, Codec
from .savings import LOSS_KERNEL, cpu_losses
from .scale_cpu import SIZES
from .scale_gpu import KERNEL, Device
from .wiki import LANGS

RESULT = Path("balanced")
MODELS = Path("models/balanced")
PER_LANG = 100_000
VARIANTS = ("langnorm", "iterated", "balanced")
SCHEDULES = {
    "langnorm": (65536, 32768, 16384, 8192),
    "iterated": (115000, 86000, 65536, 46000, 32768, 23000, 16384, 11500, 8192),
    "balanced": (115000, 86000, 65536, 46000, 32768, 23000, 16384, 11500, 8192),
}


def source_root(root=None):
    if root is not None:
        return Path(root)
    return Path(os.environ.get("POLYBYTE_SOURCE_ROOT", "."))


def pool_from(root):
    root = Path(root)
    pieces = dict.fromkeys(ALPHABET)
    for name in ("phrase", "marked"):
        path = root / f"models/scale/{name}.json"
        if digest(path) != json.loads((root / f"scale/{name}.json").read_text())["sha256"]:
            raise ValueError(name)
        model = Tokenizer.from_file(str(path))
        pieces.update(
            dict.fromkeys(model.id_to_token(i) for i in range(model.get_vocab_size()))
        )
    return list(pieces)


def language_blocks(root):
    """Load and verify the 10 x 100,000 contiguous language blocks from train.txt."""
    root = Path(root)
    meta = json.loads((root / "scale/data.json").read_text())
    if meta.get("per_language") != PER_LANG:
        raise ValueError(meta.get("per_language"))
    train_path = root / "data/scale/train.txt"
    if digest(train_path) != meta["train"]:
        raise ValueError("Training data changed")
    blocks = []
    sample = []
    with train_path.open(encoding="utf8") as stream:
        for lang in LANGS:
            rows = []
            for _ in range(PER_LANG):
                line = stream.readline()
                if not line:
                    raise ValueError(f"Short block for {lang}: {len(rows)}")
                rows.append(line.removesuffix("\n"))
            sample.extend(rows[::10_000])
            batches = [pack(rows[i : i + 5000]) for i in range(0, PER_LANG, 5000)]
            blocks.append((lang, batches))
        if stream.readline():
            raise ValueError("Unexpected trailing training rows")
    sample.extend(["गणित गणित", "abcabc", "日本語", "👋🏾"])
    return blocks, sample


def cpu_langnorm_scores(vocab, grouped_texts):
    """Reference CPU implementation of sum_l (loss_l[i] / baseline_tokens_l)."""
    model = Codec("hybrid", pieces=vocab)
    scores = np.zeros(len(vocab), dtype=np.float64)
    for texts in grouped_texts:
        baseline = sum(len(model.encode(t)) for t in texts)
        if baseline <= 0:
            continue
        losses = cpu_losses(vocab, texts)
        scores[256:] += losses[256:] / baseline
    return scores


def gpu_scores(vocab, blocks, freq_gpu, loss_gpu, normalized):
    """Compute pruning scores over the 10 language blocks on GPU."""
    scores = np.zeros(len(vocab), dtype=np.float64)
    totals = {}
    for lang, batches in blocks:
        losses = loss_gpu.usage(vocab, batches)
        if normalized:
            baseline = int(freq_gpu.usage(vocab, batches).sum())
            totals[lang] = baseline
            scores[256:] += losses[256:].astype(np.float64) / baseline
        else:
            scores[256:] += losses[256:].astype(np.float64)
    return scores, totals


def prune_vocab(vocab, scores, target):
    """Retain all 256 byte tokens and top (target - 256) pieces by descending score."""
    if not 256 <= target <= len(vocab):
        raise ValueError(target)
    keep = np.argsort(-scores[256:], kind="stable")[: target - 256] + 256
    return ALPHABET + [vocab[int(i)] for i in keep], float(scores[keep[-1]])


def check_parity(vocab, sample_texts, freq_gpu, loss_gpu, normalized):
    """Verify GPU scores match CPU reference on a stratified sample."""
    if normalized:
        # Split sample into two language-like groups to test unequal baseline weighting.
        mid = len(sample_texts) // 2
        groups = [sample_texts[:mid], sample_texts[mid:]]
        expected = cpu_langnorm_scores(vocab, groups)
        actual, _ = gpu_scores(
            vocab,
            [("g1", [pack(groups[0])]), ("g2", [pack(groups[1])])],
            freq_gpu,
            loss_gpu,
            normalized=True,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    else:
        expected = cpu_losses(vocab, sample_texts).astype(np.float64)
        actual = loss_gpu.usage(vocab, [pack(sample_texts)]).astype(np.float64)
        np.testing.assert_array_equal(actual, expected)


def train_variant(variant, blocks, sample, base_vocab, freq_gpu, loss_gpu):
    normalized = variant in ("langnorm", "balanced")
    schedule = SCHEDULES[variant]
    vocab = list(base_vocab)
    stages = []
    for target in schedule:
        start = perf_counter()
        check_parity(vocab, sample, freq_gpu, loss_gpu, normalized)
        scores, lang_baselines = gpu_scores(vocab, blocks, freq_gpu, loss_gpu, normalized)
        vocab, cutoff = prune_vocab(vocab, scores, target)
        entry = {
            "size": target,
            "positive": int(np.count_nonzero(scores[256:] > 0)),
            "cutoff": cutoff,
            "seconds": perf_counter() - start,
        }
        if target in SIZES:
            path = MODELS / f"{variant}-{target}.json"
            Codec("hybrid", pieces=vocab).save(path)
            entry["sha256"] = digest(path)
        if lang_baselines:
            entry["baselines"] = lang_baselines
        stages.append(entry)
        print(variant, target, f"{entry['seconds']:.1f}s", flush=True)
    return stages


def train(variants=VARIANTS, root=None):
    src = source_root(root)
    freq_gpu = Device(KERNEL)
    loss_gpu = Device(LOSS_KERNEL)
    base_vocab = pool_from(src)
    blocks, sample = language_blocks(src)
    MODELS.mkdir(exist_ok=True, parents=True)
    RESULT.mkdir(exist_ok=True)
    manifest_path = RESULT / "training.json"
    if manifest_path.exists():
        meta = json.loads(manifest_path.read_text(encoding="utf8"))
    else:
        meta = {
            "device": loss_gpu.name,
            "sample": len(sample),
            "pool": len(base_vocab),
            "variants": {},
        }
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(variant)
        meta["variants"][variant] = train_variant(
            variant, blocks, sample, base_vocab, freq_gpu, loss_gpu
        )
    manifest_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--source-root", default=None)
    args = parser.parse_args()
    train(tuple(args.variants), args.source_root)
