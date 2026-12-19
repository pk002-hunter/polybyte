# Adaptive allocation protocol

Fixed before external scoring. Preserve the first experiment's 18,000 training sentences, 7,094 development sentences, six languages, 8,192 total IDs and frozen BPE, byte WordPiece, mark-aware BPE and original Polybyte controls. Train only on UD. Check that zero weighting reproduces the original dictionary exactly.

* Group the UD training rows into Latin (English and Spanish), Arabic, Devanagari, Han (Chinese) and Japanese script profiles by corpus. These approximate writing systems, not per-character classifications. For each candidate piece sum its training uses across profiles weighted by inverse BPE token volume raised to 0, 0.5, 1 or 1.5. Keep 256 bytes and the top 7,936 learned pieces. Compare direct pruning with gradual pruning that recomputes demand under minimum-token segmentation twice. One shared vocabulary, no language tags or test metadata at inference.
* Select the highest UD development macro gain versus BPE among nonzero powers. Compare with the matching zero-power variant to isolate weighting. Audit slots by highest training usage per baseline token, including unused pieces.
* Fresh test sets are FLORES-200 devtest and LASER Tatoeba v1. English Tatoeba uses the English side of the Hindi pairs. Filter exact duplicates against all UD splits and previous evaluation rows. Drop entire aligned FLORES rows when filtering. Tatoeba languages are distinct samples. No selection or tuning on these corpora.
* Compute 100 × (1 − adaptive tokens / baseline tokens) separately for each language and dataset. Average both datasets equally within language, then average six languages equally. Target ≥15% against both BPE and WordPiece with exact decoding. Report each dataset separately. Paired sentence bootstrap with 2,000 draws and seed 1729 resamples FLORES rows jointly across languages and Tatoeba within each language. Intervals condition on the fitted models and assume independent Tatoeba strata, ignoring partial English/Hindi pairing.

## What changed

The selected variant recalculates token demand while pruning from 16,384 entries to 13,312, 10,752 and finally 8,192. For each profile it divides the frequency of each piece by the square root of that profile's training BPE volume, then adds these contributions across profiles. This lets shared pieces draw demand from multiple scripts. A common scaling factor leaves rankings unchanged. Inference still uses Polybyte's minimum-piece segmentation.

The [selection log](adaptive/selection.json) records all eight development scores. The allocation audit assigns each learned piece to the profile with its highest relative usage. This gives an approximate breakdown, not exclusive quotas. The fixed 256 byte IDs are excluded.

| Training profile | Unweighted | Adaptive | Change |
|---|---:|---:|---:|
| Japanese | 917 | 1,195 | +278 |
| Han | 1,472 | 1,682 | +210 |
| Latin | 2,349 | 2,005 | −344 |
| Devanagari | 1,144 | 1,029 | −115 |
| Arabic | 2,054 | 2,025 | −29 |

## Interpretation

The [external results](adaptive/REPORT.md) show a 0.54% average reduction against the original Polybyte model. Compared with gradual pruning alone, the change from weighting was −0.01% (paired 95% interval −0.09% to +0.07%). Weighting improved Japanese and Chinese on both sets at the expense of the other four languages. The development preference for weighting did not generalize. Keep unweighted gradual pruning as the simpler control for new experiments. Reserve a new test source for any further tuning.

## Reproduction

From the project root with the package installed, run `python -m polybyte.measure` to recompute the report offline from the paired lengths. For a new training run use a separate copy because these commands replace the result files.

```powershell
polybyte fetch
polybyte benchmark
python -m polybyte.adaptive
python -m polybyte.external
python -m polybyte.measure --score
polybyte encode models/adaptive.json "नमस्ते 世界"
```

The first two commands are unnecessary when the original UD data and matching model files are present. WordPiece training can vary slightly across runs. Test scoring verifies model and dataset hashes. The [external manifest](external.json) identifies all 12 files.

* [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) by the NLLB team, devtest via the [DGME mirror](https://huggingface.co/datasets/DGME/FLORES-200). All 1,012 translation rows were retained. Use upstream terms for reuse.
* [Tatoeba](https://tatoeba.org/en/terms_of_use) contributor sentences via the [LASER v1 evaluation collection](https://github.com/facebookresearch/LASER/tree/main/data/tatoeba/v1). 5,999 of 6,000 sentences remained after exact filtering. Only the English and Hindi files were drawn from the same bilingual pairs.

The archive includes paired counts, not corpus text or trained models. The six languages cover five approximate script profiles and two text domains. The results do not estimate performance for arbitrary languages or pretrained models.
