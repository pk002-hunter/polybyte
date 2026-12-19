# Cross-word learning with CUDA pruning

Use the same million training rows, ten languages and four fixed vocabulary sizes as the [scale study](SCALE.md). Take the union of the learned cross-word BPE and mark-aware candidate dictionaries. Segment each complete training sentence with the GPU shortest-path kernel, count demand, keep all bytes and the most-used learned pieces up to each budget, and recompute after each pruning stage. Preserve the earlier stable tie break by input ID, with cross-word candidates first.

Primary evaluation uses previously unused FLORES-200 dev translations and XL-Sum validation summaries. Exclude whitespace-normalized exact matches to training and the previous scale evaluation. Report the original scale split separately as a repeat comparison. No model changes or tuning on the evaluation examples.

For each comparison compute 100 × (1 − hybrid tokens / reference tokens) from totals per language and dataset. Average both datasets equally, then languages equally. A win for the original six requires ≥15% vs both standard byte BPE and byte WordPiece at the same size. Indic requires ≥15% vs BPE with Unicode marks kept alongside letters. Also report comparisons to the earlier Polybyte and cross-word models. Hindi belongs to both groups. Require exact reconstruction throughout.

## Results

[Open the interactive dashboard](dashboard/index.html) or [read the results](hybrid/REPORT.md). The dashboard runs locally with no server, analytics or network dependency. The CSV button exports the underlying per-language counts for the selected controls. Switch to Indic to default to the Unicode-aware reference. The target check always uses the group's required baselines.

Neither goal was reached. On fresh splits the 65,536-ID hybrid saved 8.72% vs byte BPE and 10.73% vs byte WordPiece on the original six languages. Hindi saved 60.08% vs BPE, Spanish saved 1.06% and the other four languages used more tokens. The Indic group saved 3.74% vs Unicode-aware BPE. Comparing different references is important here since the default splitter separates combining marks from letters.

The candidate pool contains 163,274 distinct pieces. Up to 8,202 surviving pieces include an internal space. This count is a proxy for phrase capacity, not a count of linguistic phrases. Inference minimizes token count within each input using the existing trie. The GTX 1650 computed whole-sentence demand for every stage. CPU and GPU counts agreed on a systematic sample of 1,000 training rows at each size. The 256 raw bytes always remain. Reference vocabularies, including the earlier GPU model, are frozen from the scale study.

## Evidence and limits

* The [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) dev split supplied 997 aligned rows via the [DGME mirror](https://huggingface.co/datasets/DGME/FLORES-200). The previous FLORES study used devtest.
* [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) supplied 800 validation summaries per language, sampled without replacement with seed 1729. The earlier evaluation used the test split. The new evaluation totals 17,970 examples across ten languages. The previous split contributes another 27,930 examples, with reference counts reused after verification of the split. See [source hashes](hybrid/sources.json) and [training hashes](hybrid/training.json).
* Match whitespace-normalized exact strings, dropping a complete translation set if a row overlaps. Topics and paraphrases can still overlap. The results measure token lengths on these samples only. The pointwise intervals use 2,000 paired resamples with seed 1729, keeping translations aligned and resampling summaries independently by language. They condition on the trained checkpoints and do not adjust for multiple sizes.

## Reproduction

From an installed checkout run `python -m polybyte.dashboard` to generate a self-contained `dist/Polybyte.html` from the bundled totals. To recompute the intervals and summary from the paired counts first run `python -m polybyte.hybrid_report` with the scale extra.

For training use the [scale instructions](SCALE.md) to recreate its sources and models, then run the following from the project directory. These commands replace the corresponding outputs. Source archives exclude learned dictionaries and raw texts. A new WordPiece training can yield slightly different tied merges.

```powershell
python -m polybyte.hybrid
python -m polybyte.hybrid_data
python -m polybyte.hybrid_score
python -m polybyte.hybrid_report
python -m polybyte.dashboard
polybyte encode models/hybrid/hybrid-65536.json "hello world नमस्ते"
```
