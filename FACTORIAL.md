# Factorial protocol

Before testing, train all seven combinations on the original 18,000 UD sentences and select the one maximizing the smaller of the two development macro reductions against BPE and byte WordPiece (7,094 UD development sentences). Use the existing mark-aware BPE as the all-off control. Repeat the 8,192-ID budget, 256-byte coverage and exact decoding checks. Reuse the original BPE, byte WordPiece, unweighted gradual and adaptive controls.

* M induces edge boundaries from training text. For an affix of one to four Unicode code points require eight distinct word types and an independently observed stem of at least three code points occurring at least twice. Choose one cut maximizing productivity times stem frequency. Avoid splitting before a combining mark. Apply the boundary during dictionary learning only, allowing generalization and whole-piece matches at inference. This is a morphology heuristic, not a supervised morphological analyzer.
* U uses Hugging Face Unigram with probabilistic pruning and Viterbi segmentation instead of BPE. Maximum candidate piece length 32 byte symbols.
* P learns and encodes across word boundaries within each sentence. All other cells retain the mark-aware pre-split. M boundaries still block training merges at induced affix cuts.

Use only questions from Belebele and test utterances from MASSIVE 1.1. Remove exact overlap with prior corpora and repeats, dropping aligned IDs jointly across languages. Each corpus and each of the six languages has equal weight. For each cell compute 100 × (1 − total candidate tokens / total baseline tokens) per corpus-language pair then average. Require ≥15% against both primary references. Score all cells once and distinguish the development selection from exploratory comparisons. Bootstrap aligned IDs jointly within each corpus (2,000 draws, seed 1729) for the preselected model. Intervals condition on fixed models.

## Results and limitations

[All combinations](factorial/REPORT.md) missed the 15% target. Cross-word BPE won on development data. Its external reduction was 5.14% vs byte BPE and 8.81% vs byte WordPiece, compared with 5.20% and 8.88% for the all-off control. On Belebele it saved 6.47% vs BPE, falling to 3.81% on the shorter MASSIVE utterances. The all-three model saved 0.94% vs BPE and 4.78% vs byte WordPiece.

Grouping marks with letters already accounts for much of the average gain, especially in Hindi. The morphology heuristic can mistake frequent spelling patterns for meaningful affixes. P permits arbitrary sentence-internal merges, including punctuation. U optimizes likelihood rather than token count. These findings apply to this training sample and budget. No model weights for an LLM were trained. No downstream quality or inference-speed conclusion follows.

## Reproduction

The reference run trained locally on a Windows AMD Ryzen 5 5600H CPU with 12 logical processors. The project uses Python and the native Hugging Face Tokenizers library. The saved [selection](factorial/selection.json) includes SHA-256 hashes, development scores, and single-run elapsed seconds per cell including validation. It excludes shared preparation. Retraining Unigram or WordPiece can yield different IDs or scores. The archived paired counts reproduce the report offline.

From the installed project directory, run `python -m polybyte.compare` to recompute the metrics without downloading data. For full training use a fresh copy. The following commands replace local checkpoints and reports.

```powershell
polybyte fetch
polybyte benchmark
python -m polybyte.adaptive
python -m polybyte.external
python -m polybyte.factorial
python -m polybyte.heldout
python -m polybyte.compare --score
polybyte encode models/cell-P.json "hello world नमस्ते"
```

The first four commands prepare the earlier reference models and exclusion sets. The training step accesses only UD training and development rows and the reference models. The heldout step checks all source hashes. The final scoring step verifies checkpoint hashes, then encodes and decodes every retained example. Independent training data, downloaded texts and models stay outside the archive.

## Evaluation data

* [Belebele](https://huggingface.co/datasets/facebook/belebele), Bandarkar et al., CC BY-SA 4.0. Only the 900 aligned questions per language are scored. No passages or answers are included. The questions concern FLORES content, so topic overlap remains with the earlier study. Alignment uses the source link and question number.
* [MASSIVE 1.1](https://github.com/alexa/massive), FitzGerald et al., Amazon Science, CC BY 4.0, including material from SLURP. Only test utterances are scored. Align by utterance ID. Of 2,974 IDs, 2,806 were retained across all six languages.

See the [source manifest](factorial-sources.json) for exact files. Filtering excludes exact repeats against every earlier UD, FLORES and Tatoeba file and preceding retained rows. It does not detect paraphrases. Bootstrap samples preserve alignment across languages but do not cluster multiple questions about the same passage.
