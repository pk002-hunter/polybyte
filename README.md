# Polybyte

## `polybyte` — multilingual-bpe-tokenizer

> **Why the name *Polybyte*?**
> **Poly-** stands for **polyglot** (multilingual modeling across 6–10 languages and diverse scripts including Devanagari, Bengali, Tamil, Telugu, Arabic, Chinese, and Japanese) and **poly-path** shortest-path dynamic programming segmentation. **-byte** stands for a lossless, reversible **UTF-8 byte** alphabet (`256` mandatory base tokens) with zero unknown-token collapse.

A standalone Python tokenizer and a reproducible benchmark suite on multilingual text. Polybyte keeps combining marks with letters, learns a byte vocabulary with Hugging Face Tokenizers, then uses a trie and dynamic programming to find a shortest segmentation within each text chunk. It preserves whitespace, casing and Unicode. IDs belong to the specific trained model.

## Expanded 509K pool at 131,072 IDs (Experiment 08)

[Method](RICH131.md) · [Per-size results](rich131/REPORT.md)

Expanding the candidate pool to `509,177` pieces (adding 10 per-language `49,152`-piece cross-word `BYTE` BPE vocabularies) and matching a `131,072`-ID budget against `131,072`-ID baselines (`bpe`, `wordpiece`, `marked`) pushed `iterated` over the **15% Original six target** on `FLORES + XL-Sum`: **`+15.31%` `[+15.13, +15.48]`** vs byte BPE and **`+16.99%` `[+16.83, +17.16]`** vs byte WordPiece (every Original six language positive; `+11.45%` / `+13.12%` on OPUS). On Indic languages, `balanced` reached **`+7.02%` `[+6.86, +7.18]`** vs Unicode-aware BPE on `FLORES + XL-Sum` (`+68.62%` vs byte BPE; `+3.78%` on OPUS), keeping the 15% Indic goal vs Unicode-aware BPE open.

## Language-balanced & iterative GPU pruning (Experiment 07)

[Interactive dashboard](dashboard/index.html) · [Method](BALANCED.md) · [Per-size results](balanced/REPORT.md)

Replacing Experiment 06's one-shot cut (`163K → 65K`) with smaller iterative pruning steps (`iterated`) recovered English and Spanish and beat Experiment 05 frequency pruning across all four vocabulary sizes: at 65,536 IDs on the original six languages it saved **8.07%** vs byte BPE, **10.37%** vs byte WordPiece, and **1.38%** vs frequency pruning on OPUS (`10.83%`, `12.79%`, and `2.23%` on FLORES + XL-Sum). Combining iterative pruning with equal-weight per-language normalization (`balanced`) led on Indic languages with **5.37%** vs Unicode-aware BPE on OPUS (`8.36%` on FLORES + XL-Sum). Both 15% targets remain open.

## GPU pruning by token savings (Experiment 06)

[Interactive dashboard](dashboard/index.html) · [Method](SAVINGS.md) · [Per-size results](savings/REPORT.md)

Exact leave-one-out deletion-cost pruning on the frozen one-million-row cross-word pool reached 5.29% fewer tokens than byte BPE and 7.61% fewer than byte WordPiece on the original six languages at 65,536 IDs, and 2.05% fewer than Unicode-aware BPE on the five Indic languages at 32,768 IDs on OPUS TED2020 + GNOME. At 65,536 IDs on the original six, savings pruning used 1.65% more tokens than frequency pruning. Both 15% targets remain open.

## Cross-word learning with GPU pruning

[Interactive dashboard](dashboard/index.html) · [Study and reproduction](HYBRID.md) · [Per-size results](hybrid/REPORT.md)

The 65,536-ID hybrid saved 8.72% vs BPE and 10.73% vs byte WordPiece across the original six languages. On five Indic languages it saved 3.74% vs Unicode-aware BPE. Both 15% targets remain open.

## One million sentences on ten languages

[CUDA vocabulary training](SCALE.md) and [all four vocabulary sizes](scale/REPORT.md). Polybyte exceeded the 15% target for the five Indic languages against the two standard byte baselines, and missed it for the original six languages. The mark-aware control accounts for most of the Indic savings.

## Three-method experiment

[The factorial study](FACTORIAL.md) tests morphology, Unigram and cross-word learning alone and in every combination on Belebele questions and MASSIVE utterances. Cross-word BPE led the new variants with 5.14% fewer tokens than BPE and 8.81% fewer than byte WordPiece. [Full results](factorial/REPORT.md).

## Follow-up on fresh datasets

[Adaptive allocation](ADAPTIVE.md) averaged 5.04% fewer tokens than BPE and 7.67% fewer than byte WordPiece on FLORES-200 and Tatoeba. Script weighting alone was essentially tied with unweighted gradual pruning. [See the external benchmark](adaptive/REPORT.md).

## Did the original UD experiment reach 15%?

**No on the primary metric.** Across six equally weighted treebanks, Polybyte used **7.08% fewer tokens than byte BPE** and **10.36% fewer than byte WordPiece**. Pooling tokens gives 15.71% and 17.28% respectively. Pooling weights languages by their baseline token volume.

Hindi accounts for the whole net saving against standard BPE. The Hindi test set went from 114,314 to 61,517 tokens. Each other treebank used 0.49–1.04% more tokens. Simply grouping combining marks with letters got Hindi down to 60,777 tokens with BPE alone. Against that stronger control, the average advantage of the pruned dictionary and minimum-piece segmentation was **0.84%**. Polybyte took longer to encode, decode and verify the test set.

Read the [full results](results/REPORT.md), [experiment plan](PROTOCOL.md) and [development scores](results/selection.json). This is one vocabulary size, one training sample and one treebank per language. A shorter encoding says nothing directly about downstream task quality, costs on deployed APIs or model latency.

## Run locally

Use Python 3.11+ from this directory. Tested on Windows with Python 3.14. The project is independent of the browser demo. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip install -e .
python -m unittest -v
polybyte report
```

On Linux or macOS use `source .venv/bin/activate`. The lock lists the runtime packages from the Windows experiment. For another platform, install with `python -m pip install -e .` to resolve compatible transitive dependencies.

`polybyte report` recomputes statistics from paired counts without network access. To retrain, run the following from a fresh copy. This replaces the local models and results. The first command downloads 18 files from the upstream repositories and checks [their hashes](sources.json).

```powershell
polybyte fetch
polybyte benchmark
polybyte encode models/dp2.json "नमस्ते दुनिया"
```

For a custom corpus, run `polybyte train corpus.txt custom.json --size 4096` with UTF-8 text, one document per line. Choose a smaller budget if there are too few distinct pairs for the 2× training pool. Add `--kind bpe`, `--kind marked` or `--kind wordpiece` for a baseline. Pass space-separated integer IDs to `polybyte decode custom.json`. Use the same saved model that encoded the text.

```python
from polybyte.model import Codec

model = Codec.load("models/dp2.json")
text = "नमस्ते, 世界 👋"
ids = model.encode(text)
assert model.decode(ids) == text
print(ids)
```

## How the experiment works

1. Read the official training, development and test splits. Deduplicate exact sentences globally before sampling. Train on 18,000 sentences, select on 7,094 and test on 7,012. Language balance is by sentence count in training. Sentences vary in length.
2. All models use reversible UTF-8 byte symbols. Standard BPE and WordPiece use the default ByteLevel splitting pattern without prefix spaces. WordPiece uses greedy longest matches and 256 extra continuation IDs. To ensure coverage, its trainer sees 256 two-byte alphabet examples in addition to the shared training sentences. A private marker outside the byte alphabet distinguishes continuations from literal hashes. This byte variant avoids unknown-word collapse and differs from BERT's normalized character WordPiece.
3. The mark-aware splitter includes Unicode marks alongside letters. The selected model trains a 16,384-entry mark-aware BPE pool. Keep every byte and rank multi-byte entries by observed final token frequency on training text, breaking ties by pool ID. Retain 8,192 IDs total. A merge no longer needs its intermediate pieces to remain in the vocabulary.
4. Each trie match is an edge between byte offsets with cost one. Solve the shortest path left to right and backtrack. This minimizes piece count within the fixed boundaries and vocabulary. Development candidates used 1×, 2× and 4× pools. All deployed dictionaries have the same number of IDs, with different training and memory costs.
5. Scoring checks each decode against its original sentence. The report records active ID counts and single-run wall times. Timing includes Python wrappers, decoding and validation. The WordPiece trainer can vary ID assignments and tied merges across runs. Retain model files and hashes for exact reuse. The paired token counts reproduce the reported statistics independently of retraining.

The initial run exposed a literal `##` decoding collision in a separate synthetic test. The published run uses the corrected WordPiece marker and the same selection protocol. Test data did not guide model or hyperparameter selection. Future tuning should use a fresh test corpus.

## Data and attribution

Universal Dependencies release r2.15. Each link gives the treebank contributors, provenance, citation and terms. Raw text and learned vocabularies are excluded from the source archive.

| Treebank | License |
|---|---|
| [English EWT](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.15) | CC BY-SA 4.0 |
| [Hindi HDTB](https://github.com/UniversalDependencies/UD_Hindi-HDTB/tree/r2.15) | CC BY-NC-SA 4.0 |
| [Arabic PADT](https://github.com/UniversalDependencies/UD_Arabic-PADT/tree/r2.15) | CC BY-NC-SA 3.0 |
| [Chinese GSD](https://github.com/UniversalDependencies/UD_Chinese-GSD/tree/r2.15) | CC BY-SA 4.0 |
| [Spanish AnCora](https://github.com/UniversalDependencies/UD_Spanish-AnCora/tree/r2.15) | CC BY 4.0 |
| [Japanese GSD](https://github.com/UniversalDependencies/UD_Japanese-GSD/tree/r2.15) | CC BY-SA 4.0 |

Review the upstream conditions before reuse, especially the noncommercial terms on Hindi and Arabic.
