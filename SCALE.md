# Million-sentence protocol

Before scoring, fix one joint ten-language model family. Use exactly 100,000 distinct Wikipedia sentences per language. Primary group English, Hindi, Arabic, Chinese, Spanish, Japanese. Separate Indic group Hindi, Bengali, Marathi, Tamil, Telugu. Hindi belongs to both. Use no overall average across groups.

For each size (8,192 through 65,536, doubling each time), compare CUDA-pruned Polybyte, mark-aware BPE and cross-word BPE to byte BPE and byte WordPiece. All use the same training rows and include their byte alphabet in the budget. Train nested vocabularies and score all sizes. Primary comparison is Polybyte vs both references. Other approaches are controls. A 15% result requires at least 15% average savings against each baseline in the same group and at the same size, with exact decoding.

For each dataset and language, calculate 100 × (1 − total candidate tokens / total reference tokens). Average equally across languages, then equally across datasets. Use fresh NTREX-128 English source and aligned translations plus independent XL-Sum summaries. Exclude duplicates and check overlap with prior data before training. No hyperparameter tuning on either evaluation corpus.

## Findings

[Full results by language, dataset and vocabulary](scale/REPORT.md). All four Polybyte budgets exceeded the target in the five-language Indic group and missed it on the original six. At 65,536 IDs, the original six averaged 4.54% savings vs BPE and 6.67% vs byte WordPiece. Only Hindi improved vs BPE in that group. Cross-word BPE led the original six at 7.73% and 9.80%.

At the same size, the Indic group averaged 62.10% and 62.13%. The two default splitters separate combining marks from letters. BPE with mark-aware splitting alone saved 61.57% vs standard BPE. Polybyte improved on that control by 1.48% on average. Its largest Indic gain vs the mark-aware control was 2.14% at 32,768 IDs. Each comparison averages relative changes separately, so the percentages do not add.

## Data and constraints

* [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), November 2023 dump, CC BY-SA 3.0 per dataset card. Use pinned first-shard prefixes per language. Split with punctuation and newline rules, collapse whitespace, retain terminal punctuation, length 14–160 characters and at least 40% matching the language's script pattern. Take the first 103,000 unique candidates then keep the first 100,000 passing exclusions. These are automatically segmented lines, not manually verified sentences or random samples of all Wikipedia. Language labels come from the edition.
* [NTREX-128](https://github.com/MicrosoftTranslator/NTREX), Federmann et al., CC BY-SA 4.0. Use WMT 2019 English source plus nine human translations. Retain 1,993 aligned rows, dropping a whole translation set on overlap.
* [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum), Hasan et al., BBC summaries, CC BY-NC-SA 4.0. Select 800 test summaries per language without replacement, seed 1729. These articles are independent across languages.
* Remove normalized exact overlaps with earlier UD, FLORES-200, Tatoeba and retained Belebele and MASSIVE evaluation examples. Exclude both new tests from training. Whitespace normalization is for matching. No paraphrase detection. Both fresh tests concern news. The language mix, training domain and evaluation samples changed from the smaller experiments, so these comparisons do not isolate the effect of sentence count alone.
* [Source and split hashes](scale/data.json) and [Wikipedia revision and filters](polybyte/wiki.py) pin the reference inputs. The source ZIP excludes raw texts and learned vocabularies. Check source licenses before reuse.

## Training and inference

On a Ryzen 5 5600H, Hugging Face Tokenizers fits CPU BPE, byte WordPiece and cross-word BPE at 65,536, plus a mark-aware BPE candidate pool at 131,072. Use ranked prefixes for smaller reference budgets. The script verifies the byte alphabet, merge IDs, and WordPiece continuation coverage. As in the earlier experiments, the WordPiece trainer gets 256 two-byte seeding examples. Its greedy decoder uses a byte alphabet and differs from normalized BERT tokenization. No pretrained LLM was fine-tuned.

Polybyte uses hybrid training. The CPU prepares 13,839,557 chunks and builds the trie. A custom CUDA kernel on an NVIDIA GeForce GTX 1650 computes shortest segmentations and counts token demand on all one million rows at each stage. One GPU thread handles one chunk. The CPU sorts by descending demand, breaking ties by previous ID. Preserve all 256 bytes, halve the vocabulary, then repeat with recomputed demand. This produces four nested checkpoints. CPU comparisons cover synthetic multilingual inputs and the first 2,000 training chunks at every stage. [GPU timings](scale/gpu.json) include CPU setup within each stage and exclude the initial pool and packing.

All 20 size/method combinations decode every example exactly. Confidence intervals resample 2,000 times with seed 1729, pairing methods, resampling aligned NTREX rows jointly and XL-Sum within each language. They do not correct for comparing multiple sizes or account for retraining variability. Results measure token counts, not generation quality or latency.

## Reproduction

Use a separate project copy for retraining as generated reports and checkpoints are replaced. Install Python 3.14 and run the commands below from the project directory inside a virtual environment. To recompute the tables offline only, install the scale extra and run the last command. GPU training needs a compatible NVIDIA driver. The CPU cross-word trainer can exceed 13 GB of private memory. Run the training jobs sequentially.

```powershell
python -m pip install -e ".[scale,gpu]"
polybyte fetch
python -m polybyte.external
python -m polybyte.heldout
python -m polybyte.wiki
python -m polybyte.scale_data
python -m polybyte.scale_cpu marked
python -m polybyte.scale_cpu bpe
python -m polybyte.scale_cpu wordpiece
python -m polybyte.scale_cpu phrase
python -m polybyte.pack
python -m polybyte.scale_gpu
python -m polybyte.scale_score
python -m polybyte.scale_report
```

Use `polybyte encode models/scale/polybyte-65536.json "नमस्ते दुनिया"` for a trained checkpoint. All four Polybyte JSON files work with the existing CLI. The reference tokenizer files are native Hugging Face models. Load them with `polybyte.scale_score.checkpoints` to apply the matching splitter. WordPiece training may vary slightly on tied merges. Retain the saved checkpoints for exact scoring.
