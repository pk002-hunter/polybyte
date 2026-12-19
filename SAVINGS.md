# Pruning by token savings

Freeze the same cross-word pool, training rows, byte alphabet and vocabulary sizes as the [frequency experiment](HYBRID.md). At each pruning stage, for every learned ID measure the increase in minimum token count when that ID alone is unavailable everywhere in a training sentence. Sum over the million sentences. Break ties by prior ID. Recompute scores after each vocabulary cut. These are exact individual deletion costs, not a joint optimum for a batch of removals.

Evaluate both pruning methods, standard BPE, byte WordPiece, mark-aware BPE, the earlier word-constrained GPU model and cross-word BPE on the same new examples at 8,192, 16,384, 32,768 and 65,536 IDs. No tuning on evaluation data. Require exact decoding.

For each language and corpus use 100 × (1 − candidate tokens / reference tokens), summed over sentences before dividing. Average the two corpora equally per language, then give languages equal weight. The original six must reach 15% against both byte baselines at one size. The five Indic languages must reach 15% against mark-aware BPE. Hindi belongs to both groups. The direct frequency comparison isolates the pruning change.

Use 1,200 TED2020 and 450 GNOME examples per language. Sample complete lines from the first 512 KiB of each compressed monolingual file, seed 1729. Keep 10–350 characters, ≥40% matching the language's script pattern, excluding @@ metadata. Exclude whitespace-normalized exact overlap with training, both previous scale and hybrid tests and previously retained lines.
