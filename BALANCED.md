# Language-balanced and iterative deletion-cost pruning

Freeze the same 163,274-entry cross-word pool, 1,000,000 training sentences, byte alphabet and four vocabulary sizes (8,192, 16,384, 32,768 and 65,536 IDs) as [Experiment 05](HYBRID.md) and [Experiment 06](SAVINGS.md). The training corpus contains ten contiguous 100,000-sentence blocks in language order (`en`, `hi`, `ar`, `zh`, `es`, `ja`, `bn`, `mr`, `ta`, `te`).

## Variants

1. **`langnorm`** — At each of the four target budgets, measure per-language baseline token count $B_\ell$ (`KERNEL`) and per-piece leave-one-out deletion loss $L_\ell[i]$ (`LOSS_KERNEL`) on each 100,000-sentence language block, then score each learned piece $i \ge 256$ by $\sum_{\ell=1}^{10} L_\ell[i] / B_\ell$.
2. **`iterated`** — Use raw summed deletion loss $\sum_{\ell=1}^{10} L_\ell[i]$ (the Experiment 06 objective), but prune in smaller intermediate steps (`115,000 → 86,000 → 65,536 → 46,000 → 32,768 → 23,000 → 16,384 → 11,500 → 8,192`) so interacting alternative segmentation paths are recalculated before large cuts.
3. **`balanced`** — Combine language-normalized deletion cost $\sum_{\ell=1}^{10} L_\ell[i] / B_\ell$ with the smaller iterative pruning schedule.

All variants keep the 256 byte tokens, break ties by prior vocabulary ID, verify CPU-vs-GPU score parity on a 104-sentence stratified sample before each cut, and require exact round-trip decoding on every evaluation row.

## Evaluation

Evaluate all checkpoints without test-set tuning on both held-out splits:

- **OPUS (`TED2020 + GNOME`)** — 16,500 examples from `data/savings/test.json`.
- **FLORES + XL-Sum** — 17,970 examples from `data/scale/hybrid/test.json`.

Compare directly against Experiment 05 (`frequency`), Experiment 06 (`savings`), standard byte `BPE`, byte `WordPiece`, `Unicode-aware BPE`, `cross-word BPE`, and `word-constrained GPU` using paired 95% bootstrap intervals (2,000 draws, seed 1729).
