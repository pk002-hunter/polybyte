# Expanded 509K pool at 131,072 IDs (Experiment 08)

Experiments 05–07 showed that a shared `65,536`-ID vocabulary across 10 languages allocates only ~`6,500` IDs per language, while the `163,274` base pool itself had an unpruned ceiling of `+18.29%` on the original six languages and `+15.93%` on Indic.

Experiment 08 tests two structural fixes on the same frozen `1,000,000`-row training corpus (`train.txt`) with zero test-set tuning:

1. **Expanded candidate pool (`509,177` pieces):** Union the `163,274` base pool with 10 per-language `49,152`-piece cross-word `BYTE` BPE vocabularies trained on each language's `100,000`-row block of `train.txt` (unpruned ceiling: `+30.04%` vs byte BPE on original six, `+25.61%` vs Unicode-aware BPE on Indic on OPUS).
2. **Matched `131,072`-ID budget:** Pre-prune `509,177 → 262,144` by shortest-path usage (`KERNEL`), then iteratively prune `262,144 → 185,000 → 131,072` using exact leave-one-out deletion losses (`LOSS_KERNEL`) for both raw (`iterated`) and language-normalized (`balanced`) objectives. Compare at `131,072` IDs against fresh `131,072`-ID byte `BPE`, `131,072`-ID byte `WordPiece`, and the `131,072`-ID `Unicode-aware BPE` checkpoint (`models/scale/marked.json`).

All five checkpoints passed exact round-trip decoding on every evaluation row across OPUS (`16,500` examples) and `FLORES + XL-Sum` (`17,970` examples). See [the full results and 95% bootstrap intervals](rich131/REPORT.md).
