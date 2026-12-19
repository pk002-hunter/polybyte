# Factorial results

Development pick **Cross-word**. All 12 models reconstructed all 22,236 sentences exactly. Each model has 8,192 IDs. Positive means fewer tokens.

| Method | vs BPE | vs byte WordPiece | vs all off | vs adaptive | vs gradual |
|---|---:|---:|---:|---:|---:|
| All off (mark-aware BPE) | +5.20% | +8.88% | +0.00% | -0.19% | -0.23% |
| Morphology | +4.36% | +8.07% | -0.82% | -1.01% | -1.08% |
| Unigram | -2.88% | +1.09% | -8.80% | -8.84% | -8.88% |
| Cross-word | +5.14% | +8.81% | -0.35% | -0.57% | -0.56% |
| Morphology + Unigram | -4.88% | -0.85% | -10.74% | -10.82% | -10.96% |
| Morphology + cross-word | +4.55% | +8.24% | -1.01% | -1.23% | -1.23% |
| Unigram + cross-word | +0.02% | +3.88% | -5.89% | -6.11% | -6.02% |
| All three | +0.94% | +4.78% | -4.89% | -5.11% | -5.01% |

Methods meeting both 15% thresholds – none.

## Development pick, paired 95% intervals

* bpe – 5.02% to 5.25%
* wordpiece – 8.68% to 8.94%

## Token reduction relative to bpe

| Method | Belebele | MASSIVE | English | Hindi | Arabic | Chinese | Spanish | Japanese |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All off (mark-aware BPE) | +5.80% | +4.60% | -1.72% | +40.26% | -1.39% | -0.67% | -2.69% | -2.57% |
| Morphology | +4.80% | +3.92% | -2.32% | +40.38% | -4.14% | -0.58% | -4.84% | -2.36% |
| Unigram | -2.45% | -3.30% | -7.09% | +33.11% | -15.45% | -17.51% | -6.89% | -3.42% |
| Cross-word | +6.47% | +3.81% | +0.12% | +37.78% | -2.45% | -1.55% | +2.06% | -5.15% |
| Morphology + Unigram | -4.25% | -5.50% | -10.67% | +33.30% | -22.75% | -13.78% | -13.14% | -2.24% |
| Morphology + cross-word | +5.62% | +3.47% | -0.78% | +37.17% | -4.14% | -1.27% | +1.04% | -4.73% |
| Unigram + cross-word | -0.41% | +0.45% | -4.44% | +33.61% | -6.86% | -11.32% | +1.39% | -12.27% |
| All three | +2.17% | -0.30% | +0.19% | +34.36% | -5.40% | -12.19% | +0.62% | -11.97% |

## Token reduction relative to wordpiece

| Method | Belebele | MASSIVE | English | Hindi | Arabic | Chinese | Spanish | Japanese |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All off (mark-aware BPE) | +8.89% | +8.86% | +1.82% | +40.77% | +2.35% | +3.17% | +1.73% | +3.43% |
| Morphology | +7.92% | +8.21% | +1.25% | +40.89% | -0.29% | +3.26% | -0.34% | +3.63% |
| Unigram | +0.92% | +1.25% | -3.32% | +33.68% | -11.19% | -13.02% | -2.29% | +2.66% |
| Cross-word | +9.54% | +8.08% | +3.61% | +38.31% | +1.34% | +2.33% | +6.30% | +0.99% |
| Morphology + Unigram | -0.85% | -0.85% | -6.78% | +33.88% | -18.22% | -9.44% | -8.28% | +3.76% |
| Morphology + cross-word | +8.72% | +7.76% | +2.74% | +37.71% | -0.30% | +2.59% | +5.32% | +1.38% |
| Unigram + cross-word | +2.91% | +4.85% | -0.81% | +34.18% | -2.91% | -7.07% | +5.65% | -5.77% |
| All three | +5.43% | +4.14% | +3.73% | +34.93% | -1.50% | -7.90% | +4.91% | -5.47% |

The first two columns average languages within each dataset. Language columns average both datasets. See the [protocol](../FACTORIAL.md).
