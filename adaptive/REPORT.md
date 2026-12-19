# Adaptive allocation on external data

Positive percentages mean fewer tokens. Each dataset and each language has equal weight. See the [protocol](../ADAPTIVE.md).

| Reference | FLORES-200 | Tatoeba | Mean | Paired 95% interval |
|---|---:|---:|---:|---:|
| bpe | 5.66% | 4.42% | 5.04% | 4.91% to 5.16% |
| wordpiece | 8.13% | 7.20% | 7.67% | 7.54% to 7.79% |
| marked | 0.07% | -0.15% | -0.04% | -0.16% to 0.07% |
| dp2 | 0.70% | 0.39% | 0.54% | 0.44% to 0.64% |
| unweighted | -0.21% | 0.19% | -0.01% | -0.09% to 0.07% |

**15% target missed.**

The marked control uses mark-aware BPE. dp2 is the original Polybyte model. The unweighted control uses the same pruning schedule without script weights.

## flores

| Language | Rows | Adaptive tokens | vs BPE | vs WordPiece | vs marked | vs dp2 | vs unweighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 1012 | 47282 | -1.95% | -0.92% | -0.15% | -1.26% | -2.49% |
| hi | 1012 | 55651 | +37.97% | +38.34% | -3.77% | -1.12% | -2.28% |
| ar | 1012 | 45820 | +0.47% | +2.61% | +2.04% | +0.54% | -0.46% |
| zh | 1012 | 53665 | -3.81% | +0.07% | -2.81% | +3.84% | +2.25% |
| es | 1012 | 52775 | -2.06% | -1.13% | -0.11% | -2.06% | -3.42% |
| ja | 1012 | 43623 | +3.33% | +9.84% | +5.19% | +4.24% | +5.17% |

## tatoeba

| Language | Rows | Adaptive tokens | vs BPE | vs WordPiece | vs marked | vs dp2 | vs unweighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 999 | 12050 | -2.80% | -1.74% | -0.42% | -2.02% | -2.84% |
| hi | 1000 | 16894 | +30.00% | +30.27% | -6.61% | +0.14% | -1.28% |
| ar | 1000 | 11002 | +1.66% | +5.58% | +3.01% | +1.03% | -0.15% |
| zh | 1000 | 12960 | -0.35% | +3.75% | +0.77% | +4.06% | +4.90% |
| es | 1000 | 13492 | -2.59% | -2.07% | -0.13% | -4.35% | -3.42% |
| ja | 1000 | 14529 | +0.62% | +7.42% | +2.48% | +3.49% | +3.92% |

All six 8,192-ID models reconstructed all 12,071 test sentences exactly.
