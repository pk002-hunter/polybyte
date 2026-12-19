# Polybyte | test results

Selected dp2 on development data. 7,012 test sentences. All four models reconstructed every sentence exactly. 8,192 IDs each.

Positive values mean fewer tokens. Macro averages give each treebank equal weight.

| Baseline | Macro reduction | Paired 95% interval | Pooled reduction |
|---|---:|---:|---:|
| bpe | 7.08% | 6.95% to 7.23% | 15.71% |
| wordpiece | 10.36% | 10.21% to 10.52% | 17.28% |
| marked | 0.84% | 0.70% to 0.98% | 0.83% |

**15% target missed.**

| Treebank | Sentences | BPE | WordPiece | Mark-aware BPE | Polybyte | vs BPE | vs WP | vs mark-aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| en_ewt | 1912 | 44300 | 45171 | 45143 | 44588 | -0.65% | +1.29% | +1.23% |
| hi_hdtb | 1683 | 114314 | 114923 | 60777 | 61517 | +46.19% | +46.47% | -1.22% |
| ar_padt | 664 | 44157 | 44959 | 45013 | 44463 | -0.69% | +1.10% | +1.22% |
| zh_gsd | 500 | 18037 | 19465 | 18360 | 18225 | -1.04% | +6.37% | +0.74% |
| es_ancora | 1710 | 89382 | 90654 | 91411 | 89822 | -0.49% | +0.92% | +1.74% |
| ja_gsd | 543 | 17280 | 18535 | 17654 | 17420 | -0.81% | +6.02% | +1.33% |

## Single run on CPU

| Model | Dev gain vs BPE | Test IDs used | Test encode + decode + checks (s) |
|---|---:|---:|---:|
| bpe | 0.00% | 7880 | 0.769 |
| wordpiece | -3.34% | 7724 | 0.831 |
| marked | 6.15% | 7925 | 0.677 |
| dp2 | 7.10% | 7960 | 1.108 |

See [protocol](../PROTOCOL.md) for assumptions and limitations. These are token counts, not measurements of model accuracy or inference speed.
