# Track 4: per-image concept training and concept emergence over time

Test set (5,794 images). Mean ± std over seeds. 'class-trained' = existing aug_views runs (class-level concept labels); 'image-trained' = this script (per-image labels, certainty-weighted). Same evaluation code.

## A. Per-image labels (T4.1, T4.2)

| Model | Concept labels | Acc | AUC vs image labels | AUC vs class labels | ECE vs image labels | Fix 10% (image / class) | Fix 25% (image / class) | Fix 50% (image / class) |
|---|---|---|---|---|---|---|---|---|
| SNN + GRU | class-trained | 58.60 ± 0.20 | 0.7443 | 0.9174 | 0.1541 | 59.29 / 65.82 | 59.00 / 77.06 | 53.67 / 91.70 |
| SNN + GRU | image-trained | 59.66 ± 0.42 | 0.7647 | 0.8482 | 0.1616 | 60.61 / 62.60 | 61.38 / 67.17 | 58.89 / 74.19 |
| ResNet-34 + MLP | class-trained | 58.69 ± 0.78 | 0.7269 | 0.9323 | 0.1601 | 59.26 / 64.35 | 59.26 / 74.27 | 54.62 / 90.26 |
| ResNet-34 + MLP | image-trained | 58.18 ± 0.44 | 0.7551 | 0.8497 | 0.1645 | 59.02 / 60.66 | 59.85 / 64.77 | 58.70 / 71.14 |

- SNN + GRU: 25% per-image correction gain, image-trained: +1.72 pt [+1.21, +2.22]; class-trained: +0.41 pt [-0.13, +0.94] (paired bootstrap over images, seeds pooled)
- ResNet-34 + MLP: 25% per-image correction gain, image-trained: +1.67 pt [+1.21, +2.14]; class-trained: +0.57 pt [+0.11, +1.04] (paired bootstrap over images, seeds pooled)

Reading: the interpretability claim is upgraded only if per-image corrections now raise accuracy (CI above 0) for the image-trained model. Accuracy cost of per-image training = row difference in Acc.

## B. Concept emergence over time (T4.3; linear probes on cumulative spike rate, test AUC)

| Attribute type | n | AUC t=1 | t=2 | t=3 | t=4 | t=1 as % of t=4 | t=2 as % of t=4 |
|---|---|---|---|---|---|---|---|
| color | 82 | 0.8012 | 0.8580 | 0.8803 | 0.8915 | 77% | 91% |
| shape | 9 | 0.8029 | 0.8580 | 0.8794 | 0.8910 | 77% | 92% |
| pattern | 16 | 0.7600 | 0.8242 | 0.8509 | 0.8643 | 71% | 89% |
| size/length | 5 | 0.8221 | 0.8747 | 0.8965 | 0.9061 | 79% | 92% |

'% of t=4' = (AUC_t - 0.5) / (AUC_4 - 0.5): how much of the final above-chance signal is already there. Rule: an insight figure only if the groups clearly differ; otherwise supplement.
