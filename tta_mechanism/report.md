# T5.10: is the extra TTA gain concentrated on unstable images? (5794 test images, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 53 min)

g = correct(mean of copies 1..8) - correct(copy 1); u = 1 - share of the modal class among single-copy predictions of copies 9..16 (disjoint from g). Improved models, seeds 0-4 pooled; set A copies.

| Model | mean g (pt) | mean u | Spearman rho(u, g) [95% CI] |
|---|---|---|---|
| SNN + GRU (improved) | +8.97 | 0.241 | +0.107 [+0.092, +0.123] |
| ResNet-34 + MLP (improved) | +6.58 | 0.230 | +0.104 [+0.089, +0.118] |

rho_SNN - rho_ResNet34 = +0.004 [-0.017, +0.024] (paired bootstrap over images, 10,000 resamples)

**Rule: (a) rho_SNN lower bound > 0: yes; (b) difference lower bound > 0: no -> no mechanism claim (descriptive only)**

## Mean gain g by instability quartile (descriptive)

| Model | Bin (u range) | n (image x seed) | mean g (pt) |
|---|---|---|---|
| SNN + GRU (improved) | u <= 0.000 | 10400 | +3.24 |
| SNN + GRU (improved) | 0.000 < u <= 0.125 | 4286 | +9.94 |
| SNN + GRU (improved) | 0.125 < u <= 0.500 | 10585 | +13.54 |
| SNN + GRU (improved) | u > 0.500 | 3699 | +10.87 |
| ResNet-34 + MLP (improved) | u <= 0.000 | 11428 | +1.88 |
| ResNet-34 + MLP (improved) | 0.000 < u <= 0.125 | 3747 | +8.33 |
| ResNet-34 + MLP (improved) | 0.125 < u <= 0.375 | 6775 | +9.82 |
| ResNet-34 + MLP (improved) | u > 0.375 | 7020 | +10.19 |

## T5.12: concepts under averaging (descriptive; copies 1..8 vs copy 1)

| Model | AUC copy 1 / mean of 8 | ECE raw copy 1 / mean of 8 | ECE Platt copy 1 / mean of 8 |
|---|---|---|---|
| SNN + GRU (improved) | 0.9574 / 0.9724 | 0.0427 / 0.0157 | 0.0126 / 0.0306 |
| ResNet-34 + MLP (improved) | 0.9568 / 0.9707 | 0.0391 / 0.0173 | 0.0153 / 0.0309 |
