# Madam item 6: 10 seeds, improved recipe (CUB test, 5,794 images)

| Model | Accuracy % (10 seeds) | seeds 0-4 | seeds 5-9 | Concept AUC | per-seed accuracy |
|---|---|---|---|---|---|
| SNN + GRU (improved) | 61.21 ± 0.53 | 61.16 | 61.25 | 0.9552 | 61.79, 61.60, 61.67, 60.65, 60.11, 61.20, 61.18, 61.68, 61.25, 60.93 |
| ResNet-34 + MLP (improved) | 60.60 ± 0.63 | 60.29 | 60.91 | 0.9555 | 61.08, 59.18, 60.42, 60.34, 60.42, 60.86, 60.49, 61.29, 61.43, 60.51 |
| ResNet-50 linear (improved) | 63.31 ± 0.56 | 63.61 | 63.00 | 0.9291 | 64.10, 63.58, 63.20, 64.03, 63.15, 63.36, 63.70, 62.81, 62.51, 62.62 |

## Comparisons (hierarchical bootstrap over seeds and images, 10,000 resamples)

| Comparison | seeds | Difference (pt) | 95 % CI | 90 % CI | seeds > 0 |
|---|---|---|---|---|---|
| SNN - ResNet-34 + MLP (improved) | 0-9 | +0.60 | [-0.45, +1.70] | [-0.28, +1.51] | 8/10 |
| SNN - ResNet-34 + MLP (improved) | 0-4 | +0.87 | [-0.48, +2.22] | [-0.27, +2.02] | 4/5 |
| SNN - ResNet-50 linear (improved) | 0-9 | -2.10 | [-3.15, -1.05] | [-2.99, -1.20] | 0/10 |
| SNN - ResNet-50 linear (improved) | 0-4 | -2.45 | [-3.65, -1.21] | [-3.47, -1.43] | 0/5 |

## Allowed sentences (pre-registered, 10 seeds)

- S1 "SNN and ResNet-34 are equivalent within ±1 pt": **NOT allowed** (90 % CI must be inside (-1, +1))
- S2 "SNN is more accurate than ResNet-34": **NOT allowed** (95 % CI > 0 and >= 8/10 seeds)
- S3 "ResNet-50 is more accurate than the SNN": **ALLOWED** (95 % CI upper bound < 0)
