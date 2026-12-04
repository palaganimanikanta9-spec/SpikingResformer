# Ablation: readout (mean vs attention) x concept-loss weight lambda_c

Seeds [0, 1, 2]; test accuracy and NEC = 5 gap to a size-matched random-112 layer are means over seeds; CIs are paired bootstrap over the 5,794 test images (10,000 resamples), seed-averaged within each resample.

## SNN + GRU

| lambda_c | Mean: acc | Mean: concept err % | Mean: NEC-5 - random | Attention: acc | Attention: concept err % | Attention: NEC-5 - random | Attention - mean, acc (95% CI) |
|---|---|---|---|---|---|---|---|
| 1 | 58.60 | 12.5 | -1.39 [-2.18, -0.60] | 61.84 | 10.7 | +1.06 [+0.30, +1.80] | +3.24 [+2.33, +4.14] |
| 2 | 57.31 | 10.3 | +1.05 [+0.25, +1.86] | 61.60 | 7.9 | +3.59 [+2.80, +4.38] | +4.29 [+3.39, +5.19] |
| 3 | 57.70 | 8.8 | +3.97 [+3.15, +4.83] | 61.68 | 7.3 | +4.80 [+4.01, +5.60] | +3.98 [+3.07, +4.91] |
| 5 | 55.62 | 8.5 | +4.20 [+3.39, +5.05] | 60.78 | 6.9 | +7.76 [+6.95, +8.54] | +5.15 [+4.23, +6.07] |

Interaction (attention gain at lambda_c = 3 minus at lambda_c = 1): +0.74 [-0.09, +1.56]

## ResNet-34 + MLP

| lambda_c | Mean: acc | Mean: concept err % | Mean: NEC-5 - random | Attention: acc | Attention: concept err % | Attention: NEC-5 - random | Attention - mean, acc (95% CI) |
|---|---|---|---|---|---|---|---|
| 1 | 58.69 | 9.8 | -2.96 [-3.73, -2.21] | 61.16 | 8.7 | -3.46 [-4.19, -2.74] | +2.46 [+1.68, +3.22] |
| 2 | 58.05 | 8.7 | +0.13 [-0.64, +0.89] | 60.89 | 7.0 | +1.86 [+1.15, +2.58] | +2.84 [+2.06, +3.61] |
| 3 | 57.04 | 8.0 | +4.02 [+3.27, +4.78] | 60.23 | 6.8 | +3.52 [+2.83, +4.22] | +3.19 [+2.40, +3.99] |
| 5 | 56.90 | 7.5 | +5.78 [+5.01, +6.55] | 59.50 | 6.8 | +3.83 [+3.15, +4.52] | +2.60 [+1.84, +3.39] |

Interaction (attention gain at lambda_c = 3 minus at lambda_c = 1): +0.72 [-0.12, +1.56]

## SNN + GRU minus ResNet-34 + MLP, same cell (accuracy, 95% CI)

| lambda_c | Mean pooling | Attention |
|---|---|---|
| 1 | -0.10 [-1.20, +1.01] | +0.68 [-0.37, +1.73] |
| 2 | -0.74 [-1.85, +0.38] | +0.71 [-0.32, +1.74] |
| 3 | +0.66 [-0.45, +1.79] | +1.46 [+0.40, +2.51] |
| 5 | -1.28 [-2.39, -0.17] | +1.27 [+0.21, +2.31] |

Mean-pooling cells and attention at lambda_c = 3 are the existing runs (gonogo_step1, gonogo_step2), restricted to seeds 0-2; attention at lambda_c = 1, 2, 5 is new. Same data, views, recipe and selection rule.
