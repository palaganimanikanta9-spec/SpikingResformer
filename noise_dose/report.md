# T5.7: flip rate vs input noise (1000 test images, 2 draws per level, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 7 min)

Cell = % of images whose predicted class changes vs clean in >= 1 of 2 draws, pooled over seeds, [Wilson 95% CI]. Noise: x * (1 + eps * N(0, 1)).

| Model | 1e-09 | 1e-08 | 1e-07 | 1e-06 | 1e-05 | 1e-04 | 1e-03 |
|---|---|---|---|---|---|---|---|
| SNN + GRU, main | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.3] | 9.8 [8.8, 10.9] | 34.1 [32.5, 35.8] | 42.7 [41.0, 44.5] | 43.9 [42.1, 45.7] | 45.4 [43.6, 47.2] |
| ResNet-34 + MLP, main | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.2] | 0.1 [0.0, 0.3] | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.3] | 0.1 [0.0, 0.3] | 0.4 [0.2, 0.7] |
| SNN + GRU, improved | 0.0 [0.0, 0.1] | 0.1 [0.1, 0.3] | 11.6 [10.8, 12.6] | 35.5 [34.2, 36.8] | 44.6 [43.2, 46.0] | 45.0 [43.7, 46.4] | 45.1 [43.7, 46.5] |
| ResNet-34 + MLP, improved | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | 0.4 [0.3, 0.7] |

Share of input values actually changed by the noise (float32): 1e-09: 0.0%, 1e-08: 0.1%, 1e-07: 65.8%, 1e-06: 96.4%, 1e-05: 99.6%, 1e-04: 100.0%, 1e-03: 100.0%

## Reading (pre-registered)

- main: SNN flips more than ResNet-34 (CIs separated) at eps = 1e-07, 1e-06, 1e-05, 1e-04, 1e-03; curves monotone (within 1 pt): yes -> figure OK
- improved: SNN flips more than ResNet-34 (CIs separated) at eps = 1e-07, 1e-06, 1e-05, 1e-04, 1e-03; curves monotone (within 1 pt): yes -> figure OK
