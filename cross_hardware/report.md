# R3-C: the same heads on features from a different GPU (laptop RTX 3050 vs Tesla T4, torch 2.11.0+cu130)

Feature agreement T4 vs laptop (per image): test: corr min 0.7576, mean 0.8645, rel L2 0.453, identical images 0; held_out: corr min 0.7850, mean 0.8635, rel L2 0.455, identical images 0

| Head (5 seeds) | Acc laptop | Acc T4 | AUC laptop | AUC T4 | Test predictions changed % (per seed) |
|---|---|---|---|---|---|
| standard | 58.53 ± 0.52 | 58.54 ± 0.57 | 0.9176 | 0.9174 | 31.8 (31.6, 32.4, 31.8, 31.3, 32.0) |
| noiseaug | 59.34 ± 0.57 | 59.05 ± 0.46 | 0.9182 | 0.9180 | 30.7 (30.4, 30.9, 30.6, 30.7, 31.0) |

## Rule (pre-registered)

- Changed predictions NOISE-AUG - STANDARD: -1.1 pt [-1.6, -0.6], relative reduction 3 % (needs >= 30 % and CI excluding 0): NOT met
- T4 accuracy NOISE-AUG - STANDARD: +0.52 pt [+0.16, +0.87] (needs lower bound > -0.5): met

**R3-C: rule NOT met -> descriptive**

Measurement: on a different GPU, 31.8 % of the STANDARD heads' test predictions change class (pooled over 5 seeds).
