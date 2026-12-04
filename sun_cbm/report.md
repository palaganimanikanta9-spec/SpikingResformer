# Madam item 5: SUN Attribute (second dataset, per-image attribute labels)

8604 train / 1434 held-out / 4302 test images, 717 scene classes, 102 attributes (present iff >= 2 of 3 votes), improved recipe, seeds 0-4.

| Model | Accuracy % | Concept AUC (per-image labels) | Concept ECE raw -> Platt | Class ECE | Intervention 10 / 25 / 50 % |
|---|---|---|---|---|---|
| SNN + GRU | 31.92 ± 0.66 | 0.8715 | 0.1478 -> 0.0180 | 0.0311 | 31.27 / 29.79 / 25.94 |
| ResNet-34 + MLP | 29.29 ± 0.90 | 0.8582 | 0.1462 -> 0.0180 | 0.0466 | 28.93 / 28.15 / 24.72 |
| ResNet-50 linear | 37.43 ± 0.58 | 0.8680 | 0.1428 -> 0.0183 | 0.0499 | 36.14 / 33.64 / 27.84 |

## Rules (pre-registered)

- S1 SNN + GRU: 25 % per-image correction gain -2.13 pt [-2.70, -1.55] -> **NOT shown effective**
- S1 ResNet-34 + MLP: 25 % per-image correction gain -1.14 pt [-1.64, -0.65] -> **NOT shown effective**
- S1 ResNet-50 linear: 25 % per-image correction gain -3.78 pt [-4.41, -3.17] -> **NOT shown effective**
- S2 accuracy SNN - ResNet-34 + MLP: +2.63 pt [+1.63, +3.65] -> **SNN higher**
- S3 concept AUC SNN - ResNet-34 + MLP: +0.0133 [+0.0103, +0.0164] (bootstrap over attributes) -> **SNN higher**
- S2 accuracy SNN - ResNet-50 linear: -5.51 pt [-6.54, -4.46] -> **SNN lower**
- S3 concept AUC SNN - ResNet-50 linear: +0.0035 [+0.0002, +0.0067] (bootstrap over attributes) -> **SNN higher**

Calibration columns are descriptive. Interventions replace a random share of each image's 102 concept probabilities by its true per-image label (same mask for every model).
