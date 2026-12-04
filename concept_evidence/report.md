# Concept evidence: calibration, image-level validity, faithfulness

ECE = per-concept 15-bin equal-width ECE on the 5,794 test images, mean over 112 concepts, then mean over seeds. Pooled ECE = one reliability diagram over all 112 x 5,794 pairs (as Fig. 1a). Platt fitted on the 899 held-out images; rare = class-level train prevalence < 10%.

## A. Calibration

| Model | ECE raw (mean / median / p90 / max) | ECE cal (mean / median / p90 / max) | Pooled ECE raw -> cal | Brier raw -> cal | Rare: ECE raw -> cal, Brier cal, AUC | Platt on half A / half B / all |
|---|---|---|---|---|---|---|
| SNN + GRU, main | 0.0803 / 0.0786 / 0.1089 / 0.1397 | 0.0177 / 0.0173 / 0.0249 / 0.0316 | 0.0709 -> 0.0105 | 0.0915 -> 0.0716 | 0.0925 -> 0.0191, 0.0422, 0.9166 (n = 36) | 0.0231 / 0.0258 / 0.0177 |
| ResNet-34 + MLP, main | 0.0608 / 0.0601 / 0.0833 / 0.1052 | 0.0168 / 0.0163 / 0.0230 / 0.0355 | 0.0530 -> 0.0096 | 0.0741 -> 0.0624 | 0.0635 -> 0.0167, 0.0363, 0.9320 (n = 36) | 0.0202 / 0.0230 / 0.0168 |
| SNN + GRU, improved | 0.0441 / 0.0386 / 0.0792 / 0.1112 | 0.0124 / 0.0120 / 0.0184 / 0.0267 | 0.0416 -> 0.0034 | 0.0577 -> 0.0520 | 0.0241 -> 0.0101, 0.0282, 0.9619 (n = 36) | 0.0140 / 0.0143 / 0.0124 |
| ResNet-34 + MLP, improved | 0.0407 / 0.0358 / 0.0726 / 0.1005 | 0.0143 / 0.0135 / 0.0206 / 0.0303 | 0.0371 -> 0.0077 | 0.0552 -> 0.0503 | 0.0238 -> 0.0115, 0.0271, 0.9595 (n = 36) | 0.0168 / 0.0156 / 0.0143 |

Per seed, raw ECE (mean over concepts): SNN + GRU main: 0.0761, 0.0879, 0.0769; ResNet-34 + MLP main: 0.0617, 0.0612, 0.0595; SNN + GRU improved: 0.0439, 0.0439, 0.0442, 0.0441, 0.0444; ResNet-34 + MLP improved: 0.0412, 0.0415, 0.0401, 0.0402, 0.0404

## B. Concepts vs image-level annotations (visible pairs only)

| Model | AUC vs image labels | Acc vs image labels (%) | Class-level vector vs image labels (%) | Follows the image when it disagrees with the species (%) |
|---|---|---|---|---|
| SNN + GRU, main | 0.7443 | 77.82 | 81.67 | 22.92 (of 105,805 pairs) |
| ResNet-34 + MLP, main | 0.7269 | 78.84 | 81.67 | 18.43 (of 105,805 pairs) |
| SNN + GRU, improved | 0.7553 | 80.55 | 81.67 | 16.04 (of 105,805 pairs) |
| ResNet-34 + MLP, improved | 0.7368 | 80.52 | 81.67 | 15.16 (of 105,805 pairs) |

SNN - ResNet-34, main: concept accuracy vs image labels -1.01 [-1.13, -0.90] points (per-image, paired bootstrap).

SNN - ResNet-34, improved: concept accuracy vs image labels +0.03 [-0.06, +0.12] points (per-image, paired bootstrap).

## C. Intervention: class-level vs image-level corrections (own head, raw concepts)

| Model | No correction | 10% class / image | 25% class / image | 50% class / image |
|---|---|---|---|---|
| SNN + GRU, main | 58.60 | 66.11 / 59.19 | 75.90 / 58.43 | 92.35 / 53.47 |
| ResNet-34 + MLP, main | 58.69 | 64.70 / 59.44 | 72.92 / 59.43 | 90.89 / 55.03 |
| SNN + GRU, improved | 61.16 | 67.08 / 61.52 | 76.12 / 60.97 | 93.74 / 55.49 |
| ResNet-34 + MLP, improved | 60.29 | 65.39 / 60.77 | 73.53 / 60.55 | 92.74 / 56.12 |

SNN + GRU, main: image-level minus class-level correction at 25%: -17.47 [-18.03, -16.92] points.

ResNet-34 + MLP, main: image-level minus class-level correction at 25%: -13.50 [-13.97, -13.04] points.

SNN + GRU, improved: image-level minus class-level correction at 25%: -15.15 [-15.61, -14.68] points.

ResNet-34 + MLP, improved: image-level minus class-level correction at 25%: -12.98 [-13.38, -12.58] points.

## D. Faithfulness

| Model | Soft acc | Hard concepts, own head | Hard concepts, retrained head | Delete top-1 / random-1: class changed % | Delete top-3 / random-3: class changed % | Delete top-5 / random-5: class changed % | Counterfactual class vector -> target % |
|---|---|---|---|---|---|---|---|
| SNN + GRU, main | 58.60 | 56.17 | 55.86 | 32.8 / 2.1 | 64.7 / 5.1 | 81.2 / 7.3 | 96.4 |
| ResNet-34 + MLP, main | 58.69 | 56.86 | 56.53 | 25.9 / 1.5 | 52.7 / 3.9 | 69.0 / 5.4 | 95.5 |
| SNN + GRU, improved | 61.16 | 59.53 | 59.45 | 28.6 / 1.3 | 56.9 / 3.2 | 74.3 / 5.3 | 99.0 |
| ResNet-34 + MLP, improved | 60.29 | 58.97 | 58.96 | 24.8 / 1.2 | 49.8 / 3.3 | 66.4 / 4.7 | 98.9 |

Reading guide: B tests whether concepts describe the photo or only the species; C shows how much of the intervention gain survives realistic (image-level) corrections; D1/D2 measure leakage through soft scores; D3 checks that the concepts named as most important are the ones the decision depends on.
