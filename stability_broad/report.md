# Stability under tiny input noise, broadened (eps = 1e-06, 2 draws, 5794 test images, NVIDIA GeForce RTX 3050 6GB Laptop GPU)

Clean repeat = the identical input run twice (non-determinism). Concept decisions: raw score >= 0.5.

| Model | Seeds | Clean repeat: class changed % | Class changed, per draw % | Class changed, >= 1 draw % [95% CI] | Concepts changed (of 112) | Changed if conf >= 0.5 / < 0.5 % | Accuracy clean / noise1 |
|---|---|---|---|---|---|---|---|
| SNN + GRU, main | 3 | 0.00 | 21.7 | 31.4 [30.7, 32.1] (seeds: 31.3, 31.2, 31.6) | 5.65 | 10.6 / 55.4 | 58.60 / 59.19 |
| ResNet-34 + MLP, main | 3 | 0.00 | 0.1 | 0.1 [0.0, 0.1] (seeds: 0.1, 0.1, 0.1) | 0.01 | 0.0 / 0.2 | 58.69 / 58.69 |
| SNN + GRU, improved | 5 | 0.00 | 25.0 | 35.4 [34.8, 35.9] (seeds: 34.8, 35.5, 34.7, 36.0, 35.8) | 4.33 | 16.6 / 65.7 | 61.16 / 61.33 |
| ResNet-34 + MLP, improved | 5 | 0.00 | 0.1 | 0.1 [0.1, 0.1] (seeds: 0.1, 0.1, 0.2, 0.1, 0.1) | 0.01 | 0.0 / 0.2 | 60.28 / 60.28 |

SNN - ResNet-34 (main), images whose class changed under >= 1 draw: 31.3 [30.4, 32.2] points (paired bootstrap).
SNN - ResNet-34 (improved), images whose class changed under >= 1 draw: 35.3 [34.3, 36.2] points (paired bootstrap).
SNN improved - SNN main: 4.0 [3.1, 4.9] points.
