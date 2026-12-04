# T5.6: TTA confirmation, improved models, 5 seeds (5794 test images, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 180 min)

Accuracy %, mean ± std over seeds; probabilities averaged over the first k NEW TRAIN_TF copies (set A seed 20261151, set B seed 20261152; identical copy to both backbones).

| Model | Set | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|---|
| SNN + GRU (improved) | A | 62.29 ± 0.70 | 66.98 ± 0.52 | 69.77 ± 0.46 | 71.25 ± 0.51 |
| SNN + GRU (improved) | B | 62.79 ± 0.50 | 67.03 ± 0.46 | 69.60 ± 0.36 | 70.96 ± 0.43 |
| ResNet-34 + MLP (improved) | A | 61.32 ± 0.56 | 64.91 ± 0.29 | 66.85 ± 0.60 | 67.90 ± 0.59 |
| ResNet-34 + MLP (improved) | B | 60.42 ± 0.79 | 64.13 ± 0.50 | 66.21 ± 0.49 | 67.60 ± 0.74 |

## Primary rule (pre-registered T5.6): SNN minus ResNet-34 at k = 8

| Set | Pooled over seeds: diff [95% CI] | Per seed: diff [lower bound] | Pass |
|---|---|---|---|
| A | +3.35 [+2.47, +4.24] | +3.11 [+1.90], +3.54 [+2.26], +3.31 [+2.09], +3.92 [+2.71], +2.88 [+1.66] | yes |
| B | +3.36 [+2.46, +4.22] | +2.80 [+1.57], +3.52 [+2.30], +3.47 [+2.24], +4.21 [+2.95], +2.78 [+1.59] | yes |

**T5.6 primary rule: PASS** -> claim (only): at equal numbers of test-time passes the spiking CBM is more accurate on CUB (improved recipe).

## Secondary (descriptive, no claim)

- Set A: (SNN gain k1 -> k8) minus (ResNet-34 gain k1 -> k8): +2.39 pt [+1.51, +3.23]
- Set B: (SNN gain k1 -> k8) minus (ResNet-34 gain k1 -> k8): +0.99 pt [+0.14, +1.86]

Registry notes (written before running): single-pass numbers remain the headline; TTA gains for both models likely include a train/test augmentation mismatch; compute per prediction scales with k for both models; the 5,794 test images were already used to find the pattern, so an AwA2 replication is preferred before the paper states it.
