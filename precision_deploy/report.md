# T5.8: cross-precision deployment (held-out 899, test 5794 images, NVIDIA GeForce RTX 3050 6GB Laptop GPU, torch 2.6.0+cu124, 11 min)

Default precision found at start (P0): cuDNN TF32 = True, matmul TF32 = False. P1 = both off, P2 = both on (backbone only; heads at P0).

## Feature check vs stored caches (corr min / mean, rel L2)

| Split | Setting | SNN | ResNet-34 |
|---|---|---|---|
| held_out | P0 | 1.0000 / 1.0000, 0.000 | 1.0000 / 1.0000, 0.000 |
| held_out | P1 | 0.7804 / 0.8636, 0.455 | 1.0000 / 1.0000, 0.000 |
| held_out | P2 | 0.7849 / 0.8656, 0.452 | 1.0000 / 1.0000, 0.000 |
| test | P0 | 1.0000 / 1.0000, 0.000 | 1.0000 / 1.0000, 0.000 |
| test | P1 | 0.7576 / 0.8649, 0.454 | 1.0000 / 1.0000, 0.000 |
| test | P2 | 0.7616 / 0.8664, 0.451 | 1.0000 / 1.0000, 0.000 |

## Effect on the trained heads (test set; mean over seeds)

| Model | Seeds | Acc P0 | Acc P1 - P0 (per seed) | Acc P2 - P0 (per seed) | Class differs from P0 %: P1 / P2 [Wilson 95% CI] | AUC P0 / ΔP1 / ΔP2 | ECE raw P0 / P1 / P2 | ECE Platt P0 / P1 / P2 |
|---|---|---|---|---|---|---|---|---|
| SNN + GRU, main | 3 | 58.60 | +0.07, -0.69, -0.02 | +1.07, -0.69, +1.02 | 31.8 [31.1, 32.4] / 31.1 [30.4, 31.8] | 0.9174 / -0.0002 / +0.0002 | 0.0803 / 0.0807 / 0.0803 | 0.0177 / 0.0179 / 0.0177 |
| ResNet-34 + MLP, main | 3 | 58.69 | +0.02, +0.00, +0.00 | +0.00, +0.00, +0.00 | 0.1 [0.0, 0.1] / 0.0 [0.0, 0.0] | 0.9323 / -0.0000 / +0.0000 | 0.0608 / 0.0608 / 0.0608 | 0.0168 / 0.0168 / 0.0168 |
| SNN + GRU, improved | 5 | 61.16 | -0.54, -1.04, -1.04, +0.95, +0.98 | -0.38, +0.00, -0.41, +1.26, +0.57 | 33.3 [32.8, 33.8] / 32.9 [32.4, 33.5] | 0.9548 / +0.0007 / +0.0007 | 0.0441 / 0.0441 / 0.0439 | 0.0124 / 0.0122 / 0.0123 |
| ResNet-34 + MLP, improved | 5 | 60.28 | +0.02, +0.00, +0.03, +0.02, -0.02 | +0.00, +0.00, +0.00, +0.00, +0.00 | 0.1 [0.0, 0.1] / 0.0 [0.0, 0.0] | 0.9546 / -0.0000 / +0.0000 | 0.0407 / 0.0407 / 0.0407 | 0.0143 / 0.0143 / 0.0143 |

## Reading (pre-registered)

| Model | Aggregate stable (|Δacc| <= 1.0 every seed, P1 and P2) | Per-image unstable (> 10% change class) | Calibration does not transfer (Platt ECE + > 0.01) |
|---|---|---|---|
| SNN + GRU, main | NO | YES | no |
| ResNet-34 + MLP, main | yes | no | no |
| SNN + GRU, improved | NO | YES | no |
| ResNet-34 + MLP, improved | yes | no | no |

No other claim (rule).
