# ResNet-50 (linear) with the improved recipe (lambda_c = 3 + attention readout)

| | Value |
|---|---|
| ResNet-50 main recipe (seeds 0-2) | 62.50% |
| ResNet-50 improved (seeds 0-4) | 63.61% |
| Gain on seeds 0-2 (paired, 95% CI) | +1.13 [+0.29, +1.98] |
| SNN improved (seeds 0-4) | 61.16% |
| SNN - ResNet-50, both improved (95% CI) | -2.45 [-3.42, -1.48] |
| Concept AUC / ECE raw -> calibrated | 0.9288 / 0.0434 -> 0.0147 |
| ICRC@25% raw -> calibrated head | 83.01 -> 86.20 |
| ANEC-5 trained vs random-112 (gap, 95% CI) | 46.21 vs 22.71 (+23.50 [+22.61, +24.40]) |
| ANEC-avg trained vs random-112 | 58.91 vs 39.25 |

ResNet-50 keeps its linear head (not capacity-matched to the 1.97 M budget of the SNN and ResNet-34 + MLP).
