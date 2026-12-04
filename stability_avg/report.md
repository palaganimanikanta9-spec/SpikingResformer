# Track 5: noise averaging and temporal uncertainty (5794 test images, NVIDIA GeForce RTX 3050 6GB Laptop GPU)

Instability = two INDEPENDENT k-averaged predictions disagree (disjoint noise draws). Mean ± std over seeds 0-2. Averaging k draws costs k backbone passes per image.

## A. Noise averaging (T5.1)

| Model | eps | k | Disagree A vs B % | Changed vs clean % | Accuracy (A) % | Clean accuracy % |
|---|---|---|---|---|---|---|
| SNN + GRU, main | 1e-06 | 1 | 24.33 ± 0.41 | 21.74 ± 0.03 | 58.94 ± 0.28 | 58.60 ± 0.20 |
| SNN + GRU, main | 1e-06 | 4 | 13.36 ± 0.38 | 18.19 ± 0.47 | 61.54 ± 0.61 | 58.60 ± 0.20 |
| SNN + GRU, main | 1e-06 | 8 | 9.55 ± 0.24 | 17.01 ± 0.42 | 61.74 ± 0.54 | 58.60 ± 0.20 |
| SNN + GRU, main | 1e-04 | 1 | 32.65 ± 0.44 | 32.17 ± 0.14 | 58.34 ± 0.40 | 58.60 ± 0.20 |
| SNN + GRU, main | 1e-04 | 4 | 17.92 ± 0.18 | 26.00 ± 0.29 | 62.70 ± 0.83 | 58.60 ± 0.20 |
| SNN, improved (lc3 + attention) | 1e-06 | 1 | 27.15 ± 0.11 | 24.60 ± 0.18 | 61.25 ± 0.35 | 61.68 ± 0.10 |
| SNN, improved (lc3 + attention) | 1e-06 | 4 | 15.23 ± 0.33 | 19.87 ± 0.34 | 64.93 ± 0.23 | 61.68 ± 0.10 |
| SNN, improved (lc3 + attention) | 1e-06 | 8 | 11.47 ± 0.54 | 18.71 ± 0.34 | 65.57 ± 0.14 | 61.68 ± 0.10 |
| SNN, improved (lc3 + attention) | 1e-04 | 1 | 33.89 ± 0.65 | 33.48 ± 0.43 | 60.74 ± 0.29 | 61.68 ± 0.10 |
| SNN, improved (lc3 + attention) | 1e-04 | 4 | 19.35 ± 0.51 | 27.34 ± 0.64 | 65.96 ± 0.27 | 61.68 ± 0.10 |
| SNN, anytime (uniform) | 1e-06 | 1 | 22.78 ± 0.51 | 19.89 ± 0.87 | 58.82 ± 0.41 | 58.07 ± 0.47 |
| SNN, anytime (uniform) | 1e-06 | 4 | 12.26 ± 0.47 | 16.61 ± 0.40 | 60.71 ± 0.36 | 58.07 ± 0.47 |
| SNN, anytime (uniform) | 1e-06 | 8 | 9.14 ± 0.50 | 15.65 ± 0.31 | 60.80 ± 0.18 | 58.07 ± 0.47 |
| SNN, anytime (uniform) | 1e-04 | 1 | 31.41 ± 0.51 | 31.19 ± 0.17 | 57.87 ± 0.52 | 58.07 ± 0.47 |
| SNN, anytime (uniform) | 1e-04 | 4 | 17.12 ± 0.61 | 25.75 ± 0.40 | 61.72 ± 0.38 | 58.07 ± 0.47 |

Single-draw flip rate for reference (eps 1e-06, k = 1, 'Changed vs clean') is comparable to stability_broad's per-draw number (main: 21.7%).

## B. Temporal uncertainty for selective prediction (T5.3, anytime model, clean pass)

| Score | AURC (lower = better), mean ± std over seeds | AURC - maxprob, per seed | AUROC for flip (eps 1e-06) |
|---|---|---|---|
| maxprob | 0.19 ± 0.00 | +0.0000, +0.0000, +0.0000 | 0.889 |
| temporal | 0.19 ± 0.00 | +0.0057, +0.0064, +0.0076 | 0.875 |
| agreement | 0.22 ± 0.00 | +0.0266, +0.0314, +0.0291 | 0.840 |

- temporal - maxprob: AURC +0.0066, 95% CI [+0.0041, +0.0093] (1,000 paired image resamples, seeds averaged) -> **no gain (rule not met)**
- agreement - maxprob: AURC +0.0290, 95% CI [+0.0247, +0.0335] (1,000 paired image resamples, seeds averaged) -> **no gain (rule not met)**

Rule (pre-registered): a temporal score is a claim only if the CI is entirely below 0 and it is lower on every seed.
