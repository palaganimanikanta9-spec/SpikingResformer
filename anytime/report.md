# Anytime spiking CBM (Track 1): per-step supervision and early exit on CUB

Seeds [0, 1, 2]; lambda_c = 1.0; same data, views, recipe as aug_views. Accuracy in %, mean ± std over seeds. t = number of backbone time steps used.

## 1. Accuracy, concept AUC and ECE at each step (test, headline selection rule)

| Variant | Rule | Seeds | acc t=1 | acc t=2 | acc t=3 | acc t=4 | t2 - t4 | AUC t=4 | ECE t=4 |
|---|---|---|---|---|---|---|---|---|---|
| final (0, 0, 0, 1) | final | 3 | 3.38 ± 0.98 | 30.93 ± 0.58 | 53.00 ± 0.52 | 58.60 ± 0.20 | -27.67 ± 0.77 | 0.9174 | 0.0803 |
| uniform (1, 1, 1, 1) | mean | 3 | 32.51 ± 0.79 | 52.06 ± 0.38 | 56.55 ± 0.51 | 58.07 ± 0.47 | -6.01 ± 0.51 | 0.8999 | 0.0894 |
| increasing (1, 2, 3, 4) | mean | 3 | 29.42 ± 0.18 | 51.90 ± 0.18 | 57.44 ± 0.50 | 58.97 ± 0.28 | -7.06 ± 0.18 | 0.9082 | 0.0818 |

Reference: existing GRU (final-step only) 58.60; static decoder retrained at T = 2 is -7.61 pt vs T = 4 (timesteps/). The 'final' row is a reproduction check of the existing recipe; its early steps were never trained, so they are expected to be poor.

## 2. Early exit (test; tau chosen on held-out: fewest steps with <= 0.5 pt held-out loss vs t = 4)

| Variant | Exit rule | tau (per seed) | Test acc t=4 | Test acc with exit | Loss (pt) | Mean steps | Steps saved |
|---|---|---|---|---|---|---|---|
| final | maxprob | 0.41, 0.44, 0.34 | 58.60 ± 0.21 | 57.63 ± 0.53 | +0.97 | 3.52 | 12% |
| final | concepts | 0.84, 0.82, 0.83 | 58.60 ± 0.21 | 58.20 ± 0.28 | +0.40 | 3.89 | 3% |
| uniform | maxprob | 0.71, 0.62, 0.68 | 58.07 ± 0.47 | 57.79 ± 0.52 | +0.28 | 3.49 | 13% |
| uniform | concepts | 0.83, 0.86, 0.83 | 58.07 ± 0.47 | 57.60 ± 0.77 | +0.47 | 3.70 | 7% |
| increasing | maxprob | 0.64, 0.64, 0.61 | 58.97 ± 0.28 | 58.60 ± 0.42 | +0.38 | 3.36 | 16% |
| increasing | concepts | 0.82, 0.81, 0.85 | 58.97 ± 0.28 | 57.91 ± 0.55 | +1.06 | 3.52 | 12% |

## 3. Gate G1 (pre-registered)

Headline variant (chosen on held-out mean-over-steps accuracy): **uniform**

- (a) t2 - t4 = -6.01 pt (need >= -2.0; static baseline -7.61): **FAIL**
- (b) early exit (max prob): loss +0.28 pt (need <= 0.5), mean steps 3.49 (need <= 3.0): **FAIL**
- (c) t4 accuracy 58.07 (need >= 57.60): **pass**

**G1: FAIL**

Reproduction check: 'final' variant t = 4 accuracy 58.60 vs existing GRU 58.60 (should agree within about 0.3 pt).
