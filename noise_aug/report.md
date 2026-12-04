# R3-B: noise-augmented head training (CUB, main recipe, 5 seeds)

Extraction: 8 views x 3 eps, 56 min; clean check vs aug_views cache (corr min per view): 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000
GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU, torch 2.6.0+cu124

## E1 single-pass accuracy (clean test features)

| Head | per seed | mean | selected epoch | train min |
|---|---|---|---|---|
| standard | 58.77, 58.37, 58.65, 59.13, 57.73 | 58.53 | 44, 33, 42, 41, 38 | 0.8, 0.7, 0.7, 0.7, 0.7 |
| noiseaug | 59.27, 58.80, 59.58, 60.18, 58.85 | 59.34 | 40, 31, 46, 41, 43 | 0.8, 0.7, 0.7, 0.7, 0.6 |

Reproduction check (STANDARD vs existing aug_views runs, seeds 0-2): 58.77 vs 58.77, 58.37 vs 58.37, 58.65 vs 58.65

NOISE-AUG - STANDARD: +0.81 pt [+0.47, +1.16]; positive in 5 of 5 seeds

## E2 flip rate at eps 1e-6 (1000 test images, 2 draws, T5.7 harness)

STANDARD 33.8% | NOISE-AUG 32.6% | ResNet-34 0.1% | difference -1.2 pt [-2.4, -0.0] | relative reduction 4% -> (a) **NOT met**

## E3 predictions changing between precision settings (test set)

| Setting | STANDARD % | NOISE-AUG % | ResNet-34 % | Difference [95% CI] | Relative reduction |
|---|---|---|---|---|---|
| P0 vs P1 | 31.5 | 30.4 | 0.1 | -1.1 [-1.6, -0.6] | 4% |
| P0 vs P2 | 30.7 | 29.6 | 0.0 | -1.1 [-1.6, -0.6] | 4% |

P0 features vs stored cache: corr min 1.0000. (b) **NOT met**

## E4 k = 8 TTA accuracy (tta_confirm set A copies)

STANDARD 67.45 | NOISE-AUG 67.53 (per seed: 67.74/68.02, 66.55/65.60, 67.93/68.42, 68.24/68.26, 66.76/67.36)

## Rule (pre-registered)

- (a) E2 flip rate >= 30% lower, CI excludes 0: NO
- (b) E3 change rate >= 30% lower for P1 and P2, CI excludes 0: NO
- (c) E1 non-inferior (CI lower bound +0.47 > -0.5): yes

**R3-B: NO METHOD CLAIM (negative result)**

Limitation (stated in advance): main (pooled) recipe only.
