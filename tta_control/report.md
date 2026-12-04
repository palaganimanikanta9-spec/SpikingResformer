# T5.5: test-time averaging, SNN noise vs ANN test-time augmentation (5794 test images, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 36 min)

Accuracy %, mean ± std over seeds. 4-pass conditions average softmax over 4 passes (noise eps = 0.0001). Every 4-pass condition costs 4 backbone passes per image.

| Model | Seeds | clean | noise4 | tta4 | tta_noise4 |
|---|---|---|---|---|---|
| SNN + GRU, improved | 5 | 61.16 ± 0.74 | 66.12 ± 0.57 | 69.25 ± 0.46 | 68.93 ± 0.49 |
| ResNet-34 + MLP, improved | 5 | 60.28 ± 0.70 | 60.29 ± 0.71 | 66.30 ± 0.66 | 66.31 ± 0.68 |
| SNN + GRU, main | 3 | 58.60 ± 0.20 | 62.97 ± 0.82 | 65.44 ± 0.81 | 65.56 ± 1.30 |
| ResNet-34 + MLP, main | 3 | 58.69 ± 0.78 | 58.70 ± 0.79 | 64.19 ± 0.24 | 64.18 ± 0.25 |

## Primary comparison (pre-registered): improved SNN noise4 minus improved ResNet-34 tta4

Difference: -0.19 pt, 95% CI [-1.10, +0.71] (paired bootstrap over images, seeds averaged); higher on every seed: no

**No spike-specific claim (rule not met)**

## Secondary (no claim attached)

- improved: SNN + GRU noise4 minus SNN + GRU clean: +4.95 pt [+4.27, +5.61]
- improved: ResNet-34 + MLP tta4 minus ResNet-34 + MLP clean: +6.02 pt [+5.48, +6.55]
- improved: SNN + GRU tta4 minus ResNet-34 + MLP tta4: +2.95 pt [+2.04, +3.85]
- improved: SNN + GRU tta_noise4 minus ResNet-34 + MLP tta4: +2.63 pt [+1.74, +3.54]
- improved: ResNet-34 + MLP noise4 minus ResNet-34 + MLP clean: +0.01 pt [-0.01, +0.03]
- main: SNN + GRU noise4 minus SNN + GRU clean: +4.38 pt [+3.66, +5.11]
- main: ResNet-34 + MLP tta4 minus ResNet-34 + MLP clean: +5.49 pt [+4.88, +6.10]
- main: SNN + GRU tta4 minus ResNet-34 + MLP tta4: +1.25 pt [+0.24, +2.28]
- main: SNN + GRU tta_noise4 minus ResNet-34 + MLP tta4: +1.37 pt [+0.35, +2.39]
- main: ResNet-34 + MLP noise4 minus ResNet-34 + MLP clean: +0.01 pt [-0.02, +0.03]
