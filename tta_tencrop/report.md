# T5.11: standard 10-crop TTA, improved models, 5 seeds (5794 test images, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 27 min)

Resize(256) + TenCrop(224), probabilities averaged over 10 crops; baseline Resize(256) + CenterCrop(224). Accuracy %, mean ± std over seeds.

| Model | centre crop | 10 crops |
|---|---|---|
| SNN + GRU (improved) | 65.36 ± 0.54 | 71.94 ± 0.46 |
| ResNet-34 + MLP (improved) | 63.43 ± 0.46 | 68.60 ± 0.62 |

## Rule (pre-registered): SNN minus ResNet-34 at 10 crops

Pooled: +3.34 [+2.45, +4.20]; per seed (diff [lower bound]): +3.05 [+1.85], +3.92 [+2.73], +2.83 [+1.61], +3.99 [+2.73], +2.92 [+1.66]

**T5.11: PASS -> claim only: also under standard 10-crop TTA**

## Descriptive

- SNN + GRU (improved): 10 crops minus centre crop +6.58 pt [+5.93, +7.25]
- ResNet-34 + MLP (improved): 10 crops minus centre crop +5.16 pt [+4.57, +5.75]
- SNN minus ResNet-34 at the centre crop: +1.93 pt [+0.97, +2.87]
