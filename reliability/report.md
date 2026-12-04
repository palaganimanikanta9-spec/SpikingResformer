# Madam item 7: calibration in detail (improved models, 10 seeds, CUB test 5,794 images)

Raw = model output; calibrated = per-concept Platt (concepts) / temperature scaling (classes), both fitted on the 899 held-out images only. Mean ± std over 10 seeds. Lower is better for ECE, Brier and NLL.

## Concepts (112 per image, class-level labels)

| Model | Pooled ECE raw | Pooled ECE cal | Mean per-concept ECE raw -> cal | Brier raw | Brier cal |
|---|---|---|---|---|---|
| SNN + GRU | 0.0417 ± 0.0006 | 0.0034 ± 0.0005 | 0.0443 -> 0.0124 | 0.0578 ± 0.0008 | 0.0520 ± 0.0005 |
| ResNet-34 + MLP | 0.0373 ± 0.0011 | 0.0080 ± 0.0007 | 0.0404 -> 0.0144 | 0.0545 ± 0.0014 | 0.0498 ± 0.0011 |
| ResNet-50 linear | 0.0358 ± 0.0053 | 0.0057 ± 0.0009 | 0.0428 -> 0.0147 | 0.0740 ± 0.0028 | 0.0678 ± 0.0010 |

## Classes (200 species, top-label)

| Model | Accuracy % | Mean confidence % raw | ECE raw | ECE after T | Brier raw | Brier after T | NLL raw -> after T | T |
|---|---|---|---|---|---|---|---|---|
| SNN + GRU | 61.21 ± 0.53 | 61.99 | 0.0232 ± 0.0043 | 0.0205 ± 0.0028 | 0.5116 ± 0.0040 | 0.5116 ± 0.0038 | 1.538 -> 1.538 | 1.04 ± 0.03 |
| ResNet-34 + MLP | 60.60 ± 0.63 | 65.30 | 0.0500 ± 0.0191 | 0.0194 ± 0.0036 | 0.5218 ± 0.0054 | 0.5182 ± 0.0064 | 1.621 -> 1.613 | 1.11 ± 0.06 |
| ResNet-50 linear | 63.31 ± 0.56 | 48.54 | 0.1478 ± 0.0337 | 0.0330 ± 0.0073 | 0.5176 ± 0.0157 | 0.4874 ± 0.0042 | 1.440 -> 1.346 | 0.77 ± 0.05 |

Mean confidence above accuracy = over-confident; below = under-confident. Diagrams: reliability_concepts.png, reliability_classes.png (bins of all 10 seeds pooled); numbers per bin in bins.csv.

Descriptive only (no pass/fail sentence was registered for this item).
