# Madam item 3: are the concepts visually grounded? (pointing game on CUB part keypoints)

1000 test images, 21552 (image, concept) pairs (concept present + visible, part keypoint visible), 101 concepts, improved models, seeds 0-4 pooled. Hit = maximum of the concept's gradient x input map within tau x sqrt(bbox area) of the concept's body part. 95 % CI: bootstrap over images.

## Hit rate % (tau = 0.2 primary)

| Model / baseline | tau 0.1 | tau 0.2 [95 % CI] | tau 0.3 |
|---|---|---|---|
| SNN + GRU | 10.0 | 29.9 [29.3, 30.6] | 50.1 |
| SNN + GRU, map pooled to 7 x 7 | 9.1 | 28.9 [28.2, 29.6] | 48.6 |
| SNN + GRU: shuffled-concept map (B1) | 9.4 | 28.1 [27.5, 28.7] | 47.8 |
| ResNet-34 + MLP | 8.1 | 25.9 [25.2, 26.5] | 44.6 |
| ResNet-34 + MLP: shuffled-concept map (B1) | 6.3 | 20.5 [19.9, 21.0] | 37.5 |
| ResNet-50 linear | 7.7 | 24.0 [23.4, 24.7] | 41.2 |
| ResNet-50 linear: shuffled-concept map (B1) | 5.3 | 17.2 [16.8, 17.7] | 31.4 |
| bounding-box centre (B2) | 4.9 | 19.2 [18.4, 20.0] | 39.3 |
| random point in bounding box (B3) | 3.7 | 12.7 [12.6, 12.8] | 24.7 |

## Rules (pre-registered, tau = 0.2)

- G1 SNN + GRU: hit - shuffled +1.8 [+1.3, +2.3]; hit - bbox centre +10.7 [+9.7, +11.7] -> "concept-specifically grounded": **ALLOWED**
- G1 ResNet-34 + MLP: hit - shuffled +5.4 [+4.9, +5.9]; hit - bbox centre +6.6 [+5.6, +7.7] -> "concept-specifically grounded": **ALLOWED**
- G1 ResNet-50 linear: hit - shuffled +6.8 [+6.3, +7.3]; hit - bbox centre +4.8 [+3.8, +5.9] -> "concept-specifically grounded": **ALLOWED**
- G2 SNN - ResNet-34: native +4.1 [+3.4, +4.8]; SNN pooled to 7 x 7 +3.0 [+2.4, +3.7] -> **SNN better grounded (ALLOWED)**
- Descriptive: SNN - ResNet-50 +5.9 [+5.2, +6.6]

## Per body part (tau 0.2, hit rate %; descriptive)

| Part group | pairs | SNN | SNN 7x7 | ResNet-34 | ResNet-50 | shuffled (SNN) | bbox centre |
|---|---|---|---|---|---|---|---|
| back | 1527 | 23.0 | 25.9 | 24.2 | 16.9 | 22.6 | 22.2 |
| back+nape | 1377 | 41.3 | 40.2 | 35.9 | 26.0 | 40.5 | 19.5 |
| beak | 2645 | 24.2 | 21.8 | 21.2 | 22.0 | 23.0 | 0.9 |
| belly | 1533 | 29.7 | 29.7 | 27.1 | 29.6 | 25.5 | 35.0 |
| belly+breast+throat | 1183 | 66.5 | 63.8 | 57.7 | 53.0 | 64.8 | 37.7 |
| breast | 1907 | 36.4 | 36.7 | 32.5 | 30.2 | 33.4 | 11.5 |
| crown | 950 | 26.9 | 24.1 | 21.3 | 20.6 | 23.2 | 1.1 |
| crown+forehead+leye+reye+nape | 410 | 39.5 | 37.9 | 34.0 | 29.3 | 44.6 | 3.9 |
| forehead | 951 | 28.0 | 25.1 | 24.1 | 22.4 | 26.6 | 0.9 |
| leye+reye | 813 | 37.0 | 31.9 | 30.4 | 31.4 | 33.3 | 1.6 |
| lleg+rleg | 624 | 13.8 | 13.1 | 11.6 | 17.7 | 14.1 | 16.0 |
| lwing+rwing | 2841 | 34.9 | 34.5 | 29.2 | 24.9 | 32.5 | 72.2 |
| nape | 1094 | 34.3 | 32.5 | 27.1 | 23.8 | 30.8 | 4.8 |
| tail | 2716 | 4.3 | 4.5 | 3.0 | 4.9 | 4.2 | 1.1 |
| throat | 981 | 40.4 | 37.2 | 33.8 | 33.7 | 36.9 | 2.9 |
