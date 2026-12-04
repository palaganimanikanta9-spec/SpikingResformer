# R3-E: is the instability concentrated in low-confidence predictions? (5 STANDARD heads of R3-B)

Confidence = max softmax on P0 features. Change rates pooled over seeds, 95 % bootstrap CI over images (2,000 resamples).

## precision P0 vs P1 (5,794 images): overall change rate 31.5 %

| Confidence bin | pairs | share % | change rate % [95 % CI] |
|---|---|---|---|
| [0, 0.3) | 5179 | 17.9 | 67.6 [66.2, 69.0] |
| [0.3, 0.5) | 8303 | 28.7 | 46.3 [45.0, 47.6] |
| [0.5, 0.7) | 6170 | 21.3 | 22.3 [21.0, 23.6] |
| [0.7, 1.0] | 9318 | 32.2 | 4.5 [3.9, 5.1] |

- Share of all changes from c < 0.5: 80.4 %
- Change rate for c >= 0.9: 0.6 % [0.3, 0.9] (3708 pairs)
- Rule: (i) lowest [0, 0.3) / top [0.7, 1.0] = 15.03x (needs >= 3 and non-overlapping CIs) ->met; (ii) non-increasing (2 pt) -> met => sentence **ALLOWED** for this measurement

## precision P0 vs P2 (5,794 images): overall change rate 30.7 %

| Confidence bin | pairs | share % | change rate % [95 % CI] |
|---|---|---|---|
| [0, 0.3) | 5179 | 17.9 | 66.8 [65.3, 68.2] |
| [0.3, 0.5) | 8303 | 28.7 | 44.7 [43.4, 46.1] |
| [0.5, 0.7) | 6170 | 21.3 | 21.7 [20.4, 23.0] |
| [0.7, 1.0] | 9318 | 32.2 | 4.0 [3.5, 4.6] |

- Share of all changes from c < 0.5: 80.7 %
- Change rate for c >= 0.9: 0.5 % [0.2, 0.7] (3708 pairs)
- Rule: (i) lowest [0, 0.3) / top [0.7, 1.0] = 16.55x (needs >= 3 and non-overlapping CIs) ->met; (ii) non-increasing (2 pt) -> met => sentence **ALLOWED** for this measurement

## noise eps 1e-6, >= 1 of 2 draws (1,000 images): overall change rate 33.8 %

| Confidence bin | pairs | share % | change rate % [95 % CI] |
|---|---|---|---|
| [0, 0.3) | 954 | 19.1 | 69.8 [66.0, 73.6] |
| [0.3, 0.5) | 1420 | 28.4 | 49.4 [46.2, 52.4] |
| [0.5, 0.7) | 1047 | 20.9 | 26.0 [22.5, 29.5] |
| [0.7, 1.0] | 1579 | 31.6 | 3.4 [2.2, 4.7] |

- Share of all changes from c < 0.5: 80.8 %
- Change rate for c >= 0.9: 0.2 % [0.0, 0.5] (642 pairs)
- Rule: (i) lowest [0, 0.3) / top [0.7, 1.0] = 20.80x (needs >= 3 and non-overlapping CIs) ->met; (ii) non-increasing (2 pt) -> met => sentence **ALLOWED** for this measurement

**R3-E: "the instability is concentrated in low-confidence predictions": ALLOWED (all three measurements)**
