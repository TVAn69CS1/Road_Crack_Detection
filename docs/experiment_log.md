# Experiment Log

Record:
- Experiment ID
- Dataset
- Algorithm
- Parameters
- Precision
- Recall
- F1-score
- IoU
- Dice
- Runtime
- Observations

---

## E0–E8 Ablation & Final Integration Summary (Test Split, n = 69)

- **Dataset:** `test` split (`69` images, `512x512`, held out during validation tuning).
- **Final Integrated Config (`E8`):** `clahe_bilateral` + `blackhat (kernel=15, ellipse)` + `percentile (95)` + `postprocessing (closing=3x3 ellipse, min_skeleton_length=35, min_slenderness=8.0, restore_original=True)` + `HSV road-marking exclusion`.

| Exp ID | Stage / Method | Precision | Recall | F1 / Dice | IoU | Skeleton F1 | Marking Overlap (px) |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 | Baseline: Grayscale + Otsu | 0.0127 | 0.8331 | 0.0245 | 0.0126 | 0.0660 | 11264 |
| E1 | LAB-L + Illumination Norm + Otsu | 0.0153 | 0.8431 | 0.0290 | 0.0151 | 0.0647 | 14694 |
| E2 | + CLAHE + Otsu | 0.0097 | 0.8539 | 0.0191 | 0.0097 | 0.0415 | 21673 |
| E3a | + Median 3x3 + CLAHE + Otsu | 0.0108 | 0.8816 | 0.0213 | 0.0108 | 0.0529 | 21522 |
| E3b | + Bilateral + CLAHE + Otsu | 0.0120 | 0.8898 | 0.0235 | 0.0120 | 0.0624 | 21247 |
| E4 | + Black-hat + Otsu (no marking mask) | 0.0159 | 0.8440 | 0.0307 | 0.0158 | 0.0777 | 13411 |
| E5a | + Frangi + Otsu (no marking mask) | 0.0254 | 0.4481 | 0.0474 | 0.0245 | 0.0959 | 6952 |
| E5b | + Gabor (comparison) + Otsu | 0.0056 | 0.3968 | 0.0109 | 0.0055 | 0.0391 | 56957 |
| E6 | + Combined (0.4BH + 0.6Frangi) + Percentile | 0.0413 | 0.4245 | 0.0737 | 0.0387 | 0.1478 | 4953 |
| E6_bh | Black-hat + Percentile (no postproc) | 0.0566 | 0.5682 | 0.1006 | 0.0537 | 0.2208 | 3864 |
| E7 | + Post-processing (Closing + Skel Length & Slenderness) | 0.1747 | 0.4799 | 0.2337 | 0.1362 | 0.5137 | 1994 |
| E8 | + HSV Road-Marking Exclusion (Full Pipeline) | 0.1695 | 0.4748 | 0.2289 | 0.1332 | 0.5056 | 0 |

## Stage-by-Stage Runtime Summary (Test Split, n = 69)

| Stage | Mean (ms/image) | Median (ms/image) | Total (s) |
|---|---:|---:|---:|
| Module 1: Road Marking Mask (HSV) | 12.85 | 12.72 | 0.89 |
| Module 2: Preprocessing (LAB + Norm + CLAHE + Filter) | 156.01 | 151.73 | 10.76 |
| Module 3: Feature Extraction (Black-hat/Frangi/Gabor) | 543.46 | 525.04 | 37.50 |
| Module 3: Thresholding | 16.57 | 16.35 | 1.14 |
| Module 4: Post-processing (Closing + Skeleton Filter) | 18.06 | 17.59 | 1.25 |
| Module 4: Evaluation & Overlay | 90.95 | 90.59 | 6.28 |
| **Total Pipeline (End-to-End)** | **893.50** | **872.57** | **61.65** |

## Observations
- Module 4 post-processing (`E7`) removes short speckle noise and thick non-crack blobs while retaining original crack pixels, improving test-split `Skeleton F1` from `0.2208` to `0.5056` (`2.29x`) and `IoU` from `0.0537` to `0.1332` (`2.48x`), with only `18.1 ms/image` overhead.
- Re-checking the HSV road-marking mask (`E8`) guarantees `0` pixels of crack prediction inside detected road markings across both `validation` (`3,977 px` removed) and `test` (`1,994 px` removed). On the `validation` marking subset, `E8` improves `Precision` (`0.1278 -> 0.1483`) and `Skeleton F1` (`0.3587 -> 0.3769`), while on the `test` marking subset, aggressive dilation (`dilate_radius=12`) occasionally masks cracks adjacent to bright markings/curbs.
