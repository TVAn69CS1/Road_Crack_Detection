# Ablation Study E0-E8 (validation split)

| experiment_id | description | images | precision | recall | f1 | iou | dice | skeleton_precision | skeleton_recall | skeleton_f1 | positive_fraction | marking_overlap_pixels | mean_runtime_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | Baseline: Grayscale + Otsu | 68 | 0.0141 | 0.8695 | 0.0275 | 0.0141 | 0.0275 | 0.0307 | 0.9408 | 0.0586 | 0.4881 | 16974 | 2.5483 |
| E1 | LAB-L + Illumination Norm + Otsu | 68 | 0.0156 | 0.8508 | 0.0300 | 0.0155 | 0.0300 | 0.0301 | 0.9809 | 0.0574 | 0.4704 | 48691 | 35.2632 |
| E2 | + CLAHE + Otsu | 68 | 0.0130 | 0.8554 | 0.0254 | 0.0130 | 0.0254 | 0.0269 | 0.9840 | 0.0517 | 0.4906 | 62476 | 2.8886 |
| E3a | + Median 3x3 + CLAHE + Otsu | 68 | 0.0141 | 0.8833 | 0.0274 | 0.0140 | 0.0274 | 0.0329 | 0.9533 | 0.0627 | 0.4729 | 57527 | 3.1295 |
| E3b | + Bilateral + CLAHE + Otsu | 68 | 0.0144 | 0.8905 | 0.0281 | 0.0144 | 0.0281 | 0.0352 | 0.9422 | 0.0665 | 0.4732 | 52439 | 3.3802 |
| E4 | + Black-hat + Otsu (no marking mask) | 68 | 0.0174 | 0.8245 | 0.0336 | 0.0172 | 0.0336 | 0.0426 | 0.9561 | 0.0794 | 0.3580 | 32643 | 8.8034 |
| E5a | + Frangi + Otsu (no marking mask) | 68 | 0.0296 | 0.4074 | 0.0512 | 0.0268 | 0.0512 | 0.0599 | 0.9053 | 0.1043 | 0.1087 | 10540 | 438.1983 |
| E5b | + Gabor (comparison) + Otsu (no marking mask) | 68 | 0.0064 | 0.3572 | 0.0125 | 0.0063 | 0.0125 | 0.0216 | 0.6708 | 0.0413 | 0.3907 | 78831 | 34.6898 |
| E6 | + Combined (0.4BH + 0.6Frangi) + Percentile | 68 | 0.0463 | 0.3540 | 0.0784 | 0.0416 | 0.0784 | 0.0908 | 0.8233 | 0.1567 | 0.0500 | 6384 | 5.4425 |
| E6_bh | Best Upstream: Black-hat + Percentile (no postproc) | 68 | 0.0660 | 0.5032 | 0.1119 | 0.0606 | 0.1119 | 0.1390 | 0.7986 | 0.2253 | 0.0515 | 6672 | 3.2845 |
| E7 | + Post-processing (Closing + Skel Length & Slenderness) | 68 | 0.2150 | 0.3988 | 0.2507 | 0.1501 | 0.2507 | 0.5022 | 0.5560 | 0.4861 | 0.0140 | 3977 | 10.6906 |
| E8 | + HSV Road-Marking Exclusion (Full Pipeline) | 68 | 0.2162 | 0.3960 | 0.2506 | 0.1502 | 0.2506 | 0.5072 | 0.5492 | 0.4872 | 0.0136 | 0 | 477.7648 |
