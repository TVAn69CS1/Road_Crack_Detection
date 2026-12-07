# Ablation Study E0-E8 (test split)

| experiment_id | description | images | precision | recall | f1 | iou | dice | skeleton_precision | skeleton_recall | skeleton_f1 | positive_fraction | marking_overlap_pixels | mean_runtime_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | Baseline: Grayscale + Otsu | 69 | 0.0127 | 0.8331 | 0.0245 | 0.0126 | 0.0245 | 0.0376 | 0.9389 | 0.0660 | 0.4902 | 11264 | 2.7473 |
| E1 | LAB-L + Illumination Norm + Otsu | 69 | 0.0153 | 0.8431 | 0.0290 | 0.0151 | 0.0290 | 0.0357 | 0.9809 | 0.0647 | 0.4667 | 14694 | 37.3567 |
| E2 | + CLAHE + Otsu | 69 | 0.0097 | 0.8539 | 0.0191 | 0.0097 | 0.0191 | 0.0213 | 0.9827 | 0.0415 | 0.4981 | 21673 | 3.1445 |
| E3a | + Median 3x3 + CLAHE + Otsu | 69 | 0.0108 | 0.8816 | 0.0213 | 0.0108 | 0.0213 | 0.0274 | 0.9460 | 0.0529 | 0.4807 | 21522 | 3.2681 |
| E3b | + Bilateral + CLAHE + Otsu | 69 | 0.0120 | 0.8898 | 0.0235 | 0.0120 | 0.0235 | 0.0330 | 0.9343 | 0.0624 | 0.4771 | 21247 | 3.6028 |
| E4 | + Black-hat + Otsu (no marking mask) | 69 | 0.0159 | 0.8440 | 0.0307 | 0.0158 | 0.0307 | 0.0419 | 0.9549 | 0.0777 | 0.3389 | 13411 | 9.2353 |
| E5a | + Frangi + Otsu (no marking mask) | 69 | 0.0254 | 0.4481 | 0.0474 | 0.0245 | 0.0474 | 0.0515 | 0.9160 | 0.0959 | 0.0996 | 6952 | 465.0639 |
| E5b | + Gabor (comparison) + Otsu (no marking mask) | 69 | 0.0056 | 0.3968 | 0.0109 | 0.0055 | 0.0109 | 0.0204 | 0.6754 | 0.0391 | 0.3774 | 56957 | 37.6841 |
| E6 | + Combined (0.4BH + 0.6Frangi) + Percentile | 69 | 0.0413 | 0.4245 | 0.0737 | 0.0387 | 0.0737 | 0.0827 | 0.8509 | 0.1478 | 0.0500 | 4953 | 5.7059 |
| E6_bh | Best Upstream: Black-hat + Percentile (no postproc) | 69 | 0.0566 | 0.5682 | 0.1006 | 0.0537 | 0.1006 | 0.1308 | 0.8357 | 0.2208 | 0.0515 | 3864 | 3.5582 |
| E7 | + Post-processing (Closing + Skel Length & Slenderness) | 69 | 0.1747 | 0.4799 | 0.2337 | 0.1362 | 0.2337 | 0.4760 | 0.6398 | 0.5137 | 0.0160 | 1994 | 11.5679 |
| E8 | + HSV Road-Marking Exclusion (Full Pipeline) | 69 | 0.1695 | 0.4748 | 0.2289 | 0.1332 | 0.2289 | 0.4624 | 0.6333 | 0.5056 | 0.0159 | 0 | 511.5656 |
