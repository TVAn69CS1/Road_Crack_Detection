# Full Pipeline Method Comparison (validation split, ranked by Skeleton F1)

| preprocessing | feature | threshold | mean_precision | mean_recall | mean_f1 | mean_iou | mean_dice | mean_skeleton_precision | mean_skeleton_recall | mean_skeleton_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clahe_bilateral | blackhat | percentile | 0.2162 | 0.3960 | 0.2506 | 0.1502 | 0.2506 | 0.5072 | 0.5492 | 0.4872 |
| clahe_bilateral | blackhat | hysteresis | 0.1968 | 0.4337 | 0.2447 | 0.1457 | 0.2447 | 0.4697 | 0.5909 | 0.4844 |
| clahe_median | blackhat | percentile | 0.2286 | 0.3425 | 0.2420 | 0.1451 | 0.2420 | 0.5268 | 0.4795 | 0.4597 |
| clahe_median | blackhat | hysteresis | 0.2077 | 0.3676 | 0.2371 | 0.1415 | 0.2371 | 0.4818 | 0.5043 | 0.4549 |
| clahe_bilateral | combined | hysteresis | 0.1847 | 0.2913 | 0.1933 | 0.1124 | 0.1933 | 0.4049 | 0.5261 | 0.4132 |
| clahe_bilateral | combined | percentile | 0.1977 | 0.2460 | 0.1860 | 0.1079 | 0.1860 | 0.4432 | 0.4651 | 0.4050 |
| clahe_median | combined | hysteresis | 0.2051 | 0.2155 | 0.1715 | 0.0988 | 0.1715 | 0.4391 | 0.4234 | 0.3794 |
| clahe_median | combined | percentile | 0.1951 | 0.1797 | 0.1576 | 0.0908 | 0.1576 | 0.4469 | 0.3678 | 0.3591 |
| clahe_bilateral | frangi | absolute | 0.1392 | 0.2785 | 0.1643 | 0.0932 | 0.1643 | 0.2935 | 0.5692 | 0.3589 |
| clahe_bilateral | frangi | hysteresis | 0.1859 | 0.2028 | 0.1567 | 0.0896 | 0.1567 | 0.4015 | 0.4129 | 0.3523 |
| clahe_bilateral | frangi | percentile | 0.1975 | 0.1761 | 0.1488 | 0.0851 | 0.1488 | 0.4276 | 0.3651 | 0.3371 |
| clahe_median | frangi | absolute | 0.1310 | 0.2425 | 0.1512 | 0.0855 | 0.1512 | 0.2782 | 0.5192 | 0.3335 |
