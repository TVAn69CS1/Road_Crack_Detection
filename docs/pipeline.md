# Pipeline and generated artifacts

Run commands from the repository root after installing `requirements.txt`.

## Module 1: dataset and road-marking exclusion

```powershell
python -X utf8 -m src.data.check_dataset
python -X utf8 -m src.data.make_overlays
```

Inputs use RGB images from `data/raw/images/Img` and ground-truth masks from
`data/ground_truth/masks/GT`. The dataset check reports image/mask pairing,
dimensions, mask values, and split overlap. Marking contact sheets are written
to `results/overlays/road_marking/`.

The HSV detector returns an undilated candidate map and a dilated exclusion
mask. Yellow and low-saturation white candidates are filtered by connected
component shape. Inspect contact sheets, especially bright pavement cases,
before treating the mask as final.

## Module 2: preprocessing

```powershell
python -X utf8 -m src.preprocessing.preprocessing
```

Input arrays are RGB. The main branch converts to LAB, uses L, applies Gaussian
illumination normalization (sigma 25), then CLAHE (clip limit 2.0, 8x8 tiles).
Median 3x3 and bilateral (d=5, sigmaColor=50, sigmaSpace=50) are run in
parallel on the same normalized L image. CLAHE versions of both branches are
saved for comparison.

Per-stage PNGs and comparison sheets go to
`results/intermediate/preprocessing/`. `preprocessing_contrast.csv` reports
per-image crack-to-nearby-background brightness contrast using the GT mask;
`preprocessing_summary.csv` reports mean and median. This is a contrast proxy,
not a segmentation F1 score. It slightly favored CLAHE+Median (62.67 vs 62.37),
but a controlled downstream validation comparison with the same combined
feature map and Otsu favored CLAHE+Bilateral (Skeleton F1 0.0934 vs 0.0829).
Use CLAHE+Bilateral as the current An candidate, subject to further tuning.

## Module 3: features and initial threshold masks

```powershell
python -X utf8 -m src.main --split all
```

The pipeline uses the `clahe_median` image, computes normalized Black-hat,
Frangi, and multi-angle Gabor maps, then combines Black-hat and Frangi as
`0.4 * Black-hat + 0.6 * Frangi`. The HSV road-marking exclusion mask is applied
to all response maps. Otsu, hysteresis, absolute, and percentile threshold
variants are saved as initial binary masks. Outputs are in
`results/intermediate/features/`, `results/masks/road_marking/`,
`results/masks/initial/`, and per-image run summaries in `results/metrics/`.

Threshold masks are intentionally pre-postprocessing. Review them and tune
threshold settings before relying on them for final crack segmentation.

## Validation screening for An and Nguyen

```powershell
python -X utf8 -m experiments.compare_upstream_validation
```

This compares both An preprocessing branches, all four feature maps, and all
four threshold methods against GT on the 68 validation images only. It writes
`results/metrics/upstream_validation_comparison.csv`, ranked by mean Skeleton
F1 (3 px tolerance). The current top Nguyen candidate is CLAHE+Bilateral,
Black-hat, percentile threshold: Skeleton F1 0.1786, pixel F1 0.0875, IoU
0.0466, precision 0.0490, recall 0.5817. These scores are low and indicate
many false positives; this is only the best among the current tested options,
not a final-quality segmentation. Keep the 69-image test split untouched for
Vũ's final pipeline evaluation.

## Module 4: post-processing, evaluation, and integration

```powershell
python -X utf8 -m src.main --split test --recompute-preprocessing
python -X utf8 -m experiments.ablation_study --split test
python -X utf8 -m experiments.compare_methods --split validation
python -X utf8 -m pytest -v
```

Module 4 (`src/postprocessing/postprocessing.py` and `src/evaluation/evaluation.py`) completes the pipeline:
1. Morphological Closing with a `3x3` ellipse kernel (`closing_kernel: 3`, `closing_shape: ellipse`).
2. Topological skeletonization via `skimage.morphology.skeletonize`.
3. Per-component measurement of `skeleton_length`, `mean_width`, and `slenderness = skeleton_length / mean_width`.
4. Connected-component filtering (`skeleton_length >= 35`, `min_slenderness >= 8.0`).
5. Restoring the original binary mask pixels of accepted components (`restore_original: true`).
6. Re-applying the HSV road-marking exclusion mask to guarantee zero boundary leakage.

Outputs are written to `results/masks/final/`, `results/overlays/final/`, `results/overlays/comparison/`, `results/figures/`, and `results/metrics/` (`evaluation_<split>.csv`, `evaluation_summary_<split>.csv`, `runtime_<split>.csv`, `runtime_summary_<split>.csv`). Compact summary tables are saved in `docs/results/`.

On the held-out 69-image `test` split, the full pipeline achieves Pixel Precision `0.1695`, Recall `0.4748`, F1/Dice `0.2289`, IoU `0.1332`, Skeleton Precision `0.4624`, Skeleton Recall `0.6333`, Skeleton F1 `0.5056`, with `0` road-marking overlap pixels and mean post-processing time `18.1 ms/image` (`893.5 ms/image` end-to-end including intermediate exports and overlays).
