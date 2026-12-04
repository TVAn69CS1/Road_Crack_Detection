# Road Crack Detection

## 1. Introduction

A road crack detection and segmentation project
using traditional digital image processing techniques.

## 2. Main Pipeline

1. Road marking exclusion using HSV
2. RGB to LAB / Grayscale
3. Illumination normalization
4. CLAHE enhancement
5. Noise reduction (Median / Bilateral)
6. Feature extraction (Black-hat / Frangi / Sato / Gabor)
7. Response normalization and combination
8. Thresholding (Otsu / Hysteresis)
9. Morphological post-processing
10. Connected component filtering
11. Final crack segmentation mask
12. Evaluation and visualization

## 3. Project Structure

- configs/: Configuration files
- data/: Dataset and ground truth
- src/data/: Dataset loading
- src/preprocessing/: Image preprocessing
- src/detection/: Crack feature extraction and thresholding
- src/postprocessing/: Mask refinement
- src/evaluation/: Evaluation metrics
- experiments/: Experimental comparisons
- results/: Generated outputs
- notebooks/: Exploration
- tests/: Unit tests
- docs/: Documentation

## 4. Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | Dataset and HSV mask |
| Member 2 | Image preprocessing |
| Member 3 | Feature extraction and thresholding |
| Member 4 | Post-processing and evaluation |

All members participate in testing and experiments.

## 5. Installation

```bash
python -m venv .venv
```

Windows activation:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Run

```bash
python -m src.main
```

## 7. Evaluation Metrics

- Precision
- Recall
- F1-score
- Dice Score
- IoU
- Skeleton Precision / Recall / F1
- Processing time

## 8. Experiments

Ablation studies are used to evaluate the contribution
of each processing stage.

## 9. Development Guidelines

- Each member develops an assigned module.
- Use Git branches for separate features.
- Test modules before integration.
- Do not upload large datasets to GitHub.
- Document parameters and experimental results.

## 10. Project Status

Project structure initialized.
