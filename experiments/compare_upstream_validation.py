"""Compare An/Nguyen options on validation data against crack ground truth.

Run from the repository root with ``python -X utf8 -m experiments.compare_upstream_validation``.
The test split is intentionally not read by this experiment.
"""
from __future__ import annotations

import csv

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from src.data.data_loader import (
    get_path, imread_unicode, load_config, load_image, load_mask, read_split,
)
from src.detection.feature_extraction import extract_features
from src.detection.road_marking_mask import road_marking_mask
from src.detection.thresholding import threshold_response


PREPROCESSING = ("clahe_median", "clahe_bilateral")
FEATURES = ("blackhat", "frangi", "gabor", "combined")
THRESHOLDS = ("otsu", "hysteresis", "absolute", "percentile")


def _scores(prediction: np.ndarray, target: np.ndarray, tolerance: int) -> dict[str, float]:
    pred = prediction.astype(bool)
    truth = target.astype(bool)
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0

    pred_skel = skeletonize(pred)
    truth_skel = skeletonize(truth)
    if truth_skel.any():
        dist_to_truth = distance_transform_edt(~truth_skel)
        skel_precision = float(np.count_nonzero(pred_skel & (dist_to_truth <= tolerance)) / max(pred_skel.sum(), 1))
    else:
        skel_precision = float(not pred_skel.any())
    if pred_skel.any():
        dist_to_pred = distance_transform_edt(~pred_skel)
        skel_recall = float(np.count_nonzero(truth_skel & (dist_to_pred <= tolerance)) / max(truth_skel.sum(), 1))
    else:
        skel_recall = float(not truth_skel.any())
    skel_f1 = (2 * skel_precision * skel_recall / (skel_precision + skel_recall)
               if skel_precision + skel_recall else 0.0)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "dice": dice,
        "skeleton_precision": skel_precision,
        "skeleton_recall": skel_recall,
        "skeleton_f1": skel_f1,
        "positive_fraction": float(pred.mean()),
    }


def main() -> None:
    cfg = load_config()
    root = get_path("results", cfg)
    pre_dir = root / "intermediate" / "preprocessing"
    stems = read_split("validation", cfg)
    tolerance = int(cfg.get("evaluation", {}).get("skeleton_tolerance", 3))
    per_image: dict[tuple[str, str, str], list[dict[str, float]]] = {}

    for index, stem in enumerate(stems, 1):
        rgb = load_image(stem, cfg)
        target = load_mask(stem, cfg).astype(bool)
        exclusion = road_marking_mask(rgb, cfg).astype(bool)
        for prep in PREPROCESSING:
            image_path = pre_dir / prep / f"{stem}.png"
            gray = imread_unicode(image_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Preprocessed image missing or unreadable: {image_path}")
            maps = extract_features(gray, cfg, exclusion_mask=exclusion)
            for feature_name in FEATURES:
                for threshold_name in THRESHOLDS:
                    pred = threshold_response(maps[feature_name], threshold_name, cfg, exclusion)
                    key = (prep, feature_name, threshold_name)
                    per_image.setdefault(key, []).append(_scores(pred, target, tolerance))
        if index == 1 or index % 10 == 0 or index == len(stems):
            print(f"[{index}/{len(stems)}] {stem}")

    rows = []
    for (prep, feature, threshold), image_scores in per_image.items():
        row = {"preprocessing": prep, "feature": feature, "threshold": threshold,
               "validation_images": len(image_scores)}
        for metric in image_scores[0]:
            row[f"mean_{metric}"] = float(np.mean([item[metric] for item in image_scores]))
        rows.append(row)
    rows.sort(key=lambda row: row["mean_skeleton_f1"], reverse=True)

    output = get_path("results", cfg) / "metrics" / "upstream_validation_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Validation options ranked by mean Skeleton F1 (tolerance={tolerance}px):")
    for row in rows[:10]:
        print("{preprocessing:16s} {feature:9s} {threshold:10s} "
              "SkelF1={mean_skeleton_f1:.4f} F1={mean_f1:.4f} "
              "IoU={mean_iou:.4f} P={mean_precision:.4f} R={mean_recall:.4f} "
              "positive={mean_positive_fraction:.2%}".format(**row))

    print("\nAn comparison with a fixed combined+Otsu detector:")
    for prep in PREPROCESSING:
        row = next(item for item in rows if item["preprocessing"] == prep
                   and item["feature"] == "combined" and item["threshold"] == "otsu")
        print(f"{prep:16s} SkelF1={row['mean_skeleton_f1']:.4f} "
              f"F1={row['mean_f1']:.4f} IoU={row['mean_iou']:.4f}")
    print(f"Saved comparison: {output}")


if __name__ == "__main__":
    main()
