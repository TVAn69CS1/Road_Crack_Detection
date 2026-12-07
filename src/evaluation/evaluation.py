"""Evaluation metrics, overlay visualizations, and summary tables for crack segmentation."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from src.data.data_loader import imwrite_unicode


DEFAULT_CFG: dict[str, Any] = {
    "skeleton_tolerance": 3,
}


def _settings(cfg: dict | None) -> dict[str, Any]:
    settings = dict(DEFAULT_CFG)
    if cfg:
        settings.update(cfg.get("evaluation", cfg))
    return settings


def _to_bool_2d(mask: np.ndarray, name: str = "mask") -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    return arr.astype(bool)


def compute_pixel_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float | int]:
    """Compute pixel-level Precision, Recall, F1, IoU, and Dice against ground truth."""
    pred = _to_bool_2d(prediction, "prediction")
    truth = _to_bool_2d(ground_truth, "ground_truth")
    if pred.shape != truth.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs ground_truth {truth.shape}")

    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    tn = int(np.count_nonzero(~pred & ~truth))

    if tp + fp + fn == 0:
        precision = recall = f1 = iou = dice = 1.0
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn)
        dice = (2.0 * tp) / (2 * tp + fp + fn)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "dice": float(dice),
        "positive_fraction": float(pred.mean()),
        "gt_fraction": float(truth.mean()),
    }


def compute_skeleton_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    tolerance: int = 3,
) -> dict[str, float | int]:
    """Compute tolerance-based Skeleton Precision, Skeleton Recall, and Skeleton F1."""
    pred = _to_bool_2d(prediction, "prediction")
    truth = _to_bool_2d(ground_truth, "ground_truth")
    if pred.shape != truth.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs ground_truth {truth.shape}")
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")

    pred_skel = skeletonize(pred) if pred.any() else np.zeros_like(pred, dtype=bool)
    truth_skel = skeletonize(truth) if truth.any() else np.zeros_like(truth, dtype=bool)
    pred_count = int(np.count_nonzero(pred_skel))
    truth_count = int(np.count_nonzero(truth_skel))

    if truth_count > 0:
        dist_to_truth = distance_transform_edt(~truth_skel)
        skel_precision = (
            float(np.count_nonzero(pred_skel & (dist_to_truth <= tolerance)) / pred_count)
            if pred_count > 0
            else 0.0
        )
    else:
        skel_precision = 1.0 if pred_count == 0 else 0.0

    if pred_count > 0:
        dist_to_pred = distance_transform_edt(~pred_skel)
        skel_recall = (
            float(np.count_nonzero(truth_skel & (dist_to_pred <= tolerance)) / truth_count)
            if truth_count > 0
            else 0.0
        )
    else:
        skel_recall = 1.0 if truth_count == 0 else 0.0

    skel_f1 = (
        float(2.0 * skel_precision * skel_recall / (skel_precision + skel_recall))
        if (skel_precision + skel_recall) > 0
        else 0.0
    )

    return {
        "skeleton_precision": float(skel_precision),
        "skeleton_recall": float(skel_recall),
        "skeleton_f1": float(skel_f1),
        "pred_skeleton_pixels": pred_count,
        "gt_skeleton_pixels": truth_count,
    }


def evaluate_mask(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    cfg: dict | None = None,
    tolerance: int | None = None,
    exclusion_mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute pixel and skeleton evaluation metrics for one predicted mask."""
    settings = _settings(cfg)
    tol = int(settings["skeleton_tolerance"] if tolerance is None else tolerance)
    metrics: dict[str, float | int] = {}
    metrics.update(compute_pixel_metrics(prediction, ground_truth))
    metrics.update(compute_skeleton_metrics(prediction, ground_truth, tolerance=tol))

    if exclusion_mask is not None:
        excl = _to_bool_2d(exclusion_mask, "exclusion_mask")
        pred = _to_bool_2d(prediction, "prediction")
        if excl.shape != pred.shape:
            raise ValueError("exclusion_mask must match prediction dimensions")
        metrics["marking_overlap_pixels"] = int(np.count_nonzero(pred & excl))
    return metrics


DEFAULT_METRIC_KEYS = (
    "precision",
    "recall",
    "f1",
    "iou",
    "dice",
    "skeleton_precision",
    "skeleton_recall",
    "skeleton_f1",
    "positive_fraction",
)


def aggregate_metrics(
    rows: list[dict[str, Any]],
    metric_keys: Iterable[str] = DEFAULT_METRIC_KEYS,
) -> dict[str, float | int]:
    """Aggregate per-image evaluation rows into mean, std, median, and micro metrics."""
    if not rows:
        return {"count": 0}

    summary: dict[str, float | int] = {"count": len(rows)}
    for key in metric_keys:
        vals = [float(r[key]) for r in rows if key in r and np.isfinite(float(r[key]))]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            summary[f"mean_{key}"] = float(arr.mean())
            summary[f"std_{key}"] = float(arr.std())
            summary[f"median_{key}"] = float(np.median(arr))

    if all(k in rows[0] for k in ("tp", "fp", "fn")):
        tp = sum(int(r["tp"]) for r in rows)
        fp = sum(int(r["fp"]) for r in rows)
        fn = sum(int(r["fn"]) for r in rows)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
        dice = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
        summary["micro_precision"] = float(p)
        summary["micro_recall"] = float(r)
        summary["micro_f1"] = float(f1)
        summary["micro_iou"] = float(iou)
        summary["micro_dice"] = float(dice)

    if "marking_overlap_pixels" in rows[0]:
        summary["total_marking_overlap_pixels"] = sum(int(r["marking_overlap_pixels"]) for r in rows)

    return summary


def create_segmentation_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (255, 50, 50),
    alpha: float = 0.55,
    draw_contours: bool = True,
) -> np.ndarray:
    """Overlay predicted crack segmentation mask on an RGB image (returns RGB uint8)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    binary = _to_bool_2d(mask, "mask")
    if binary.shape != rgb.shape[:2]:
        raise ValueError("mask dimensions must match rgb dimensions")

    out = rgb.copy()
    if binary.any():
        color_arr = np.asarray(color, dtype=np.float32)
        out[binary] = ((1.0 - alpha) * out[binary].astype(np.float32) + alpha * color_arr).astype(np.uint8)
        if draw_contours:
            contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 1)
    return out


def create_diagnostic_overlay(
    rgb: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    exclusion_mask: np.ndarray | None = None,
    alpha: float = 0.65,
) -> np.ndarray:
    """Overlay TP (green), FP (red), FN (blue), and optional road-marking boundary (yellow)."""
    pred = _to_bool_2d(prediction, "prediction")
    truth = _to_bool_2d(ground_truth, "ground_truth")
    if pred.shape != rgb.shape[:2] or truth.shape != rgb.shape[:2]:
        raise ValueError("Masks must match rgb dimensions")

    out = rgb.copy()
    tp = pred & truth
    fp = pred & ~truth
    fn = ~pred & truth

    for region, color in (
        (fn, (60, 140, 255)),
        (fp, (255, 60, 60)),
        (tp, (40, 230, 80)),
    ):
        if region.any():
            c = np.asarray(color, dtype=np.float32)
            out[region] = ((1.0 - alpha) * out[region].astype(np.float32) + alpha * c).astype(np.uint8)

    if exclusion_mask is not None:
        excl = _to_bool_2d(exclusion_mask, "exclusion_mask").astype(np.uint8)
        contours, _ = cv2.findContours(excl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 220, 40), 1)
    return out


def create_comparison_panel(
    rgb: np.ndarray,
    initial_mask: np.ndarray,
    final_mask: np.ndarray,
    ground_truth: np.ndarray | None = None,
    exclusion_mask: np.ndarray | None = None,
    tile_size: int = 256,
) -> np.ndarray:
    """Create a 2x2 comparison panel (RGB | Initial Mask | Final Mask | Overlay)."""
    init_u8 = (_to_bool_2d(initial_mask, "initial_mask").astype(np.uint8)) * 255
    final_u8 = (_to_bool_2d(final_mask, "final_mask").astype(np.uint8)) * 255

    if ground_truth is not None:
        overlay = create_diagnostic_overlay(rgb, final_mask, ground_truth, exclusion_mask)
        overlay_title = "Eval (TP=G, FP=R, FN=B)"
    else:
        overlay = create_segmentation_overlay(rgb, final_mask)
        overlay_title = "Final Overlay"

    tiles = [
        ("Original RGB", rgb),
        ("Initial Mask", cv2.cvtColor(init_u8, cv2.COLOR_GRAY2RGB)),
        ("Final Mask", cv2.cvtColor(final_u8, cv2.COLOR_GRAY2RGB)),
        (overlay_title, overlay),
    ]

    header_h = 22
    panel = np.zeros((2 * (tile_size + header_h), 2 * tile_size, 3), dtype=np.uint8)
    for idx, (title, img) in enumerate(tiles):
        r, c = divmod(idx, 2)
        y = r * (tile_size + header_h)
        x = c * tile_size
        resized = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        panel[y + header_h : y + header_h + tile_size, x : x + tile_size] = resized
        cv2.putText(
            panel,
            title,
            (x + 6, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return panel


def save_overlay_rgb(path: str | Path, rgb_overlay: np.ndarray) -> None:
    """Save an RGB overlay image safely to disk (supports non-ASCII Windows paths)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb_overlay, cv2.COLOR_RGB2BGR)
    if not imwrite_unicode(target, bgr):
        raise IOError(f"Could not save overlay image: {target}")


def save_csv_rows(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    """Write a list of dict rows to a UTF-8-SIG CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
        for row in rows[1:]:
            for k in row.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
    with target.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(path: str | Path, title: str, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    """Write a GitHub-flavored Markdown summary table."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = columns or list(rows[0].keys())
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        formatted = []
        for c in cols:
            val = row.get(c, "")
            if isinstance(val, float):
                formatted.append(f"{val:.4f}")
            else:
                formatted.append(str(val))
        lines.append("| " + " | ".join(formatted) + " |")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
