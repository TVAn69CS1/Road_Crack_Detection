"""Post-processing for binary crack masks: closing, skeleton filtering, and marking re-check.

Pipeline stages implemented for Module 4:
1. Morphological Closing with a 3x3 structuring element to bridge tiny gaps.
2. Skeletonization to extract 1-pixel crack centerlines.
3. Connected-component measurement of skeleton length and slenderness.
4. Filtering of noisy / non-slender components.
5. Restoring the accepted components' mask (preserving original crack width).
6. Re-applying the HSV road-marking exclusion mask to prevent boundary leakage.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from src.detection.road_marking_mask import apply_exclusion


DEFAULT_CFG: dict[str, Any] = {
    "closing_kernel": 3,
    "closing_shape": "ellipse",
    "skeleton_length_threshold": 25,
    "min_slenderness": 3.5,
    "min_area": 0,
    "max_mean_width": None,
    "restore_original": True,
}


def _settings(cfg: dict | None) -> dict[str, Any]:
    settings = dict(DEFAULT_CFG)
    if cfg:
        settings.update(cfg.get("postprocessing", cfg))
    return settings


def _to_binary_uint8(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError("Mask must be a 2D array")
    return (arr > 0).astype(np.uint8)


def morphological_closing(
    mask: np.ndarray,
    kernel_size: int = 3,
    shape: str = "ellipse",
) -> np.ndarray:
    """Apply morphological closing to bridge small discontinuities in crack masks."""
    binary = _to_binary_uint8(mask)
    size = int(kernel_size)
    if size <= 1:
        return binary
    if size % 2 == 0:
        raise ValueError("closing_kernel must be an odd integer >= 1")
    shape_map = {
        "ellipse": cv2.MORPH_ELLIPSE,
        "rect": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
    }
    morph_shape = shape_map.get(shape.lower())
    if morph_shape is None:
        raise ValueError(f"Unsupported closing_shape: {shape}")
    kernel = cv2.getStructuringElement(morph_shape, (size, size))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel).astype(np.uint8)


def compute_skeleton(mask: np.ndarray) -> np.ndarray:
    """Compute the 1-pixel topological skeleton of a binary mask (uint8 0/1)."""
    binary = _to_binary_uint8(mask)
    if not binary.any():
        return np.zeros_like(binary, dtype=np.uint8)
    return skeletonize(binary.astype(bool)).astype(np.uint8)


def _component_aspect_ratio(component_roi: np.ndarray) -> float:
    """Compute minAreaRect long/short ratio for an isolated binary ROI."""
    contours, _ = cv2.findContours(component_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 1.0
    contour = max(contours, key=cv2.contourArea)
    (_, _), (width, height), _ = cv2.minAreaRect(contour)
    long_side = max(width, height, 1.0)
    short_side = max(min(width, height), 1.0)
    return float(long_side / short_side)


def analyze_components(
    mask: np.ndarray,
    skeleton: np.ndarray | None = None,
    compute_aspect: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Measure skeleton length and slenderness for each 8-connected component.

    Slenderness is defined as ``skeleton_length / mean_width`` where
    ``mean_width = area / skeleton_length`` (equivalently ``skeleton_length**2 / area``).
    This stays large for thin curved or branched cracks while remaining small
    for compact blobs and patches.
    """
    binary = _to_binary_uint8(mask)
    if skeleton is None:
        skeleton = compute_skeleton(binary)
    else:
        skeleton = _to_binary_uint8(skeleton)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components: list[dict[str, Any]] = []
    if num_labels <= 1:
        return labels, components

    skel_labels = labels[skeleton > 0]
    skel_counts = np.bincount(skel_labels, minlength=num_labels)

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        skel_len = int(skel_counts[label])
        mean_width = float(area / max(skel_len, 1))
        slenderness = float(skel_len / max(mean_width, 1e-6))

        comp_info: dict[str, Any] = {
            "label": label,
            "area": area,
            "bbox": (x, y, w, h),
            "skeleton_length": skel_len,
            "mean_width": mean_width,
            "slenderness": slenderness,
        }
        if compute_aspect:
            roi = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
            comp_info["aspect_ratio"] = _component_aspect_ratio(roi)
        components.append(comp_info)

    return labels, components


def filter_components(
    labels: np.ndarray,
    components: list[dict[str, Any]],
    min_skeleton_length: int = 25,
    min_slenderness: float = 3.5,
    min_area: int = 0,
    max_mean_width: float | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Filter connected components by skeleton length, slenderness, and optional width/area."""
    keep = np.zeros(int(labels.max()) + 1, dtype=bool)
    evaluated: list[dict[str, Any]] = []

    for comp in components:
        reasons = []
        if comp["skeleton_length"] < min_skeleton_length:
            reasons.append("short_skeleton")
        if comp["slenderness"] < min_slenderness:
            reasons.append("low_slenderness")
        if min_area > 0 and comp["area"] < min_area:
            reasons.append("small_area")
        if max_mean_width is not None and comp["mean_width"] > max_mean_width:
            reasons.append("too_wide")

        accepted = len(reasons) == 0
        if accepted:
            keep[comp["label"]] = True

        item = dict(comp)
        item["accepted"] = accepted
        item["reject_reason"] = ",".join(reasons)
        evaluated.append(item)

    accepted_mask = keep[labels].astype(np.uint8)
    return accepted_mask, evaluated


def postprocess_mask(
    binary_mask: np.ndarray,
    cfg: dict | None = None,
    exclusion_mask: np.ndarray | None = None,
    return_details: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Run full Module 4 post-processing on an initial binary crack mask.

    Args:
        binary_mask: Initial 2D binary crack mask (0/1 or 0/255).
        cfg: Full config dict (with ``postprocessing`` section) or flat postprocessing dict.
        exclusion_mask: Optional road-marking exclusion mask (1 = excluded region).
        return_details: If True, return intermediate masks and component statistics.
    """
    settings = _settings(cfg)
    original = _to_binary_uint8(binary_mask)

    if exclusion_mask is not None:
        excl = _to_binary_uint8(exclusion_mask)
        if excl.shape != original.shape:
            raise ValueError("Exclusion mask must match binary_mask dimensions")
    else:
        excl = None

    closed = morphological_closing(
        original,
        kernel_size=int(settings["closing_kernel"]),
        shape=str(settings.get("closing_shape", "ellipse")),
    )
    skeleton = compute_skeleton(closed)
    labels, components = analyze_components(closed, skeleton=skeleton)
    accepted_region, evaluated_components = filter_components(
        labels,
        components,
        min_skeleton_length=int(settings["skeleton_length_threshold"]),
        min_slenderness=float(settings["min_slenderness"]),
        min_area=int(settings.get("min_area", 0)),
        max_mean_width=settings.get("max_mean_width"),
    )

    if settings.get("restore_original", True):
        restored = (original & accepted_region).astype(np.uint8)
    else:
        restored = accepted_region

    removed_marking_pixels = 0
    if excl is not None:
        removed_marking_pixels = int(np.count_nonzero(restored & excl))
        final_mask = apply_exclusion(restored, excl).astype(np.uint8)
    else:
        final_mask = restored

    if not return_details:
        return final_mask

    final_skeleton = compute_skeleton(final_mask)
    accepted_count = sum(1 for item in evaluated_components if item["accepted"])
    return {
        "final_mask": final_mask,
        "closed_mask": closed,
        "skeleton": skeleton,
        "final_skeleton": final_skeleton,
        "accepted_region": accepted_region,
        "components": evaluated_components,
        "summary": {
            "total_components": len(evaluated_components),
            "accepted_components": accepted_count,
            "rejected_components": len(evaluated_components) - accepted_count,
            "initial_positive_pixels": int(np.count_nonzero(original)),
            "closed_positive_pixels": int(np.count_nonzero(closed)),
            "final_positive_pixels": int(np.count_nonzero(final_mask)),
            "removed_marking_pixels": removed_marking_pixels,
        },
    }
