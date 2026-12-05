"""Road-marking exclusion masks from RGB images.

The detector separates long lane markings from compact white painted patches.
All thresholds are starting points and should be checked with the generated
overlays on the project's validation images.
"""
from pathlib import Path

import cv2
import numpy as np


DEFAULT_CFG = {
    "yellow": {"h_min": 15, "h_max": 35, "s_min": 100, "v_min": 120},
    "white": {"s_max": 40, "v_min": 200, "max_local_std": 16, "window": 9},
    "min_area": 300,
    "min_length": 150,
    "min_aspect": 3.0,
    "big_area": 30000,
    # Compact-patch limits apply only to bright, low-saturation white candidates.
    "white_patch_min_area": 1200,
    "white_patch_min_long_side": 45,
    "white_patch_min_short_side": 25,
    "white_patch_max_side": 180,
    "white_patch_min_aspect": 1.2,
    "white_patch_max_aspect": 3.5,
    "white_patch_min_fill": 0.72,
    "white_patch_min_solidity": 0.82,
    "dilate_radius": 12,
}


def _cfg(cfg: dict | None) -> dict:
    out = {key: dict(value) if isinstance(value, dict) else value
           for key, value in DEFAULT_CFG.items()}
    if cfg:
        marking_cfg = cfg.get("road_marking", cfg)
        for key, value in marking_cfg.items():
            if isinstance(value, dict) and key in out:
                out[key].update(value)
            else:
                out[key] = value
    return out


def _remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            kept[labels == label] = 1
    return kept


def _keep_marking_shapes(mask: np.ndarray, cfg: dict, allow_white_patches: bool) -> np.ndarray:
    """Keep elongated markings and, for white candidates, solid compact patches."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = np.zeros_like(mask)

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= cfg["big_area"]:
            kept[labels == label] = 1
            continue

        component = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)
        (_, _), (width, height), _ = cv2.minAreaRect(contour)
        long_side = max(width, height)
        short_side = max(min(width, height), 1.0)
        aspect = long_side / short_side

        is_long_marking = (
            long_side >= cfg["min_length"] and aspect >= cfg["min_aspect"]
        )
        if is_long_marking:
            kept[labels == label] = 1
            continue

        if not allow_white_patches:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area > 0 else 0.0
        box_area = max(long_side * short_side, 1.0)
        fill_ratio = area / box_area
        is_compact_white_patch = (
            area >= cfg["white_patch_min_area"]
            and long_side >= cfg["white_patch_min_long_side"]
            and short_side >= cfg["white_patch_min_short_side"]
            and long_side <= cfg["white_patch_max_side"]
            and short_side <= cfg["white_patch_max_side"]
            and cfg["white_patch_min_aspect"] <= aspect <= cfg["white_patch_max_aspect"]
            and fill_ratio >= cfg["white_patch_min_fill"]
            and solidity >= cfg["white_patch_min_solidity"]
        )
        if is_compact_white_patch:
            kept[labels == label] = 1

    return kept

def _close_small_gaps(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def detect_road_marking(rgb: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Return the undilated road-marking mask as uint8 values 0/1."""
    settings = _cfg(cfg)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)

    yellow_cfg = settings["yellow"]
    yellow = (
        (hue >= yellow_cfg["h_min"])
        & (hue <= yellow_cfg["h_max"])
        & (saturation > yellow_cfg["s_min"])
        & (value > yellow_cfg["v_min"])
    ).astype(np.uint8)

    white_cfg = settings["white"]
    value_float = value.astype(np.float32)
    window = int(white_cfg["window"])
    kernel_size = (window, window)
    local_mean = cv2.blur(value_float, kernel_size)
    local_variance = np.maximum(
        cv2.blur(value_float * value_float, kernel_size) - local_mean * local_mean,
        0,
    )
    local_std = np.sqrt(local_variance)
    white = (
        (saturation < white_cfg["s_max"])
        & (local_mean > white_cfg["v_min"])
        & (local_std < white_cfg["max_local_std"])
    ).astype(np.uint8)

    yellow = _remove_small(_close_small_gaps(yellow), int(settings["min_area"]))
    white = _remove_small(_close_small_gaps(white), int(settings["min_area"]))
    yellow = _keep_marking_shapes(yellow, settings, allow_white_patches=False)
    white = _keep_marking_shapes(white, settings, allow_white_patches=True)
    return (yellow | white).astype(np.uint8)


def road_marking_mask(rgb: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Return the exclusion mask after dilation as uint8 values 0/1."""
    settings = _cfg(cfg)
    mask = detect_road_marking(rgb, cfg)
    radius = int(settings["dilate_radius"])
    if radius > 0:
        size = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask, kernel)
    return mask


def apply_exclusion(response: np.ndarray, exclusion: np.ndarray) -> np.ndarray:
    """Zero the response inside a road-marking exclusion mask."""
    if response.shape[:2] != exclusion.shape[:2]:
        raise ValueError("Response map and exclusion mask must have the same height and width")
    return response * (1 - exclusion.astype(response.dtype))


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha: float = 0.45) -> np.ndarray:
    """Overlay a binary mask on an RGB image and return RGB uint8."""
    output = rgb.copy()
    selected = mask.astype(bool)
    color_array = np.asarray(color, dtype=np.float32)
    output[selected] = (
        (1 - alpha) * output[selected].astype(np.float32) + alpha * color_array
    ).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, color, 1)
    return output


def save_overlay(path: str | Path, rgb: np.ndarray, mask: np.ndarray, **kwargs) -> None:
    """Save an RGB overlay, including to Windows paths containing non-ASCII text."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(overlay_mask(rgb, mask, **kwargs), cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(path.suffix or ".png", bgr)
    if not success:
        raise IOError(f"Could not encode overlay image: {path}")
    encoded.tofile(str(path))