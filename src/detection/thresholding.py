"""Otsu, hysteresis, absolute, and percentile thresholds for crack responses."""
from __future__ import annotations

import cv2
import numpy as np


DEFAULT_CFG = {
    "method": "otsu",
    "absolute_threshold": 0.35,
    "percentile": 92,
    "low_percentile": 82,
    "high_percentile": 95,
}


def _settings(cfg: dict | None) -> dict:
    settings = dict(DEFAULT_CFG)
    if cfg:
        settings.update(cfg.get("thresholding", cfg))
    return settings


def otsu_threshold(response: np.ndarray) -> np.ndarray:
    """Threshold a normalized float response and return uint8 values 0/1."""
    values = np.clip(np.asarray(response, dtype=np.float32), 0, 1)
    gray = np.round(values * 255).astype(np.uint8)
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary.astype(np.uint8)


def hysteresis_threshold(response: np.ndarray, low: float | None = None,
                         high: float | None = None, low_percentile: float = 82,
                         high_percentile: float = 95,
                         eligible: np.ndarray | None = None) -> np.ndarray:
    """Keep weak pixels connected to at least one strong response pixel."""
    values = np.asarray(response, dtype=np.float32)
    valid = np.ones(values.shape, dtype=bool) if eligible is None else eligible.astype(bool)
    samples = values[valid]
    if samples.size == 0:
        return np.zeros(values.shape, np.uint8)
    low_value = float(np.percentile(samples, low_percentile)) if low is None else float(low)
    high_value = float(np.percentile(samples, high_percentile)) if high is None else float(high)
    if high_value < low_value:
        raise ValueError("Hysteresis high threshold must be >= low threshold")
    weak = ((values >= low_value) & valid).astype(np.uint8)
    strong = (values >= high_value) & valid
    count, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return keep[labels].astype(np.uint8)


def threshold_response(response: np.ndarray, method: str = "otsu",
                       cfg: dict | None = None,
                       exclusion_mask: np.ndarray | None = None) -> np.ndarray:
    """Threshold a feature map; output is a binary uint8 mask with values 0/1."""
    settings = _settings(cfg)
    method = method.lower()
    values = np.asarray(response, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("response must be a 2D map")
    eligible = np.ones(values.shape, dtype=bool)
    if exclusion_mask is not None:
        if exclusion_mask.shape != values.shape:
            raise ValueError("Exclusion mask must match response dimensions")
        eligible &= ~exclusion_mask.astype(bool)

    if method == "otsu":
        result = otsu_threshold(values)
    elif method == "hysteresis":
        result = hysteresis_threshold(
            values,
            low_percentile=float(settings["low_percentile"]),
            high_percentile=float(settings["high_percentile"]),
            eligible=eligible,
        )
    elif method == "absolute":
        threshold = float(settings["absolute_threshold"])
        if not 0 <= threshold <= 1:
            raise ValueError("absolute_threshold must be in [0, 1]")
        result = (values >= threshold).astype(np.uint8)
    elif method == "percentile":
        percentile = float(settings["percentile"])
        if not 0 <= percentile <= 100:
            raise ValueError("percentile must be in [0, 100]")
        samples = values[eligible]
        threshold = float(np.percentile(samples, percentile)) if samples.size else 1.1
        result = (values >= threshold).astype(np.uint8)
    else:
        raise ValueError(f"Unknown threshold method: {method}")

    result[~eligible] = 0
    return result.astype(np.uint8)


def threshold_feature_map(response: np.ndarray, cfg: dict | None = None,
                          exclusion_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return all requested threshold experiments and any configured method."""
    settings = _settings(cfg)
    methods = ["otsu", "hysteresis", "absolute", "percentile"]
    configured = str(settings.get("method", "otsu")).lower()
    if configured not in methods:
        methods.append(configured)
    return {method: threshold_response(response, method, settings, exclusion_mask)
            for method in methods}
