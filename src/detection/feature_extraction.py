"""Road-crack feature maps: Black-hat, Frangi, and multi-orientation Gabor."""
from __future__ import annotations

import cv2
import numpy as np

from src.detection.road_marking_mask import apply_exclusion, road_marking_mask


DEFAULT_CFG = {
    "blackhat_kernel": 19,
    "frangi_sigma_min": 1,
    "frangi_sigma_max": 3,
    "blackhat_weight": 0.4,
    "frangi_weight": 0.6,
    "gabor_kernel": 21,
    "gabor_sigma": 4.0,
    "gabor_wavelength": 10.0,
    "gabor_gamma": 0.5,
    "gabor_angles": [0, 45, 90, 135],
}


def _settings(cfg: dict | None) -> dict:
    settings = dict(DEFAULT_CFG)
    if cfg:
        settings.update(cfg.get("detection", cfg))
    return settings


def normalize_response(response: np.ndarray, low_percentile: float = 1,
                       high_percentile: float = 99) -> np.ndarray:
    """Robustly scale a response map into [0, 1]."""
    values = np.asarray(response, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Feature response must be a 2D map")
    low, high = np.percentile(values, [low_percentile, high_percentile])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros(values.shape, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def blackhat_response(gray: np.ndarray, kernel_size: int = 19) -> np.ndarray:
    """Morphological Black-hat highlights dark structures on a bright surface."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("blackhat kernel_size must be odd and >= 3")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    return normalize_response(response)


def frangi_response(gray: np.ndarray, sigma_min: float = 1,
                    sigma_max: float = 3) -> np.ndarray:
    """Vesselness response for dark, line-like cracks at multiple scales."""
    if sigma_min <= 0 or sigma_max < sigma_min:
        raise ValueError("Require 0 < sigma_min <= sigma_max")
    try:
        from skimage.filters import frangi
    except ImportError as exc:
        raise RuntimeError("Frangi needs scikit-image; install requirements.txt") from exc
    image = gray.astype(np.float32) / 255.0
    sigmas = np.arange(float(sigma_min), float(sigma_max) + 0.001, 1.0)
    response = frangi(image, sigmas=sigmas, black_ridges=True)
    return normalize_response(response)


def gabor_response(gray: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Maximum absolute Gabor response over the configured orientations."""
    settings = _settings(cfg)
    size = int(settings["gabor_kernel"])
    if size < 3 or size % 2 == 0:
        raise ValueError("gabor_kernel must be odd and >= 3")
    image = gray.astype(np.float32) / 255.0
    responses = []
    for angle in settings["gabor_angles"]:
        kernel = cv2.getGaborKernel(
            (size, size), float(settings["gabor_sigma"]), np.deg2rad(float(angle)),
            float(settings["gabor_wavelength"]), float(settings["gabor_gamma"]), 0,
            ktype=cv2.CV_32F,
        )
        kernel /= max(float(np.sum(np.abs(kernel))), 1e-8)
        responses.append(np.abs(cv2.filter2D(image, cv2.CV_32F, kernel)))
    return normalize_response(np.maximum.reduce(responses))


def extract_features(gray: np.ndarray, cfg: dict | None = None,
                     rgb: np.ndarray | None = None,
                     exclusion_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return normalized feature maps and the combined 0.4*Black-hat+0.6*Frangi map.

    ``gray`` is the preprocessed 8-bit L-channel image. Give either ``rgb`` or
    ``exclusion_mask`` to remove road markings from all returned maps.
    """
    settings = _settings(cfg)
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("gray must be a 2D uint8 image")
    blackhat = blackhat_response(gray, int(settings["blackhat_kernel"]))
    frangi = frangi_response(gray, float(settings["frangi_sigma_min"]),
                             float(settings["frangi_sigma_max"]))
    gabor = gabor_response(gray, settings)
    weights = float(settings["blackhat_weight"]), float(settings["frangi_weight"])
    if min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("Black-hat/Frangi weights must be non-negative with positive sum")
    combined = (weights[0] * blackhat + weights[1] * frangi) / sum(weights)
    combined = np.clip(combined, 0, 1).astype(np.float32)

    if exclusion_mask is None and rgb is not None:
        exclusion_mask = road_marking_mask(rgb, cfg)
    if exclusion_mask is not None:
        exclusion_mask = np.asarray(exclusion_mask)
        if exclusion_mask.shape != gray.shape:
            raise ValueError("Exclusion mask must match gray image dimensions")
        exclusion = exclusion_mask.astype(bool)
        blackhat[exclusion] = frangi[exclusion] = gabor[exclusion] = combined[exclusion] = 0
    return {"blackhat": blackhat, "frangi": frangi, "gabor": gabor,
            "combined": combined}
