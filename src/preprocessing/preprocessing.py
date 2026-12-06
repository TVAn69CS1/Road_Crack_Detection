"""Preprocess road images using an RGB input contract.

The primary pipeline uses the L channel from CIE LAB, illumination
normalization, CLAHE, and parallel Median/Bilateral denoising branches. Run
from the repository root with ``python -m src.preprocessing.preprocessing``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.data.data_loader import (
    get_path,
    imwrite_unicode,
    list_stems,
    load_config,
    load_image,
    load_mask,
)


def _preprocessing_cfg(cfg: dict | None = None) -> dict:
    defaults = {
        "gaussian_sigma": 25,
        "clahe_clip_limit": 2.0,
        "clahe_grid_size": 8,
        "median_kernel": 3,
        "bilateral_d": 5,
        "bilateral_sigma_color": 50,
        "bilateral_sigma_space": 50,
    }
    if cfg:
        defaults.update(cfg.get("preprocessing", cfg))
    return defaults


def convert_to_lab(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert an RGB uint8 image to LAB and return (LAB, L channel)."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3)")
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    return lab, lab[:, :, 0]


def convert_to_gray(image_rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image to grayscale for a comparison baseline."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3)")
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def normalize_illumination(image: np.ndarray, sigma: float = 25) -> np.ndarray:
    """Flatten slow illumination changes while retaining local crack contrast."""
    if sigma <= 0:
        raise ValueError("sigma must be greater than zero")
    background = cv2.GaussianBlur(image, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    normalized = image.astype(np.float32) - background.astype(np.float32) + float(background.mean())
    return np.clip(normalized, 0, 255).astype(np.uint8)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0,
                tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    return clahe.apply(image)


def apply_median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Median kernel_size must be an odd integer >= 3")
    return cv2.medianBlur(image, int(kernel_size))


def apply_bilateral_filter(image: np.ndarray, d: int = 5,
                           sigma_color: float = 50,
                           sigma_space: float = 50) -> np.ndarray:
    return cv2.bilateralFilter(image, int(d), float(sigma_color), float(sigma_space))


def preprocess_image(image_rgb: np.ndarray, cfg: dict | None = None) -> dict[str, np.ndarray]:
    """Return intermediate images; input and retained color image are RGB."""
    settings = _preprocessing_cfg(cfg)
    lab, lab_l = convert_to_lab(image_rgb)
    gray = convert_to_gray(image_rgb)
    normalized = normalize_illumination(lab_l, settings["gaussian_sigma"])
    clahe = apply_clahe(
        normalized,
        settings["clahe_clip_limit"],
        (int(settings["clahe_grid_size"]), int(settings["clahe_grid_size"])),
    )

    # Both filters receive the same normalized L-channel input for a fair comparison.
    median = apply_median_filter(normalized, settings["median_kernel"])
    bilateral = apply_bilateral_filter(
        normalized,
        settings["bilateral_d"],
        settings["bilateral_sigma_color"],
        settings["bilateral_sigma_space"],
    )
    return {
        "original_rgb": image_rgb,
        "lab_l": lab_l,
        "gray": gray,
        "normalized": normalized,
        "clahe": clahe,
        "median": median,
        "bilateral": bilateral,
        "clahe_median": apply_clahe( median, settings["clahe_clip_limit"],
                                      (int(settings["clahe_grid_size"]), int(settings["clahe_grid_size"]))),
        "clahe_bilateral": apply_clahe(bilateral, settings["clahe_clip_limit"],
                                        (int(settings["clahe_grid_size"]), int(settings["clahe_grid_size"]))),
    }


def crack_background_contrast(image: np.ndarray, crack_mask: np.ndarray) -> float:
    """Measure GT crack/background brightness gap; larger is clearer separation."""
    crack = crack_mask.astype(bool)
    if not crack.any():
        return float("nan")
    margin = cv2.dilate(crack.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(bool)
    background = ~margin
    if not background.any():
        return float("nan")
    # Cracks should be darker than nearby pavement, so positive is better.
    return float(image[background].mean() - image[crack].mean())


def _comparison_sheet(results: dict[str, np.ndarray], size: int = 256) -> np.ndarray:
    stages = ("original_rgb", "gray", "lab_l", "normalized", "clahe",
              "median", "bilateral", "clahe_median", "clahe_bilateral")
    cols, rows = 3, 3
    sheet = np.zeros((rows * (size + 24), cols * size, 3), dtype=np.uint8)
    for i, name in enumerate(stages):
        image = results[name]
        if image.ndim == 2:
            tile = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            tile = image.copy()
        tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA)
        row, col = divmod(i, cols)
        y, x = row * (size + 24), col * size
        sheet[y:y + size, x:x + size] = tile
        cv2.putText(sheet, name, (x + 4, y + size + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return sheet


def save_results(results: dict[str, np.ndarray], output_dir: Path,
                 image_stem: str) -> None:
    for name, image in results.items():
        stage_dir = output_dir / name
        stage_dir.mkdir(parents=True, exist_ok=True)
        to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if name == "original_rgb" else image
        if not imwrite_unicode(stage_dir / f"{image_stem}.png", to_save):
            raise IOError(f"Could not save {name} for {image_stem}")
    compare_dir = output_dir / "comparison"
    compare_dir.mkdir(parents=True, exist_ok=True)
    if not imwrite_unicode(compare_dir / f"{image_stem}.png", _comparison_sheet(results)):
        raise IOError(f"Could not save comparison for {image_stem}")


def process_dataset(output_dir: Path | None = None, limit: int | None = None) -> tuple[int, int]:
    cfg = load_config()
    stems = sorted(set(list_stems(get_path("images", cfg))) & set(list_stems(get_path("masks", cfg))))
    if limit is not None:
        stems = stems[:limit]
    output_dir = output_dir or (get_path("results", cfg) / "intermediate" / "preprocessing")
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, str | float]] = []
    failed = 0
    for index, stem in enumerate(stems, start=1):
        try:
            image = load_image(stem, cfg)
            mask = load_mask(stem, cfg)
            results = preprocess_image(image, cfg)
            save_results(results, output_dir, stem)
            row: dict[str, str | float] = {"image": stem}
            for name in ("normalized", "clahe", "median", "bilateral", "clahe_median", "clahe_bilateral"):
                row[f"{name}_crack_contrast"] = crack_background_contrast(results[name], mask)
            metric_rows.append(row)
            if index == 1 or index % 50 == 0 or index == len(stems):
                print(f"[{index}/{len(stems)}] {stem}")
        except Exception as exc:
            failed += 1
            print(f"[ERROR] {stem}: {exc}")

    metric_path = output_dir / "preprocessing_contrast.csv"
    fields = ["image"] + [f"{name}_crack_contrast" for name in
                           ("normalized", "clahe", "median", "bilateral", "clahe_median", "clahe_bilateral")]
    with metric_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metric_rows)
    summary_path = output_dir / "preprocessing_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "mean_crack_background_contrast", "median_crack_background_contrast"])
        for col in fields[1:]:
            values = np.asarray([r[col] for r in metric_rows], dtype=np.float64)
            values = values[np.isfinite(values)]
            writer.writerow([col.removesuffix("_crack_contrast"),
                             float(values.mean()) if values.size else "",
                             float(np.median(values)) if values.size else ""])
    print(f"Done: {len(metric_rows)} processed, {failed} failed. Output: {output_dir}")
    print(f"Contrast tables: {metric_path.name}, {summary_path.name}")
    return len(metric_rows), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N image pairs")
    args = parser.parse_args()
    process_dataset(args.output, args.limit)


if __name__ == "__main__":
    main()
