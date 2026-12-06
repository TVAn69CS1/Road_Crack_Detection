"""Run preprocessing and the Module 3 crack-feature/threshold pipeline.

Run at the repository root: ``python -m src.main --split all``.
"""
from __future__ import annotations

import argparse
import csv
import time

import cv2
import numpy as np

from src.data.data_loader import (
    get_path,
    imread_unicode,
    imwrite_unicode,
    list_stems,
    load_config,
    load_image,
    read_split,
)
from src.detection.feature_extraction import extract_features
from src.detection.road_marking_mask import road_marking_mask
from src.detection.thresholding import threshold_feature_map
from src.preprocessing.preprocessing import preprocess_image, save_results


def run(split: str = "all", limit: int | None = None) -> tuple[int, int]:
    cfg = load_config()
    image_dir = get_path("images", cfg)
    output_root = get_path("results", cfg)
    pre_dir = output_root / "intermediate" / "preprocessing"
    feature_dir = output_root / "intermediate" / "features"
    marking_dir = output_root / "masks" / "road_marking"
    binary_root = output_root / "masks" / "initial"
    metric_dir = output_root / "metrics"
    for folder in (pre_dir, feature_dir, marking_dir, binary_root, metric_dir):
        folder.mkdir(parents=True, exist_ok=True)

    if split == "all":
        stems = list_stems(image_dir)
    else:
        stems = read_split(split, cfg)
    if limit is not None:
        stems = stems[:limit]

    rows = []
    failed = 0
    for index, stem in enumerate(stems, 1):
        started = time.perf_counter()
        try:
            rgb = load_image(stem, cfg)
            prepared_path = pre_dir / "clahe_median" / f"{stem}.png"
            prepared = imread_unicode(prepared_path, cv2.IMREAD_GRAYSCALE) if prepared_path.exists() else None
            if prepared is None:
                prepared_results = preprocess_image(rgb, cfg)
                save_results(prepared_results, pre_dir, stem)
                prepared = prepared_results["clahe_median"]

            exclusion = road_marking_mask(rgb, cfg)
            features = extract_features(prepared, cfg, exclusion_mask=exclusion)
            for name, response in features.items():
                feature_out = feature_dir / name
                feature_out.mkdir(parents=True, exist_ok=True)
                imwrite_unicode(feature_out / f"{stem}.png", np.round(response * 255).astype(np.uint8))
            marking_path = marking_dir / f"{stem}.png"
            imwrite_unicode(marking_path, (exclusion * 255).astype(np.uint8))

            masks = threshold_feature_map(features["combined"], cfg, exclusion)
            row = {"image": stem, "road_marking_fraction": float(exclusion.mean())}
            for method, binary in masks.items():
                method_dir = binary_root / method
                method_dir.mkdir(parents=True, exist_ok=True)
                imwrite_unicode(method_dir / f"{stem}.png", (binary * 255).astype(np.uint8))
                row[f"{method}_positive_fraction"] = float(binary.mean())
            row["runtime_seconds"] = time.perf_counter() - started
            rows.append(row)
            if index == 1 or index % 25 == 0 or index == len(stems):
                print(f"[{index}/{len(stems)}] {stem}")
        except Exception as exc:
            failed += 1
            print(f"[ERROR] {stem}: {exc}")

    table = metric_dir / f"module3_{split}_summary.csv"
    fields = sorted({key for row in rows for key in row})
    if rows:
        with table.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Module 3: {len(rows)} processed, {failed} failed; outputs: {output_root}")
    if rows:
        print(f"Per-image summary: {table}")
    return len(rows), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("all", "train", "validation", "test"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run(args.split, args.limit)


if __name__ == "__main__":
    main()
