"""Run the full integrated Road Crack Detection pipeline (Modules 1 to 4)."""
from __future__ import annotations

import argparse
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
    load_mask,
    read_split,
)
from src.detection.feature_extraction import extract_features
from src.detection.road_marking_mask import road_marking_mask
from src.detection.thresholding import threshold_feature_map
from src.evaluation.evaluation import (
    aggregate_metrics,
    create_comparison_panel,
    create_segmentation_overlay,
    evaluate_mask,
    save_csv_rows,
    save_overlay_rgb,
)
from src.postprocessing.postprocessing import postprocess_mask
from src.preprocessing.preprocessing import preprocess_image, save_results


def _runtime_summary(runtime_rows: list[dict]) -> list[dict]:
    stages = [
        ("road_marking_ms", "Module 1: Road Marking Mask (HSV)"),
        ("preprocessing_ms", "Module 2: Preprocessing (LAB + Norm + CLAHE + Filter)"),
        ("feature_extraction_ms", "Module 3: Feature Extraction (Black-hat/Frangi/Gabor)"),
        ("thresholding_ms", "Module 3: Thresholding"),
        ("postprocessing_ms", "Module 4: Post-processing (Closing + Skeleton Filter)"),
        ("evaluation_ms", "Module 4: Evaluation & Overlay"),
        ("total_pipeline_ms", "Total Pipeline (End-to-End)"),
    ]
    summary = []
    for key, label in stages:
        vals = np.asarray([float(r[key]) for r in runtime_rows if key in r], dtype=np.float64)
        if vals.size == 0:
            continue
        summary.append({
            "stage": label,
            "images": int(vals.size),
            "mean_ms": float(vals.mean()),
            "std_ms": float(vals.std()),
            "median_ms": float(np.median(vals)),
            "min_ms": float(vals.min()),
            "max_ms": float(vals.max()),
            "total_seconds": float(vals.sum() / 1000.0),
        })
    return summary


def run(
    split: str = "all",
    limit: int | None = None,
    recompute_preprocessing: bool = False,
    save_intermediates: bool = True,
) -> tuple[int, int]:
    cfg = load_config()
    image_dir = get_path("images", cfg)
    output_root = get_path("results", cfg)

    pre_dir = output_root / "intermediate" / "preprocessing"
    feature_dir = output_root / "intermediate" / "features"
    marking_dir = output_root / "masks" / "road_marking"
    initial_root = output_root / "masks" / "initial"
    final_dir = output_root / "masks" / "final"
    overlay_final_dir = output_root / "overlays" / "final"
    overlay_cmp_dir = output_root / "overlays" / "comparison"
    metric_dir = output_root / "metrics"

    for folder in (
        pre_dir,
        feature_dir,
        marking_dir,
        initial_root,
        final_dir,
        overlay_final_dir,
        overlay_cmp_dir,
        metric_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    stems = list_stems(image_dir) if split == "all" else read_split(split, cfg)
    if limit is not None:
        stems = stems[:limit]

    prep_branch = str(cfg.get("preprocessing", {}).get("active_branch", "clahe_bilateral"))
    feature_name = str(cfg.get("detection", {}).get("active_feature", "blackhat"))
    threshold_method = str(cfg.get("thresholding", {}).get("method", "percentile")).lower()

    module3_rows = []
    eval_rows = []
    runtime_rows = []
    failed = 0

    for index, stem in enumerate(stems, 1):
        t_pipeline_start = time.perf_counter()
        try:
            rgb = load_image(stem, cfg)

            # Module 1: Road-marking exclusion mask (HSV)
            t0 = time.perf_counter()
            exclusion = road_marking_mask(rgb, cfg)
            t_marking = (time.perf_counter() - t0) * 1000.0

            # Module 2: Preprocessing (always timed accurately; optionally re-use saved PNGs)
            t0 = time.perf_counter()
            prepared_path = pre_dir / prep_branch / f"{stem}.png"
            prepared = (
                None
                if recompute_preprocessing or not prepared_path.exists()
                else imread_unicode(prepared_path, cv2.IMREAD_GRAYSCALE)
            )
            if prepared is None:
                prepared_results = preprocess_image(rgb, cfg)
                if save_intermediates:
                    save_results(prepared_results, pre_dir, stem)
                prepared = prepared_results[prep_branch]
            t_pre = (time.perf_counter() - t0) * 1000.0

            # Module 3a: Feature extraction
            t0 = time.perf_counter()
            features = extract_features(prepared, cfg, exclusion_mask=exclusion)
            t_feat = (time.perf_counter() - t0) * 1000.0

            if save_intermediates:
                for name, response in features.items():
                    f_out = feature_dir / name
                    f_out.mkdir(parents=True, exist_ok=True)
                    imwrite_unicode(f_out / f"{stem}.png", np.round(response * 255).astype(np.uint8))
                imwrite_unicode(marking_dir / f"{stem}.png", (exclusion * 255).astype(np.uint8))

            # Module 3b: Thresholding
            t0 = time.perf_counter()
            masks = threshold_feature_map(features[feature_name], cfg, exclusion)
            initial_mask = masks[threshold_method]
            t_thresh = (time.perf_counter() - t0) * 1000.0

            if save_intermediates:
                for method, binary in masks.items():
                    m_dir = initial_root / method
                    m_dir.mkdir(parents=True, exist_ok=True)
                    imwrite_unicode(m_dir / f"{stem}.png", (binary * 255).astype(np.uint8))

            # Module 4a: Post-processing
            t0 = time.perf_counter()
            pp_details = postprocess_mask(initial_mask, cfg, exclusion_mask=exclusion, return_details=True)
            final_mask = pp_details["final_mask"]
            t_post = (time.perf_counter() - t0) * 1000.0

            imwrite_unicode(final_dir / f"{stem}.png", (final_mask * 255).astype(np.uint8))

            # Module 4b: Evaluation against Ground Truth & Overlays
            t0 = time.perf_counter()
            try:
                gt_mask = load_mask(stem, cfg)
            except FileNotFoundError:
                gt_mask = None

            seg_overlay = create_segmentation_overlay(rgb, final_mask)
            save_overlay_rgb(overlay_final_dir / f"{stem}.png", seg_overlay)

            cmp_panel = create_comparison_panel(
                rgb,
                initial_mask,
                final_mask,
                ground_truth=gt_mask,
                exclusion_mask=exclusion,
            )
            save_overlay_rgb(overlay_cmp_dir / f"{stem}.png", cmp_panel)

            if gt_mask is not None:
                metrics = evaluate_mask(final_mask, gt_mask, cfg, exclusion_mask=exclusion)
                metrics["image"] = stem
                metrics["total_components"] = pp_details["summary"]["total_components"]
                metrics["accepted_components"] = pp_details["summary"]["accepted_components"]
                metrics["removed_marking_pixels"] = pp_details["summary"]["removed_marking_pixels"]
                eval_rows.append(metrics)
            t_eval = (time.perf_counter() - t0) * 1000.0

            t_total = (time.perf_counter() - t_pipeline_start) * 1000.0

            m3_row = {
                "image": stem,
                "road_marking_fraction": float(exclusion.mean()),
                "final_positive_fraction": float(final_mask.mean()),
                "runtime_seconds": t_total / 1000.0,
            }
            for method, binary in masks.items():
                m3_row[f"{method}_positive_fraction"] = float(binary.mean())
            module3_rows.append(m3_row)

            runtime_rows.append({
                "image": stem,
                "road_marking_ms": t_marking,
                "preprocessing_ms": t_pre,
                "feature_extraction_ms": t_feat,
                "thresholding_ms": t_thresh,
                "postprocessing_ms": t_post,
                "evaluation_ms": t_eval,
                "core_inference_ms": t_marking + t_pre + t_feat + t_thresh + t_post,
                "total_pipeline_ms": t_total,
            })

            if index == 1 or index % 25 == 0 or index == len(stems):
                print(f"[{index}/{len(stems)}] {stem}")
        except Exception as exc:
            failed += 1
            print(f"[ERROR] {stem}: {exc}")

    if module3_rows:
        save_csv_rows(metric_dir / f"module3_{split}_summary.csv", module3_rows)

    if eval_rows:
        eval_csv = metric_dir / f"evaluation_{split}.csv"
        save_csv_rows(eval_csv, eval_rows)
        agg = aggregate_metrics(eval_rows)
        agg["split"] = split
        agg["preprocessing"] = prep_branch
        agg["feature"] = feature_name
        agg["threshold"] = threshold_method
        save_csv_rows(metric_dir / f"evaluation_summary_{split}.csv", [agg])
        print(
            f"Evaluation ({split}, n={agg['count']}): "
            f"P={agg['mean_precision']:.4f} R={agg['mean_recall']:.4f} "
            f"F1={agg['mean_f1']:.4f} IoU={agg['mean_iou']:.4f} Dice={agg['mean_dice']:.4f} | "
            f"SkelP={agg['mean_skeleton_precision']:.4f} "
            f"SkelR={agg['mean_skeleton_recall']:.4f} SkelF1={agg['mean_skeleton_f1']:.4f} | "
            f"MarkingLeakage={agg.get('total_marking_overlap_pixels', 0)} px"
        )

    if runtime_rows:
        save_csv_rows(metric_dir / f"runtime_{split}.csv", runtime_rows)
        rt_summary = _runtime_summary(runtime_rows)
        save_csv_rows(metric_dir / f"runtime_summary_{split}.csv", rt_summary)
        total_row = next((r for r in rt_summary if "Total Pipeline" in r["stage"]), None)
        if total_row:
            print(f"Runtime ({split}): mean {total_row['mean_ms']:.1f} ms/image")

    print(f"Pipeline done: {len(runtime_rows)} processed, {failed} failed; outputs: {output_root}")
    return len(runtime_rows), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("all", "train", "validation", "test"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--recompute-preprocessing",
        action="store_true",
        help="Re-run Module 2 preprocessing instead of reusing cached PNGs",
    )
    parser.add_argument(
        "--no-intermediates",
        action="store_true",
        help="Skip rewriting intermediate preprocessing/feature/initial PNGs",
    )
    args = parser.parse_args()
    run(
        split=args.split,
        limit=args.limit,
        recompute_preprocessing=args.recompute_preprocessing,
        save_intermediates=not args.no_intermediates,
    )


if __name__ == "__main__":
    main()
