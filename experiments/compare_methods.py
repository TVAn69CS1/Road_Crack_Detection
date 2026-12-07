"""Compare preprocessing, feature, and threshold combinations WITH Module 4 post-processing."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.data_loader import get_path, load_config, load_image, load_mask, project_root, read_split
from src.detection.feature_extraction import extract_features
from src.detection.road_marking_mask import road_marking_mask
from src.detection.thresholding import threshold_response
from src.evaluation.evaluation import aggregate_metrics, evaluate_mask, save_csv_rows, write_markdown_table
from src.postprocessing.postprocessing import postprocess_mask
from src.preprocessing.preprocessing import preprocess_image


PREPROCESSING = ("clahe_median", "clahe_bilateral")
FEATURES = ("blackhat", "frangi", "gabor", "combined")
THRESHOLDS = ("otsu", "hysteresis", "absolute", "percentile")


def _plot_top_methods(rows: list[dict], out_path: Path, split: str, top_n: int = 10) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top = rows[:top_n]
    labels = [f"{r['preprocessing'].replace('clahe_', '')}\n{r['feature']}+{r['threshold']}" for r in top]
    skel_f1 = [r["mean_skeleton_f1"] for r in top]
    f1 = [r["mean_f1"] for r in top]
    iou = [r["mean_iou"] for r in top]

    x = np.arange(len(top))
    width = 0.27
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.bar(x - width, skel_f1, width, label="Skeleton F1", color="#54a24b")
    ax.bar(x, f1, width, label="Pixel F1 / Dice", color="#4c78a8")
    ax.bar(x + width, iou, width, label="IoU", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, max(max(skel_f1) * 1.18, 0.1))
    ax.set_ylabel("Score")
    ax.set_title(f"Top {len(top)} Full-Pipeline Configurations ({split} split)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_comparison(split: str = "validation", limit: int | None = None) -> None:
    cfg = load_config()
    stems = read_split(split, cfg)
    if limit is not None:
        stems = stems[:limit]

    per_combo: dict[tuple[str, str, str], list[dict]] = {}
    for index, stem in enumerate(stems, 1):
        rgb = load_image(stem, cfg)
        gt = load_mask(stem, cfg)
        excl = road_marking_mask(rgb, cfg)
        pre_res = preprocess_image(rgb, cfg)

        for prep in PREPROCESSING:
            feats = extract_features(pre_res[prep], cfg, exclusion_mask=excl)
            for feat_name in FEATURES:
                for thr_name in THRESHOLDS:
                    init_mask = threshold_response(feats[feat_name], thr_name, cfg, excl)
                    final_mask = postprocess_mask(init_mask, cfg, exclusion_mask=excl)
                    scores = evaluate_mask(final_mask, gt, cfg, exclusion_mask=excl)
                    per_combo.setdefault((prep, feat_name, thr_name), []).append(scores)

        if index == 1 or index % 20 == 0 or index == len(stems):
            print(f"[Compare {split}] {index}/{len(stems)} {stem}")

    rows = []
    for (prep, feat_name, thr_name), image_scores in per_combo.items():
        agg = aggregate_metrics(image_scores)
        rows.append({
            "preprocessing": prep,
            "feature": feat_name,
            "threshold": thr_name,
            "images": agg["count"],
            "mean_precision": agg["mean_precision"],
            "mean_recall": agg["mean_recall"],
            "mean_f1": agg["mean_f1"],
            "mean_iou": agg["mean_iou"],
            "mean_dice": agg["mean_dice"],
            "mean_skeleton_precision": agg["mean_skeleton_precision"],
            "mean_skeleton_recall": agg["mean_skeleton_recall"],
            "mean_skeleton_f1": agg["mean_skeleton_f1"],
            "mean_positive_fraction": agg["mean_positive_fraction"],
            "total_marking_overlap_pixels": agg.get("total_marking_overlap_pixels", 0),
        })
    rows.sort(key=lambda r: (r["mean_skeleton_f1"], r["mean_f1"]), reverse=True)

    results_root = get_path("results", cfg)
    out_csv = results_root / "metrics" / f"full_pipeline_comparison_{split}.csv"
    save_csv_rows(out_csv, rows)
    docs_dir = project_root() / "docs" / "results"
    save_csv_rows(docs_dir / f"full_pipeline_comparison_{split}.csv", rows)
    write_markdown_table(
        docs_dir / f"full_pipeline_comparison_{split}.md",
        f"Full Pipeline Method Comparison ({split} split, ranked by Skeleton F1)",
        rows[:12],
        columns=[
            "preprocessing",
            "feature",
            "threshold",
            "mean_precision",
            "mean_recall",
            "mean_f1",
            "mean_iou",
            "mean_dice",
            "mean_skeleton_precision",
            "mean_skeleton_recall",
            "mean_skeleton_f1",
        ],
    )
    _plot_top_methods(rows, results_root / "figures" / f"method_comparison_{split}.png", split)

    print(f"\nTop 10 full-pipeline methods ({split}, with Module 4 post-processing):")
    for row in rows[:10]:
        print(
            f"{row['preprocessing']:16s} {row['feature']:9s} {row['threshold']:10s} | "
            f"SkelF1={row['mean_skeleton_f1']:.4f} F1={row['mean_f1']:.4f} "
            f"IoU={row['mean_iou']:.4f} P={row['mean_precision']:.4f} R={row['mean_recall']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_comparison(args.split, args.limit)


if __name__ == "__main__":
    main()
