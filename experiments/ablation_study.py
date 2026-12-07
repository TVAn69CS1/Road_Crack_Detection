"""Ablation study E0-E8 and Module 4 (E7) post-processing breakdown.

Run from the repository root:
    python -X utf8 -m experiments.ablation_study --split validation
    python -X utf8 -m experiments.ablation_study --split test
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.data_loader import (
    get_path,
    load_config,
    load_image,
    load_mask,
    project_root,
    read_split,
)
from src.detection.feature_extraction import (
    blackhat_response,
    extract_features,
    frangi_response,
    gabor_response,
)
from src.detection.road_marking_mask import road_marking_mask
from src.detection.thresholding import otsu_threshold, threshold_response
from src.evaluation.evaluation import (
    aggregate_metrics,
    evaluate_mask,
    save_csv_rows,
    write_markdown_table,
)
from src.postprocessing.postprocessing import (
    analyze_components,
    compute_skeleton,
    filter_components,
    morphological_closing,
    postprocess_mask,
)
from src.preprocessing.preprocessing import (
    apply_bilateral_filter,
    apply_clahe,
    apply_median_filter,
    convert_to_gray,
    convert_to_lab,
    normalize_illumination,
)


def _load_group_map(cfg: dict) -> dict[str, str]:
    import csv
    csv_path = get_path("splits", cfg) / "image_groups.csv"
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8") as f:
        return {row["image"]: row["group"] for row in csv.DictReader(f)}


def _summarize_experiment(
    exp_id: str,
    name: str,
    rows: list[dict],
    runtimes_ms: list[float],
) -> dict:
    agg = aggregate_metrics(rows)
    return {
        "experiment_id": exp_id,
        "description": name,
        "images": agg["count"],
        "precision": agg["mean_precision"],
        "recall": agg["mean_recall"],
        "f1": agg["mean_f1"],
        "iou": agg["mean_iou"],
        "dice": agg["mean_dice"],
        "skeleton_precision": agg["mean_skeleton_precision"],
        "skeleton_recall": agg["mean_skeleton_recall"],
        "skeleton_f1": agg["mean_skeleton_f1"],
        "positive_fraction": agg["mean_positive_fraction"],
        "marking_overlap_pixels": agg.get("total_marking_overlap_pixels", 0),
        "mean_runtime_ms": float(np.mean(runtimes_ms)) if runtimes_ms else 0.0,
    }


def _plot_ablation(summary_rows: list[dict], out_path: Path, split: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["experiment_id"] for r in summary_rows]
    f1_vals = [r["f1"] for r in summary_rows]
    iou_vals = [r["iou"] for r in summary_rows]
    skel_f1_vals = [r["skeleton_f1"] for r in summary_rows]

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.bar(x - width, f1_vals, width, label="Pixel F1 / Dice", color="#4c78a8")
    ax.bar(x, iou_vals, width, label="IoU", color="#f58518")
    ax.bar(x + width, skel_f1_vals, width, label="Skeleton F1", color="#54a24b")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0, max(max(skel_f1_vals) * 1.18, 0.1))
    ax.set_ylabel("Score")
    ax.set_title(f"Ablation Study E0-E8 ({split} split)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_ablation(split: str = "validation", limit: int | None = None) -> None:
    cfg = load_config()
    pre_cfg = cfg.get("preprocessing", {})
    det_cfg = cfg.get("detection", {})
    pp_cfg = cfg.get("postprocessing", {})
    stems = read_split(split, cfg)
    if limit is not None:
        stems = stems[:limit]
    group_map = _load_group_map(cfg)

    experiments_meta = [
        ("E0", "Baseline: Grayscale + Otsu"),
        ("E1", "LAB-L + Illumination Norm + Otsu"),
        ("E2", "+ CLAHE + Otsu"),
        ("E3a", "+ Median 3x3 + CLAHE + Otsu"),
        ("E3b", "+ Bilateral + CLAHE + Otsu"),
        ("E4", "+ Black-hat + Otsu (no marking mask)"),
        ("E5a", "+ Frangi + Otsu (no marking mask)"),
        ("E5b", "+ Gabor (comparison) + Otsu (no marking mask)"),
        ("E6", "+ Combined (0.4BH + 0.6Frangi) + Percentile"),
        ("E6_bh", "Best Upstream: Black-hat + Percentile (no postproc)"),
        ("E7", "+ Post-processing (Closing + Skel Length & Slenderness)"),
        ("E8", "+ HSV Road-Marking Exclusion (Full Pipeline)"),
    ]
    exp_rows: dict[str, list[dict]] = {eid: [] for eid, _ in experiments_meta}
    exp_times: dict[str, list[float]] = {eid: [] for eid, _ in experiments_meta}

    e7_steps = [
        ("E7_0_raw", "Initial Mask (Black-hat + Percentile + Marking Mask)"),
        ("E7_1_closing", "+ Morphological Closing 3x3"),
        ("E7_2_skel_len", "+ Skeleton Length Filter"),
        ("E7_3_slenderness", "+ Slenderness Filter + Keep Original Mask"),
        ("E7_4_marking_check", "+ Re-apply Road Marking Exclusion"),
    ]
    e7_rows: dict[str, list[dict]] = {k: [] for k, _ in e7_steps}
    e7_times: dict[str, list[float]] = {k: [] for k, _ in e7_steps}

    e8_marking_rows: dict[str, list[dict]] = {"without_E8": [], "with_E8": []}

    sigma = float(pre_cfg.get("gaussian_sigma", 25))
    clip = float(pre_cfg.get("clahe_clip_limit", 2.0))
    grid = (int(pre_cfg.get("clahe_grid_size", 8)), int(pre_cfg.get("clahe_grid_size", 8)))
    med_k = int(pre_cfg.get("median_kernel", 3))
    bil_d = int(pre_cfg.get("bilateral_d", 5))
    bil_sc = float(pre_cfg.get("bilateral_sigma_color", 50))
    bil_ss = float(pre_cfg.get("bilateral_sigma_space", 50))

    bh_k = int(det_cfg.get("blackhat_kernel", 15))
    fr_min = float(det_cfg.get("frangi_sigma_min", 1))
    fr_max = float(det_cfg.get("frangi_sigma_max", 3))

    close_k = int(pp_cfg.get("closing_kernel", 3))
    close_shape = str(pp_cfg.get("closing_shape", "ellipse"))
    min_slen = int(pp_cfg.get("skeleton_length_threshold", 35))
    min_slend = float(pp_cfg.get("min_slenderness", 8.0))

    for idx, stem in enumerate(stems, 1):
        rgb = load_image(stem, cfg)
        gt = load_mask(stem, cfg)
        excl = road_marking_mask(rgb, cfg)

        # E0: Grayscale + Otsu (inverted because cracks are dark)
        t0 = time.perf_counter()
        gray = convert_to_gray(rgb)
        pred_e0 = 1 - otsu_threshold(gray.astype(np.float32) / 255.0)
        exp_times["E0"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E0"].append(evaluate_mask(pred_e0, gt, cfg, exclusion_mask=excl))

        # E1: LAB L + Illumination Norm + Otsu (inverted dark cracks)
        t0 = time.perf_counter()
        _, lab_l = convert_to_lab(rgb)
        norm_l = normalize_illumination(lab_l, sigma)
        pred_e1 = 1 - otsu_threshold(norm_l.astype(np.float32) / 255.0)
        exp_times["E1"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E1"].append(evaluate_mask(pred_e1, gt, cfg, exclusion_mask=excl))

        # E2: + CLAHE + Otsu
        t0 = time.perf_counter()
        clahe_l = apply_clahe(norm_l, clip, grid)
        pred_e2 = 1 - otsu_threshold(clahe_l.astype(np.float32) / 255.0)
        exp_times["E2"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E2"].append(evaluate_mask(pred_e2, gt, cfg, exclusion_mask=excl))

        # E3a: + Median + CLAHE + Otsu
        t0 = time.perf_counter()
        med = apply_median_filter(norm_l, med_k)
        clahe_med = apply_clahe(med, clip, grid)
        pred_e3a = 1 - otsu_threshold(clahe_med.astype(np.float32) / 255.0)
        exp_times["E3a"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E3a"].append(evaluate_mask(pred_e3a, gt, cfg, exclusion_mask=excl))

        # E3b: + Bilateral + CLAHE + Otsu
        t0 = time.perf_counter()
        bil = apply_bilateral_filter(norm_l, bil_d, bil_sc, bil_ss)
        clahe_bil = apply_clahe(bil, clip, grid)
        pred_e3b = 1 - otsu_threshold(clahe_bil.astype(np.float32) / 255.0)
        exp_times["E3b"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E3b"].append(evaluate_mask(pred_e3b, gt, cfg, exclusion_mask=excl))

        # Feature maps WITHOUT road marking exclusion (for E4..E7)
        t0 = time.perf_counter()
        bh_map = blackhat_response(clahe_bil, bh_k)
        pred_e4 = otsu_threshold(bh_map)
        exp_times["E4"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E4"].append(evaluate_mask(pred_e4, gt, cfg, exclusion_mask=excl))

        t0 = time.perf_counter()
        fr_map = frangi_response(clahe_bil, fr_min, fr_max)
        pred_e5a = otsu_threshold(fr_map)
        exp_times["E5a"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E5a"].append(evaluate_mask(pred_e5a, gt, cfg, exclusion_mask=excl))

        t0 = time.perf_counter()
        gb_map = gabor_response(clahe_bil, det_cfg)
        pred_e5b = otsu_threshold(gb_map)
        exp_times["E5b"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E5b"].append(evaluate_mask(pred_e5b, gt, cfg, exclusion_mask=excl))

        # E6: Combined + Percentile (without exclusion)
        t0 = time.perf_counter()
        w_bh = float(det_cfg.get("blackhat_weight", 0.4))
        w_fr = float(det_cfg.get("frangi_weight", 0.6))
        comb_map = np.clip((w_bh * bh_map + w_fr * fr_map) / (w_bh + w_fr), 0.0, 1.0).astype(np.float32)
        pred_e6 = threshold_response(comb_map, "percentile", cfg, exclusion_mask=None)
        exp_times["E6"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E6"].append(evaluate_mask(pred_e6, gt, cfg, exclusion_mask=excl))

        # E6_bh: Black-hat + Percentile (without exclusion)
        t0 = time.perf_counter()
        pred_e6_bh = threshold_response(bh_map, "percentile", cfg, exclusion_mask=None)
        exp_times["E6_bh"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E6_bh"].append(evaluate_mask(pred_e6_bh, gt, cfg, exclusion_mask=excl))

        # E7: + Post-processing (without road marking exclusion)
        t0 = time.perf_counter()
        pred_e7 = postprocess_mask(pred_e6_bh, cfg, exclusion_mask=None)
        exp_times["E7"].append((time.perf_counter() - t0) * 1000.0)
        exp_rows["E7"].append(evaluate_mask(pred_e7, gt, cfg, exclusion_mask=excl))

        # E8: Full Pipeline WITH HSV Road-Marking Exclusion
        t0 = time.perf_counter()
        feats_excl = extract_features(clahe_bil, cfg, exclusion_mask=excl)
        init_e8 = threshold_response(feats_excl["blackhat"], "percentile", cfg, exclusion_mask=excl)
        pred_e8 = postprocess_mask(init_e8, cfg, exclusion_mask=excl)
        exp_times["E8"].append((time.perf_counter() - t0) * 1000.0)
        row_e8 = evaluate_mask(pred_e8, gt, cfg, exclusion_mask=excl)
        exp_rows["E8"].append(row_e8)

        if group_map.get(stem) == "marking" or excl.mean() >= 0.005:
            e8_marking_rows["without_E8"].append(evaluate_mask(pred_e7, gt, cfg, exclusion_mask=excl))
            e8_marking_rows["with_E8"].append(row_e8)

        # Detailed E7 breakdown (starting from initial mask with exclusion)
        t0 = time.perf_counter()
        e7_rows["E7_0_raw"].append(evaluate_mask(init_e8, gt, cfg, exclusion_mask=excl))
        e7_times["E7_0_raw"].append(0.0)

        t0 = time.perf_counter()
        closed = morphological_closing(init_e8, kernel_size=close_k, shape=close_shape)
        t_c = (time.perf_counter() - t0) * 1000.0
        e7_rows["E7_1_closing"].append(evaluate_mask(closed, gt, cfg, exclusion_mask=excl))
        e7_times["E7_1_closing"].append(t_c)

        t0 = time.perf_counter()
        skel = compute_skeleton(closed)
        labels, comps = analyze_components(closed, skeleton=skel)
        acc_len, _ = filter_components(labels, comps, min_skeleton_length=min_slen, min_slenderness=0.0)
        mask_len = (init_e8 & acc_len).astype(np.uint8)
        t_l = (time.perf_counter() - t0) * 1000.0
        e7_rows["E7_2_skel_len"].append(evaluate_mask(mask_len, gt, cfg, exclusion_mask=excl))
        e7_times["E7_2_skel_len"].append(t_c + t_l)

        t0 = time.perf_counter()
        acc_slend, _ = filter_components(labels, comps, min_skeleton_length=min_slen, min_slenderness=min_slend)
        mask_slend = (init_e8 & acc_slend).astype(np.uint8)
        t_s = (time.perf_counter() - t0) * 1000.0
        e7_rows["E7_3_slenderness"].append(evaluate_mask(mask_slend, gt, cfg, exclusion_mask=excl))
        e7_times["E7_3_slenderness"].append(t_c + t_l + t_s)

        t0 = time.perf_counter()
        mask_final = postprocess_mask(init_e8, cfg, exclusion_mask=excl)
        t_f = (time.perf_counter() - t0) * 1000.0
        e7_rows["E7_4_marking_check"].append(evaluate_mask(mask_final, gt, cfg, exclusion_mask=excl))
        e7_times["E7_4_marking_check"].append(t_f)

        if idx == 1 or idx % 20 == 0 or idx == len(stems):
            print(f"[Ablation {split}] {idx}/{len(stems)} {stem}")

    summary_e0_e8 = [
        _summarize_experiment(eid, desc, exp_rows[eid], exp_times[eid])
        for eid, desc in experiments_meta
    ]
    summary_e7 = [
        _summarize_experiment(eid, desc, e7_rows[eid], e7_times[eid])
        for eid, desc in e7_steps
    ]
    summary_e8_marking = [
        _summarize_experiment("E7_no_marking_mask", "Full pipeline WITHOUT HSV marking exclusion (marking subset)", e8_marking_rows["without_E8"], []),
        _summarize_experiment("E8_with_marking_mask", "Full pipeline WITH HSV marking exclusion (marking subset)", e8_marking_rows["with_E8"], []),
    ] if e8_marking_rows["with_E8"] else []

    results_root = get_path("results", cfg)
    metric_dir = results_root / "metrics"
    fig_dir = results_root / "figures"
    docs_res_dir = project_root() / "docs" / "results"

    save_csv_rows(metric_dir / f"ablation_e0_e8_{split}.csv", summary_e0_e8)
    save_csv_rows(metric_dir / f"ablation_e7_breakdown_{split}.csv", summary_e7)
    if summary_e8_marking:
        save_csv_rows(metric_dir / f"ablation_e8_marking_{split}.csv", summary_e8_marking)

    save_csv_rows(docs_res_dir / f"ablation_e0_e8_{split}.csv", summary_e0_e8)
    write_markdown_table(
        docs_res_dir / f"ablation_e0_e8_{split}.md",
        f"Ablation Study E0-E8 ({split} split)",
        summary_e0_e8,
    )
    save_csv_rows(docs_res_dir / f"ablation_e7_breakdown_{split}.csv", summary_e7)
    if summary_e8_marking:
        save_csv_rows(docs_res_dir / f"ablation_e8_marking_{split}.csv", summary_e8_marking)

    _plot_ablation(summary_e0_e8, fig_dir / f"ablation_e0_e8_{split}.png", split)

    print(f"\n=== E0-E8 Summary ({split}) ===")
    for r in summary_e0_e8:
        print(
            f"{r['experiment_id']:6s} | P={r['precision']:.4f} R={r['recall']:.4f} "
            f"F1={r['f1']:.4f} IoU={r['iou']:.4f} Dice={r['dice']:.4f} "
            f"SkelF1={r['skeleton_f1']:.4f} Leak={r['marking_overlap_pixels']}px"
        )
    print(f"\n=== E7 Post-processing Breakdown ({split}) ===")
    for r in summary_e7:
        print(
            f"{r['experiment_id']:18s} | P={r['precision']:.4f} R={r['recall']:.4f} "
            f"F1={r['f1']:.4f} IoU={r['iou']:.4f} SkelF1={r['skeleton_f1']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_ablation(args.split, args.limit)


if __name__ == "__main__":
    main()
