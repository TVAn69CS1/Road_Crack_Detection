"""Unit and integration tests for the Road Crack Detection pipeline (Modules 1-4)."""
from __future__ import annotations

import numpy as np
import pytest

from src.detection.feature_extraction import extract_features
from src.detection.road_marking_mask import road_marking_mask
from src.detection.thresholding import threshold_feature_map
from src.evaluation.evaluation import (
    aggregate_metrics,
    compute_pixel_metrics,
    compute_skeleton_metrics,
    create_comparison_panel,
    create_diagnostic_overlay,
    create_segmentation_overlay,
    evaluate_mask,
)
from src.postprocessing.postprocessing import (
    analyze_components,
    compute_skeleton,
    morphological_closing,
    postprocess_mask,
)
from src.preprocessing.preprocessing import preprocess_image


def test_morphological_closing_bridges_one_pixel_gap() -> None:
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[16, 4:15] = 1
    mask[16, 16:28] = 1  # 1-pixel gap at col 15
    closed_rect = morphological_closing(mask, kernel_size=3, shape="rect")
    assert closed_rect[16, 15] == 1

    thick = np.zeros((32, 32), dtype=np.uint8)
    thick[14:17, 4:15] = 1
    thick[14:17, 16:28] = 1
    closed_ellipse = morphological_closing(thick, kernel_size=3, shape="ellipse")
    assert closed_ellipse[15, 15] == 1


def test_postprocessing_filters_specks_and_blobs_keeps_original_crack() -> None:
    mask = np.zeros((128, 128), dtype=np.uint8)
    # 1. Long thin crack (length ~80, thickness 2) -> should be kept with original pixels
    mask[20:22, 15:95] = 1
    # 2. Short speck (length 8) -> should be removed
    mask[50, 20:28] = 1
    # 3. Thick compact blob (20x20, slenderness ~ 1) -> should be removed
    mask[70:90, 60:80] = 1

    cfg = {
        "closing_kernel": 3,
        "skeleton_length_threshold": 25,
        "min_slenderness": 8.0,
        "restore_original": True,
    }
    details = postprocess_mask(mask, cfg, return_details=True)
    final_mask = details["final_mask"]

    assert details["summary"]["total_components"] == 3
    assert details["summary"]["accepted_components"] == 1
    assert np.array_equal(final_mask[20:22, 15:95], np.ones((2, 80), dtype=np.uint8))
    assert final_mask[50, 20:28].sum() == 0
    assert final_mask[70:90, 60:80].sum() == 0


def test_postprocessing_reapplies_road_marking_exclusion() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[30:32, 10:55] = 1
    exclusion = np.zeros((64, 64), dtype=np.uint8)
    exclusion[25:40, 45:60] = 1

    cfg = {
        "closing_kernel": 3,
        "skeleton_length_threshold": 20,
        "min_slenderness": 4.0,
        "restore_original": True,
    }
    details = postprocess_mask(mask, cfg, exclusion_mask=exclusion, return_details=True)
    final_mask = details["final_mask"]

    assert details["summary"]["removed_marking_pixels"] > 0
    assert np.count_nonzero(final_mask & exclusion) == 0


def test_compute_skeleton_empty_and_nonempty() -> None:
    empty = np.zeros((20, 20), dtype=np.uint8)
    assert compute_skeleton(empty).sum() == 0

    line = np.zeros((32, 32), dtype=np.uint8)
    line[10:13, 5:25] = 1
    skel = compute_skeleton(line)
    assert 15 <= int(skel.sum()) <= 25
    _, comps = analyze_components(line, skeleton=skel)
    assert len(comps) == 1
    assert comps[0]["slenderness"] > 5.0


def test_pixel_and_skeleton_metrics() -> None:
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[30, 10:50] = 1

    # Exact match
    exact = evaluate_mask(gt, gt, tolerance=3)
    assert exact["precision"] == pytest.approx(1.0)
    assert exact["recall"] == pytest.approx(1.0)
    assert exact["f1"] == pytest.approx(1.0)
    assert exact["iou"] == pytest.approx(1.0)
    assert exact["dice"] == pytest.approx(1.0)
    assert exact["skeleton_f1"] == pytest.approx(1.0)

    # Shifted by 2 pixels: pixel IoU is 0, but skeleton F1 with tolerance=3 is 1.0
    shifted = np.zeros((64, 64), dtype=np.uint8)
    shifted[32, 10:50] = 1
    m_tol3 = evaluate_mask(shifted, gt, tolerance=3)
    m_tol0 = compute_skeleton_metrics(shifted, gt, tolerance=0)
    assert m_tol3["iou"] == pytest.approx(0.0)
    assert m_tol3["skeleton_f1"] == pytest.approx(1.0)
    assert m_tol0["skeleton_f1"] == pytest.approx(0.0)

    # Empty GT and empty prediction
    empty = np.zeros((16, 16), dtype=np.uint8)
    m_empty = compute_pixel_metrics(empty, empty)
    assert m_empty["iou"] == pytest.approx(1.0)
    assert m_empty["dice"] == pytest.approx(1.0)


def test_aggregate_metrics_and_overlays() -> None:
    rgb = np.full((64, 64, 3), 140, dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[20, 10:50] = 1
    pred = np.zeros((64, 64), dtype=np.uint8)
    pred[20, 10:40] = 1

    row = evaluate_mask(pred, gt, tolerance=2)
    agg = aggregate_metrics([row, row])
    assert agg["count"] == 2
    assert agg["mean_precision"] == pytest.approx(1.0)
    assert agg["mean_recall"] == pytest.approx(0.75)

    seg_ov = create_segmentation_overlay(rgb, pred)
    diag_ov = create_diagnostic_overlay(rgb, pred, gt)
    panel = create_comparison_panel(rgb, pred, pred, ground_truth=gt, tile_size=64)
    assert seg_ov.shape == (64, 64, 3) and seg_ov.dtype == np.uint8
    assert diag_ov.shape == (64, 64, 3) and diag_ov.dtype == np.uint8
    assert panel.shape[1] == 128 and panel.shape[2] == 3


def test_end_to_end_synthetic_pipeline() -> None:
    rng = np.random.default_rng(42)
    rgb = rng.integers(125, 145, size=(128, 128, 3), dtype=np.uint8)
    # Dark linear crack
    rgb[60:62, 20:105] = 45
    # Bright yellow road marking strip
    rgb[10:25, 10:120] = [230, 210, 30]

    gt = np.zeros((128, 128), dtype=np.uint8)
    gt[60:62, 20:105] = 1

    excl = road_marking_mask(rgb)
    pre = preprocess_image(rgb)["clahe_bilateral"]
    feats = extract_features(pre, exclusion_mask=excl)
    masks = threshold_feature_map(feats["blackhat"], exclusion_mask=excl)
    final_mask = postprocess_mask(masks["percentile"], exclusion_mask=excl)
    metrics = evaluate_mask(final_mask, gt, exclusion_mask=excl)

    assert metrics["marking_overlap_pixels"] == 0
    assert metrics["skeleton_recall"] > 0.7
