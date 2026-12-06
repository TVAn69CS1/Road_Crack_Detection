"""Tạo overlay mask vạch sơn hàng loạt, ghép thành các tờ ảnh (contact sheet) để xem bằng mắt.

Chạy từ thư mục gốc repo:  python -m src.data.make_overlays
Kết quả nằm ở results/overlays/road_marking/ (thư mục này không được push lên git).

Màu: xanh lá = vạch sơn phát hiện được, đỏ = vùng loại trừ sau khi dilate.
Nhãn trên mỗi ô: tên ảnh và tỉ lệ pixel vạch sơn phát hiện được (chưa dilate).
"""
import argparse
import csv
import random

import cv2
import numpy as np

from src.data.data_loader import get_path, imwrite_unicode, load_config, load_image
from src.detection.road_marking_mask import detect_road_marking, overlay_mask, road_marking_mask

CELL, COLS, ROWS = 256, 4, 3


def make_cell(stem, rgb, cfg, ratio):
    raw = detect_road_marking(rgb, cfg)
    excl = road_marking_mask(rgb, cfg)
    out = overlay_mask(rgb, excl, color=(255, 0, 0), alpha=0.30)
    out = overlay_mask(out, raw, color=(0, 255, 0), alpha=0.50)
    out = cv2.resize(out, (CELL, CELL), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    label = f"{stem}  {100 * ratio:.1f}%"
    cv2.rectangle(bgr, (0, 0), (CELL, 18), (0, 0, 0), -1)
    cv2.putText(bgr, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return bgr


def write_sheets(cells, out_dir, prefix):
    per = COLS * ROWS
    n_sheets = 0
    for i in range(0, len(cells), per):
        chunk = cells[i:i + per]
        sheet = np.zeros((ROWS * CELL, COLS * CELL, 3), np.uint8)
        for j, c in enumerate(chunk):
            r, col = divmod(j, COLS)
            sheet[r * CELL:(r + 1) * CELL, col * CELL:(col + 1) * CELL] = c
        n_sheets += 1
        imwrite_unicode(out_dir / f"{prefix}_{n_sheets:02d}.png", sheet)
    return n_sheets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=12, help="số ảnh có tỉ lệ vạch sơn cao nhất trong nhóm bright/dark")
    ap.add_argument("--random", type=int, default=12, help="số ảnh ngẫu nhiên thêm mỗi nhóm bright/dark")
    a = ap.parse_args()

    cfg = load_config()
    seed = cfg.get("project", {}).get("random_seed", 42)
    rng = random.Random(seed)
    csv_path = get_path("splits", cfg) / "image_groups.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["marking_ratio"] = float(r["marking_ratio"])

    out_dir = get_path("results", cfg) / "overlays" / "road_marking"
    out_dir.mkdir(parents=True, exist_ok=True)

    picks = {}
    picks["marking"] = sorted((r for r in rows if r["group"] == "marking"), key=lambda r: r["marking_ratio"])
    for g in ("bright", "dark"):
        grp = [r for r in rows if r["group"] == g]
        top = sorted(grp, key=lambda r: -r["marking_ratio"])[:a.top]
        rest = [r for r in grp if r not in top]
        rnd = rng.sample(rest, min(a.random, len(rest)))
        picks[f"{g}_check"] = top + rnd

    for name, items in picks.items():
        cells = [make_cell(r["image"], load_image(r["image"], cfg), cfg, r["marking_ratio"]) for r in items]
        n = write_sheets(cells, out_dir, name)
        print(f"{name}: {len(items)} ảnh -> {n} tờ ({name}_01.png ...)")

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "split", "marking_ratio"])
        for r in sorted(rows, key=lambda r: -r["marking_ratio"]):
            w.writerow([r["image"], r["group"], r["split"], f"{r['marking_ratio']:.4f}"])
    print("Thư mục kết quả:", out_dir)


if __name__ == "__main__":
    main()