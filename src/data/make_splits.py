"""Gán nhóm ảnh tự động và chia train/validation/test phân tầng theo nhóm.

Nhóm (quy tắc đơn giản, có thể sửa tay trong image_groups.csv sau đó):
  marking : có vạch sơn (tỉ lệ mask vạch sơn >= --marking-ratio)
  bright  : nền sáng (độ sáng trung bình >= trung vị các ảnh không có vạch)
  dark    : nền tối

Chạy từ thư mục gốc repo:  python -m src.data.make_splits [--force]
Mặc định không ghi đè nếu các file splits đã có nội dung.
"""
import argparse
import csv
import random

import cv2
import numpy as np

from src.data.data_loader import get_path, list_stems, load_config, load_image
from src.detection.road_marking_mask import detect_road_marking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--marking-ratio", type=float, default=0.005)
    ap.add_argument("--force", action="store_true", help="ghi đè splits đã có")
    a = ap.parse_args()

    cfg = load_config()
    split_dir = get_path("splits", cfg)
    split_dir.mkdir(parents=True, exist_ok=True)
    targets = [split_dir / f"{n}.txt" for n in ("train", "validation", "test")]
    if not a.force and any(t.exists() and t.stat().st_size > 0 for t in targets):
        raise SystemExit("Các file splits đã có nội dung. Dùng --force nếu muốn ghi đè.")

    seed = cfg.get("project", {}).get("random_seed", 42)
    stems = sorted(set(list_stems(get_path("images", cfg))) & set(list_stems(get_path("masks", cfg))))

    rows = []
    for s in stems:
        rgb = load_image(s, cfg)
        ratio = float(detect_road_marking(rgb, cfg).mean())
        gray = float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean())
        rows.append({"image": s, "marking_ratio": ratio, "mean_gray": gray})

    plain = [r["mean_gray"] for r in rows if r["marking_ratio"] < a.marking_ratio]
    med = float(np.median(plain)) if plain else 128.0
    for r in rows:
        r["group"] = ("marking" if r["marking_ratio"] >= a.marking_ratio
                      else "bright" if r["mean_gray"] >= med else "dark")

    rng = random.Random(seed)
    split_of = {}
    for g in sorted({r["group"] for r in rows}):
        items = [r["image"] for r in rows if r["group"] == g]
        rng.shuffle(items)
        n_tr = round(len(items) * a.train)
        n_va = round(len(items) * a.val)
        for i, s in enumerate(items):
            split_of[s] = "train" if i < n_tr else "validation" if i < n_tr + n_va else "test"

    for name, path in zip(("train", "validation", "test"), targets):
        names = sorted(s for s, sp in split_of.items() if sp == name)
        path.write_text("\n".join(names) + "\n", encoding="utf-8")

    with open(split_dir / "image_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "split", "marking_ratio", "mean_gray"])
        for r in rows:
            w.writerow([r["image"], r["group"], split_of[r["image"]],
                        f"{r['marking_ratio']:.4f}", f"{r['mean_gray']:.1f}"])

    print(f"Seed {seed} | ngưỡng sáng/tối (trung vị) = {med:.1f}")
    for g in sorted({r["group"] for r in rows}):
        c = {sp: sum(1 for r in rows if r["group"] == g and split_of[r["image"]] == sp)
             for sp in ("train", "validation", "test")}
        print(f"  {g:8s} {c}")


if __name__ == "__main__":
    main()