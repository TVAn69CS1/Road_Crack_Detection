"""Kiểm tra dữ liệu: cặp ảnh-mask, kích thước, giá trị mask, danh sách chia.

Chạy từ thư mục gốc repo:  python -m src.data.check_dataset
"""
from collections import Counter

import cv2
import numpy as np

from src.data.data_loader import (get_path, imread_unicode, list_stems, load_config,
                                  load_mask, read_split, _find_file)


def main():
    cfg = load_config()
    img_dir, mask_dir = get_path("images", cfg), get_path("masks", cfg)
    imgs, masks = set(list_stems(img_dir)), set(list_stems(mask_dir))
    print(f"Ảnh: {len(imgs)} | Mask: {len(masks)}")
    print("Ảnh thiếu mask :", sorted(imgs - masks)[:10] or "không")
    print("Mask thiếu ảnh :", sorted(masks - imgs)[:10] or "không")

    sizes, exts, mask_vals, ratios, bad = Counter(), Counter(), Counter(), [], []
    for stem in sorted(imgs & masks):
        p = _find_file(img_dir, stem)
        exts[p.suffix.lower()] += 1
        im = imread_unicode(p)
        if im is None:
            bad.append(stem)
            continue
        m = load_mask(stem, cfg)
        if im.shape[:2] != m.shape[:2]:
            bad.append(stem)
        sizes[im.shape[:2]] += 1
        ratios.append(m.mean())
        raw = imread_unicode(_find_file(mask_dir, stem), cv2.IMREAD_UNCHANGED)
        mask_vals[tuple(int(x) for x in np.unique(raw)[:4])] += 1

    if not ratios:
        raise SystemExit("Không đọc được ảnh/mask nào. Kiểm tra đường dẫn trong configs/config.yaml (mục paths) hoặc file ảnh bị hỏng.")
    print("Định dạng ảnh:", dict(exts))
    print("Kích thước (H, W):", dict(sizes))
    print("Giá trị mask:", dict(mask_vals.most_common(3)))
    r = np.array(ratios)
    print(f"Tỉ lệ pixel nứt: trung bình {100*r.mean():.2f}% | nhỏ nhất {100*r.min():.2f}% | lớn nhất {100*r.max():.2f}%")
    print("Mask rỗng (không có nứt):", int((r == 0).sum()))
    print("Ảnh lỗi hoặc lệch kích thước:", bad or "không")

    print("\n--- Danh sách chia ---")
    sp = {}
    for name in ("train", "validation", "test"):
        try:
            sp[name] = read_split(name, cfg)
        except FileNotFoundError:
            sp[name] = []
        print(f"{name}: {len(sp[name])}")
    allv = sum(sp.values(), [])
    print("Tổng:", len(allv), "| duy nhất:", len(set(allv)))
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        print(f"Trùng {a}/{b}:", sorted(set(sp[a]) & set(sp[b]))[:5] or "không")
    print("Có trong splits nhưng không có ảnh:", sorted(set(allv) - imgs)[:5] or "không")
    print("Có ảnh nhưng không nằm trong splits:", len(imgs - set(allv)))


if __name__ == "__main__":
    main()