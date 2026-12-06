"""Đọc dữ liệu: ảnh RGB, mask nhị phân và danh sách chia train/validation/test.

Quy ước dùng chung cho cả nhóm:
  - ảnh:  numpy uint8, RGB, shape (H, W, 3)
  - mask: numpy uint8, giá trị 0/1, shape (H, W)
  - tên mẫu (stem): tên file không có đuôi, ví dụ "0001"
"""
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

DEFAULT_PATHS = {
    "images": "data/raw/images/Img",
    "masks": "data/ground_truth/masks/GT",
    "splits": "data/splits",
    "results": "results",
}


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """Đọc ảnh an toàn với đường dẫn có chữ có dấu trên Windows
    (cv2.imread thường thất bại với đường dẫn kiểu 'Đồ án xử lý ảnh')."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, img) -> bool:
    """Ghi ảnh an toàn với đường dẫn có chữ có dấu. Đuôi file quyết định định dạng."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def project_root() -> Path:
    """Thư mục gốc của repo (cách file này 2 cấp: src/data/ -> gốc)."""
    return Path(__file__).resolve().parents[2]


def load_config(path: str = "configs/config.yaml") -> dict:
    cfg_path = project_root() / path
    if not cfg_path.exists():
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_path(key: str, cfg: dict | None = None) -> Path:
    cfg = cfg if cfg is not None else load_config()
    rel = cfg.get("paths", {}).get(key, DEFAULT_PATHS[key])
    return project_root() / rel


def _find_file(folder: Path, stem: str) -> Path:
    for ext in IMG_EXTS:
        for e in (ext, ext.upper()):
            p = folder / f"{stem}{e}"
            if p.exists():
                return p
    raise FileNotFoundError(f"Không thấy file '{stem}' trong {folder}")


def list_stems(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def read_split(name: str, cfg: dict | None = None) -> list[str]:
    """Đọc data/splits/<name>.txt (name: train | validation | test).
    Mỗi dòng là một tên ảnh; có hay không có đuôi file đều được."""
    path = get_path("splits", cfg) / f"{name}.txt"
    with open(path, "r", encoding="utf-8") as f:
        return [Path(line.strip()).stem for line in f if line.strip()]


def load_image(stem: str, cfg: dict | None = None) -> np.ndarray:
    """Trả về ảnh RGB uint8."""
    path = _find_file(get_path("images", cfg), stem)
    bgr = imread_unicode(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def binarize_mask(raw: np.ndarray) -> np.ndarray:
    """Đưa mask về 0/1, chấp nhận mask 0/255, 0/1 hoặc mask 3 kênh."""
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    thr = 0 if raw.max() <= 1 else 127
    return (raw > thr).astype(np.uint8)


def load_mask(stem: str, cfg: dict | None = None) -> np.ndarray:
    """Trả về mask ground truth uint8 0/1."""
    path = _find_file(get_path("masks", cfg), stem)
    raw = imread_unicode(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"Không đọc được mask: {path}")
    return binarize_mask(raw)


def load_pair(stem: str, cfg: dict | None = None):
    """(ảnh RGB uint8, mask 0/1 uint8). Báo lỗi nếu kích thước lệch nhau."""
    img, mask = load_image(stem, cfg), load_mask(stem, cfg)
    if img.shape[:2] != mask.shape[:2]:
        raise ValueError(f"{stem}: ảnh {img.shape[:2]} và mask {mask.shape[:2]} lệch kích thước")
    return img, mask


def iter_split(name: str, cfg: dict | None = None):
    """Duyệt (stem, ảnh, mask) của một tập."""
    for stem in read_split(name, cfg):
        img, mask = load_pair(stem, cfg)
        yield stem, img, mask