
import cv2
import numpy as np
from pathlib import Path


# ==========================================
# 1. CHUYEN DOI KHONG GIAN MAU
# ==========================================

def convert_to_lab(image):
    """Chuyen BGR sang LAB va lay kenh L."""

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    return lab, l_channel


# ==========================================
# 2. CHUAN HOA ANH SANG
# ==========================================

def normalize_illumination(image, sigma=25):
    """Chuan hoa anh sang bang Gaussian Blur."""

    background = cv2.GaussianBlur(
        image, (0, 0), sigmaX=sigma
    )

    normalized = (
        image.astype(np.float32)
        - background.astype(np.float32)
        + np.mean(background)
    )

    normalized = np.clip(normalized, 0, 255)

    return normalized.astype(np.uint8)


# ==========================================
# 3. TANG TUONG PHAN CLAHE
# ==========================================

def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    return clahe.apply(image)


# ==========================================
# 4. MEDIAN FILTER
# ==========================================

def apply_median_filter(image, kernel_size=3):

    return cv2.medianBlur(image, kernel_size)


# ==========================================
# 5. BILATERAL FILTER
# ==========================================

def apply_bilateral_filter(image):

    return cv2.bilateralFilter(
        image,
        d=5,
        sigmaColor=50,
        sigmaSpace=50
    )


# ==========================================
# 6. PIPELINE TIEN XU LY MOT ANH
# ==========================================


def preprocess_image(image):

    # 1. Chuyen RGB/BGR sang Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Hieu chinh anh sang
    normalized = normalize_illumination(gray)

    # 3. Thu nghiem hai bo loc nhieu
    median = apply_median_filter(normalized)
    bilateral = apply_bilateral_filter(normalized)

    # 4. Tang cuong tuong phan sau khi khu nhieu
    clahe_gray = apply_clahe(normalized)
    clahe_median = apply_clahe(median)
    clahe_bilateral = apply_clahe(bilateral)

    return {
        "original": image,
        "gray": gray,
        "normalized": normalized,
        "median": median,
        "bilateral": bilateral,
        "clahe_gray": clahe_gray,
        "clahe_median": clahe_median,
        "clahe_bilateral": clahe_bilateral
    }


# ==========================================
# 7. LUU KET QUA
# ==========================================

def save_results(results, output_dir, image_stem):

    output_dir = Path(output_dir)

    # Luu tung ket qua
    for name, image in results.items():

        stage_dir = output_dir / name
        stage_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(stage_dir / f"{image_stem}.png"),
            image
        )

    # Tao danh sach anh so sanh
    comparison_images = [
        results["original"],
        cv2.cvtColor(results["gray"], cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(results["normalized"], cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(results["median"], cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(results["bilateral"], cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(results["clahe_gray"], cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(results["clahe_median"], cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(results["clahe_bilateral"], cv2.COLOR_GRAY2BGR)
    ]

    # Resize anh
    height, width = 400, 600

    resized = [
        cv2.resize(img, (width, height))
        for img in comparison_images
    ]

    # Ghep thanh 2 hang, moi hang 4 anh
    top = np.hstack(resized[:4])
    bottom = np.hstack(resized[4:])

    comparison = np.vstack([top, bottom])

    # Luu anh comparison
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(comparison_dir / f"{image_stem}.png"),
        comparison
    )



# ==========================================
# 8. XU LY TOAN BO DATASET
# ==========================================

def process_dataset(input_dir, output_dir):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    valid_extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff"
    }

    image_paths = sorted([
        path for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in valid_extensions
    ])

    if not image_paths:
        print("Khong tim thay anh:", input_dir)
        return

    print(f"Tim thay {len(image_paths)} anh.")

    success = 0
    failed = 0

    for index, image_path in enumerate(image_paths, start=1):

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"[LOI] Khong doc duoc: {image_path.name}")
            failed += 1
            continue

        try:
            results = preprocess_image(image)

            save_results(
                results,
                output_dir,
                image_path.stem
            )

            success += 1

            print(
                f"[{index}/{len(image_paths)}] "
                f"Da xu ly: {image_path.name}"
            )

        except Exception as error:
            print(f"[LOI] {image_path.name}: {error}")
            failed += 1

    print("\n========== KET QUA ==========")
    print("Tong so anh:", len(image_paths))
    print("Xu ly thanh cong:", success)
    print("That bai:", failed)
    print("Thu muc ket qua:", output_dir)


# ==========================================
# 9. CHUONG TRINH CHINH
# ==========================================

if __name__ == "__main__":

    input_dir = "data/raw/images/Img"

    output_dir = "data/processed/preprocessing"

    process_dataset(input_dir, output_dir)
