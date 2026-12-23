"""Đo màu sắc, bề mặt, hình dạng của từng ảnh đã cắt.

Cách chạy:  python scripts/data/extract_features.py [đường dẫn objects.csv]
Kết quả: features.csv nằm cạnh objects.csv. Cần chạy split.py trước.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from settings import arguments, load_config


def content_area(image, width, height, size):
    """Bỏ viền đen đã đệm ở script cắt ảnh, chỉ giữ phần ảnh thật."""
    scale = size / max(width, height)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = round((size - new_width) / 2), round((size - new_height) / 2)
    return image.crop((left, top, left + new_width, top + new_height))


def main_color(hue, saturation, value, options):
    """Tên màu chiếm nhiều điểm ảnh nhất."""
    dark = value < options["dark_value"]
    gray = ~dark & (saturation < options["gray_saturation"])
    colored = ~dark & ~gray
    degrees = hue * 360
    shares = {"den": np.mean(dark), "trang_xam": np.mean(gray)}
    for name, (low, high) in options["hue_ranges"].items():
        if low <= high:
            inside = (degrees >= low) & (degrees < high)
        else:  # khoảng vắt qua 360 độ, như màu đỏ
            inside = (degrees >= low) | (degrees < high)
        shares[name] = np.mean(colored & inside)
    return max(shares, key=shares.get)


def inner(mask):
    """Những điểm mà cả 8 điểm xung quanh cũng thuộc vật (bỏ đường viền)."""
    padded = np.pad(mask, 1)
    result = mask.copy()
    for dy in range(3):
        for dx in range(3):
            result &= padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return result


def texture(gray, mask, options):
    """GLCM: so độ sáng hai điểm cạnh nhau. LBP: so mỗi điểm với 8 điểm xung quanh."""
    levels = (gray * options["gray_levels"] // 256).astype(int)  # gom bớt mức xám
    difference = np.concatenate([
        (levels[:, :-1] - levels[:, 1:])[mask[:, :-1] & mask[:, 1:]],
        (levels[:-1, :] - levels[1:, :])[mask[:-1, :] & mask[1:, :]],
    ])
    if difference.size == 0:
        difference = np.zeros(1)
    contrast = np.mean(difference ** 2)                 # cao = sần sùi
    smoothness = np.mean(1 / (1 + np.abs(difference)))  # cao = nhẵn đều

    center = gray[1:-1, 1:-1]
    around = [gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:], gray[1:-1, 2:],
              gray[2:, 2:], gray[2:, 1:-1], gray[2:, :-2], gray[1:-1, :-2]]
    bits = np.stack([neighbor > center + options["lbp_tolerance"] for neighbor in around])
    changes = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    inside = inner(mask)[1:-1, 1:-1]
    rough_points = np.mean(changes[inside] > 2) if inside.any() else 0.0  # cao = vân rối
    return contrast, smoothness, rough_points


def measure(image, width, height, size, options, mask_image=None, background=None):
    """Trả về các đặc điểm của một ảnh đã cắt. width, height là kích thước khung gốc.

    Có mask_image thì chỉ đo trên vật; không có thì đo cả khung.
    """
    area = content_area(image.convert("RGB"), width, height, size)
    hsv = np.asarray(area.convert("HSV"), float) / 255
    gray = np.asarray(area.convert("L"), float)
    mask = np.ones(gray.shape, bool)
    if mask_image is not None:
        cut = content_area(mask_image.convert("L"), width, height, size)
        found = np.asarray(cut) >= background["threshold"]
        if found.mean() >= background["min_fraction"]:  # tách hỏng thì dùng cả khung
            mask = found
    # ảnh quá dẹt thì lặp mép cho đủ 3x3 điểm
    pad = ((0, max(0, 3 - gray.shape[0])), (0, max(0, 3 - gray.shape[1])))
    gray, mask = np.pad(gray, pad, mode="edge"), np.pad(mask, pad, mode="edge")
    hsv = np.pad(hsv, (*pad, (0, 0)), mode="edge")
    hue, saturation, value = hsv[mask].T
    contrast, smoothness, rough_points = texture(gray, mask, options)
    step_y, step_x = np.gradient(gray)
    edges = np.hypot(step_x, step_y)[inner(mask)]
    outline = np.sum(mask & ~inner(mask))
    return {
        "mau": main_color(hue, saturation, value, options),
        "do_dam_mau": saturation.mean(),
        "da_dang_mau": saturation.std(),
        "do_sang": value.mean(),
        "do_bong": np.mean((value > options["shine_value"]) & (saturation < options["shine_saturation"])),
        "do_san": contrast,
        "do_nhan": smoothness,
        "do_hat": rough_points,
        "mat_do_canh": np.mean(edges > options["edge_strength"]) if edges.size else 0.0,
        "dai_rong": max(width, height) / min(width, height),
        "do_phu": mask.mean(),                         # vật chiếm bao nhiêu phần khung
        "do_phuc_tap": outline / np.sqrt(mask.sum()),  # đường viền càng ngoằn ngoèo càng cao
    }


def main(table, config):
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if "split" not in rows[0]:
        sys.exit("Chưa chia tập. Hãy chạy split.py trước.")

    results = []
    for number, row in enumerate(rows, 1):
        mask_file = table.parent / "masks" / row["file"]
        mask = Image.open(mask_file) if mask_file.exists() else None
        with Image.open(table.parent / row["file"]) as image:
            values = measure(image, int(row["width"]), int(row["height"]), int(row["size"]),
                             config["features"], mask, config["background"])
        values = {k: v if k == "mau" else round(float(v), 4) for k, v in values.items()}
        results.append({"file": row["file"], "class": row["class"], "split": row["split"], **values})
        if number % 200 == 0:
            print(f"  đã đo {number}/{len(rows)}")

    output_file = table.parent / "features.csv"
    with open(output_file, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Đã đo {len(results)} ảnh, lưu ở {output_file}")


if __name__ == "__main__":
    parser = arguments("Đo đặc điểm ảnh")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn objects.csv")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.table or Path(settings["output_dir"]) / "objects.csv", settings)
