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


def texture(gray, options):
    """GLCM: so độ sáng hai điểm cạnh nhau. LBP: so mỗi điểm với 8 điểm xung quanh."""
    levels = (gray * options["gray_levels"] // 256).astype(int)  # gom bớt mức xám
    pairs = [(levels[:, :-1], levels[:, 1:]), (levels[:-1, :], levels[1:, :])]
    difference = np.concatenate([(a - b).ravel() for a, b in pairs])
    contrast = np.mean(difference ** 2)                 # cao = sần sùi
    smoothness = np.mean(1 / (1 + np.abs(difference)))  # cao = nhẵn đều

    center = gray[1:-1, 1:-1]
    around = [gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:], gray[1:-1, 2:],
              gray[2:, 2:], gray[2:, 1:-1], gray[2:, :-2], gray[1:-1, :-2]]
    bits = np.stack([neighbor > center + options["lbp_tolerance"] for neighbor in around])
    changes = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    rough_points = np.mean(changes > 2)                 # cao = nhiều hạt, vân rối
    return contrast, smoothness, rough_points


def measure(image, width, height, size, options):
    """Trả về các đặc điểm của một ảnh đã cắt. width, height là kích thước khung gốc."""
    area = content_area(image.convert("RGB"), width, height, size)
    hue, saturation, value = np.moveaxis(np.asarray(area.convert("HSV"), float) / 255, -1, 0)
    gray = np.asarray(area.convert("L"), float)
    # ảnh quá dẹt thì lặp mép cho đủ 3x3 điểm
    gray = np.pad(gray, ((0, max(0, 3 - gray.shape[0])), (0, max(0, 3 - gray.shape[1]))), mode="edge")
    contrast, smoothness, rough_points = texture(gray, options)
    step_y, step_x = np.gradient(gray)
    return {
        "mau": main_color(hue, saturation, value, options),
        "do_dam_mau": saturation.mean(),
        "da_dang_mau": saturation.std(),
        "do_sang": value.mean(),
        "do_bong": np.mean((value > options["shine_value"]) & (saturation < options["shine_saturation"])),
        "do_san": contrast,
        "do_nhan": smoothness,
        "do_hat": rough_points,
        "mat_do_canh": np.mean(np.hypot(step_x, step_y) > options["edge_strength"]),
        "dai_rong": max(width, height) / min(width, height),
    }


def main(table, config):
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if "split" not in rows[0]:
        sys.exit("Chưa chia tập. Hãy chạy split.py trước.")

    results = []
    for number, row in enumerate(rows, 1):
        with Image.open(table.parent / row["file"]) as image:
            values = measure(image, int(row["width"]), int(row["height"]),
                             int(row["size"]), config["features"])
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
