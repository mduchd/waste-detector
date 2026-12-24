"""Cắt từng vật theo khung, đưa về cùng kích thước. Dataset gốc không bị sửa.

Cách chạy:  python scripts/data/crop_resize.py <thư mục 1> [thư mục 2 ...] [--out <thư mục kết quả>]
"""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageOps

from check_dataset import find_images, label_for, read_boxes
from settings import arguments, load_config


def crop_object(image, box, size):
    """Cắt theo khung, giữ nguyên tỉ lệ, phần thừa đệm màu đen.

    Trả về (ảnh size × size, kích thước khung trước khi phóng).
    """
    _, x, y, w, h = box                  # nhãn ghi theo tỉ lệ 0-1, x y là TÂM khung
    width, height = image.size

    # đổi ra 4 cạnh tính bằng điểm ảnh, không cho lòi ra ngoài ảnh
    left = max(0, round((x - w / 2) * width))
    top = max(0, round((y - h / 2) * height))
    right = min(width, round((x + w / 2) * width))
    bottom = min(height, round((y + h / 2) * height))

    # khung phải rộng và cao ít nhất 1 điểm ảnh
    right = max(right, left + 1)
    bottom = max(bottom, top + 1)

    crop = image.crop((left, top, right, bottom))
    resized = ImageOps.pad(crop, (size, size), color=0)    # phóng/thu rồi đệm đen
    return resized, crop.size


def write_table(target, rows):
    """Ghi objects.csv: mỗi dòng là một vật đã cắt."""
    with open(target / "objects.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(folders, target, config):
    images = find_images(folders, config)
    target.mkdir(parents=True, exist_ok=True)
    size = config["image_size"]
    rows = []

    for number, (path, classes) in enumerate(images):
        label = label_for(path)
        if not label.exists():
            continue
        boxes, _ = read_boxes(label, classes, config)
        if not boxes:
            continue

        with Image.open(path) as opened:
            image = opened.convert("RGB")

        # mỗi khung cắt thành một ảnh riêng
        for index, box in enumerate(boxes):
            result, (width, height) = crop_object(image, box, size)
            name = f"{number:06d}_{path.stem}_{index}.png"    # số ở đầu để không trùng tên
            result.save(target / name)
            rows.append({
                "file": name,
                "source": str(path.resolve()),
                "class": box[0],
                "width": width,
                "height": height,
                "size": size,
            })

    if not rows:
        sys.exit("Không có khung nào để cắt.")
    write_table(target, rows)
    print(f"Đã cắt {len(rows)} ảnh, lưu ở {target}")


if __name__ == "__main__":
    parser = arguments("Cắt ảnh theo khung")
    parser.add_argument("folders", nargs="+", type=Path, help="một hoặc nhiều thư mục dataset")
    parser.add_argument("--out", type=Path, help="thư mục kết quả")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_target = Path(settings["output_dir"])
    main(options.folders, options.out or default_target, settings)
