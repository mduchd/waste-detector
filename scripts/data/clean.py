"""Làm sạch dataset và gộp nhiều dataset thành một. Dataset gốc không bị sửa.

Cách chạy:  python scripts/data/clean.py <thư mục 1> [thư mục 2 ...] [--out <thư mục mới>]
Kết quả: ảnh, nhãn, classes.txt và clean_report.csv (đã bỏ gì, vì sao).
"""
import csv
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from check_dataset import find_images, label_for, read_boxes
from settings import arguments, load_config


def overlap(first, second):
    """IoU: phần chung chia cho phần gộp của hai khung (0 = rời nhau, 1 = trùng khít)."""
    _, x1, y1, w1, h1 = first
    _, x2, y2, w2, h2 = second
    width = max(0, min(x1 + w1 / 2, x2 + w2 / 2) - max(x1 - w1 / 2, x2 - w2 / 2))
    height = max(0, min(y1 + h1 / 2, y2 + h2 / 2) - max(y1 - h1 / 2, y2 - h2 / 2))
    common = width * height
    return common / (w1 * h1 + w2 * h2 - common)


def clean_boxes(boxes, options):
    """Trả về (khung giữ lại, ghi chú). Khung giữ lại là None nếu hai nhãn mâu thuẫn."""
    notes, kept = [], []
    for box in sorted(boxes, key=lambda b: -b[3] * b[4]):  # xét khung to trước
        if box[3] * box[4] < options["min_box_area"]:
            notes.append("bỏ 1 khung quá nhỏ")
            continue
        same = next((other for other in kept if overlap(box, other) >= options["max_iou"]), None)
        if same is None:
            kept.append(box)
        elif same[0] == box[0]:
            notes.append("bỏ 1 khung vẽ đè")
        else:
            return None, [f"một vật bị gắn hai loại: {same[0]} và {box[0]}"]
    return kept, notes


def main(folders, target, config):
    if target.exists() and any(target.iterdir()):
        sys.exit(f"{target} đã có file. Hãy xóa hoặc chọn thư mục khác bằng --out.")
    if any(target.resolve().is_relative_to(folder.resolve()) for folder in folders):
        sys.exit("Thư mục kết quả không được nằm trong dataset gốc.")

    images = find_images(folders, config)
    # một danh sách loại chung, vì mỗi dataset có thể đánh số khác nhau
    classes = list(config["classes"])
    for _, names in images:
        for name in names:
            name = config["rename_classes"].get(name, name)
            if name not in classes:
                classes.append(name)

    target.mkdir(parents=True, exist_ok=True)
    report, seen, total = [], {}, Counter()

    def note(path, action, reason):
        report.append({"image": str(path), "action": action, "reason": reason})
        total[action, reason] += 1

    for number, (path, names) in enumerate(images):
        try:
            with Image.open(path) as image:
                image.load()
        except OSError:
            note(path, "bỏ ảnh", "ảnh hỏng")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            note(path, "bỏ ảnh", "trùng y hệt ảnh khác")
            continue
        seen[digest] = path

        label = label_for(path)
        boxes, errors = read_boxes(label, names, config) if label.exists() else ([], 0)
        if errors:
            note(path, "sửa nhãn", "bỏ dòng nhãn viết sai")
        boxes, notes = clean_boxes(boxes, config["clean"])
        if boxes is None:
            note(path, "bỏ ảnh", notes[0])
            continue
        for text in notes:
            note(path, "sửa nhãn", text)
        if not boxes:
            note(path, "bỏ ảnh", "không có khung dùng được")
            continue
        if len(boxes) > 1:
            note(path, "xem lại", "nhiều hơn 1 khung")

        name = f"{number:06d}_{path.stem}"  # số ở đầu để không trùng tên
        shutil.copy2(path, target / (name + path.suffix.lower()))
        lines = [f"{classes.index(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
        (target / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        total["giữ"] += 1

    (target / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    with open(target / "clean_report.csv", "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=["image", "action", "reason"])
        writer.writeheader()
        writer.writerows(report)

    print(f"Đầu vào {len(images)} ảnh, giữ lại {total.pop('giữ', 0)} ảnh, lưu ở {target}")
    for (action, reason), number in total.most_common():
        print(f"  {action}: {reason}: {number}")


if __name__ == "__main__":
    parser = arguments("Làm sạch dataset")
    parser.add_argument("folders", nargs="+", type=Path, help="một hoặc nhiều thư mục dataset")
    parser.add_argument("--out", type=Path, help="thư mục kết quả, phải trống")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.folders, options.out or Path(settings["clean"]["output_dir"]), settings)
