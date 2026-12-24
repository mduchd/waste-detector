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


# ---------------------------------------------------------------------------
# Phần 1: dọn khung trong một ảnh
# ---------------------------------------------------------------------------

def overlap(first, second):
    """IoU: phần chung chia cho phần gộp của hai khung (0 = rời nhau, 1 = trùng khít)."""
    _, x1, y1, w1, h1 = first
    _, x2, y2, w2, h2 = second

    # bề rộng phần chung = cạnh phải nhỏ hơn trừ cạnh trái lớn hơn
    common_left = max(x1 - w1 / 2, x2 - w2 / 2)
    common_right = min(x1 + w1 / 2, x2 + w2 / 2)
    common_width = max(0, common_right - common_left)

    common_top = max(y1 - h1 / 2, y2 - h2 / 2)
    common_bottom = min(y1 + h1 / 2, y2 + h2 / 2)
    common_height = max(0, common_bottom - common_top)

    common_area = common_width * common_height
    total_area = w1 * h1 + w2 * h2 - common_area
    return common_area / total_area


def box_area(box):
    """Diện tích khung: rộng × cao."""
    _, x, y, w, h = box
    return w * h


def find_overlapping(box, kept, max_iou):
    """Tìm khung đã giữ mà đè lên khung đang xét. Không có thì trả về None."""
    for other in kept:
        if overlap(box, other) >= max_iou:
            return other
    return None


def clean_boxes(boxes, options):
    """Trả về (khung giữ lại, ghi chú). Khung giữ lại là None nếu hai nhãn mâu thuẫn."""
    notes = []
    kept = []

    for box in sorted(boxes, key=box_area, reverse=True):    # xét khung to trước
        if box_area(box) < options["min_box_area"]:
            notes.append("bỏ 1 khung quá nhỏ")
            continue

        same = find_overlapping(box, kept, options["max_iou"])
        if same is None:
            kept.append(box)                                 # không đè khung nào
        elif same[0] == box[0]:
            notes.append("bỏ 1 khung vẽ đè")                 # đè, cùng loại
        else:
            reason = f"một vật bị gắn hai loại: {same[0]} và {box[0]}"
            return None, [reason]                            # đè, khác loại

    return kept, notes


# ---------------------------------------------------------------------------
# Phần 2: các việc phụ
# ---------------------------------------------------------------------------

def check_target(folders, target):
    """Không cho ghi đè, không cho ghi vào trong dataset gốc."""
    if target.exists() and any(target.iterdir()):
        sys.exit(f"{target} đã có file. Hãy xóa hoặc chọn thư mục khác bằng --out.")
    for folder in folders:
        if target.resolve().is_relative_to(folder.resolve()):
            sys.exit("Thư mục kết quả không được nằm trong dataset gốc.")


def common_class_list(images, config):
    """Một danh sách loại chung, vì mỗi dataset có thể đánh số khác nhau."""
    classes = list(config["classes"])
    for _, names in images:
        for name in names:
            new_name = config["rename_classes"].get(name, name)
            if new_name not in classes:
                classes.append(new_name)
    return classes


def is_readable(image_path):
    """Thử mở ảnh. Mở được thì True."""
    try:
        with Image.open(image_path) as image:
            image.load()
    except OSError:
        return False
    return True


def save_image_and_label(path, boxes, number, classes, target):
    """Chép ảnh sang thư mục mới và ghi file nhãn theo số loại chung."""
    name = f"{number:06d}_{path.stem}"    # số ở đầu để không trùng tên
    shutil.copy2(path, target / (name + path.suffix.lower()))

    lines = []
    for class_name, x, y, w, h in boxes:
        class_id = classes.index(class_name)
        lines.append(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

    text = "\n".join(lines) + "\n"
    (target / f"{name}.txt").write_text(text, encoding="utf-8")


def write_report(target, report):
    """Ghi clean_report.csv: ảnh nào bị làm gì, vì sao."""
    with open(target / "clean_report.csv", "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=["image", "action", "reason"])
        writer.writeheader()
        writer.writerows(report)


# ---------------------------------------------------------------------------
# Phần 3: chạy làm sạch
# ---------------------------------------------------------------------------

def main(folders, target, config):
    check_target(folders, target)
    images = find_images(folders, config)
    classes = common_class_list(images, config)
    target.mkdir(parents=True, exist_ok=True)

    report = []          # danh sách ghi chú
    seen = set()         # "vân tay" của các file đã gặp
    total = Counter()    # đếm mỗi loại ghi chú
    kept_images = 0

    def note(path, action, reason):
        report.append({"image": str(path), "action": action, "reason": reason})
        total[action, reason] += 1

    for number, (path, names) in enumerate(images):
        # 1. ảnh hỏng
        if not is_readable(path):
            note(path, "bỏ ảnh", "ảnh hỏng")
            continue

        # 2. ảnh trùng y hệt
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            note(path, "bỏ ảnh", "trùng y hệt ảnh khác")
            continue
        seen.add(digest)

        # 3. đọc nhãn
        label = label_for(path)
        boxes = []
        errors = 0
        if label.exists():
            boxes, errors = read_boxes(label, names, config)
        if errors:
            note(path, "sửa nhãn", "bỏ dòng nhãn viết sai")

        # 4. dọn khung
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

        # 5. chép sang thư mục mới
        save_image_and_label(path, boxes, number, classes, target)
        kept_images += 1

    (target / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    write_report(target, report)

    print(f"Đầu vào {len(images)} ảnh, giữ lại {kept_images} ảnh, lưu ở {target}")
    for (action, reason), number in total.most_common():
        print(f"  {action}: {reason}: {number}")


if __name__ == "__main__":
    parser = arguments("Làm sạch dataset")
    parser.add_argument("folders", nargs="+", type=Path, help="một hoặc nhiều thư mục dataset")
    parser.add_argument("--out", type=Path, help="thư mục kết quả, phải trống")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_target = Path(settings["clean"]["output_dir"])
    main(options.folders, options.out or default_target, settings)
