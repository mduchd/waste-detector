"""Kiểm tra dataset: mỗi ảnh đi kèm một file nhãn .txt cùng tên. Chỉ đọc, không sửa.

File nhãn nằm cạnh ảnh, hoặc ảnh ở thư mục images/ còn nhãn ở thư mục labels/.

Cách chạy:  python scripts/data/check_dataset.py <thư mục 1> [thư mục 2 ...]

Tên loại rác lấy từ classes.txt hoặc data.yaml của từng dataset. Không có thì lấy
"classes" trong file cấu hình. "rename_classes" dùng để gộp các tên khác nhau.
"""
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from settings import arguments, load_config


def names_in_yaml(path):
    """Đọc mục "names" trong data.yaml (kiểu Roboflow xuất ra)."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for number, line in enumerate(lines):
        if not line.startswith("names:"):
            continue
        inline = line[len("names:"):].strip()
        if inline.startswith("["):  # names: ['a', 'b']
            items = inline.strip("[]").split(",")
        else:                       # mỗi tên một dòng: "- a" hoặc "0: a"
            items = []
            for item in lines[number + 1:]:
                if not item.strip() or not (item[0].isspace() or item.startswith("-")):
                    break
                items.append(item.strip().lstrip("-").split(":", 1)[-1])
        return [item.strip().strip("'\"") for item in items if item.strip()]
    return []


def find_classes(folder, root, config):
    """Tìm classes.txt hoặc data.yaml từ thư mục chứa ảnh ngược lên đến gốc dataset."""
    for place in [folder, *folder.parents]:
        listing = place / "classes.txt"
        if listing.exists():
            names = [line.strip() for line in listing.read_text(encoding="utf-8-sig").splitlines()]
            return [name for name in names if name]
        if (place / "data.yaml").exists():
            names = names_in_yaml(place / "data.yaml")
            if names:
                return names
        if place == root:
            break
    if not config["classes"]:
        sys.exit(f"Không tìm thấy classes.txt hay data.yaml cho {folder}, và cấu hình cũng chưa có 'classes'.")
    return config["classes"]


def find_images(folders, config):
    """Trả về (ảnh, danh sách tên loại) của mọi ảnh trong các dataset."""
    found, cache = [], {}
    for root in folders:
        if not root.is_dir():
            sys.exit(f"Không có thư mục {root}")
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in config["image_types"]:
                continue
            if path.parent not in cache:
                cache[path.parent] = find_classes(path.parent, root, config)
            found.append((path, cache[path.parent]))
    if not found:
        sys.exit("Không thấy ảnh nào.")
    return found


def label_for(image):
    """Tìm file nhãn của một ảnh. Không có thì trả về đường dẫn cạnh ảnh (chưa tồn tại)."""
    beside = image.with_suffix(".txt")
    parts = list(beside.parts)
    for i in range(len(parts) - 2, -1, -1):
        if not beside.exists() and parts[i].lower() == "images":
            separate = Path(*parts[:i], "labels", *parts[i + 1:])
            return separate if separate.exists() else beside
    return beside


def read_boxes(label_file, classes, config):
    """Mỗi dòng nhãn: số_lớp tâm_x tâm_y rộng cao (tỉ lệ 0-1). Trả về (khung, số dòng sai)."""
    boxes, errors = [], 0
    for line in label_file.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            class_id, x, y, w, h = line.split()
            class_id, x, y, w, h = int(class_id), float(x), float(y), float(w), float(h)
            inside = min(x - w / 2, y - h / 2) >= -0.002 and max(x + w / 2, y + h / 2) <= 1.002
            if not (0 <= class_id < len(classes) and w > 0 and h > 0 and inside):
                raise ValueError
            name = config["rename_classes"].get(classes[class_id], classes[class_id])
            boxes.append((name, x, y, w, h))
        except ValueError:
            errors += 1
    return boxes, errors


def main(folders, config):
    images = find_images(folders, config)
    count = Counter()
    problems = {"Ảnh hỏng": [], "Chưa có khung": [], "Dòng nhãn sai": [], "Nhiều hơn 1 khung": []}
    for image, classes in images:
        for name in classes:
            count[config["rename_classes"].get(name, name)] += 0  # loại chưa có ảnh vẫn hiện số 0
        try:
            with Image.open(image) as opened:
                opened.load()
        except OSError:
            problems["Ảnh hỏng"].append(str(image))
            continue

        label = label_for(image)
        boxes, errors = read_boxes(label, classes, config) if label.exists() else ([], 0)
        if errors:
            problems["Dòng nhãn sai"].append(str(image))
        if not boxes:
            problems["Chưa có khung"].append(str(image))
        if len(boxes) > 1:
            problems["Nhiều hơn 1 khung"].append(str(image))
        count.update(box[0] for box in boxes)

    print(f"Tổng số ảnh: {len(images)}")
    print("\nSố khung mỗi loại:")
    for name, number in count.items():
        print(f"  {name:15} {number}")
    for title, names in problems.items():
        print(f"\n{title}: {len(names)}")
        for name in names:
            print(f"  {name}")


if __name__ == "__main__":
    parser = arguments("Kiểm tra dataset")
    parser.add_argument("folders", nargs="+", type=Path, help="một hoặc nhiều thư mục dataset")
    options = parser.parse_args()
    main(options.folders, load_config(options.config))
