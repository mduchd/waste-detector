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


# ---------------------------------------------------------------------------
# Phần 1: tìm tên các loại rác
# ---------------------------------------------------------------------------

def names_in_yaml(path):
    """Đọc mục "names" trong data.yaml (kiểu Roboflow xuất ra).

    Có 2 kiểu viết:
        names: ['a', 'b']          (cùng một dòng)
        names:                     (mỗi tên một dòng)
          - a                      (hoặc "0: a")
    """
    lines = path.read_text(encoding="utf-8-sig").splitlines()

    for number, line in enumerate(lines):
        if not line.startswith("names:"):
            continue

        after_colon = line[len("names:"):].strip()
        if after_colon.startswith("["):
            # kiểu cùng một dòng: bỏ ngoặc vuông rồi cắt theo dấu phẩy
            items = after_colon.strip("[]").split(",")
        else:
            # kiểu mỗi tên một dòng: đọc các dòng bên dưới
            items = []
            for item in lines[number + 1:]:
                is_empty = not item.strip()
                is_inside_list = item[:1].isspace() or item.startswith("-")
                if is_empty or not is_inside_list:
                    break
                text = item.strip().lstrip("-")
                name = text.split(":", 1)[-1]     # "0: a" lấy phần "a"
                items.append(name)

        names = []
        for item in items:
            if item.strip():
                names.append(item.strip().strip("'\""))   # bỏ khoảng trắng và dấu nháy
        return names

    return []


def read_classes_file(path):
    """Đọc classes.txt: mỗi dòng một tên loại."""
    names = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name = line.strip()
        if name:
            names.append(name)
    return names


def find_classes(folder, root, config):
    """Tìm classes.txt hoặc data.yaml từ thư mục chứa ảnh ngược lên đến gốc dataset."""
    places = [folder]
    places.extend(folder.parents)          # thư mục cha, ông, ...

    for place in places:
        classes_file = place / "classes.txt"
        if classes_file.exists():
            return read_classes_file(classes_file)

        yaml_file = place / "data.yaml"
        if yaml_file.exists():
            names = names_in_yaml(yaml_file)
            if names:
                return names

        if place == root:                  # không tìm cao hơn gốc dataset
            break

    if not config["classes"]:
        sys.exit(f"Không tìm thấy classes.txt hay data.yaml cho {folder}, "
                 f"và cấu hình cũng chưa có 'classes'.")
    return config["classes"]


# ---------------------------------------------------------------------------
# Phần 2: tìm ảnh và đọc nhãn
# ---------------------------------------------------------------------------

def find_images(folders, config):
    """Tìm mọi ảnh trong các dataset.

    Trả về danh sách các cặp (đường dẫn ảnh, danh sách tên loại).
    """
    found = []
    classes_of_folder = {}   # nhớ lại, để mỗi thư mục chỉ phải tìm một lần

    for root in folders:
        if not root.is_dir():
            sys.exit(f"Không có thư mục {root}")

        for path in sorted(root.rglob("*")):        # mọi file trong mọi thư mục con
            if path.suffix.lower() not in config["image_types"]:
                continue                            # không phải ảnh
            if path.parent not in classes_of_folder:
                classes_of_folder[path.parent] = find_classes(path.parent, root, config)
            found.append((path, classes_of_folder[path.parent]))

    if not found:
        sys.exit("Không thấy ảnh nào.")
    return found


def label_for(image):
    """Tìm file nhãn của một ảnh. Không có thì trả về đường dẫn cạnh ảnh (chưa tồn tại)."""
    beside = image.with_suffix(".txt")
    if beside.exists():
        return beside

    # Không nằm cạnh ảnh: thử đổi thư mục "images" trong đường dẫn thành "labels"
    parts = list(beside.parts)
    for i in range(len(parts) - 2, -1, -1):        # đi từ thư mục gần ảnh nhất trở lên
        if parts[i].lower() == "images":
            new_parts = parts[:i] + ["labels"] + parts[i + 1:]
            separate = Path(*new_parts)
            if separate.exists():
                return separate
            return beside

    return beside


def read_boxes(label_file, classes, config):
    """Đọc file nhãn. Mỗi dòng: số_lớp tâm_x tâm_y rộng cao (tỉ lệ 0-1).

    Trả về (danh sách khung, số dòng sai). Mỗi khung là (tên loại, x, y, rộng, cao).
    """
    boxes = []
    errors = 0

    for line in label_file.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue

        try:
            class_id, x, y, w, h = line.split()     # phải có đúng 5 phần
            class_id = int(class_id)
            x = float(x)
            y = float(y)
            w = float(w)
            h = float(h)
        except ValueError:
            errors += 1
            continue

        # khung phải nằm trong ảnh (cho lệch 0.002 vì làm tròn số)
        left = x - w / 2
        top = y - h / 2
        right = x + w / 2
        bottom = y + h / 2
        inside = min(left, top) >= -0.002 and max(right, bottom) <= 1.002

        class_is_valid = 0 <= class_id < len(classes)
        size_is_valid = w > 0 and h > 0
        if not (class_is_valid and size_is_valid and inside):
            errors += 1
            continue

        old_name = classes[class_id]
        name = config["rename_classes"].get(old_name, old_name)   # đổi tên nếu cấu hình yêu cầu
        boxes.append((name, x, y, w, h))

    return boxes, errors


# ---------------------------------------------------------------------------
# Phần 3: chạy kiểm tra
# ---------------------------------------------------------------------------

def is_readable(image_path):
    """Thử mở ảnh. Mở được thì True."""
    try:
        with Image.open(image_path) as opened:
            opened.load()
    except OSError:
        return False
    return True


def main(folders, config):
    images = find_images(folders, config)

    count = Counter()        # số khung của mỗi loại
    broken = []              # ảnh hỏng
    no_box = []              # ảnh chưa có khung
    wrong_line = []          # ảnh có dòng nhãn sai
    many_boxes = []          # ảnh nhiều hơn 1 khung

    for image, classes in images:
        for name in classes:
            new_name = config["rename_classes"].get(name, name)
            count[new_name] += 0       # loại chưa có ảnh vẫn hiện số 0

        if not is_readable(image):
            broken.append(str(image))
            continue

        label = label_for(image)
        boxes = []
        errors = 0
        if label.exists():
            boxes, errors = read_boxes(label, classes, config)

        if errors:
            wrong_line.append(str(image))
        if not boxes:
            no_box.append(str(image))
        if len(boxes) > 1:
            many_boxes.append(str(image))
        for box in boxes:
            count[box[0]] += 1

    print(f"Tổng số ảnh: {len(images)}")
    print("\nSố khung mỗi loại:")
    for name, number in count.items():
        print(f"  {name:15} {number}")

    problems = {
        "Ảnh hỏng": broken,
        "Chưa có khung": no_box,
        "Dòng nhãn sai": wrong_line,
        "Nhiều hơn 1 khung": many_boxes,
    }
    for title, names in problems.items():
        print(f"\n{title}: {len(names)}")
        for name in names:
            print(f"  {name}")


if __name__ == "__main__":
    parser = arguments("Kiểm tra dataset")
    parser.add_argument("folders", nargs="+", type=Path, help="một hoặc nhiều thư mục dataset")
    options = parser.parse_args()
    main(options.folders, load_config(options.config))
