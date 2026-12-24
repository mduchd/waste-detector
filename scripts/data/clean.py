"""Làm sạch dữ liệu: kiểm tra dataset, bỏ dữ liệu lỗi, gộp nhiều dataset thành một.

Cách chạy:
  python scripts/data/clean.py <thư mục 1> [thư mục 2 ...]           làm sạch
  python scripts/data/clean.py <thư mục 1> [thư mục 2 ...] --check   chỉ báo lỗi, không ghi gì
  thêm --out <thư mục mới> để đổi nơi lưu kết quả

Dataset gốc không bị sửa. Kết quả: ảnh, nhãn, classes.txt và clean_report.csv.

Mỗi ảnh đi kèm một file nhãn .txt cùng tên, nằm cạnh ảnh, hoặc ảnh ở thư mục
images/ còn nhãn ở thư mục labels/. Tên loại rác lấy từ classes.txt hoặc data.yaml
của từng dataset. Không có thì lấy "classes" trong file cấu hình.
"rename_classes" dùng để gộp các tên khác nhau.
"""
import csv
import hashlib
import shutil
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
# Phần 3: kiểm tra (chỉ báo lỗi)
# ---------------------------------------------------------------------------

def is_readable(image_path):
    """Thử mở ảnh. Mở được thì True."""
    try:
        with Image.open(image_path) as opened:
            opened.load()
    except OSError:
        return False
    return True


def check(folders, config):
    """Chỉ đọc và in ra các lỗi, không sửa gì."""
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


# ---------------------------------------------------------------------------
# Phần 4: dọn khung trong một ảnh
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
# Phần 5: các việc phụ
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
# Phần 6: chạy làm sạch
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
    parser.add_argument("--check", action="store_true", help="chỉ báo lỗi, không ghi gì")
    options = parser.parse_args()
    settings = load_config(options.config)

    if options.check:
        check(options.folders, settings)
    else:
        default_target = Path(settings["clean"]["output_dir"])
        main(options.folders, options.out or default_target, settings)
