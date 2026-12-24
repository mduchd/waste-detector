"""Chia ảnh thành 3 tập: train (học), val (chỉnh), test (kiểm tra).

Cách chạy:  python scripts/data/split.py [đường dẫn objects.csv]
Ghi thêm cột "split" vào file đó. Tỉ lệ chia nằm trong file cấu hình.

Thứ tự công việc (xem hàm main ở gần cuối file):
  1. Đọc danh sách vật đã cắt.
  2. Gom các ảnh gần giống nhau thành nhóm.
  3. Chia các nhóm vào train, val, test.
  4. Ghi kết quả.
"""
import csv
import random
from collections import Counter
from pathlib import Path

from PIL import Image

from settings import arguments, load_config


# ---------------------------------------------------------------------------
# Phần 1: đọc và ghi file danh sách
# ---------------------------------------------------------------------------

def read_table(table):
    """Đọc objects.csv. Mỗi dòng là một vật đã cắt."""
    with open(table, newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    return rows


def write_table(table, rows):
    """Ghi lại objects.csv, lúc này mỗi dòng đã có thêm cột "split"."""
    column_names = rows[0].keys()
    with open(table, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(rows)


def objects_by_image(rows):
    """Một ảnh gốc có thể cắt ra nhiều vật. Gom các vật theo ảnh gốc.

    Kết quả có dạng: {đường dẫn ảnh gốc: [vật 1, vật 2, ...]}
    """
    objects = {}
    for row in rows:
        image_path = row["source"]
        if image_path not in objects:
            objects[image_path] = []
        objects[image_path].append(row)
    return objects


# ---------------------------------------------------------------------------
# Phần 2: tìm ảnh gần giống nhau
# ---------------------------------------------------------------------------

def fingerprint(path):
    """Đổi một ảnh thành dãy 64 số 0 và 1 (cách này tên là dHash).

    Hai ảnh gần giống nhau sẽ cho hai dãy gần giống nhau.
    """
    with Image.open(path) as image:
        gray = image.convert("L")                      # đổi sang đen trắng
        small = gray.resize((9, 8), Image.LANCZOS)     # ngang 9 ô, dọc 8 ô
        pixels = small.tobytes()                       # 72 độ sáng xếp một hàng

    bits = ""
    for row in range(8):
        for column in range(8):
            position = row * 9 + column
            left = pixels[position]
            right = pixels[position + 1]
            if left > right:
                bits = bits + "1"
            else:
                bits = bits + "0"
    # Cất dãy dưới dạng một con số, để so hàng triệu cặp ảnh cho nhanh.
    return int(bits, 2)


def count_differences(first, second):
    """Đếm xem hai dãy khác nhau ở bao nhiêu chỗ."""
    mixed = first ^ second          # chỗ giống thành 0, chỗ khác thành 1
    as_text = bin(mixed)            # viết ra dạng chữ "0b0101..."
    return as_text.count("1")       # đếm số chỗ khác


def find_leader(leaders, image_number):
    """Tìm trưởng nhóm của một ảnh.

    leaders[i] là ảnh đứng trên ảnh i. Trưởng nhóm là ảnh đứng trên chính nó.
    Đi ngược lên cho tới khi gặp trưởng nhóm.
    """
    while leaders[image_number] != image_number:
        image_number = leaders[image_number]
    return image_number


def group_similar(fingerprints, max_difference):
    """Gom các ảnh gần giống nhau thành nhóm.

    Trả về danh sách các nhóm, mỗi nhóm là danh sách số thứ tự ảnh.
    """
    total_images = len(fingerprints)

    # Lúc đầu mỗi ảnh là một nhóm riêng, tự làm trưởng nhóm.
    leaders = []
    for i in range(total_images):
        leaders.append(i)

    # So từng cặp ảnh. Giống nhau thì nhập hai nhóm làm một.
    for i in range(total_images):
        for j in range(i):
            differences = count_differences(fingerprints[i], fingerprints[j])
            if differences <= max_difference:
                leader_of_i = find_leader(leaders, i)
                leader_of_j = find_leader(leaders, j)
                leaders[leader_of_i] = leader_of_j

    # Ảnh nào chung trưởng nhóm thì xếp chung một danh sách.
    groups = {}
    for i in range(total_images):
        leader = find_leader(leaders, i)
        if leader not in groups:
            groups[leader] = []
        groups[leader].append(i)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Phần 3: chia nhóm vào train, val, test
# ---------------------------------------------------------------------------

def most_common_class(members):
    """Loại rác xuất hiện nhiều nhất trong một nhóm."""
    count = Counter()
    for row in members:
        count[row["class"]] += 1
    top_name, top_number = count.most_common(1)[0]
    return top_name


def groups_by_class(groups, images, objects):
    """Xếp các nhóm theo loại rác, để loại nào cũng được chia đủ 3 tập.

    Kết quả có dạng: {loại rác: [nhóm 1, nhóm 2, ...]}
    """
    by_class = {}
    for group in groups:
        # lấy tất cả vật của tất cả ảnh trong nhóm
        members = []
        for image_number in group:
            image_path = images[image_number]
            members.extend(objects[image_path])

        class_name = most_common_class(members)
        if class_name not in by_class:
            by_class[class_name] = []
        by_class[class_name].append(members)
    return by_class


def most_missing_split(ratios, total, used):
    """Tập nào đang thiếu nhiều vật nhất so với tỉ lệ cần có."""
    best_split = None
    best_missing = None
    for split_name in ratios:
        wanted = ratios[split_name] * total
        missing = wanted - used[split_name]
        if best_split is None or missing > best_missing:
            best_split = split_name
            best_missing = missing
    return best_split


def assign_splits(by_class, ratios, seed):
    """Ghi vào mỗi vật xem nó thuộc train, val hay test.

    Cả nhóm ảnh giống nhau luôn vào cùng một tập.
    """
    shuffler = random.Random(seed)  # cùng seed thì lần nào chạy cũng chia như nhau

    for class_name in sorted(by_class):
        class_groups = by_class[class_name]
        shuffler.shuffle(class_groups)              # trộn ngẫu nhiên
        class_groups.sort(key=len, reverse=True)    # nhóm to xếp trước

        total = 0
        for members in class_groups:
            total = total + len(members)

        used = Counter()  # mỗi tập đã nhận bao nhiêu vật
        for members in class_groups:
            split_name = most_missing_split(ratios, total, used)
            used[split_name] += len(members)
            for row in members:
                row["split"] = split_name


# ---------------------------------------------------------------------------
# Phần 4: in kết quả và chạy
# ---------------------------------------------------------------------------

def print_summary(rows, ratios, total_images, groups):
    """In số nhóm, và số vật mỗi loại trong từng tập."""
    largest_group = 0
    for group in groups:
        if len(group) > largest_group:
            largest_group = len(group)
    print(f"{total_images} ảnh gốc, gom thành {len(groups)} nhóm, "
          f"nhóm lớn nhất {largest_group} ảnh")

    class_names = set()
    count = Counter()
    for row in rows:
        class_names.add(row["class"])
        count[row["split"], row["class"]] += 1

    for split_name in ratios:
        detail = {}
        split_total = 0
        for class_name in sorted(class_names):
            number = count[split_name, class_name]
            detail[class_name] = number
            split_total = split_total + number
        print(f"{split_name:6} {split_total:5}  {detail}")


def main(table, config):
    ratios = config["split"]["ratios"]
    max_difference = config["split"]["max_difference"]
    seed = config["split"]["seed"]

    # 1. đọc danh sách vật đã cắt
    rows = read_table(table)
    objects = objects_by_image(rows)

    # 2. gom ảnh gần giống nhau
    images = sorted(objects)
    fingerprints = []
    for image_path in images:
        fingerprints.append(fingerprint(image_path))
    groups = group_similar(fingerprints, max_difference)

    # 3. chia vào train, val, test
    by_class = groups_by_class(groups, images, objects)
    assign_splits(by_class, ratios, seed)

    # 4. ghi kết quả
    write_table(table, rows)
    print_summary(rows, ratios, len(images), groups)


if __name__ == "__main__":
    parser = arguments("Chia tập train/val/test")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn objects.csv")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_table = Path(settings["output_dir"]) / "objects.csv"
    main(options.table or default_table, settings)
