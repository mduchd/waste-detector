"""Chia ảnh thành 3 tập: train (học), val (chỉnh), test (kiểm tra).

Cách chạy:  python scripts/data/split.py [đường dẫn objects.csv]
Ghi thêm cột "split" vào file đó. Tỉ lệ chia nằm trong file cấu hình.
"""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from settings import arguments, load_config


def fingerprint(path):
    """dHash: thu ảnh còn 9x8 điểm xám, ghi lại điểm bên trái có sáng hơn bên phải không."""
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8), Image.LANCZOS).tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            value = (value << 1) | (left > pixels[row * 9 + column + 1])
    return value


def group_similar(hashes, max_difference):
    """Gom các ảnh gần giống nhau (khác không quá max_difference trên 64 bit) thành một nhóm."""
    parent = list(range(len(hashes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        for j in range(i):
            if bin(hashes[i] ^ hashes[j]).count("1") <= max_difference:
                parent[root(i)] = root(j)
    groups = defaultdict(list)
    for i in range(len(hashes)):
        groups[root(i)].append(i)
    return list(groups.values())


def main(table, config):
    ratios = config["split"]["ratios"]
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    objects = defaultdict(list)  # ảnh gốc -> các vật cắt từ ảnh đó
    for row in rows:
        objects[row["source"]].append(row)

    images = sorted(objects)
    groups = group_similar([fingerprint(path) for path in images],
                           config["split"]["max_difference"])

    by_class = defaultdict(list)  # loại rác -> các nhóm, để loại nào cũng chia đủ 3 tập
    for group in groups:
        members = [row for i in group for row in objects[images[i]]]
        main_class = Counter(row["class"] for row in members).most_common(1)[0][0]
        by_class[main_class].append(members)

    shuffler = random.Random(config["split"]["seed"])
    for name in sorted(by_class):
        class_groups = by_class[name]
        shuffler.shuffle(class_groups)
        class_groups.sort(key=len, reverse=True)  # nhóm to xếp trước
        total = sum(len(members) for members in class_groups)
        used = Counter()
        for members in class_groups:
            split = max(ratios, key=lambda s: ratios[s] * total - used[s])  # tập đang thiếu nhất
            used[split] += len(members)
            for row in members:
                row["split"] = split

    with open(table, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(images)} ảnh gốc, gom thành {len(groups)} nhóm, nhóm lớn nhất {max(map(len, groups))} ảnh")
    table_count = Counter((row["split"], row["class"]) for row in rows)
    for split in ratios:
        detail = {name: table_count[split, name] for name in sorted({row["class"] for row in rows})}
        print(f"{split:6} {sum(detail.values()):5}  {detail}")


if __name__ == "__main__":
    parser = arguments("Chia tập train/val/test")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn objects.csv")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.table or Path(settings["output_dir"]) / "objects.csv", settings)
