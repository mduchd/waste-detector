"""Đổi số thành mức (thấp, vừa, cao).

Cách chạy:  python training/discretize.py [đường dẫn features.csv]
Kết quả nằm cạnh features.csv:
  thresholds.json   mốc chia, web sẽ dùng lại
  transactions.csv  mỗi ảnh một dòng toàn chữ
"""
import csv
import json
import sys
from bisect import bisect_left
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
from settings import arguments, load_config

KEEP = ["file", "class", "split"]  # thông tin về ảnh, không phải đặc điểm


def is_number(text):
    """Chữ này có đổi được thành số không."""
    try:
        float(text)
    except ValueError:
        return False
    return True


def learn_thresholds(rows, level_count):
    """Chọn mốc sao cho mỗi mức có số ảnh gần bằng nhau. Chỉ đưa tập train vào đây.

    Ví dụ 3 mức thì lấy 2 mốc: ở 1/3 và 2/3 danh sách đã xếp từ nhỏ đến lớn.
    """
    positions = []
    for i in range(1, level_count):
        positions.append(i / level_count)

    thresholds = {}
    for name in rows[0]:
        if name in KEEP:
            continue
        if not is_number(rows[0][name]):
            continue          # cột chữ sẵn (như màu) thì giữ nguyên

        values = []
        for row in rows:
            values.append(float(row[name]))

        cuts = np.quantile(values, positions)
        unique_cuts = set()
        for cut in cuts:
            unique_cuts.add(float(cut))
        thresholds[name] = sorted(unique_cuts)
    return thresholds


def apply_thresholds(row, thresholds, levels):
    """Đổi một ảnh. Web cũng gọi hàm này để xử lý ảnh mới giống hệt lúc học."""
    converted = {}
    for name, value in row.items():
        if name in thresholds:
            # đếm xem có bao nhiêu mốc nhỏ hơn giá trị này, đó là số thứ tự mức
            level_number = bisect_left(thresholds[name], float(value))
            converted[name] = levels[level_number]
        else:
            converted[name] = value
    return converted


def main(table, config):
    levels = config["levels"]
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    train = []
    for row in rows:
        if row["split"] == "train":
            train.append(row)
    if not train:
        sys.exit("Không có ảnh train. Hãy chạy split.py rồi extract_features.py.")

    # mốc chỉ học từ train, sau đó áp dụng cho mọi ảnh
    thresholds = learn_thresholds(train, len(levels))
    results = []
    for row in rows:
        results.append(apply_thresholds(row, thresholds, levels))

    saved = {"levels": levels, "thresholds": thresholds}
    (table.parent / "thresholds.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")

    output_file = table.parent / "transactions.csv"
    with open(output_file, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Mốc chia (học từ {len(train)} ảnh train):")
    for name, cuts in thresholds.items():
        short_cuts = []
        for cut in cuts:
            short_cuts.append(round(cut, 3))
        print(f"  {name:12} {short_cuts}")
    print(f"Đã đổi {len(results)} ảnh, lưu ở {output_file}")


if __name__ == "__main__":
    parser = arguments("Đổi số thành mức")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn features.csv")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_table = Path(settings["output_dir"]) / "features.csv"
    main(options.table or default_table, settings)
