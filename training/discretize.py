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
    try:
        float(text)
        return True
    except ValueError:
        return False


def learn_thresholds(rows, level_count):
    """Chọn mốc sao cho mỗi mức có số ảnh gần bằng nhau. Chỉ đưa tập train vào đây."""
    thresholds = {}
    for name in rows[0]:
        if name in KEEP or not is_number(rows[0][name]):
            continue  # cột chữ sẵn (như màu) thì giữ nguyên
        values = [float(row[name]) for row in rows]
        cuts = np.quantile(values, [i / level_count for i in range(1, level_count)])
        thresholds[name] = sorted({float(cut) for cut in cuts})
    return thresholds


def apply_thresholds(row, thresholds, levels):
    """Đổi một ảnh. Web cũng gọi hàm này để xử lý ảnh mới giống hệt lúc học."""
    return {
        name: levels[bisect_left(thresholds[name], float(value))] if name in thresholds else value
        for name, value in row.items()
    }


def main(table, config):
    levels = config["levels"]
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    train = [row for row in rows if row["split"] == "train"]
    if not train:
        sys.exit("Không có ảnh train. Hãy chạy split.py rồi extract_features.py.")

    thresholds = learn_thresholds(train, len(levels))
    results = [apply_thresholds(row, thresholds, levels) for row in rows]

    saved = {"levels": levels, "thresholds": thresholds}
    (table.parent / "thresholds.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    with open(table.parent / "transactions.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Mốc chia (học từ {len(train)} ảnh train):")
    for name, cuts in thresholds.items():
        print(f"  {name:12} {[round(cut, 3) for cut in cuts]}")
    print(f"Đã đổi {len(results)} ảnh, lưu ở {table.parent / 'transactions.csv'}")


if __name__ == "__main__":
    parser = arguments("Đổi số thành mức")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn features.csv")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.table or Path(settings["output_dir"]) / "features.csv", settings)
