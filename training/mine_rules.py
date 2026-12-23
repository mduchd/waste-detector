"""Tìm luật "đặc điểm -> loại rác" bằng Apriori, chỉ học trên tập train.

Cách chạy:  python training/mine_rules.py [đường dẫn transactions.csv]
Kết quả: rules.json nằm cạnh transactions.csv.
"""
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
from settings import arguments, load_config

KEEP = ["file", "class", "split"]


def items_of(row):
    """Một ảnh thành tập các món, ví dụ {"mau=cam_nau", "do_san=cao"}."""
    return {f"{name}={value}" for name, value in row.items() if name not in KEEP}


def mine(rows, options):
    total = len(rows)
    # mỗi món / mỗi loại được ghi thành một số nhị phân: bit thứ i = ảnh thứ i có nó
    item_mask, class_mask = {}, {}
    for i, row in enumerate(rows):
        for item in items_of(row):
            item_mask[item] = item_mask.get(item, 0) | (1 << i)
        class_mask[row["class"]] = class_mask.get(row["class"], 0) | (1 << i)
    count = lambda mask: bin(mask).count("1")

    # số ảnh tối thiểu tính riêng cho từng loại, để loại ít ảnh không bị mất luật
    needed = {name: max(options["min_count"], options["min_class_support"] * count(mask))
              for name, mask in class_mask.items()}

    rules = []
    level = {(item,): mask for item, mask in sorted(item_mask.items())}
    for size in range(1, options["max_items"] + 1):
        frequent = {}
        for itemset, mask in level.items():
            for name, members in class_mask.items():
                both = count(mask & members)
                if both < needed[name]:
                    continue
                frequent[itemset] = mask
                confidence = both / count(mask)
                lift = confidence / (count(members) / total)
                if confidence >= options["min_confidence"] and lift >= options["min_lift"]:
                    rules.append({"if": list(itemset), "then": name, "count": both,
                                  "support": both / total, "confidence": confidence, "lift": lift})
        if size == options["max_items"]:
            break
        # ghép hai tập chỉ khác món cuối; mọi tập con của tập mới đều phải phổ biến
        level = {}
        for first, second in combinations(sorted(frequent), 2):
            if first[:-1] != second[:-1]:
                continue
            if first[-1].split("=")[0] == second[-1].split("=")[0]:
                continue  # một đặc điểm không thể có hai mức cùng lúc
            candidate = first + second[-1:]
            if all(part in frequent for part in combinations(candidate, size)):
                level[candidate] = frequent[first] & frequent[second]
    return rules


def remove_redundant(rules):
    """Bỏ luật dài mà không chính xác hơn một luật ngắn nằm trong nó."""
    kept, seen = [], {}
    for rule in sorted(rules, key=lambda r: len(r["if"])):
        earlier = seen.setdefault(rule["then"], {})
        conditions = sorted(rule["if"])
        # tra từng tập con trong bảng, nhanh hơn nhiều so với so từng luật một
        shorter = (part for size in range(1, len(conditions))
                   for part in combinations(conditions, size))
        if not any(earlier.get(part, 0) >= rule["confidence"] for part in shorter):
            kept.append(rule)
            earlier[tuple(conditions)] = rule["confidence"]
    # luật tốt xếp trước
    return sorted(kept, key=lambda r: (-r["confidence"], -r["support"], len(r["if"])))


def main(table, config):
    with open(table, newline="", encoding="utf-8") as source:
        train = [row for row in csv.DictReader(source) if row["split"] == "train"]
    if not train:
        sys.exit("Không có ảnh train trong file.")

    rules = remove_redundant(mine(train, config["rules"]))
    names = [row["class"] for row in train]
    saved = {"default_class": max(sorted(set(names)), key=names.count), "rules": rules}
    (table.parent / "rules.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")

    print(f"Tìm được {len(rules)} luật từ {len(train)} ảnh train")
    for name in sorted(set(names)):
        own = [rule for rule in rules if rule["then"] == name]
        print(f"\n{name}: {len(own)} luật")
        for rule in own[:3]:
            print(f"  {' và '.join(rule['if'])}  (đúng {rule['confidence']:.0%}, {rule['count']} ảnh)")


if __name__ == "__main__":
    parser = arguments("Tìm luật bằng Apriori")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn transactions.csv")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.table or Path(settings["output_dir"]) / "transactions.csv", settings)
