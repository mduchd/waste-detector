"""Tìm luật "đặc điểm -> loại rác" bằng Apriori, chỉ học trên tập train.

Cách chạy:  python training/mine_rules.py [đường dẫn transactions.csv]
Kết quả: rules.json nằm cạnh transactions.csv.

Vài từ dùng trong file này:
  món (item)        một đặc điểm kèm mức, ví dụ "do_san=cao"
  tập món (itemset) vài món đi cùng nhau
  support           luật đúng trên bao nhiêu phần của toàn bộ ảnh
  confidence        trong các ảnh có tập món đó, bao nhiêu phần đúng loại
  lift              đúng hơn đoán bừa bao nhiêu lần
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
    items = set()
    for name, value in row.items():
        if name not in KEEP:
            items.add(f"{name}={value}")
    return items


# ---------------------------------------------------------------------------
# Phần 1: đếm nhanh bằng số nhị phân
# ---------------------------------------------------------------------------
# Mỗi món (và mỗi loại) được ghi thành một số nhị phân: chữ số thứ i là 1 nếu
# ảnh thứ i có món đó. Muốn biết ảnh nào có cả hai món thì dùng phép &.

def count_ones(mask):
    """Số ảnh trong mask = số chữ số 1."""
    return bin(mask).count("1")


def build_masks(rows):
    """Trả về (mask của từng món, mask của từng loại)."""
    item_mask = {}
    class_mask = {}
    for i, row in enumerate(rows):
        this_image = 1 << i                 # số chỉ có chữ số thứ i là 1
        for item in items_of(row):
            item_mask[item] = item_mask.get(item, 0) | this_image
        name = row["class"]
        class_mask[name] = class_mask.get(name, 0) | this_image
    return item_mask, class_mask


def minimum_counts(class_mask, options):
    """Số ảnh tối thiểu tính riêng cho từng loại, để loại ít ảnh không bị mất luật."""
    needed = {}
    for name, mask in class_mask.items():
        by_share = options["min_class_support"] * count_ones(mask)
        needed[name] = max(options["min_count"], by_share)
    return needed


# ---------------------------------------------------------------------------
# Phần 2: thuật toán Apriori
# ---------------------------------------------------------------------------

def join_itemsets(frequent, size):
    """Ghép các tập phổ biến cỡ `size` thành tập cỡ `size + 1`."""
    bigger = {}
    for first, second in combinations(sorted(frequent), 2):
        # chỉ ghép hai tập khác nhau đúng món cuối
        if first[:-1] != second[:-1]:
            continue
        first_feature = first[-1].split("=")[0]
        second_feature = second[-1].split("=")[0]
        if first_feature == second_feature:
            continue          # một đặc điểm không thể có hai mức cùng lúc

        candidate = first + second[-1:]

        # tính chất Apriori: mọi tập con của tập mới đều phải phổ biến
        all_parts_frequent = True
        for part in combinations(candidate, size):
            if part not in frequent:
                all_parts_frequent = False
                break

        if all_parts_frequent:
            bigger[candidate] = frequent[first] & frequent[second]
    return bigger


def mine(rows, options):
    """Tìm mọi luật đạt ngưỡng. Trả về danh sách luật."""
    total = len(rows)
    item_mask, class_mask = build_masks(rows)
    needed = minimum_counts(class_mask, options)

    # bắt đầu với các tập chỉ có 1 món
    level = {}
    for item, mask in sorted(item_mask.items()):
        level[(item,)] = mask

    rules = []
    for size in range(1, options["max_items"] + 1):
        frequent = {}
        for itemset, mask in level.items():
            for name, members in class_mask.items():
                both = count_ones(mask & members)      # ảnh vừa có tập món vừa đúng loại
                if both < needed[name]:
                    continue
                frequent[itemset] = mask

                confidence = both / count_ones(mask)
                class_share = count_ones(members) / total
                lift = confidence / class_share
                if confidence >= options["min_confidence"] and lift >= options["min_lift"]:
                    rules.append({
                        "if": list(itemset),
                        "then": name,
                        "count": both,
                        "support": both / total,
                        "confidence": confidence,
                        "lift": lift,
                    })

        if size == options["max_items"]:
            break
        level = join_itemsets(frequent, size)
    return rules


# ---------------------------------------------------------------------------
# Phần 3: bỏ luật thừa
# ---------------------------------------------------------------------------

def number_of_conditions(rule):
    return len(rule["if"])


def best_first(rule):
    """Thứ tự xếp: đúng nhiều trước, rồi phổ biến trước, rồi ngắn trước."""
    return (-rule["confidence"], -rule["support"], len(rule["if"]))


def has_better_shorter_rule(rule, earlier):
    """Có luật ngắn hơn, nằm trong luật này, mà đúng bằng hoặc hơn không.

    earlier: {tập điều kiện: confidence} của các luật cùng loại đã giữ.
    """
    conditions = sorted(rule["if"])
    # tra từng tập con trong bảng, nhanh hơn nhiều so với so từng luật một
    for size in range(1, len(conditions)):
        for part in combinations(conditions, size):
            if earlier.get(part, 0) >= rule["confidence"]:
                return True
    return False


def remove_redundant(rules):
    """Bỏ luật dài mà không chính xác hơn một luật ngắn nằm trong nó."""
    kept = []
    seen = {}       # {loại rác: {tập điều kiện: confidence}}

    for rule in sorted(rules, key=number_of_conditions):     # xét luật ngắn trước
        if rule["then"] not in seen:
            seen[rule["then"]] = {}
        earlier = seen[rule["then"]]

        if not has_better_shorter_rule(rule, earlier):
            kept.append(rule)
            earlier[tuple(sorted(rule["if"]))] = rule["confidence"]

    return sorted(kept, key=best_first)      # luật tốt xếp trước


# ---------------------------------------------------------------------------
# Phần 4: chạy
# ---------------------------------------------------------------------------

def most_common_name(names):
    """Loại nhiều ảnh nhất. Bằng nhau thì lấy tên đứng trước theo bảng chữ cái."""
    return max(sorted(set(names)), key=names.count)


def print_rules(rules, names, train_count):
    print(f"Tìm được {len(rules)} luật từ {train_count} ảnh train")
    for name in sorted(set(names)):
        own = []
        for rule in rules:
            if rule["then"] == name:
                own.append(rule)
        print(f"\n{name}: {len(own)} luật")
        for rule in own[:3]:
            conditions = " và ".join(rule["if"])
            print(f"  {conditions}  (đúng {rule['confidence']:.0%}, {rule['count']} ảnh)")


def main(table, config):
    train = []
    with open(table, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["split"] == "train":
                train.append(row)
    if not train:
        sys.exit("Không có ảnh train trong file.")

    all_rules = mine(train, config["rules"])
    rules = remove_redundant(all_rules)

    names = []
    for row in train:
        names.append(row["class"])

    saved = {"default_class": most_common_name(names), "rules": rules}
    (table.parent / "rules.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print_rules(rules, names, len(train))


if __name__ == "__main__":
    parser = arguments("Tìm luật bằng Apriori")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn transactions.csv")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_table = Path(settings["output_dir"]) / "transactions.csv"
    main(options.table or default_table, settings)
