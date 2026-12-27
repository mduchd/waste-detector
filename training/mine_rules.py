"""Tìm luật "đặc điểm -> loại rác" bằng Apriori, chỉ học trên tập train.

Cách chạy:  python training/mine_rules.py [đường dẫn transactions.csv]
Kết quả: rules.json nằm cạnh transactions.csv.

Vài từ dùng trong file này:
  mục (item)        một đặc điểm kèm mức, ví dụ "do_san=cao"
  tập mục (itemset) vài mục đi cùng nhau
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
    """Một ảnh thành tập các mục, ví dụ {"mau=cam_nau", "do_san=cao"}."""
    items = set()
    for name, value in row.items():
        if name not in KEEP:
            items.add(f"{name}={value}")
    return items


# ---------------------------------------------------------------------------
# Phần 1: chuẩn bị
# ---------------------------------------------------------------------------
# Ảnh được đánh số 0, 1, 2... Với mỗi mục (và mỗi loại rác) ta ghi lại tập số
# của các ảnh có nó. Muốn biết ảnh nào có cả hai thì lấy phần chung bằng phép &.

def find_images_of(rows):
    """Trả về (ảnh chứa từng mục, ảnh thuộc từng loại)."""
    images_of_item = {}
    images_of_class = {}
    for number, row in enumerate(rows):
        for item in items_of(row):
            if item not in images_of_item:
                images_of_item[item] = set()
            images_of_item[item].add(number)

        name = row["class"]
        if name not in images_of_class:
            images_of_class[name] = set()
        images_of_class[name].add(number)
    return images_of_item, images_of_class


def minimum_supports(images_of_class, options):
    """minsupp (số ảnh) tính riêng cho từng loại, để loại ít ảnh không bị mất luật."""
    minsupp = {}
    for name, images in images_of_class.items():
        by_share = options["min_class_support"] * len(images)
        minsupp[name] = max(options["min_count"], by_share)
    return minsupp


# ---------------------------------------------------------------------------
# Phần 2: thuật toán Apriori, đặt tên giống slide
# ---------------------------------------------------------------------------
# C (C_k trên slide): các tập mục ứng viên cỡ k
# L (L_k trên slide): các tập mục phổ biến cỡ k
# Cả hai có dạng {tập mục: tập số ảnh chứa nó}.

def apriori_gen(L, k):
    """Ghép các tập phổ biến cỡ k thành các ứng viên cỡ k + 1."""
    C = {}
    for first, second in combinations(sorted(L), 2):
        # chỉ ghép hai tập khác nhau đúng mục cuối
        if first[:-1] != second[:-1]:
            continue
        first_feature = first[-1].split("=")[0]
        second_feature = second[-1].split("=")[0]
        if first_feature == second_feature:
            continue          # một đặc điểm không thể có hai mức cùng lúc

        candidate = first + second[-1:]

        # tính chất Apriori: mọi tập con của tập mới đều phải phổ biến
        all_parts_frequent = True
        for part in combinations(candidate, k):
            if part not in L:
                all_parts_frequent = False
                break

        if all_parts_frequent:
            C[candidate] = L[first] & L[second]     # ảnh chứa cả hai tập
    return C


def mine(rows, options):
    """Tìm mọi luật X -> loại rác đạt ngưỡng. Trả về danh sách luật."""
    total = len(rows)
    images_of_item, images_of_class = find_images_of(rows)
    minsupp = minimum_supports(images_of_class, options)

    # C_1: các ứng viên chỉ có 1 mục
    C = {}
    for item, images in sorted(images_of_item.items()):
        C[(item,)] = images

    rules = []
    for k in range(1, options["max_items"] + 1):
        L = {}
        for X, images_with_X in C.items():
            for name, images_of_Y in images_of_class.items():
                count = len(images_with_X & images_of_Y)      # supp(X và loại)
                if count < minsupp[name]:
                    continue
                L[X] = images_with_X                          # X là tập phổ biến

                confidence = count / len(images_with_X)       # conf(X -> loại)
                class_share = len(images_of_Y) / total
                lift = confidence / class_share
                if confidence >= options["min_confidence"] and lift >= options["min_lift"]:
                    rules.append({
                        "if": list(X),
                        "then": name,
                        "count": count,
                        "support": count / total,
                        "confidence": confidence,
                        "lift": lift,
                    })

        if k == options["max_items"]:
            break
        C = apriori_gen(L, k)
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
