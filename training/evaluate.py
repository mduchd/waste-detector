"""Chấm điểm bộ luật trên ảnh chưa dùng để học.

Cách chạy:  python training/evaluate.py [đường dẫn transactions.csv] [--split val|test]
Dùng val khi đang chỉnh cấu hình; test chỉ chấm lần cuối.
rules.json phải nằm cạnh transactions.csv.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
from settings import arguments, load_config
from mine_rules import items_of


# ---------------------------------------------------------------------------
# Phần 1: đoán loại rác bằng cách cho các luật bỏ phiếu
# ---------------------------------------------------------------------------

def matching(row, rules, limit):
    """Vài luật tốt nhất khớp với ảnh (rules đã xếp luật tốt lên trước)."""
    items = items_of(row)
    matched = []
    for rule in rules:
        if items.issuperset(rule["if"]):      # ảnh có đủ mọi điều kiện của luật
            matched.append(rule)
            if len(matched) == limit:
                break
    return matched


def tally(matched, model):
    """Tổng điểm mỗi loại được các luật bầu.

    Mỗi phiếu nặng bằng độ đúng của luật. balance > 0 thì loại ít ảnh được cộng nặng hơn.

        S(c) = tổng của  conf(r) / p(c)^β     (r thuộc M(x) và r đoán loại c)

        M(x)    = matched      (tối đa K luật tốt nhất khớp với ảnh, K = vote_rules)
        conf(r) = rule["confidence"]
        p(c)    = class_share  (tỉ lệ ảnh của loại c trong tập huấn luyện)
        β       = balance

    Bước chọn loại có S(c) lớn nhất (arg max) nằm ở hàm vote() bên dưới.
    """
    class_share = model.get("class_share", {})
    balance = model.get("balance", 0)

    votes = {}
    for rule in matched:
        name = rule["then"]
        weight = rule["confidence"] / class_share.get(name, 1) ** balance
        votes[name] = votes.get(name, 0) + weight
    return votes


def vote(matched, model):
    """Cho các luật bỏ phiếu, trả về (loại thắng, luật tốt nhất ủng hộ loại đó)."""
    if not matched:
        return model["default_class"], None     # không luật nào khớp

    votes = tally(matched, model)
    winner = max(votes, key=votes.get)          # hòa thì loại có luật tốt hơn thắng

    for rule in matched:
        if rule["then"] == winner:
            return winner, rule


def predict(row, model):
    """Đoán loại rác của một ảnh."""
    matched = matching(row, model["rules"], model.get("vote_rules", 1))
    return vote(matched, model)


# ---------------------------------------------------------------------------
# Phần 2: tính điểm
# ---------------------------------------------------------------------------

def class_scores(name, actual, guessed):
    """Điểm của một loại: (precision, recall, F1, số ảnh thật).

    precision: trong các ảnh máy đoán là loại này, đúng bao nhiêu phần.
    recall:    trong các ảnh thật là loại này, máy tìm ra bao nhiêu phần.
    """
    right = 0
    for real, guess in zip(actual, guessed):
        if real == name and guess == name:
            right += 1

    precision = right / max(1, guessed.count(name))
    recall = right / actual.count(name)
    f1 = 0.0
    if right:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1, actual.count(name)


def scores(actual, guessed):
    """Accuracy, Macro-F1 và điểm từng loại có trong tập đang chấm."""
    correct = 0
    for real, guess in zip(actual, guessed):
        if real == guess:
            correct += 1
    accuracy = correct / len(actual)

    per_class = {}
    for name in sorted(set(actual)):
        per_class[name] = class_scores(name, actual, guessed)

    total_f1 = 0
    for precision, recall, f1, number in per_class.values():
        total_f1 += f1
    macro_f1 = total_f1 / len(per_class)      # trung bình F1, loại nào cũng nặng như nhau

    return accuracy, macro_f1, per_class


# ---------------------------------------------------------------------------
# Phần 3: chạy
# ---------------------------------------------------------------------------

def read_split(table, split):
    """Chỉ lấy các dòng thuộc một tập."""
    rows = []
    with open(table, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["split"] == split:
                rows.append(row)
    return rows


def main(table, split):
    rows = read_split(table, split)
    if not rows:
        sys.exit(f"Không có ảnh nào trong tập {split}.")
    model = json.loads((table.parent / "rules.json").read_text(encoding="utf-8"))

    actual = []
    guessed = []
    no_rule = 0
    for row in rows:
        name, rule = predict(row, model)
        actual.append(row["class"])
        guessed.append(name)
        if rule is None:
            no_rule += 1

    accuracy, macro_f1, per_class = scores(actual, guessed)
    baseline = actual.count(model["default_class"]) / len(actual)

    print(f"Chấm trên tập {split}: {len(rows)} ảnh")
    print(f"  Accuracy : {accuracy:.1%}")
    print(f"  Macro-F1 : {macro_f1:.1%}")
    print(f"  Đoán bừa một loại ({model['default_class']}): {baseline:.1%}")
    print(f"  Không khớp luật nào: {no_rule} ảnh")

    print(f"\n{'loại':15}{'số ảnh':>8}{'precision':>11}{'recall':>9}{'F1':>7}")
    for name, (precision, recall, f1, number) in per_class.items():
        print(f"{name:15}{number:8}{precision:11.1%}{recall:9.1%}{f1:7.1%}")

    print("\nNhầm lẫn (thật -> đoán):")
    pairs = Counter(zip(actual, guessed))
    for (real, wrong), number in pairs.most_common():
        if real != wrong:
            print(f"  {real} -> {wrong}: {number} ảnh")


if __name__ == "__main__":
    parser = arguments("Chấm điểm bộ luật")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn transactions.csv")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_table = Path(settings["output_dir"]) / "transactions.csv"
    main(options.table or default_table, options.split)
