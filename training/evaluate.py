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


def matching(row, rules, limit):
    """Vài luật tốt nhất khớp với ảnh (rules đã xếp luật tốt lên trước)."""
    items = items_of(row)
    matched = []
    for rule in rules:
        if items.issuperset(rule["if"]):
            matched.append(rule)
            if len(matched) == limit:
                break
    return matched


def vote(matched, model):
    """Cho các luật bỏ phiếu, trả về (loại thắng, luật tốt nhất ủng hộ loại đó).

    Mỗi phiếu nặng bằng độ đúng của luật. balance > 0 thì loại ít ảnh được cộng nặng hơn.
    """
    if not matched:
        return model["default_class"], None
    share, balance = model.get("class_share", {}), model.get("balance", 0)
    votes = {}
    for rule in matched:
        weight = rule["confidence"] / share.get(rule["then"], 1) ** balance
        votes[rule["then"]] = votes.get(rule["then"], 0) + weight
    winner = max(votes, key=votes.get)  # hòa thì loại có luật tốt hơn thắng
    return winner, next(rule for rule in matched if rule["then"] == winner)


def predict(row, model):
    """Đoán loại rác của một ảnh. Web cũng gọi hàm này."""
    return vote(matching(row, model["rules"], model.get("vote_rules", 1)), model)


def scores(actual, guessed):
    """Accuracy, Macro-F1 và điểm từng loại có trong tập đang chấm."""
    accuracy = sum(a == g for a, g in zip(actual, guessed)) / len(actual)
    per_class = {}
    for name in sorted(set(actual)):
        right = sum(a == g == name for a, g in zip(actual, guessed))
        precision = right / max(1, guessed.count(name))
        recall = right / actual.count(name)
        f1 = 2 * precision * recall / (precision + recall) if right else 0.0
        per_class[name] = (precision, recall, f1, actual.count(name))
    macro_f1 = sum(value[2] for value in per_class.values()) / len(per_class)
    return accuracy, macro_f1, per_class


def main(table, split):
    with open(table, newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["split"] == split]
    if not rows:
        sys.exit(f"Không có ảnh nào trong tập {split}.")
    model = json.loads((table.parent / "rules.json").read_text(encoding="utf-8"))

    actual = [row["class"] for row in rows]
    predictions = [predict(row, model) for row in rows]
    guessed = [name for name, _ in predictions]
    accuracy, macro_f1, per_class = scores(actual, guessed)
    baseline = actual.count(model["default_class"]) / len(actual)

    print(f"Chấm trên tập {split}: {len(rows)} ảnh")
    print(f"  Accuracy : {accuracy:.1%}")
    print(f"  Macro-F1 : {macro_f1:.1%}")
    print(f"  Đoán bừa một loại ({model['default_class']}): {baseline:.1%}")
    print(f"  Không khớp luật nào: {sum(rule is None for _, rule in predictions)} ảnh")
    print(f"\n{'loại':15}{'số ảnh':>8}{'precision':>11}{'recall':>9}{'F1':>7}")
    for name, (precision, recall, f1, number) in per_class.items():
        print(f"{name:15}{number:8}{precision:11.1%}{recall:9.1%}{f1:7.1%}")
    print("\nNhầm lẫn (thật -> đoán):")
    for (real, wrong), number in Counter(zip(actual, guessed)).most_common():
        if real != wrong:
            print(f"  {real} -> {wrong}: {number} ảnh")


if __name__ == "__main__":
    parser = arguments("Chấm điểm bộ luật")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn transactions.csv")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.table or Path(settings["output_dir"]) / "transactions.csv", options.split)
