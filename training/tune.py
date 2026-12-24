"""Chọn ngưỡng Support, Confidence, Lift và số luật bỏ phiếu tốt nhất trên tập Validation.

Cách chạy:  python training/tune.py [đường dẫn transactions.csv]
Học luật trên train, chấm trên val, không đụng tới test.
Kết quả nằm cạnh transactions.csv:
  rules.json       bộ luật của mức ngưỡng tốt nhất
  tune_report.csv  điểm của mọi mức đã thử
Sau đó chấm test một lần:  python training/evaluate.py --split test
"""
import csv
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
from settings import arguments, load_config
from evaluate import matching, scores, vote
from mine_rules import mine, remove_redundant


def read_train_and_val(table):
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    train = []
    val = []
    for row in rows:
        if row["split"] == "train":
            train.append(row)
        elif row["split"] == "val":
            val.append(row)
    if not train or not val:
        sys.exit("Cần có cả ảnh train và val trong file.")
    return train, val


def loosest_options(config):
    """Ngưỡng dễ nhất trong các ngưỡng sẽ thử."""
    loosest = dict(config["rules"])
    for name, values in config["tune"].items():
        if name != "vote_rules" and name != "balance":
            loosest[name] = min(values)
    return loosest


def filter_rules(all_rules, support, confidence, lift, class_size, min_count):
    """Giữ lại các luật đạt một mức ngưỡng."""
    passed = []
    for rule in all_rules:
        needed = max(min_count, support * class_size[rule["then"]])
        if rule["count"] >= needed and rule["confidence"] >= confidence and rule["lift"] >= lift:
            passed.append(rule)
    return passed


def best_score_first(result):
    return (-result["macro_f1"], -result["accuracy"], result["rules"])


def write_report(table, results):
    with open(table.parent / "tune_report.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


def print_top(results, val_count):
    print(f"Đã thử {len(results)} mức trên {val_count} ảnh val. 5 mức tốt nhất:")
    print(f"{'support':>8}{'confidence':>12}{'lift':>6}{'phiếu':>7}{'cân':>6}"
          f"{'số luật':>9}{'Accuracy':>10}{'Macro-F1':>10}")
    for r in results[:5]:
        print(f"{r['min_class_support']:8}{r['min_confidence']:12}{r['min_lift']:6}"
              f"{r['vote_rules']:7}{r['balance']:6}{r['rules']:9}"
              f"{r['accuracy']:10.1%}{r['macro_f1']:10.1%}")


def main(table, config):
    train, val = read_train_and_val(table)
    grid = config["tune"]                    # các giá trị sẽ thử

    class_size = Counter()                   # số ảnh train của mỗi loại
    for row in train:
        class_size[row["class"]] += 1
    default_class = max(sorted(class_size), key=class_size.get)
    class_share = {}
    for name, number in class_size.items():
        class_share[name] = number / len(train)

    actual = []
    for row in val:
        actual.append(row["class"])

    # tìm luật một lần ở mức dễ nhất, các mức khó hơn chỉ cần lọc lại
    all_rules = mine(train, loosest_options(config))

    results = []
    best_key = None
    best_result = None
    best_model = None

    # thử mọi cách kết hợp 3 ngưỡng
    thresholds_to_try = product(grid["min_class_support"], grid["min_confidence"], grid["min_lift"])
    for support, confidence, lift in thresholds_to_try:
        passed = filter_rules(all_rules, support, confidence, lift,
                              class_size, config["rules"]["min_count"])
        useful = remove_redundant(passed)

        # tìm luật khớp một lần cho mỗi ảnh, các kiểu bỏ phiếu dùng lại
        matched = []
        for row in val:
            matched.append(matching(row, useful, max(grid["vote_rules"])))

        # thử mọi cách bỏ phiếu
        for votes, balance in product(grid["vote_rules"], grid["balance"]):
            model = {
                "default_class": default_class,
                "vote_rules": votes,
                "balance": balance,
                "class_share": class_share,
                "rules": useful,
            }
            guessed = []
            for found in matched:
                name, _ = vote(found[:votes], model)
                guessed.append(name)

            accuracy, macro_f1, _ = scores(actual, guessed)
            result = {
                "min_class_support": support,
                "min_confidence": confidence,
                "min_lift": lift,
                "vote_rules": votes,
                "balance": balance,
                "rules": len(useful),
                "accuracy": round(accuracy, 4),
                "macro_f1": round(macro_f1, 4),
            }
            results.append(result)

            # ưu tiên Macro-F1, bằng nhau thì lấy bộ ít luật hơn cho dễ giải thích
            key = (macro_f1, accuracy, -len(useful), -votes, -balance)
            if best_key is None or key > best_key:
                best_key = key
                best_result = result
                best_model = model

    results.sort(key=best_score_first)
    write_report(table, results)

    thresholds_used = {}
    for name in grid:
        thresholds_used[name] = best_result[name]
    best_model["thresholds_used"] = thresholds_used
    (table.parent / "rules.json").write_text(json.dumps(best_model, indent=2), encoding="utf-8")

    print_top(results, len(val))
    print(f"\nChọn: {thresholds_used}. Đã lưu rules.json.")


if __name__ == "__main__":
    parser = arguments("Chọn ngưỡng trên tập Validation")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn transactions.csv")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_table = Path(settings["output_dir"]) / "transactions.csv"
    main(options.table or default_table, settings)
