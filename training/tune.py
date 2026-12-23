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


def main(table, config):
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]
    if not train or not val:
        sys.exit("Cần có cả ảnh train và val trong file.")

    class_size = Counter(row["class"] for row in train)
    default_class = max(sorted(class_size), key=class_size.get)
    actual = [row["class"] for row in val]
    grid = config["tune"]

    # tìm luật một lần ở mức dễ nhất, các mức khó hơn chỉ cần lọc lại
    loosest = {**config["rules"], **{name: min(values) for name, values in grid.items() if name not in ("vote_rules", "balance")}}
    all_rules = mine(train, loosest)
    class_share = {name: number / len(train) for name, number in class_size.items()}

    results, best = [], None
    for support, confidence, lift in product(grid["min_class_support"],
                                             grid["min_confidence"], grid["min_lift"]):
        passed = [
            rule for rule in all_rules
            if rule["count"] >= max(config["rules"]["min_count"], support * class_size[rule["then"]])
            and rule["confidence"] >= confidence and rule["lift"] >= lift
        ]
        useful = remove_redundant(passed)
        # tìm luật khớp một lần cho mỗi ảnh, các kiểu bỏ phiếu dùng lại
        matched = [matching(row, useful, max(grid["vote_rules"])) for row in val]
        for votes, balance in product(grid["vote_rules"], grid["balance"]):
            model = {"default_class": default_class, "vote_rules": votes, "balance": balance,
                     "class_share": class_share, "rules": useful}
            guessed = [vote(found[:votes], model)[0] for found in matched]
            accuracy, macro_f1, _ = scores(actual, guessed)
            result = {"min_class_support": support, "min_confidence": confidence,
                      "min_lift": lift, "vote_rules": votes, "balance": balance,
                      "rules": len(useful), "accuracy": round(accuracy, 4),
                      "macro_f1": round(macro_f1, 4)}
            results.append(result)
            # ưu tiên Macro-F1, bằng nhau thì lấy bộ ít luật hơn cho dễ giải thích
            key = (macro_f1, accuracy, -len(useful), -votes, -balance)
            if best is None or key > best[0]:
                best = (key, result, model)

    results.sort(key=lambda r: (-r["macro_f1"], -r["accuracy"], r["rules"]))
    with open(table.parent / "tune_report.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    _, chosen, model = best
    model["thresholds_used"] = {name: chosen[name] for name in grid}
    (table.parent / "rules.json").write_text(json.dumps(model, indent=2), encoding="utf-8")

    print(f"Đã thử {len(results)} mức trên {len(val)} ảnh val. 5 mức tốt nhất:")
    print(f"{'support':>8}{'confidence':>12}{'lift':>6}{'phiếu':>7}{'cân':>6}{'số luật':>9}{'Accuracy':>10}{'Macro-F1':>10}")
    for r in results[:5]:
        print(f"{r['min_class_support']:8}{r['min_confidence']:12}{r['min_lift']:6}{r['vote_rules']:7}{r['balance']:6}"
              f"{r['rules']:9}{r['accuracy']:10.1%}{r['macro_f1']:10.1%}")
    print(f"\nChọn: {model['thresholds_used']}. Đã lưu rules.json.")


if __name__ == "__main__":
    parser = arguments("Chọn ngưỡng trên tập Validation")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn transactions.csv")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.table or Path(settings["output_dir"]) / "transactions.csv", settings)
