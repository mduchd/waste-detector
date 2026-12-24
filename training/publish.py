"""Chấm điểm bộ luật rồi đưa sang thư mục models/ cho web dùng.

Cách chạy:  python training/publish.py        (sau khi chạy tune.py)
Kết quả nằm trong models/ và được đưa vào git, nên máy khác không cần dataset vẫn chạy được web:
  rules.json       bộ luật
  thresholds.json  mốc chia mức
  report.json      điểm số và các luật mạnh nhất, để web hiển thị
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "data"))
from settings import arguments, load_config
from evaluate import predict, scores


def rows_of_split(rows, split):
    selected = []
    for row in rows:
        if row["split"] == split:
            selected.append(row)
    return selected


def evaluate_split(rows, model):
    """Điểm số trên một tập."""
    actual = []
    guessed = []
    for row in rows:
        name, _ = predict(row, model)
        actual.append(row["class"])
        guessed.append(name)

    accuracy, macro_f1, per_class = scores(actual, guessed)

    classes = {}
    for name, (precision, recall, f1, count) in per_class.items():
        classes[name] = {"precision": precision, "recall": recall, "f1": f1, "count": count}

    return {
        "count": len(rows),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "baseline": actual.count(model["default_class"]) / len(actual),  # đoán mọi ảnh một loại
        "classes": classes,
    }


def top_rules_per_class(rows, model):
    """3 luật mạnh nhất của mỗi loại (bộ luật đã xếp luật tốt lên trước)."""
    names = set()
    for row in rows:
        names.add(row["class"])

    top = {}
    for name in sorted(names):
        own = []
        for rule in model["rules"]:
            if rule["then"] == name:
                own.append(rule)
        top[name] = own[:3]
    return top


def write_json(path, data, indent):
    path.write_text(json.dumps(data, indent=indent), encoding="utf-8")


def main(source, target):
    with open(source / "transactions.csv", newline="", encoding="utf-8") as table:
        rows = list(csv.DictReader(table))
    model = json.loads((source / "rules.json").read_text(encoding="utf-8"))
    thresholds = json.loads((source / "thresholds.json").read_text(encoding="utf-8"))

    split_count = Counter()
    for row in rows:
        split_count[row["split"]] += 1

    split_scores = {}
    for split in ("val", "test"):
        split_scores[split] = evaluate_split(rows_of_split(rows, split), model)

    report = {
        "objects": len(rows),
        "split": split_count,
        "rules": len(model["rules"]),
        "vote_rules": model.get("vote_rules", 1),
        "scores": split_scores,
        "top_rules": top_rules_per_class(rows, model),
    }

    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "rules.json", model, None)
    write_json(target / "thresholds.json", thresholds, 2)
    write_json(target / "report.json", report, 2)

    for split, result in split_scores.items():
        print(f"{split:5} Accuracy {result['accuracy']:.1%}   Macro-F1 {result['macro_f1']:.1%}")
    print(f"Đã đưa {report['rules']} luật sang {target}")


if __name__ == "__main__":
    parser = arguments("Chấm điểm và đưa bộ luật cho web")
    parser.add_argument("source", nargs="?", type=Path, help="thư mục chứa rules.json vừa học")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_source = ROOT / settings["output_dir"]
    main(options.source or default_source, ROOT / "models")
