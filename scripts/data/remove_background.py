"""Tách nền để phần đo chỉ tính trên vật. Cần: pip install rembg onnxruntime

Cách chạy:  python scripts/data/remove_background.py [đường dẫn objects.csv]
Tách trên ảnh gốc rồi mới cắt theo khung (tách trên ảnh đã cắt thì hỏng nhiều).
Kết quả: thư mục masks/ cạnh objects.csv, trắng là vật, đen là nền.
Dừng giữa chừng thì chạy lại, ảnh đã làm được bỏ qua.
"""
import csv
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
from rembg import new_session, remove

from crop_resize import crop_object
from settings import arguments, load_config


def box_of(row):
    """Đọc lại khung của một vật từ file nhãn của ảnh gốc."""
    source = Path(row["source"])
    label = source.with_suffix(".txt")  # ảnh đã qua clean.py có nhãn nằm cạnh
    if not label.exists():
        label = source.parent.parent / "labels" / f"{source.stem}.txt"
    index = int(Path(row["file"]).stem.rsplit("_", 1)[1])
    lines = [line for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return (row["class"], *map(float, lines[index].split()[1:]))


def main(table, config):
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    folder = table.parent / "masks"
    folder.mkdir(exist_ok=True)

    waiting = defaultdict(list)  # ảnh gốc -> các vật chưa tách
    for row in rows:
        if not (folder / row["file"]).exists():
            waiting[row["source"]].append(row)
    print(f"Cần tách {len(waiting)} ảnh")

    session = new_session(config["background"]["model"])
    start = time.time()
    for number, (path, objects) in enumerate(waiting.items(), 1):
        with Image.open(path) as image:
            mask = remove(image.convert("RGB"), session=session, only_mask=True)
        for row in objects:
            result, _ = crop_object(mask, box_of(row), int(row["size"]))
            result.save(folder / row["file"])
        if number % 100 == 0:
            left = (time.time() - start) / number * (len(waiting) - number)
            print(f"  {number}/{len(waiting)}, còn khoảng {left / 60:.0f} phút", flush=True)
    print(f"Xong, lưu ở {folder}")


if __name__ == "__main__":
    parser = arguments("Tách nền")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn objects.csv")
    options = parser.parse_args()
    settings = load_config(options.config)
    main(options.table or Path(settings["output_dir"]) / "objects.csv", settings)
