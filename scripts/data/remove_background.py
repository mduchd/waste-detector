"""Tách nền để phần đo chỉ tính trên vật. Cần: pip install rembg onnxruntime

Cách chạy:  python scripts/data/remove_background.py [đường dẫn objects.csv]
Tách trên ảnh gốc rồi mới cắt theo khung (tách trên ảnh đã cắt thì hỏng nhiều).
Kết quả: thư mục masks/ cạnh objects.csv, trắng là vật, đen là nền.
Dừng giữa chừng thì chạy lại, ảnh đã làm được bỏ qua.
"""
import csv
import time
from pathlib import Path

from PIL import Image
from rembg import new_session, remove

from crop_resize import crop_object
from settings import arguments, load_config


def box_of(row):
    """Đọc lại khung của một vật từ file nhãn của ảnh gốc."""
    source = Path(row["source"])
    label = source.with_suffix(".txt")        # ảnh đã qua clean.py có nhãn nằm cạnh
    if not label.exists():
        label = source.parent.parent / "labels" / f"{source.stem}.txt"

    # tên file vật có dạng ..._0.png, số cuối là thứ tự khung trong ảnh
    file_stem = Path(row["file"]).stem
    index = int(file_stem.rsplit("_", 1)[1])

    lines = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            lines.append(line)

    parts = lines[index].split()
    x = float(parts[1])
    y = float(parts[2])
    w = float(parts[3])
    h = float(parts[4])
    return (row["class"], x, y, w, h)


def objects_without_mask(rows, folder):
    """Gom các vật chưa tách nền theo ảnh gốc: {ảnh gốc: [vật, ...]}."""
    waiting = {}
    for row in rows:
        if (folder / row["file"]).exists():
            continue                          # đã làm rồi
        image_path = row["source"]
        if image_path not in waiting:
            waiting[image_path] = []
        waiting[image_path].append(row)
    return waiting


def main(table, config):
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    folder = table.parent / "masks"
    folder.mkdir(exist_ok=True)

    waiting = objects_without_mask(rows, folder)
    print(f"Cần tách {len(waiting)} ảnh")

    session = new_session(config["background"]["model"])    # nạp mô hình tách nền
    start = time.time()

    for number, (path, objects) in enumerate(waiting.items(), 1):
        with Image.open(path) as image:
            mask = remove(image.convert("RGB"), session=session, only_mask=True)

        # cắt mặt nạ theo đúng khung của từng vật
        for row in objects:
            result, _ = crop_object(mask, box_of(row), int(row["size"]))
            result.save(folder / row["file"])

        if number % 100 == 0:
            seconds_per_image = (time.time() - start) / number
            seconds_left = seconds_per_image * (len(waiting) - number)
            print(f"  {number}/{len(waiting)}, còn khoảng {seconds_left / 60:.0f} phút", flush=True)

    print(f"Xong, lưu ở {folder}")


if __name__ == "__main__":
    parser = arguments("Tách nền")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn objects.csv")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_table = Path(settings["output_dir"]) / "objects.csv"
    main(options.table or default_table, settings)
