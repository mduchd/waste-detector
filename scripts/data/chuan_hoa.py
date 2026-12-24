"""Chạy cả bước chuẩn hóa: từ ảnh đã làm sạch đến bảng dữ liệu dạng mức.

Cách chạy:  python scripts/data/chuan_hoa.py [thư mục ảnh đã làm sạch ...]
Không ghi thư mục thì lấy data/cleaned. Cần chạy clean.py trước.

File này không tự xử lý gì, chỉ gọi lần lượt 5 file:
  1. crop_resize.py        cắt từng vật, đưa về 256×256
  2. split.py              chia train/val/test (phải chia trước khi đổi thành mức)
  3. remove_background.py  tách nền (lâu; ảnh đã tách rồi thì bỏ qua)
  4. extract_features.py   đo 15 đặc điểm
  5. discretize.py         đổi số thành mức, mốc chỉ học từ train

Kết quả cuối: transactions.csv, là đầu vào của bước tìm luật (training/tune.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import crop_resize
import discretize
import extract_features
import remove_background
import split
from settings import arguments, load_config


def main(folders, config):
    output = Path(config["output_dir"])
    objects_table = output / "objects.csv"        # danh sách vật đã cắt
    features_table = output / "features.csv"      # số đo của từng vật

    print("\n[1/5] Cắt ảnh")
    crop_resize.main(folders, output, config)

    print("\n[2/5] Chia tập")
    split.main(objects_table, config)

    print("\n[3/5] Tách nền")
    remove_background.main(objects_table, config)

    print("\n[4/5] Đo đặc điểm")
    extract_features.main(objects_table, config)

    print("\n[5/5] Đổi số thành mức")
    discretize.main(features_table, config)


if __name__ == "__main__":
    parser = arguments("Chạy cả bước chuẩn hóa")
    parser.add_argument("folders", nargs="*", type=Path, help="thư mục ảnh đã làm sạch")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_folder = Path(settings["clean"]["output_dir"])
    main(options.folders or [default_folder], settings)
