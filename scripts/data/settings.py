"""Đọc file cấu hình dùng chung cho các script."""
import argparse
import json
import sys
from pathlib import Path

# Thư mục gốc của dự án: đi lên 2 cấp tính từ file này (scripts/data/settings.py)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "training" / "configs" / "data.json"


def arguments(description):
    """Tạo bộ đọc tham số dòng lệnh, script nào cũng có --config."""
    sys.stdout.reconfigure(encoding="utf-8")   # để in được tiếng Việt
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="file cấu hình")
    return parser


def load_config(path):
    """Đọc file cấu hình .json thành một dict."""
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text)
