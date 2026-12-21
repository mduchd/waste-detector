"""Đọc file cấu hình dùng chung cho các script."""
import argparse
import json
import sys
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "training" / "configs" / "data.json"


def arguments(description):
    """Tạo bộ đọc tham số dòng lệnh, script nào cũng có --config."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="file cấu hình")
    return parser


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
