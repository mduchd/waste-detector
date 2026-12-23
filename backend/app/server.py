"""Máy chủ web: đưa trang frontend lên và đoán loại rác trong vùng người dùng chọn.

Cách chạy:  python backend/app/server.py
Rồi mở http://127.0.0.1:8000

Cần có rules.json và thresholds.json (chạy discretize.py và tune.py trước).
"""
import base64
import csv
import io
import json
import sys
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "data"), str(ROOT / "training")]

from crop_resize import crop_object
from discretize import apply_thresholds
from evaluate import predict
from extract_features import measure
from settings import arguments, load_config

MAX_UPLOAD = 15 * 1024 * 1024
session = None  # bộ tách nền, chỉ nạp khi cần vì nạp khá lâu


def background_mask(image, config):
    global session
    from rembg import new_session, remove
    if session is None:
        session = new_session(config["background"]["model"])
    return remove(image, session=session, only_mask=True)


def classify(image, selection, config, model_dir):
    """selection là vùng chọn {x, y, width, height} tính theo tỉ lệ 0-1 của ảnh."""
    model = json.loads((model_dir / "rules.json").read_text(encoding="utf-8"))
    saved = json.loads((model_dir / "thresholds.json").read_text(encoding="utf-8"))
    x, y, width, height = (float(selection[key]) for key in ("x", "y", "width", "height"))
    box = ("", x + width / 2, y + height / 2, width, height)

    # ảnh điện thoại hay có "cờ xoay", trình duyệt hiểu cờ này nên máy chủ cũng phải xoay theo
    image = ImageOps.exif_transpose(image).convert("RGB")
    size = config["image_size"]
    crop, (crop_width, crop_height) = crop_object(image, box, size)

    # chỉ tách nền nếu bộ luật được học từ ảnh đã tách nền
    mask = None
    if min(saved["thresholds"].get("do_phu", [1])) < 1:
        mask, _ = crop_object(background_mask(image, config), box, size)

    values = measure(crop, crop_width, crop_height, size, config["features"], mask, config["background"])
    values = {k: v if k == "mau" else round(float(v), 4) for k, v in values.items()}
    row = apply_thresholds(values, saved["thresholds"], saved["levels"])
    name, rule = predict(row, model)
    return {
        "class": name,
        "rule": rule and {"if": rule["if"], "confidence": rule["confidence"]},
    }


def progress(model_dir):
    """Đếm số ảnh đã tách nền, để trang progress.html vẽ thanh tiến độ."""
    with open(model_dir / "objects.csv", newline="", encoding="utf-8") as source:
        total = sum(1 for _ in csv.DictReader(source))
    times = []
    for path in (model_dir / "masks").glob("*.png"):
        times.append(path.stat().st_mtime)
    times.sort()
    recent = times[-100:]  # tốc độ tính theo 100 ảnh gần nhất
    rate = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0
    return {
        "done": len(times),
        "total": total,
        "seconds_left": (total - len(times)) / rate if rate else None,
        "idle_seconds": time.time() - times[-1] if times else None,
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, config, model_dir, **kwargs):
        self.config, self.model_dir = config, model_dir
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def reply(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/api/progress":
            return super().do_GET()
        try:
            self.reply(200, progress(self.model_dir))
        except OSError:
            self.reply(503, {"error": "Chưa có ảnh đã cắt."})

    def do_POST(self):
        if self.path != "/api/predict":
            return self.reply(404, {"error": "Không có địa chỉ này."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_UPLOAD:
                return self.reply(413, {"error": "Ảnh quá lớn, hãy chọn ảnh dưới 10 MB."})
            request = json.loads(self.rfile.read(length))
            data = base64.b64decode(request["image"].split(",", 1)[-1])
            with Image.open(io.BytesIO(data)) as image:
                result = classify(image, request["selection"], self.config, self.model_dir)
        except FileNotFoundError:
            return self.reply(503, {"error": "Chưa có bộ luật. Hãy chạy discretize.py và tune.py."})
        except (KeyError, ValueError, OSError):
            return self.reply(400, {"error": "Không đọc được ảnh hoặc vùng chọn."})
        self.reply(200, result)


if __name__ == "__main__":
    parser = arguments("Máy chủ web")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, help="thư mục chứa rules.json")
    options = parser.parse_args()
    settings = load_config(options.config)
    model_dir = options.model or ROOT / settings["output_dir"]
    handler = partial(Handler, config=settings, model_dir=model_dir)
    print(f"Mở http://127.0.0.1:{options.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", options.port), handler).serve_forever()
