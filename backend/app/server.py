"""Máy chủ web: đưa trang frontend lên và đoán loại rác trong vùng người dùng chọn.

Cách chạy:  python backend/app/server.py
Rồi mở http://127.0.0.1:8000

Bộ luật lấy từ thư mục models/ (tạo bằng training/publish.py).
"""
import base64
import csv
import io
import json
import os
import sys
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "scripts" / "data"))

from crop_resize import crop_object
from discretize import apply_thresholds
from evaluate import matching, tally, vote
from extract_features import measure, round_values
from settings import arguments, load_config

MAX_UPLOAD = 15 * 1024 * 1024
session = None  # bộ tách nền, chỉ nạp khi cần vì nạp khá lâu


# ---------------------------------------------------------------------------
# Phần 1: tách nền và thu khung
# ---------------------------------------------------------------------------

def background_mask(image, config):
    global session
    from rembg import new_session, remove
    if session is None:
        session = new_session(config["background"]["model"])
    return remove(image, session=session, only_mask=True)


def tighten(mask, selection, config):
    """Thu khung người dùng kéo cho ôm sát vật, giống khung đã vẽ lúc học.

    selection và kết quả đều là (trái, trên, rộng, cao) theo tỉ lệ 0-1.
    Không tìm thấy vật trong khung thì giữ nguyên.
    """
    from scipy import ndimage  # đi kèm thư viện tách nền

    # đổi khung người dùng kéo ra điểm ảnh
    x, y, width, height = selection
    full_width, full_height = mask.size
    left = max(0, round(x * full_width))
    top = max(0, round(y * full_height))
    right = max(left + 1, min(full_width, round((x + width) * full_width)))
    bottom = max(top + 1, min(full_height, round((y + height) * full_height)))

    # tìm các mảng vật trong khung (lấy cả phần mờ)
    cut = mask.crop((left, top, right, bottom)).convert("L")
    inside = np.asarray(cut) >= 64
    labels, count = ndimage.label(inside)      # đánh số từng mảng liền nhau
    if not count:
        return selection

    # bỏ đốm vụn: mảng nhỏ hơn 5% mảng to nhất
    sizes = np.bincount(labels.ravel())[1:]
    big_labels = np.flatnonzero(sizes >= 0.05 * sizes.max()) + 1
    rows, columns = np.nonzero(np.isin(labels, big_labels))
    if rows.size < config["background"]["min_fraction"] * inside.size:
        return selection

    new_left = (left + columns.min()) / full_width
    new_top = (top + rows.min()) / full_height
    new_width = (columns.max() + 1 - columns.min()) / full_width
    new_height = (rows.max() + 1 - rows.min()) / full_height
    return (new_left, new_top, new_width, new_height)


# ---------------------------------------------------------------------------
# Phần 2: đoán loại rác
# ---------------------------------------------------------------------------

def read_model(model_dir):
    """Đọc bộ luật và các mốc chia mức."""
    model = json.loads((model_dir / "rules.json").read_text(encoding="utf-8"))
    saved = json.loads((model_dir / "thresholds.json").read_text(encoding="utf-8"))
    return model, saved


def votes_as_shares(votes):
    """Đổi điểm bầu thành tỉ lệ, loại nhiều điểm đứng trước."""
    total = sum(votes.values())
    result = []
    for name in sorted(votes, key=votes.get, reverse=True):
        result.append({"class": name, "share": votes[name] / total})
    return result


def supporting_rules(matched, name):
    """3 luật đầu tiên ủng hộ loại đã đoán."""
    result = []
    for rule in matched:
        if rule["then"] == name:
            result.append({"if": rule["if"], "confidence": rule["confidence"],
                           "count": rule["count"]})
    return result[:3]


def feature_list(values, row):
    """Danh sách đặc điểm: số đo được và mức tương ứng."""
    result = []
    for name in values:
        result.append({"name": name, "value": values[name], "level": row[name]})
    return result


def classify(image, selection, config, model_dir):
    """selection là vùng chọn {x, y, width, height} tính theo tỉ lệ 0-1 của ảnh.

    Trả về cả các bước trung gian để web giải thích được vì sao đoán như vậy.
    """
    model, saved = read_model(model_dir)
    chosen = (float(selection["x"]), float(selection["y"]),
              float(selection["width"]), float(selection["height"]))

    # ảnh điện thoại hay có "cờ xoay", trình duyệt hiểu cờ này nên máy chủ cũng phải xoay theo
    image = ImageOps.exif_transpose(image).convert("RGB")

    # 1. tách nền, chỉ khi bộ luật được học từ ảnh đã tách nền
    full_mask = None
    if min(saved["thresholds"].get("do_phu", [1])) < 1:
        full_mask = background_mask(image, config)
        chosen = tighten(full_mask, chosen, config)

    # 2. cắt theo khung
    x, y, width, height = (float(value) for value in chosen)
    box = ("", x + width / 2, y + height / 2, width, height)
    size = config["image_size"]
    crop, (crop_width, crop_height) = crop_object(image, box, size)
    mask = None
    if full_mask is not None:
        mask, _ = crop_object(full_mask, box, size)

    # 3. đo đặc điểm rồi đổi thành mức
    values = measure(crop, crop_width, crop_height, size, config["features"], mask,
                     config["background"])
    values = round_values(values)
    row = apply_thresholds(values, saved["thresholds"], saved["levels"])

    # 4. cho các luật bỏ phiếu
    matched = matching(row, model["rules"], model.get("vote_rules", 1))
    name, _ = vote(matched, model)

    return {
        "class": name,
        "box": {"x": x, "y": y, "width": width, "height": height},  # khung đã ôm sát
        "matched": len(matched),
        "votes": votes_as_shares(tally(matched, model)),
        "rules": supporting_rules(matched, name),
        "features": feature_list(values, row),
        "crop": preview(crop, mask, values["do_phu"], config),
    }


def preview(crop, mask, coverage, config):
    """Ảnh đã cắt, phần nền làm mờ, gửi về dạng chữ base64 để web hiện ra."""
    if mask is not None and coverage < 1:  # coverage = 1 là tách hỏng, đã đo cả khung
        threshold = config["background"]["threshold"]
        white = Image.new("RGB", crop.size, "white")
        faded = Image.blend(crop, white, 0.75)

        def black_or_white(value):
            if value >= threshold:
                return 255
            return 0

        keep = mask.convert("L").point(black_or_white)
        crop = Image.composite(crop, faded, keep)     # vật giữ nguyên, nền làm mờ

    output = io.BytesIO()
    crop.save(output, "PNG")
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def progress(data_dir):
    """Đếm số ảnh đã tách nền, để trang progress.html vẽ thanh tiến độ."""
    with open(data_dir / "objects.csv", newline="", encoding="utf-8") as source:
        total = len(list(csv.DictReader(source)))

    times = []          # thời điểm tạo từng mặt nạ
    for path in (data_dir / "masks").glob("*.png"):
        times.append(path.stat().st_mtime)
    times.sort()

    recent = times[-100:]  # tốc độ tính theo 100 ảnh gần nhất
    rate = 0
    if len(recent) > 1 and recent[-1] > recent[0]:
        rate = (len(recent) - 1) / (recent[-1] - recent[0])

    seconds_left = None
    if rate:
        seconds_left = (total - len(times)) / rate
    idle_seconds = None
    if times:
        idle_seconds = time.time() - times[-1]

    return {
        "done": len(times),
        "total": total,
        "seconds_left": seconds_left,
        "idle_seconds": idle_seconds,
    }


# ---------------------------------------------------------------------------
# Phần 3: máy chủ web
# ---------------------------------------------------------------------------

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, config, model_dir, data_dir, **kwargs):
        self.config = config
        self.model_dir = model_dir
        self.data_dir = data_dir
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def reply(self, status, data):
        """Trả lời trình duyệt bằng JSON."""
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply_error(self, status, message):
        self.reply(status, {"error": message})

    def send_model_report(self):
        try:
            text = (self.model_dir / "report.json").read_text(encoding="utf-8")
            self.reply(200, json.loads(text))
        except (OSError, ValueError):
            self.reply_error(503, "Chưa có điểm số. Hãy chạy training/publish.py.")

    def send_progress(self):
        try:
            self.reply(200, progress(self.data_dir))
        except OSError:
            self.reply_error(503, "Chưa có ảnh đã cắt.")

    def do_GET(self):
        if self.path == "/api/model":
            self.send_model_report()
        elif self.path == "/api/progress":
            self.send_progress()
        else:
            super().do_GET()        # các file giao diện: html, css, ...

    def do_POST(self):
        if self.path != "/api/predict":
            self.reply_error(404, "Không có địa chỉ này.")
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_UPLOAD:
                self.reply_error(413, "Ảnh quá lớn, hãy chọn ảnh dưới 10 MB.")
                return
            request = json.loads(self.rfile.read(length))
            data = base64.b64decode(request["image"].split(",", 1)[-1])
            with Image.open(io.BytesIO(data)) as image:
                result = classify(image, request["selection"], self.config, self.model_dir)
        except FileNotFoundError:
            self.reply_error(503, "Chưa có bộ luật. Hãy chạy training/publish.py.")
        except ImportError:
            self.reply_error(503, "Thiếu thư viện tách nền. Hãy chạy: pip install -r requirements.txt")
        except (KeyError, ValueError, OSError):
            self.reply_error(400, "Không đọc được ảnh hoặc vùng chọn.")
        else:
            self.reply(200, result)


class Server(ThreadingHTTPServer):
    # Windows cho hai máy chủ cùng nghe một cổng, làm trang bị trả lời bởi bản cũ
    allow_reuse_address = os.name != "nt"


if __name__ == "__main__":
    parser = arguments("Máy chủ web")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=ROOT / "models", help="thư mục chứa rules.json")
    options = parser.parse_args()
    settings = load_config(options.config)

    handler = partial(Handler, config=settings, model_dir=options.model,
                      data_dir=ROOT / settings["output_dir"])
    try:
        server = Server(("127.0.0.1", options.port), handler)
    except OSError:
        sys.exit(f"Cổng {options.port} đang có máy chủ khác. Hãy tắt nó, hoặc thêm --port 8001.")
    print(f"Mở http://127.0.0.1:{options.port}", flush=True)
    server.serve_forever()
