"""Thử máy chủ web với bộ luật trong models/.

Cách chạy:  python -m unittest discover tests/api
Lần đầu chạy, thư viện tách nền tải thêm mô hình nên sẽ lâu.
"""
import base64
import json
import sys
import threading
import unittest
import urllib.request
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "app"))

import server
from settings import DEFAULT_CONFIG, load_config

CLASSES = {"cardboard", "glass", "metal", "organic", "paper", "plastic"}


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = load_config(DEFAULT_CONFIG)
        handler = partial(server.Handler, config=config, model_dir=ROOT / "models",
                          data_dir=ROOT / config["output_dir"])
        cls.web = server.Server(("127.0.0.1", 0), handler)  # cổng 0 = lấy cổng còn trống
        threading.Thread(target=cls.web.serve_forever, daemon=True).start()
        cls.address = f"http://127.0.0.1:{cls.web.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.web.shutdown()
        cls.web.server_close()

    def call(self, path, data=None):
        body = None if data is None else json.dumps(data).encode("utf-8")
        with urllib.request.urlopen(self.address + path, body, timeout=600) as response:
            return json.load(response)

    def test_model_report(self):
        report = self.call("/api/model")
        self.assertEqual(set(report["top_rules"]), CLASSES)
        self.assertGreater(report["scores"]["test"]["accuracy"], report["scores"]["test"]["baseline"])

    def test_predict(self):
        photo = (ROOT / "frontend" / "public" / "taco-demo.jpg").read_bytes()
        result = self.call("/api/predict", {
            "image": base64.b64encode(photo).decode("ascii"),
            "selection": {"x": 0.14, "y": 0.28, "width": 0.28, "height": 0.22},
        })
        self.assertIn(result["class"], CLASSES)
        self.assertEqual(len(result["features"]), 15)
        self.assertAlmostEqual(sum(vote["share"] for vote in result["votes"]), 1)
        self.assertTrue(result["rules"])
        self.assertTrue(result["crop"].startswith("data:image/png;base64,"))
        self.assertLessEqual(result["box"]["width"], 0.281)  # khung chỉ được thu vào
        self.assertLessEqual(result["box"]["height"], 0.221)


if __name__ == "__main__":
    unittest.main()
