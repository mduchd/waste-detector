# Waste Detector

Phân loại rác thải trong ảnh thành 6 loại (nhựa, giấy, bìa carton, kim loại, thủy tinh, hữu cơ)
bằng luật kết hợp tìm được từ thuật toán Apriori. Đồ án môn Kho dữ liệu và khai phá dữ liệu.

Kết quả đoán đi kèm luật giải thích, ví dụ: *màu cam nâu + độ lấm tấm thấp → bìa carton*.

## Cài đặt

Cần Python 3.9 trở lên (đã chạy trên 3.12).

```
pip install -r requirements.txt
```

## Dữ liệu

Repo có sẵn bộ đã làm sạch và gộp ở `data/cleaned` (nguồn và giấy phép xem
[data/cleaned/README.md](data/cleaned/README.md)), nên có thể chạy từ bước 3.
Ba bộ gốc tải từ Roboflow không nằm trong repo. Mỗi ảnh cần một file nhãn `.txt` cùng tên, mỗi dòng là một khung:

```
số_loại tâm_x tâm_y rộng cao      (tính theo tỉ lệ 0-1)
```

- File nhãn nằm cạnh ảnh, hoặc tách thành hai thư mục `images/` và `labels/`.
- Tên loại lấy từ `classes.txt` hoặc `data.yaml` (kiểu Roboflow xuất ra).
- Chưa đọc được nhãn COCO JSON.

Nhóm dùng 3.503 ảnh RealWaste.

## Chạy

Chạy lần lượt từ thư mục gốc của dự án. Thay `<dataset>` bằng một hoặc nhiều thư mục dữ liệu.

| Thứ tự | Lệnh | Việc làm |
|---|---|---|
| 1 | `python scripts/data/clean.py <dataset> --check` | báo lỗi trong dataset, không sửa gì |
| 2 | `python scripts/data/clean.py <dataset>` | bỏ dữ liệu lỗi, gộp thành `data/cleaned` |
| 3 | `python scripts/data/crop_resize.py data/cleaned` | cắt từng vật, đưa về 256×256 |
| 4 | `python scripts/data/split.py` | chia train/val/test 70/15/15 |
| 5 | `python scripts/data/remove_background.py` | tách nền (lâu, khoảng 3 giây mỗi ảnh trên máy của nhóm) |
| 6 | `python scripts/data/extract_features.py` | đo màu sắc, bề mặt, hình dạng |
| 7 | `python training/discretize.py` | đổi số đo thành mức, mốc học từ train |
| 8 | `python training/tune.py` | tìm luật trên train, chọn ngưỡng trên val |
| 9 | `python training/publish.py` | chấm điểm, đưa bộ luật sang `models/` cho web |

- Bước 5 bỏ qua được, khi đó đặc điểm được đo trên cả khung.
- `clean.py` không ghi đè: muốn chạy lại thì xóa `data/cleaned` trước.
- `python training/mine_rules.py` tìm luật với một bộ ngưỡng cố định, không cần khi đã chạy `tune.py`.
- Mặt nạ giữ dưới 25% khung bị coi là tách hỏng, ảnh đó được đo trên cả khung (`min_mask_fraction`).
- `python scripts/data/chuan_hoa.py` chạy gộp bước 3 đến 7.
- Mọi thông số nằm trong [training/configs/data.json](training/configs/data.json).

Kết quả trung gian nằm trong `data/cropped`: `features.csv`, `transactions.csv`, `thresholds.json`, `rules.json`.
Web chỉ đọc `models/`, nên học lại xong phải chạy bước 9 thì web mới đổi.
Muốn xem chi tiết các ảnh đoán nhầm: `python training/evaluate.py --split test`.

## Web

Không cần dataset: bộ luật đã có sẵn trong `models/`.

```
pip install -r requirements.txt
python backend/app/server.py
```

Mở http://127.0.0.1:8000. Chọn ảnh rồi kéo khung quanh món rác, hoặc bấm **Thử với ảnh mẫu**.
Web hiện:

- ảnh đã cắt và làm mờ nền,
- loại rác đoán được, điểm bầu của từng loại và ba luật giải thích,
- 15 đặc điểm đo được cùng mức của chúng,
- điểm số và các luật mạnh nhất của bộ luật.

Không kéo khung cũng được: web tìm vật trên cả ảnh (chỉ hợp với ảnh có một món). Ảnh nhiều món thì kéo khung quanh món cần xét. Kéo khung rộng cũng được: web tự thu khung cho ôm sát vật. Lần đầu phân loại, thư viện tách nền tải mô hình
nên cần mạng và hơi lâu. Mở thẳng file `index.html` thì không đoán được.

Trang http://127.0.0.1:8000/progress.html cho xem tiến độ tách nền (chỉ dùng được trên máy có dataset).

Thử máy chủ: `python -m unittest discover tests/api`

## Kết quả hiện có

Đo trên 3.503 ảnh (3.527 khung vật thể), **đã tách nền**:

| Tập | Accuracy | Macro-F1 |
|---|---|---|
| Validation | 58,7% | 56,2% |
| Test | 57,3% | 54,3% |

Đoán mọi ảnh là nhựa (loại nhiều nhất) được khoảng 26% trên tập test.

## Cấu trúc

```
scripts/data/    chuẩn bị dữ liệu và đo đặc điểm
training/        đổi mức, tìm luật, chọn ngưỡng, chấm điểm
backend/app/     máy chủ web
frontend/        giao diện
models/          bộ luật và điểm số mà web dùng
tests/api/       thử máy chủ web
```
