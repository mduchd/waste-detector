"""Đo màu sắc, bề mặt, hình dạng của từng ảnh đã cắt.

Cách chạy:  python scripts/data/extract_features.py [đường dẫn objects.csv]
Kết quả: features.csv nằm cạnh objects.csv. Cần chạy split.py trước.

"mask" trong file này là một bảng đúng/sai cùng cỡ ảnh: True = điểm ảnh thuộc vật.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from settings import arguments, load_config


def content_area(image, width, height, size):
    """Bỏ viền đen đã đệm ở script cắt ảnh, chỉ giữ phần ảnh thật."""
    scale = size / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    left = round((size - new_width) / 2)
    top = round((size - new_height) / 2)
    return image.crop((left, top, left + new_width, top + new_height))


# ---------------------------------------------------------------------------
# Phần 1: màu sắc
# ---------------------------------------------------------------------------

def main_colors(hue, saturation, value, options):
    """Tên màu chiếm nhiều điểm ảnh nhất và màu đứng thứ hai ("khong" nếu quá ít).

    hue = sắc màu, saturation = độ đậm, value = độ sáng (đều từ 0 đến 1).
    """
    dark = value < options["dark_value"]                               # điểm tối
    gray = ~dark & (saturation < options["gray_saturation"])           # điểm trắng/xám
    colored = ~dark & ~gray                                            # điểm có màu
    degrees = hue * 360                                                # đổi sắc màu ra độ

    # tỉ lệ điểm ảnh của từng màu
    shares = {}
    shares["den"] = np.mean(dark)
    shares["trang_xam"] = np.mean(gray)
    for name, (low, high) in options["hue_ranges"].items():
        if low <= high:
            inside = (degrees >= low) & (degrees < high)
        else:                        # khoảng vắt qua 360 độ, như màu đỏ
            inside = (degrees >= low) | (degrees < high)
        shares[name] = np.mean(colored & inside)

    ranking = sorted(shares, key=shares.get, reverse=True)             # nhiều nhất đứng đầu
    first = ranking[0]
    second = ranking[1]
    if shares[second] < options["second_color_share"]:
        second = "khong"
    return first, second


# ---------------------------------------------------------------------------
# Phần 2: hình dạng
# ---------------------------------------------------------------------------

def corner_points(mask):
    """Lấy góc của điểm ảnh ngoài cùng bên trái và bên phải ở mỗi hàng."""
    rows = np.flatnonzero(mask.any(axis=1))                    # các hàng có vật
    lefts = mask[rows].argmax(axis=1)                          # cột đầu tiên có vật
    reversed_rows = mask[rows][:, ::-1]                        # lật ngược trái phải
    rights = mask.shape[1] - reversed_rows.argmax(axis=1)      # cột cuối cùng có vật

    points = set()
    for y, left, right in zip(rows, lefts, rights):
        for x in (left, right):
            points.add((int(x), int(y)))        # góc trên
            points.add((int(x), int(y + 1)))    # góc dưới
    return sorted(points)


def half_hull(points):
    """Một nửa đường bao lồi (thuật toán "chuỗi đơn điệu")."""
    chain = []
    for x, y in points:
        while len(chain) > 1:
            ax, ay = chain[-2]
            bx, by = chain[-1]
            turn = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
            if turn > 0:            # rẽ đúng hướng thì giữ
                break
            chain.pop()             # điểm làm đường bao lõm vào thì bỏ
        chain.append((x, y))
    return chain[:-1]


def hull_area(mask):
    """Diện tích đa giác lồi nhỏ nhất bao quanh vật (như quấn dây thun quanh vật)."""
    points = corner_points(mask)
    hull = half_hull(points) + half_hull(points[::-1])

    # công thức tính diện tích đa giác từ toạ độ các đỉnh
    next_points = hull[1:] + hull[:1]
    total = 0
    for (x1, y1), (x2, y2) in zip(hull, next_points):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def elongation(mask):
    """Chiều dài chia chiều ngang của chính vật, vật nằm xéo vẫn đo đúng."""
    points = np.argwhere(mask).astype(float)               # toạ độ các điểm thuộc vật
    pixel_width = np.eye(2) / 12                           # mỗi điểm ảnh có bề rộng 1
    spread = np.cov(points.T, bias=True) + pixel_width     # độ trải rộng theo các hướng
    small, large = np.linalg.eigvalsh(spread)              # hướng hẹp nhất và dài nhất
    return np.sqrt(large / small)


def inner(mask):
    """Những điểm mà cả 8 điểm xung quanh cũng thuộc vật (bỏ đường viền)."""
    height, width = mask.shape
    padded = np.pad(mask, 1)          # thêm một viền False xung quanh
    result = mask.copy()
    for dy in range(3):
        for dx in range(3):
            shifted = padded[dy:dy + height, dx:dx + width]
            result &= shifted
    return result


# ---------------------------------------------------------------------------
# Phần 3: bề mặt
# ---------------------------------------------------------------------------

def neighbor_differences(gray, mask, options):
    """Độ chênh sáng giữa hai điểm cạnh nhau (ngang và dọc), chỉ tính trên vật."""
    levels = (gray * options["gray_levels"] // 256).astype(int)    # gom bớt mức xám

    horizontal = levels[:, :-1] - levels[:, 1:]
    both_horizontal = mask[:, :-1] & mask[:, 1:]
    vertical = levels[:-1, :] - levels[1:, :]
    both_vertical = mask[:-1, :] & mask[1:, :]

    difference = np.concatenate([horizontal[both_horizontal], vertical[both_vertical]])
    if difference.size == 0:
        difference = np.zeros(1)
    return difference


def rough_share(gray, mask, options):
    """LBP: so mỗi điểm với 8 điểm xung quanh, đếm tỉ lệ điểm có vân rối."""
    center = gray[1:-1, 1:-1]
    around = [                      # 8 điểm xung quanh, đi vòng theo chiều kim đồng hồ
        gray[:-2, :-2],             # trên trái
        gray[:-2, 1:-1],            # trên
        gray[:-2, 2:],              # trên phải
        gray[1:-1, 2:],             # phải
        gray[2:, 2:],               # dưới phải
        gray[2:, 1:-1],             # dưới
        gray[2:, :-2],              # dưới trái
        gray[1:-1, :-2],            # trái
    ]

    brighter = []
    for neighbor in around:
        brighter.append(neighbor > center + options["lbp_tolerance"])
    bits = np.stack(brighter)

    # đi một vòng, đếm số lần đổi giữa "sáng hơn" và "không sáng hơn"
    changes = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)

    inside = inner(mask)[1:-1, 1:-1]
    if not inside.any():
        return 0.0
    return np.mean(changes[inside] > 2)     # cao = vân rối


def texture(gray, mask, options):
    """Ba số đo bề mặt: độ sần, độ nhẵn, độ hạt."""
    difference = neighbor_differences(gray, mask, options)
    contrast = np.mean(difference ** 2)                    # cao = sần sùi
    smoothness = np.mean(1 / (1 + np.abs(difference)))     # cao = nhẵn đều
    rough_points = rough_share(gray, mask, options)
    return contrast, smoothness, rough_points


# ---------------------------------------------------------------------------
# Phần 4: đo một ảnh
# ---------------------------------------------------------------------------

def read_mask(mask_image, width, height, size, background, shape):
    """Đọc ảnh tách nền. Trả về (mask, độ trong suốt)."""
    cut = content_area(mask_image.convert("L"), width, height, size)
    strength = np.asarray(cut)       # 0 = chắc là nền, 255 = chắc là vật

    # độ trong suốt: phần vật mà bộ tách nền không chắc, hay gặp ở đồ trong
    see_through = 0.0
    present = strength > 30
    if present.any():
        see_through = np.mean(strength[present] < 225)

    found = strength >= background["threshold"]
    # mặt nạ giữ quá ít thường là cắt hỏng (hay gặp ở nhựa trong, thùng to kín khung)
    if found.mean() >= background["min_mask_fraction"]:
        return found, see_through
    return np.ones(shape, bool), see_through      # tách hỏng thì dùng cả khung


def pad_tiny_images(gray, mask, hsv):
    """Ảnh quá dẹt thì lặp mép cho đủ 3×3 điểm."""
    extra_rows = max(0, 3 - gray.shape[0])
    extra_columns = max(0, 3 - gray.shape[1])
    pad = ((0, extra_rows), (0, extra_columns))

    gray = np.pad(gray, pad, mode="edge")
    mask = np.pad(mask, pad, mode="edge")
    hsv = np.pad(hsv, (*pad, (0, 0)), mode="edge")
    return gray, mask, hsv


def measure(image, width, height, size, options, mask_image=None, background=None):
    """Trả về các đặc điểm của một ảnh đã cắt. width, height là kích thước khung gốc.

    Có mask_image thì chỉ đo trên vật; không có thì đo cả khung.
    """
    area = content_area(image.convert("RGB"), width, height, size)
    hsv = np.asarray(area.convert("HSV"), float) / 255
    gray = np.asarray(area.convert("L"), float)

    mask = np.ones(gray.shape, bool)
    see_through = 0.0
    if mask_image is not None:
        mask, see_through = read_mask(mask_image, width, height, size, background, gray.shape)

    gray, mask, hsv = pad_tiny_images(gray, mask, hsv)

    # màu sắc
    hue, saturation, value = hsv[mask].T
    color, second_color = main_colors(hue, saturation, value, options)
    shiny = (value > options["shine_value"]) & (saturation < options["shine_saturation"])

    # bề mặt
    contrast, smoothness, rough_points = texture(gray, mask, options)

    # cạnh: chỗ độ sáng đổi đột ngột
    step_y, step_x = np.gradient(gray)
    edge_strength = np.hypot(step_x, step_y)
    edges = edge_strength[inner(mask)]
    edge_density = 0.0
    if edges.size:
        edge_density = np.mean(edges > options["edge_strength"])

    # hình dạng
    outline = np.sum(mask & ~inner(mask))     # số điểm trên đường viền

    return {
        "mau": color,
        "mau_phu": second_color,
        "do_dam_mau": saturation.mean(),
        "da_dang_mau": saturation.std(),
        "do_sang": value.mean(),
        "do_bong": np.mean(shiny),
        "do_san": contrast,
        "do_nhan": smoothness,
        "do_hat": rough_points,
        "mat_do_canh": edge_density,
        "dai_rong": elongation(mask),
        "do_phu": mask.mean(),                         # vật chiếm bao nhiêu phần khung
        "do_phuc_tap": outline / np.sqrt(mask.sum()),  # đường viền càng ngoằn ngoèo càng cao
        "do_dac": mask.sum() / hull_area(mask),        # cao = khối đặc, thấp = lởm chởm
        "do_trong_suot": see_through,
    }


def round_values(values):
    """Làm tròn các số còn 4 chữ số lẻ, giữ nguyên các giá trị là chữ (tên màu)."""
    rounded = {}
    for name, value in values.items():
        if isinstance(value, str):
            rounded[name] = value
        else:
            rounded[name] = round(float(value), 4)
    return rounded


# ---------------------------------------------------------------------------
# Phần 5: đo cả danh sách
# ---------------------------------------------------------------------------

def measure_row(row, folder, config):
    """Đo một dòng trong objects.csv."""
    mask_image = None
    mask_file = folder / "masks" / row["file"]
    if mask_file.exists():
        mask_image = Image.open(mask_file)

    with Image.open(folder / row["file"]) as image:
        values = measure(image, int(row["width"]), int(row["height"]), int(row["size"]),
                         config["features"], mask_image, config["background"])

    result = {"file": row["file"], "class": row["class"], "split": row["split"]}
    result.update(round_values(values))
    return result


def main(table, config):
    with open(table, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if "split" not in rows[0]:
        sys.exit("Chưa chia tập. Hãy chạy split.py trước.")

    results = []
    for number, row in enumerate(rows, 1):
        results.append(measure_row(row, table.parent, config))
        if number % 200 == 0:
            print(f"  đã đo {number}/{len(rows)}")

    output_file = table.parent / "features.csv"
    with open(output_file, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Đã đo {len(results)} ảnh, lưu ở {output_file}")


if __name__ == "__main__":
    parser = arguments("Đo đặc điểm ảnh")
    parser.add_argument("table", nargs="?", type=Path, help="đường dẫn objects.csv")
    options = parser.parse_args()
    settings = load_config(options.config)

    default_table = Path(settings["output_dir"]) / "objects.csv"
    main(options.table or default_table, settings)
