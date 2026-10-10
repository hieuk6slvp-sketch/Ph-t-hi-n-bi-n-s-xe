import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
VIDEOS_DIR = ROOT / "videos"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# --- Phát hiện xe (YOLO26, tự tải lần chạy đầu) ---
VEHICLE_MODEL = "yolo26n.pt"
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}
VEHICLE_CONF = 0.3

# --- Phát hiện biển số (cần model biển số Việt Nam của bạn) ---
PLATE_MODEL = MODELS_DIR / "plate_vn.pt"
PLATE_CONF = 0.4
PLATE_EVERY_N_FRAMES = 3        # cứ N khung mới tìm biển một lần
MAX_OCR_PER_VEHICLE = 6         # mỗi xe chỉ đọc biển tối đa N lần
MIN_PLATE_SIZE = (40, 14)       # rộng, cao tối thiểu của ảnh biển (px)
MIN_SHARPNESS = 30.0            # bỏ ảnh biển quá mờ
MIN_VOTES = 2                   # cần ít nhất N khung hình khác nhau đồng ý để chốt biển
OCR_TOP_CROPS = 5               # giữ tối đa N ảnh biển nét nhất cho mỗi xe
OCR_EVERY_N_FRAMES = 10         # cứ N khung đọc thử một ảnh biển của mỗi xe đang thấy
LOST_AFTER_FRAMES = 30          # xe vắng mặt quá N khung thì chốt kết quả
MIN_CONFIDENCE = 0.3            # độ tin cậy tối thiểu để chốt biển

# --- OCR ---
OCR_LANGS = ["en"]
OCR_GPU = False
OCR_STOP_CONF = 0.7           # đủ tin cậy thì không thử thêm kiểu xử lý ảnh khác


def load_cameras() -> dict:
    """Đọc cameras.json: {"tên": "đường dẫn/URL"}; bỏ qua mục để trống."""
    path = ROOT / "cameras.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cams = {}
    for name, value in data.items():
        if not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        if "://" not in value and not value.isdigit():
            value = str((ROOT / value).resolve())   # đường dẫn file tương đối
        cams[name] = value
    return cams


CAMERAS = load_cameras()
DEFAULT_SOURCE = str(VIDEOS_DIR / "sample.mp4")