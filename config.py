import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
VIDEOS_DIR = ROOT / "videos"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

VEHICLE_MODEL = "yolo26n.pt"
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}
VEHICLE_CONF = 0.3

PLATE_MODEL = MODELS_DIR / "plate_vn.pt"
PLATE_CONF = 0.4
PLATE_IMGSZ = 960
PLATE_VIDEO_IMGSZ = 640
PLATE_EVERY_N_FRAMES = 3
MAX_OCR_PER_VEHICLE = 6
MIN_PLATE_SIZE = (40, 14)
MIN_SHARPNESS = 30.0
MIN_VOTES = 2
OCR_TOP_CROPS = 5
OCR_EVERY_N_FRAMES = 10
LOST_AFTER_FRAMES = 30
MIN_CONFIDENCE = 0.3

OCR_LANGS = ["en"]
OCR_GPU = False
OCR_STOP_CONF = 0.7
OCR_VIDEO_VARIANTS = 4
OCR_DECODER = "beamsearch"
OCR_MAX_WIDTH = 640
OCR_CHAR_VOTE = False


def load_cameras() -> dict:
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
            value = str((ROOT / value).resolve())
        cams[name] = value
    return cams


CAMERAS = load_cameras()
DEFAULT_SOURCE = "0"
