from pathlib import Path

from ultralytics import YOLO

from config import PLATE_CONF, PLATE_MODEL


class PlateDetector:
    """Tìm biển số bên trong ảnh đã cắt của một xe."""

    def __init__(self):
        self.model = YOLO(str(PLATE_MODEL)) if Path(PLATE_MODEL).exists() else None

    @property
    def available(self) -> bool:
        return self.model is not None

    def detect(self, vehicle_img):
        """Trả về ((x1, y1, x2, y2), độ tin cậy) trong tọa độ ảnh xe, hoặc None."""
        if not self.available or vehicle_img is None or vehicle_img.size == 0:
            return None
        result = self.model.predict(vehicle_img, conf=PLATE_CONF, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        x1, y1, x2, y2 = (int(v) for v in result.boxes.xyxy[best].tolist())
        return (x1, y1, x2, y2), float(result.boxes.conf[best])