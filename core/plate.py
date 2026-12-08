from pathlib import Path

from ultralytics import YOLO

from config import PLATE_CONF, PLATE_IMGSZ, PLATE_MODEL, PLATE_VIDEO_IMGSZ


class PlateDetector:
    def __init__(self):
        self.model = YOLO(str(PLATE_MODEL)) if Path(PLATE_MODEL).exists() else None

    @property
    def available(self) -> bool:
        return self.model is not None

    def detect(self, vehicle_img):
        if not self.available or vehicle_img is None or vehicle_img.size == 0:
            return None
        result = self.model.predict(vehicle_img, conf=PLATE_CONF, imgsz=PLATE_VIDEO_IMGSZ, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        x1, y1, x2, y2 = (int(v) for v in result.boxes.xyxy[best].tolist())
        return (x1, y1, x2, y2), float(result.boxes.conf[best])

    def detect_all(self, img, imgsz=PLATE_IMGSZ, max_plates=20):
        if not self.available or img is None or img.size == 0:
            return []
        result = self.model.predict(img, conf=PLATE_CONF, imgsz=imgsz, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        found = []
        for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            x1, y1, x2, y2 = (int(v) for v in xyxy)
            found.append(((x1, y1, x2, y2), float(conf)))
        found.sort(key=lambda b: -b[1])
        return found[:max_plates]
