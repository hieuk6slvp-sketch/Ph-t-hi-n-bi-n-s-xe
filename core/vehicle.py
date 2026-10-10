from ultralytics import YOLO

from config import VEHICLE_CLASSES, VEHICLE_CONF, VEHICLE_MODEL


class VehicleTracker:
    """Phát hiện xe bằng YOLO26 và gán ID cố định cho mỗi xe."""

    def __init__(self):
        self.model = YOLO(VEHICLE_MODEL)

    def track(self, frame):
        result = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=VEHICLE_CONF, verbose=False,
        )[0]

        vehicles = []
        if result.boxes is None or result.boxes.id is None:
            return vehicles

        for box, cls, track_id in zip(result.boxes.xyxy.tolist(),
                                      result.boxes.cls.tolist(),
                                      result.boxes.id.tolist()):
            name = self.model.names[int(cls)]
            if name in VEHICLE_CLASSES:
                vehicles.append({
                    "id": int(track_id),
                    "class": name,
                    "box": tuple(int(v) for v in box),
                })
        return vehicles