import time

import cv2

from config import (LOST_AFTER_FRAMES, MAX_OCR_PER_VEHICLE, MIN_CONFIDENCE,
                    MIN_PLATE_SIZE, MIN_SHARPNESS, MIN_VOTES, OCR_EVERY_N_FRAMES,
                    OCR_TOP_CROPS, PLATE_EVERY_N_FRAMES)
from core.ocr import PlateReader
from core.plate import PlateDetector
from core.utils import crop, display_plate, sharpness, within_one_edit
from core.vehicle import VehicleTracker


class VehicleState:
    """Mọi thông tin đang theo dõi về một xe."""

    def __init__(self, vid, cls, first_seen, status):
        self.vid = vid
        self.last_frame = 0
        self.plate_seen = False
        self.plate_rel = None        # khung biển, tương đối theo khung xe
        self.crops = []              # các ảnh biển tốt nhất chưa/đã đọc
        self.obs = []                # kết quả OCR: (biển, tin cậy, chất lượng, khung, tin cậy dò biển)
        self.ocr_count = 0
        self.finalized = False
        self.row = {                 # dòng hiển thị trong bảng kết quả
            "ID xe": vid, "Loại xe": cls, "Biển số": "", "Độ tin cậy": 0.0,
            "Trạng thái": status, "Thấy lần đầu (s)": first_seen,
            "Số khung đồng ý": 0, "Khung tốt nhất": "", "Ứng viên OCR": "",
        }


class Pipeline:
    """Nguồn khung hình -> xe -> biển số -> OCR -> bảng kết quả.

    Ảnh biển chỉ được lưu lại trong lúc xe còn trong hình; việc đọc chữ diễn ra
    thưa thớt (mỗi xe một ảnh sau mỗi vài khung) và được chốt khi xe rời khỏi
    hình, nên chạy tốt cả với video lẫn camera chạy liên tục.
    """

    def __init__(self, use_ocr: bool = True):
        self.plates = PlateDetector()
        self.reader = PlateReader() if (use_ocr and self.plates.available) else None
        self.reset()

    def reset(self):
        """Xóa trạng thái để bắt đầu một lượt chạy mới (ID xe đếm lại từ đầu)."""
        self.tracker = VehicleTracker()
        self.state = {}
        self.frame_idx = 0
        self.t0 = time.time()

    @property
    def plate_ready(self) -> bool:
        return self.plates.available

    @property
    def records(self) -> dict:
        return {vid: st.row for vid, st in self.state.items()}

    # ---------------- xử lý một khung hình ----------------
    def process(self, frame):
        """Trả về khung hình đã vẽ. Kết quả cộng dồn trong self.state."""
        self.frame_idx += 1
        elapsed = round(time.time() - self.t0, 1)

        visible = []
        for v in self.tracker.track(frame):
            st = self.state.get(v["id"])
            if st is None:
                status = "Chưa thấy biển" if self.plate_ready else "Chưa có model biển số"
                st = VehicleState(v["id"], v["class"], elapsed, status)
                self.state[v["id"]] = st
            st.last_frame = self.frame_idx
            self._collect_crop(frame, v, st)
            visible.append((v, st))

        self._read_scheduled(visible)
        self._close_lost()
        for v, st in visible:
            self._draw(frame, v, st)
        return frame

    def finish(self):
        """Chốt kết quả cho mọi xe còn lại (gọi khi hết video hoặc khi dừng)."""
        for st in self.state.values():
            if not st.finalized:
                self._finalize(st)

    # ---------------- gom ảnh biển ----------------
    def _collect_crop(self, frame, v, st):
        if not self.reader or self.frame_idx % PLATE_EVERY_N_FRAMES != 0:
            return
        vehicle_img, _ = crop(frame, v["box"])
        found = self.plates.detect(vehicle_img)
        if not found:
            return
        (x1, y1, x2, y2), plate_conf = found
        st.plate_seen = True
        st.plate_rel = (x1, y1, x2, y2)
        if st.row["Trạng thái"] == "Chưa thấy biển":
            st.row["Trạng thái"] = "Đã thấy biển, chờ đọc"

        plate_img, _ = crop(vehicle_img, (x1, y1, x2, y2), pad=0.08)
        h, w = plate_img.shape[:2]
        if w < MIN_PLATE_SIZE[0] or h < MIN_PLATE_SIZE[1]:
            return
        lap = sharpness(plate_img)
        if lap < MIN_SHARPNESS:
            return

        quality = 0.6 * plate_conf + 0.4 * (lap / (lap + 100.0))
        st.crops.append({"frame": self.frame_idx, "img": plate_img.copy(),
                         "plate_conf": plate_conf, "quality": quality, "read": False})
        st.crops.sort(key=lambda c: c["quality"], reverse=True)
        del st.crops[OCR_TOP_CROPS:]          # chỉ giữ vài ảnh tốt nhất

    # ---------------- đọc chữ ----------------
    def _read_scheduled(self, visible):
        if not self.reader or self.frame_idx % OCR_EVERY_N_FRAMES != 0:
            return
        for _v, st in visible:
            self._read_next(st, limit=1)

    def _read_next(self, st, limit):
        done = 0
        for c in st.crops:
            if done >= limit or st.ocr_count >= MAX_OCR_PER_VEHICLE:
                break
            if c["read"]:
                continue
            c["read"] = True
            done += 1
            st.ocr_count += 1
            for text, conf in self.reader.read_candidates(c["img"]):
                st.obs.append((text, conf, c["quality"], c["frame"], c["plate_conf"]))
        if done:
            self._decide(st)

    def _close_lost(self):
        for st in self.state.values():
            if not st.finalized and self.frame_idx - st.last_frame > LOST_AFTER_FRAMES:
                self._finalize(st)

    def _finalize(self, st):
        if self.reader:
            self._read_next(st, limit=MAX_OCR_PER_VEHICLE)
        st.finalized = True
        st.crops.clear()                       # giải phóng bộ nhớ
        self._decide(st)

    # ---------------- quyết định biển số ----------------
    def _decide(self, st):
        row = st.row
        if not st.obs:
            if st.finalized and st.plate_seen:
                row["Trạng thái"] = ("Không đọc được" if st.ocr_count
                                     else "Biển quá nhỏ hoặc mờ")
            return

        # Gom các kết quả khác nhau tối đa một ký tự vào cùng một nhóm
        groups = []
        for ob in st.obs:
            for g in groups:
                if within_one_edit(ob[0], g[0][0]):
                    g.append(ob)
                    break
            else:
                groups.append([ob])

        def weight(ob):
            return ob[1] * (0.5 + ob[2])

        best = max(groups, key=lambda g: (len({o[3] for o in g}),
                                          sum(weight(o) for o in g)))
        top = max(best, key=weight)
        frames = len({o[3] for o in best})
        confidence = (0.5 * max(o[1] for o in best)
                      + 0.2 * max(o[4] for o in best)
                      + 0.3 * min(1.0, frames / 3.0))

        row["Biển số"] = display_plate(top[0])
        row["Độ tin cậy"] = round(confidence, 2)
        row["Số khung đồng ý"] = frames
        row["Khung tốt nhất"] = top[3]
        row["Ứng viên OCR"] = ", ".join(sorted({o[0] for o in st.obs}))
        if frames >= MIN_VOTES and confidence >= MIN_CONFIDENCE:
            row["Trạng thái"] = "Đã chốt"
        elif st.finalized:
            row["Trạng thái"] = "Độ tin cậy thấp"
        else:
            row["Trạng thái"] = f"Tạm thời ({frames}/{MIN_VOTES})"

    # ---------------- vẽ ----------------
    def _draw(self, frame, v, st):
        x1, y1, x2, y2 = v["box"]
        label = f'{v["class"]} #{v["id"]}'
        if st.row["Biển số"]:
            label += f' {st.row["Biển số"]}'
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 120, 0), 2)
        if st.plate_rel:
            px1, py1, px2, py2 = st.plate_rel
            cv2.rectangle(frame, (x1 + px1, y1 + py1), (x1 + px2, y1 + py2),
                          (0, 220, 80), 2)

    # ---------------- thống kê ----------------
    def summary(self) -> dict:
        by_class = {}
        for st in self.state.values():
            cls = st.row["Loại xe"]
            by_class[cls] = by_class.get(cls, 0) + 1
        return {
            "total": len(self.state),
            "with_plate": sum(1 for st in self.state.values() if st.plate_seen),
            "recognized": sum(1 for st in self.state.values()
                              if st.row["Trạng thái"] == "Đã chốt"),
            "by_class": by_class,
        }

    def table(self):
        import pandas as pd
        return pd.DataFrame([st.row for st in self.state.values()])