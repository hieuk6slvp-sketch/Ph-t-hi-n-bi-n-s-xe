import cv2
import numpy as np

from config import OCR_GPU, OCR_LANGS, OCR_STOP_CONF
from core.utils import normalize_vn_plate

ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class PlateReader:
    """Đọc ký tự biển số bằng EasyOCR, thử nhiều kiểu xử lý ảnh cho mỗi biển."""

    def __init__(self):
        self.reader = None
        self.error = None

    def _load(self) -> bool:
        if self.reader is not None:
            return True
        if self.error:
            return False
        try:
            import easyocr
            self.reader = easyocr.Reader(OCR_LANGS, gpu=OCR_GPU, verbose=False)
        except Exception as exc:
            self.error = str(exc)
        return self.reader is not None

    @staticmethod
    def make_variants(plate_img):
        """Tạo vài phiên bản xử lý khác nhau của cùng một ảnh biển."""
        if plate_img is None or plate_img.size == 0:
            return []
        scale = max(2.0, min(6.0, 120.0 / max(plate_img.shape[0], 1)))
        big = cv2.resize(plate_img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        blur = cv2.GaussianBlur(contrast, (0, 0), 1.2)
        sharp = cv2.addWeighted(contrast, 1.6, blur, -0.6, 0)
        _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        block = min(51, max(11, (min(sharp.shape[:2]) // 2) * 2 + 1))
        adaptive = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, block, 7)
        return [("contrast", contrast), ("sharp", sharp),
                ("otsu", otsu), ("adaptive", adaptive)]

    def _read_one(self, img):
        """Đọc một ảnh đã xử lý; trả về (biển chuẩn hóa hoặc '', độ tin cậy)."""
        results = self.reader.readtext(img, detail=1, paragraph=False, allowlist=ALLOW)
        if not results:
            return "", 0.0

        items = []   # (y giữa, x giữa, chiều cao, chữ, độ tin cậy)
        for box, text, conf in results:
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            items.append((sum(ys) / 4, sum(xs) / 4, max(ys) - min(ys), text, float(conf)))

        med_h = float(np.median([i[2] for i in items]))
        items.sort(key=lambda i: i[0])
        lines = []                      # gom các mảnh chữ thành từng dòng
        for it in items:
            if lines and abs(it[0] - lines[-1][0][0]) < med_h * 0.6:
                lines[-1].append(it)
            else:
                lines.append([it])

        text = "".join("".join(i[3] for i in sorted(line, key=lambda i: i[1]))
                       for line in lines)
        conf = float(np.mean([i[4] for i in items]))
        return normalize_vn_plate(text), conf

    def read_candidates(self, plate_img):
        """Trả về danh sách (biển hợp lệ, độ tin cậy) từ các kiểu xử lý ảnh."""
        variants = self.make_variants(plate_img)
        if not variants or not self._load():
            return []
        found = []
        for _name, img in variants:
            text, conf = self._read_one(img)
            if text:
                found.append((text, conf))
                if conf >= OCR_STOP_CONF:      # đã đủ tin cậy, khỏi thử tiếp
                    break
        return found

    def read(self, plate_img):
        """Kết quả tốt nhất: (biển số hoặc '', độ tin cậy)."""
        found = self.read_candidates(plate_img)
        return max(found, key=lambda c: c[1]) if found else ("", 0.0)