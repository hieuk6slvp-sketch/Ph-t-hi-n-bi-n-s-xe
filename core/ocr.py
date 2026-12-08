import os
import re

import cv2
import numpy as np

from config import OCR_DECODER, OCR_GPU, OCR_LANGS, OCR_MAX_WIDTH, OCR_STOP_CONF
from core.utils import normalize_vn_plate

OCR_ENGINE = os.environ.get("OCR_ENGINE", "rapid").lower()
ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-"


def plate_from_items(items):
    if not items:
        return None
    med = float(np.median([i[2] for i in items]))
    lines = []
    for it in sorted(items, key=lambda i: i[0]):
        if lines and abs(it[0] - lines[-1][0][0]) < med * 0.6:
            lines[-1].append(it)
        else:
            lines.append([it])
    texts = ["".join(i[3] for i in sorted(line, key=lambda i: i[1])) for line in lines]
    candidates = [" ".join(texts), " ".join(reversed(texts)), " ".join(i[3] for i in items),
                  " ".join(i[3] for i in sorted(items, key=lambda i: i[1])),
                  " ".join(i[3] for i in sorted(items, key=lambda i: -i[0]))]
    conf = float(np.mean([i[4] for i in items]))
    for text in candidates:
        plate = normalize_vn_plate(text)
        if plate:
            return plate, conf
    return None


class PlateReader:
    def __init__(self, engine=None):
        self.want = (engine or OCR_ENGINE).lower()
        self.reader = None
        self.error = None
        self.engine = None

    def _load(self) -> bool:
        if self.reader is not None:
            return True
        if self.error:
            return False
        if self.want == "rapid":
            try:
                from rapidocr import RapidOCR
                base = {"Global.log_level": "critical", "Global.use_cls": False,
                        "Det.limit_side_len": 480, "Det.limit_type": "max"}
                threads = {"EngineConfig.onnxruntime.intra_op_num_threads": 2,
                           "EngineConfig.onnxruntime.inter_op_num_threads": 1}
                for params in ({**base, **threads}, base, None):
                    try:
                        self.reader = RapidOCR(params=params) if params else RapidOCR()
                        break
                    except Exception:
                        continue
                if self.reader is None:
                    raise RuntimeError("rapidocr")
                self.engine = "rapid"
                return True
            except Exception:
                pass
        try:
            import easyocr
            self.reader = easyocr.Reader(OCR_LANGS, gpu=OCR_GPU, verbose=False)
            self.engine = "easy"
        except Exception as exc:
            self.error = str(exc)
        return self.reader is not None

    def _rapid_items(self, img):
        out = self.reader(img)
        txts = getattr(out, "txts", None)
        if txts is None or len(txts) == 0:
            return []
        items = []
        for box, text, conf in zip(out.boxes, txts, out.scores):
            b = np.array(box, dtype=float)
            piece = re.sub(r"[^A-Z0-9.\-]", "", str(text).upper())
            if piece:
                items.append((b[:, 1].mean(), b[:, 0].mean(), b[:, 1].max() - b[:, 1].min(), piece, float(conf)))
        return items

    def _easy_items(self, img):
        results = self.reader.readtext(img, detail=1, paragraph=False, allowlist=ALLOW,
                                       decoder=OCR_DECODER)
        items = []
        for box, text, conf in results:
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            items.append((sum(ys) / 4, sum(xs) / 4, max(ys) - min(ys), text, float(conf)))
        return items

    def _rapid_read(self, plate_img, early_stop):
        h = max(plate_img.shape[0], 1)
        base = max(0.05, min(4.0, 96.0 / h))
        alt = min(4.0, base * 1.6)
        scales = (base, alt) if early_stop else (base, alt, base * 0.7)
        found = []
        for s in scales:
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
            big = cv2.resize(plate_img, None, fx=s, fy=s, interpolation=interp)
            big = cv2.copyMakeBorder(big, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
            got = plate_from_items(self._rapid_items(big))
            if got:
                found.append(got)
                if early_stop:
                    break
        return found

    @staticmethod
    def make_variants(plate_img):
        scale = max(2.0, min(6.0, 160.0 / max(plate_img.shape[0], 1)))
        scale = max(1.0, min(scale, OCR_MAX_WIDTH / max(plate_img.shape[1], 1)))
        big = cv2.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        blur = cv2.GaussianBlur(contrast, (0, 0), 1.2)
        sharp = cv2.addWeighted(contrast, 1.6, blur, -0.6, 0)
        _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        block = min(51, max(11, (min(sharp.shape[:2]) // 2) * 2 + 1))
        adaptive = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, block, 7)
        return [contrast, sharp, otsu, adaptive]

    def read_candidates(self, plate_img, max_variants=None, early_stop=True):
        if plate_img is None or plate_img.size == 0 or not self._load():
            return []
        if self.engine == "rapid":
            return self._rapid_read(plate_img, early_stop)
        variants = self.make_variants(plate_img)
        if max_variants:
            variants = variants[:max_variants]
        found = []
        for img in variants:
            got = plate_from_items(self._easy_items(img))
            if got:
                found.append(got)
                if early_stop and got[1] >= OCR_STOP_CONF:
                    break
        return found

    def read(self, plate_img):
        found = self.read_candidates(plate_img, early_stop=False)
        if not found:
            return "", 0.0
        score, best_conf = {}, {}
        for text, conf in found:
            score[text] = score.get(text, 0.0) + conf
            best_conf[text] = max(best_conf.get(text, 0.0), conf)
        win = max(score, key=score.get)
        return win, best_conf[win]
