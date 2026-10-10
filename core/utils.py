import re

import cv2

TO_DIGIT = {"O": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
TO_LETTER = {"0": "D", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}


def sharpness(img) -> float:
    """Độ nét của ảnh (phương sai Laplacian). Càng lớn càng nét."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop(frame, box, pad: float = 0.0):
    """Cắt ảnh theo khung (x1, y1, x2, y2), có thể nới thêm pad (tỉ lệ)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def normalize_vn_plate(text: str) -> str:
    """Chuẩn hóa biển số Việt Nam; trả về chuỗi rỗng nếu không đúng dạng.

    Dạng chấp nhận: 2 số tỉnh + 1 chữ seri + (0-1 ký tự phụ) + 4-5 số.
    Ví dụ ô tô 30A12345, xe máy 29X112345.
    """
    raw = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
    if not 7 <= len(raw) <= 9:
        return ""
    for tail_len in (5, 4):
        mid_len = len(raw) - 3 - tail_len
        if mid_len not in (0, 1):
            continue
        head = "".join(TO_DIGIT.get(c, c) for c in raw[:2])
        series = TO_LETTER.get(raw[2], raw[2])
        mid = raw[3:3 + mid_len]
        tail = "".join(TO_DIGIT.get(c, c) for c in raw[len(raw) - tail_len:])
        if not (head.isdigit() and series.isalpha() and tail.isdigit()):
            continue
        if not 11 <= int(head) <= 99:
            continue
        return head + series + mid + tail
    return ""


def display_plate(plate: str) -> str:
    """30A12345 -> 30A-123.45 ; 29X112345 -> 29X1-123.45"""
    if not plate:
        return ""
    tail_len = 5 if len(plate) - 3 >= 5 and plate[-5:].isdigit() else 4
    head, tail = plate[:-tail_len], plate[-tail_len:]
    tail = f"{tail[:3]}.{tail[3:]}" if tail_len == 5 else tail
    return f"{head}-{tail}"


def within_one_edit(a: str, b: str) -> bool:
    """True nếu hai chuỗi khác nhau tối đa một ký tự (sai, thừa hoặc thiếu)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))