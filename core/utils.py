import re

import cv2

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
TO_LETTER = {"0": "D", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
MID_FIX = {"I": "1", "O": "0", "Q": "0"}


def sharpness(img) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop(frame, box, pad: float = 0.0):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def _fit(raw: str, tails=(5, 4)):
    if not 7 <= len(raw) <= 9:
        return None
    for tail_len in tails:
        mid_len = len(raw) - 3 - tail_len
        if mid_len not in (0, 1):
            continue
        head = "".join(TO_DIGIT.get(c, c) for c in raw[:2])
        series = TO_LETTER.get(raw[2], raw[2])
        mid = "".join(MID_FIX.get(c, c) for c in raw[3:3 + mid_len])
        tail = "".join(TO_DIGIT.get(c, c) for c in raw[len(raw) - tail_len:])
        if not (head.isdigit() and series.isalpha() and tail.isdigit()):
            continue
        if not 11 <= int(head) <= 99:
            continue
        return head + series + mid + tail, tail_len
    return None


def normalize_vn_plate(text: str) -> str:
    up = (text or "").upper().replace("Đ", "D")
    groups = [g for g in (re.sub(r"[^A-Z0-9]", "", p) for p in up.split()) if g]
    raw = "".join(groups)
    hint = len(groups[-1]) if len(groups) >= 2 and len(groups[-1]) in (4, 5) else 0
    tails = ([hint] if hint else []) + [t for t in (5, 4) if t != hint]
    cands = [raw]
    if len(raw) == 10:
        if len(groups) >= 2 and len(groups[-1]) == 6:
            cands = [raw[:len(raw) - 6] + groups[-1][1:], raw[:len(raw) - 6] + groups[-1][:-1]]
        else:
            cands += [raw[1:], raw[:-1]]
    for c in cands:
        got = _fit(c, tuple(tails))
        if got:
            plate, tl = got
            if len(plate) == 8 and tl == 4 and plate[3].isdigit():
                return plate[:-4] + "-" + plate[-4:]
            return plate
    return ""


def display_plate(plate: str) -> str:
    if not plate:
        return ""
    if "-" in plate:
        head, tail = plate.split("-", 1)
    else:
        n = len(plate)
        if n == 9:
            tail_len = 5
        elif n == 7:
            tail_len = 4
        else:
            tail_len = 4 if plate[3].isalpha() else 5
        head, tail = plate[:-tail_len], plate[-tail_len:]
    if len(tail) == 5:
        tail = f"{tail[:3]}.{tail[3:]}"
    if len(head) == 4 and head[3].isdigit():
        return f"{head[:2]}-{head[2:]} {tail}"
    return f"{head}-{tail}"


def within_one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))
