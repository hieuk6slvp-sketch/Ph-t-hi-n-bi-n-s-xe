import time

import cv2

from config import CAMERAS


def resolve_source(source: str):
    """Trả về (giá trị để mở, có phải luồng trực tiếp không)."""
    source = CAMERAS.get(source, source)      # cho phép gọi camera theo tên
    if source.isdigit():
        return int(source), True              # webcam
    if "://" in source:
        return source, True                   # camera IP / luồng mạng
    return source, False                      # file video


class FrameSource:
    """Một nguồn khung hình: file video, webcam hoặc camera giao thông."""

    def __init__(self, source: str):
        self.target, self.is_live = resolve_source(source)
        self.cap = None
        self._open()

    def _open(self):
        if isinstance(self.target, int):
            self.cap = cv2.VideoCapture(self.target, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.target)
        if self.is_live:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # giảm độ trễ

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        """Trả về khung hình, hoặc None khi hết video / mất hẳn tín hiệu."""
        ok, frame = self.cap.read()
        if ok:
            return frame
        if not self.is_live:
            return None
        for attempt in range(1, 6):           # camera mất tín hiệu: thử nối lại
            print(f"Mất tín hiệu, nối lại lần {attempt}/5...")
            self.cap.release()
            time.sleep(2)
            self._open()
            ok, frame = self.cap.read()
            if ok:
                return frame
        return None

    @property
    def fps(self) -> float:
        return self.cap.get(cv2.CAP_PROP_FPS) or 25.0

    @property
    def size(self):
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def release(self):
        if self.cap is not None:
            self.cap.release()