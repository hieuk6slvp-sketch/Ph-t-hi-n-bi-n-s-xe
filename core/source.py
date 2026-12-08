import hashlib
import os
import sys
import time
from pathlib import Path

import cv2

from config import CAMERAS, OUTPUT_DIR

PROXY_TRIGGER = 1600
PROXY_SIDE = 1280


def resolve_source(source: str):
    source = CAMERAS.get(source, source)
    if source.isdigit():
        return int(source), True
    if "://" in source:
        return source, True
    return source, False


class FrameSource:
    def __init__(self, source: str):
        self.target, self.is_live = resolve_source(source)
        self.cap = None
        self._open()

    def _open(self):
        if isinstance(self.target, int) and sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(self.target, cv2.CAP_DSHOW)
        elif not self.is_live and isinstance(self.target, str):
            self.cap = self._open_file(self.target)
        else:
            self.cap = cv2.VideoCapture(self.target)
        if self.is_live:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _open_file(self, path):
        self.hw = False
        if os.environ.get("BTL_NO_HW") != "1":
            try:
                cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.hw = True
                        return cap
                cap.release()
            except Exception:
                pass
        return cv2.VideoCapture(path)

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        ok, frame = self.cap.read()
        if ok:
            return frame
        if not self.is_live:
            return None
        for attempt in range(1, 6):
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


def ensure_proxy(path, progress=None):
    p = Path(path)
    if not p.exists():
        return path
    st = p.stat()
    tag = hashlib.md5(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:8]
    cache_dir = OUTPUT_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)
    out = cache_dir / f"{p.stem}_{tag}.mp4"
    if out.exists() and out.stat().st_size > 0:
        return str(out)
    src = FrameSource(str(p))
    if not src.is_opened():
        return path
    w, h = src.size
    if max(w, h) <= PROXY_TRIGGER:
        src.release()
        return path
    total = int(src.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    k = PROXY_SIDE / max(w, h)
    nw, nh = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    part = out.with_name(out.stem + ".part.mp4")
    writer = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (nw, nh))
    n = 0
    ok_all = True
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            writer.write(cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA))
            n += 1
            if progress is not None and n % 10 == 0:
                progress(n, total)
    except Exception:
        ok_all = False
    finally:
        writer.release()
        src.release()
    if not ok_all or n == 0:
        try:
            part.unlink()
        except OSError:
            pass
        return path
    os.replace(part, out)
    if progress is not None:
        progress(total or n, total or n)
    return str(out)
