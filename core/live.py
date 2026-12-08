import os
import queue
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from config import MIN_PLATE_SIZE, PLATE_CONF
from core.source import FrameSource
from core.utils import crop, display_plate, sharpness, within_one_edit

MIN_SHARP_LIVE = 15.0
MAX_READS = 6
OCR_GAP = 0.3
DROP_AFTER = 1.5
MATCH_IOU = 0.15
CAP_MAX = 1600
CONFIRM_VOTES = 2
MERGE_GAP = 12.0
DETECT_MAX_FPS = 6.0


def limit_threads():
    n = max(2, (os.cpu_count() or 4) // 3)
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass
    cv2.setNumThreads(2)


def plate_key(text):
    return "".join(c for c in text.upper() if c.isalnum())


def merge_items(items):
    merged = []
    for it in sorted(items, key=lambda i: i["first"]):
        key = plate_key(it["plate"])
        target = None
        if key:
            for m in merged:
                mk = plate_key(m["plate"])
                if mk and it["first"] - m["ts"] <= MERGE_GAP and within_one_edit(key, mk):
                    target = m
                    break
        if target is None:
            merged.append(dict(it))
            continue
        if (it["votes"], it["conf"]) > (target["votes"], target["conf"]):
            keep = dict(it)
            keep["time"], keep["first"] = target["time"], target["first"]
        else:
            keep = target
        keep["votes"] = target["votes"] + it["votes"]
        keep["ts"] = max(target["ts"], it["ts"])
        if "ok" in (target["kind"], it["kind"]) or keep["votes"] >= CONFIRM_VOTES:
            keep["kind"], keep["status"] = "ok", "Đã chốt"
        merged[merged.index(target)] = keep
    return merged


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


class Track:
    def __init__(self, tid, box, now):
        self.tid = tid
        self.box = box
        self.first = now
        self.last = now
        self.score = {}
        self.votes = {}
        self.confs = {}
        self.reads = 0
        self.last_ocr = 0.0
        self.pending = False
        self.plate_img = None
        self.vehicle_img = None
        self.best_q = -1.0

    def add_call(self, cands):
        by_text = {}
        for text, conf in cands:
            by_text[text] = max(by_text.get(text, 0.0), conf)
        for text, conf in by_text.items():
            self.score[text] = self.score.get(text, 0.0) + conf
            self.votes[text] = self.votes.get(text, 0) + 1
            self.confs.setdefault(text, []).append(conf)

    def best(self):
        if not self.score:
            return "", 0, 0.0
        text = max(self.score, key=self.score.get)
        confs = self.confs[text]
        return text, self.votes[text], sum(confs) / len(confs)


def parse_roi(value):
    if not value:
        return None
    try:
        if isinstance(value, (tuple, list)):
            parts = [float(v) for v in value]
        else:
            parts = [float(v) for v in str(value).replace(" ", "").split(",")]
    except ValueError:
        return None
    if len(parts) != 4:
        return None
    x0, y0, x1, y1 = parts
    x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
    y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
    if x1 - x0 < 0.05 or y1 - y0 < 0.05:
        return None
    if x0 <= 0.001 and y0 <= 0.001 and x1 >= 0.999 and y1 >= 0.999:
        return None
    return (x0, y0, x1, y1)


class LiveEngine:
    def __init__(self, model, reader, source, imgsz=960, roi=None, width=1920, height=1080):
        self.model = model
        self.reader = reader
        self.source = source
        self.imgsz = imgsz
        self.roi = parse_roi(roi)
        self.width = width
        self.height = height
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ended = threading.Event()
        self.detect_done = threading.Event()
        self.ocr_q = queue.Queue(maxsize=3)
        self.frame = None
        self.frame_id = 0
        self.tracks = {}
        self.next_id = 1
        self.cap_fps = 0.0
        self.det_fps = 0.0
        self.pos = 0
        self.total = 0
        self.fps = 25.0
        self.is_live = False
        self.src_size = (0, 0)
        self.src = None
        self.threads = []
        self.error = None

    @property
    def state(self):
        return self.tracks

    def _apply_mode(self, mjpg):
        cap = self.src.cap
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def _burst_fps(self, n=20):
        cap = self.src.cap
        for _ in range(3):
            cap.grab()
        t0 = time.time()
        got = sum(1 for _ in range(n) if cap.grab())
        return got / max(time.time() - t0, 1e-6)

    def _tune_live(self):
        self._apply_mode(False)
        base = self._burst_fps()
        if base >= 25:
            return
        self._apply_mode(True)
        if self._burst_fps() < base * 1.3:
            self.src.cap.release()
            self.src._open()
            self._apply_mode(False)

    def start(self):
        limit_threads()
        self.src = FrameSource(self.source)
        if not self.src.is_opened():
            self.error = f"Không mở được nguồn: {self.source}"
            self.ended.set()
            self.detect_done.set()
            return False
        if self.src.is_live and isinstance(self.src.target, int):
            self._tune_live()
        self.src_size = (int(self.src.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(self.src.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        self.is_live = self.src.is_live
        self.fps = self.src.fps
        self.total = 0 if self.is_live else max(0, int(self.src.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self.threads = [
            threading.Thread(target=self._capture_loop, daemon=True),
            threading.Thread(target=self._detect_loop, daemon=True),
            threading.Thread(target=self._ocr_loop, daemon=True),
        ]
        for t in self.threads:
            t.start()
        return True

    def stop(self):
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=3)
        if self.src is not None:
            try:
                self.src.release()
            except Exception:
                pass
            self.src = None

    @property
    def finished(self):
        if not self.ended.is_set() or not self.detect_done.is_set():
            return False
        with self.lock:
            busy = any(tr.pending for tr in self.tracks.values())
        return not busy and self.ocr_q.empty()

    def _capture_loop(self):
        src = self.src
        fps = max(src.fps, 1.0)
        paced = not src.is_live
        n, t0 = 0, time.time()
        start = time.time()
        idx = 0
        try:
            while not self.stop_event.is_set():
                if paced:
                    behind = int((time.time() - start) * fps) - idx
                    while behind > 1:
                        if not src.cap.grab():
                            break
                        idx += 1
                        behind -= 1
                frame = src.read()
                if frame is None:
                    break
                idx += 1
                fh, fw = frame.shape[:2]
                side = max(fh, fw)
                if side > CAP_MAX:
                    r = CAP_MAX / side
                    frame = cv2.resize(frame, (int(fw * r), int(fh * r)), interpolation=cv2.INTER_AREA)
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
                    self.pos = idx
                n += 1
                now = time.time()
                if now - t0 >= 1.0:
                    self.cap_fps = n / (now - t0)
                    n, t0 = 0, now
                if paced:
                    wait = start + idx / fps - time.time()
                    if wait > 0:
                        time.sleep(wait)
        finally:
            self.ended.set()

    def _detect_loop(self):
        last_id = -1
        n, t0 = 0, time.time()
        try:
            while not self.stop_event.is_set():
                with self.lock:
                    frame, fid = self.frame, self.frame_id
                if frame is None or fid == last_id:
                    if self.ended.is_set() and fid == last_id:
                        break
                    time.sleep(0.005)
                    continue
                last_id = fid
                fh, fw = frame.shape[:2]
                if self.roi:
                    rx0, ry0 = int(self.roi[0] * fw), int(self.roi[1] * fh)
                    rx1, ry1 = int(self.roi[2] * fw), int(self.roi[3] * fh)
                    view = frame[ry0:ry1, rx0:rx1]
                else:
                    rx0, ry0 = 0, 0
                    view = frame
                started = time.time()
                try:
                    result = self.model.predict(view, conf=PLATE_CONF, imgsz=self.imgsz, verbose=False)[0]
                except Exception as exc:
                    self.error = str(exc)
                    time.sleep(0.2)
                    continue
                boxes = []
                if result.boxes is not None and len(result.boxes):
                    for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
                        x1, y1, x2, y2 = (int(v) for v in xyxy)
                        boxes.append(((x1 + rx0, y1 + ry0, x2 + rx0, y2 + ry0), float(conf)))
                self._update_tracks(frame, boxes)
                n += 1
                spare = 1.0 / DETECT_MAX_FPS - (time.time() - started)
                if spare > 0:
                    time.sleep(spare)
                t = time.time()
                if t - t0 >= 1.0:
                    self.det_fps = n / (t - t0)
                    n, t0 = 0, t
        finally:
            self.detect_done.set()

    def _update_tracks(self, frame, boxes):
        now = time.time()
        jobs = []
        with self.lock:
            used = set()
            for box, _conf in sorted(boxes, key=lambda b: -b[1]):
                best, best_iou = None, MATCH_IOU
                for tid, tr in self.tracks.items():
                    if tid in used or now - tr.last > DROP_AFTER:
                        continue
                    v = iou(box, tr.box)
                    if v > best_iou:
                        best, best_iou = tid, v
                if best is None:
                    best = self.next_id
                    self.next_id += 1
                    self.tracks[best] = Track(best, box, now)
                tr = self.tracks[best]
                used.add(best)
                tr.box = box
                tr.last = now
                w, h = box[2] - box[0], box[3] - box[1]
                if (tr.reads < MAX_READS and not tr.pending and now - tr.last_ocr >= OCR_GAP
                        and w >= MIN_PLATE_SIZE[0] and h >= MIN_PLATE_SIZE[1]):
                    jobs.append((best, box))
        for tid, box in jobs:
            plate_img, _ = crop(frame, box, pad=0.08)
            if plate_img.size == 0:
                continue
            q = sharpness(plate_img)
            if q < MIN_SHARP_LIVE:
                continue
            vehicle_img, _ = crop(frame, box, pad=2.5)
            try:
                self.ocr_q.put_nowait((tid, plate_img))
            except queue.Full:
                continue
            with self.lock:
                tr = self.tracks.get(tid)
                if tr is not None:
                    tr.pending = True
                    if q > tr.best_q:
                        tr.best_q = q
                        tr.plate_img = plate_img.copy()
                        tr.vehicle_img = vehicle_img.copy() if vehicle_img.size else None

    def _ocr_loop(self):
        while not self.stop_event.is_set():
            try:
                tid, img = self.ocr_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                cands = self.reader.read_candidates(img, max_variants=2)
            except Exception:
                cands = []
            now = time.time()
            with self.lock:
                tr = self.tracks.get(tid)
                if tr is not None:
                    tr.pending = False
                    tr.last_ocr = now
                    tr.reads += 1
                    if cands:
                        tr.add_call(cands)

    def snapshot(self):
        now = time.time()
        with self.lock:
            frame, fid = self.frame, self.frame_id
            snap = []
            for tr in self.tracks.values():
                if now - tr.last <= DROP_AFTER:
                    text, votes, conf = tr.best()
                    snap.append((tr.box, text, votes, conf))
            cap_fps, det_fps = self.cap_fps, self.det_fps
        return frame, fid, snap, cap_fps, det_fps

    def items(self):
        now = time.time()
        done = self.ended.is_set() and self.detect_done.is_set()
        out = []
        with self.lock:
            for tid, tr in list(self.tracks.items()):
                text, votes, conf = tr.best()
                visible = (now - tr.last <= DROP_AFTER) and not done
                if text and (votes >= CONFIRM_VOTES or (not visible and conf >= 0.9)):
                    kind, status = "ok", "Đã chốt"
                elif visible:
                    kind, status = "pending", "Đang xử lý"
                else:
                    kind, status = "fail", "Không đọc được"
                first = datetime.fromtimestamp(tr.first)
                last = datetime.fromtimestamp(tr.last)
                out.append({
                    "id": tid, "cls": "vehicle",
                    "plate": display_plate(text) if text else "",
                    "conf": float(conf), "status": status, "kind": kind,
                    "time": first.strftime("%H:%M:%S"), "ts": last.timestamp(),
                    "first": first.timestamp(), "votes": votes,
                    "ver": int(max(tr.best_q, 0) * 1000),
                })
        return merge_items(out)

    def rows(self):
        rows = []
        for it in sorted(self.items(), key=lambda i: i["id"]):
            if it["plate"]:
                rows.append([it["time"], it["plate"], f'{it["conf"]:.0%}', it["votes"]])
        return rows


def render(frame, snap, cap_fps, det_fps, canvas_w=1100, canvas_h=640, roi=None, hud=True):
    h, w = frame.shape[:2]
    k = min(canvas_w / w, canvas_h / h, 2.0)
    nw, nh = max(1, int(w * k)), max(1, int(h * k))
    ox, oy = (canvas_w - nw) // 2, (canvas_h - nh) // 2
    out = np.zeros((canvas_h, canvas_w, 3), np.uint8)
    interp = cv2.INTER_AREA if k < 1.0 else cv2.INTER_LINEAR
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=interp)
    if roi:
        rx0, ry0 = int(roi[0] * nw) + ox, int(roi[1] * nh) + oy
        rx1, ry1 = int(roi[2] * nw) + ox, int(roi[3] * nh) + oy
        cv2.rectangle(out, (rx0, ry0), (rx1, ry1), (255, 200, 0), 1)
    for (bx1, by1, bx2, by2), text, votes, _conf in snap:
        x1, y1 = int(bx1 * k) + ox, int(by1 * k) + oy
        x2, y2 = int(bx2 * k) + ox, int(by2 * k) + oy
        ok = votes >= CONFIRM_VOTES
        color = (0, 220, 80) if ok else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = display_plate(text) if text else "..."
        if text and not ok:
            label += " ?"
        cv2.putText(out, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if hud:
        text = f"Camera {cap_fps:.0f} fps | Nhan dien {det_fps:.1f} fps"
        cv2.putText(out, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out
