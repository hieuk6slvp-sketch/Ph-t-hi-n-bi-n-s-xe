import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from config import DEFAULT_SOURCE, OUTPUT_DIR, PLATE_MODEL

IMG_EXT = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".dib", ".webp", ".tif", ".tiff"}
WINDOW = "Nhan dien bien so"
CANVAS_W = 1100
CANVAS_H = 640


def collect_images(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        elif p.suffix.lower() in IMG_EXT:
            files.append(p)
    return files


def cmd_anh(args):
    import numpy as np
    import pandas as pd

    from core.pipeline import Pipeline

    files = collect_images(args.paths)
    if not files:
        sys.exit("Không tìm thấy ảnh nào.")
    pipe = Pipeline()
    if not pipe.plate_ready:
        sys.exit("Chưa có models/plate_vn.pt")

    out_dir = OUTPUT_DIR / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for f in files:
        img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print("Bỏ qua (không đọc được):", f)
            continue
        annotated, rows = pipe.process_image(img)
        cv2.imencode(".jpg", annotated)[1].tofile(str(out_dir / f"{f.stem}_ketqua.jpg"))
        for r in rows:
            all_rows.append({"Ảnh": f.name, **r})
        found = ", ".join(r["Biển số"] or "?" for r in rows) or "không thấy biển"
        print(f"{f.name}: {found}")

    if pipe.reader is not None and pipe.reader.error:
        print("Lỗi OCR:", pipe.reader.error)
    if all_rows:
        csv_path = OUTPUT_DIR / "ketqua_anh.csv"
        pd.DataFrame(all_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
        print("Đã lưu bảng:", csv_path)
    print("Ảnh có khung nằm trong:", out_dir)


def cmd_video(args):
    from core.pipeline import Pipeline
    from core.source import FrameSource

    src = FrameSource(args.source)
    if not src.is_opened():
        sys.exit(f"Không mở được nguồn: {args.source}")
    pipe = Pipeline(use_ocr=not args.no_ocr)
    if not pipe.plate_ready:
        print("Chưa có model biển số (models/plate_vn.pt): chỉ phát hiện và đếm xe.")

    writer = None
    if args.save_video:
        writer = cv2.VideoWriter(str(OUTPUT_DIR / "result.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), src.fps, src.size)
    last = time.time()
    while True:
        frame = src.read()
        if frame is None:
            break
        frame = pipe.process(frame)
        now = time.time()
        fps = 1 / max(now - last, 1e-6)
        last = now
        cv2.putText(frame, f"FPS {fps:.1f} | Xe: {len(pipe.records)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Giam sat giao thong", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    src.release()
    pipe.finish()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    df = pipe.table()
    if not df.empty:
        csv_path = OUTPUT_DIR / "ketqua.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"Đã lưu {len(df)} xe vào {csv_path}")
    print("Thống kê:", pipe.summary())


def save_live_csv(engine):
    rows = engine.rows()
    if not rows:
        return None
    path = OUTPUT_DIR / "ketqua_webcam.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Thoi gian", "Bien so", "Do tin cay", "So lan doc giong nhau"])
        w.writerows(rows)
    return path, rows


def cmd_live(args):
    from ultralytics import YOLO

    from core.live import LiveEngine, parse_roi, render
    from core.ocr import PlateReader
    from core.source import ensure_proxy, resolve_source

    if not Path(PLATE_MODEL).exists():
        sys.exit(f"Không thấy model: {PLATE_MODEL}")

    print("Đang nạp model biển số và OCR, lần đầu có thể mất vài phút...")
    model = YOLO(str(PLATE_MODEL))
    reader = PlateReader()
    if not reader._load():
        sys.exit(f"Không nạp được OCR: {reader.error}")

    roi = parse_roi(args.roi)
    play_src = args.source
    if not resolve_source(play_src)[1]:
        state = {"last": -1}

        def on_progress(done, total):
            pct = int(done * 100 / total) if total else 0
            if pct // 5 != state["last"]:
                state["last"] = pct // 5
                print(f"Video rất lớn, đang tối ưu lần đầu: {pct}%")

        play_src = ensure_proxy(play_src, on_progress)
    engine = LiveEngine(model, reader, play_src, imgsz=args.imgsz, roi=roi,
                        width=args.width, height=args.height)
    if not engine.start():
        sys.exit(engine.error)

    show = not args.no_show
    writer = None
    last_id = -1
    user_quit = False
    window_ready = False
    print("Đang chạy. Bấm q hoặc Esc trong cửa sổ để thoát, s để chụp ảnh.")
    try:
        while True:
            frame, fid, snap, cap_fps, det_fps = engine.snapshot()
            if frame is None or fid == last_id:
                if engine.ended.is_set():
                    break
                if show:
                    cv2.waitKey(5)
                else:
                    time.sleep(0.005)
                continue
            last_id = fid
            out = render(frame, snap, cap_fps, det_fps, CANVAS_W, CANVAS_H, roi)
            if args.save:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(str(OUTPUT_DIR / "webcam_ketqua.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
                writer.write(out)
            if show:
                try:
                    if not window_ready:
                        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(WINDOW, out.shape[1], out.shape[0])
                        window_ready = True
                    cv2.imshow(WINDOW, out)
                    key = cv2.waitKey(1) & 0xFF
                    closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                except cv2.error:
                    print("OpenCV không mở được cửa sổ. Chạy: py -m pip uninstall opencv-python-headless -y "
                          "rồi py -m pip install --force-reinstall opencv-python")
                    user_quit = True
                    break
                if key in (ord("q"), 27) or closed:
                    user_quit = True
                    break
                if key == ord("s"):
                    p = OUTPUT_DIR / f"webcam_{datetime.now():%H%M%S}.jpg"
                    cv2.imencode(".jpg", out)[1].tofile(str(p))
                    print("Đã lưu ảnh:", p)
    except KeyboardInterrupt:
        user_quit = True

    if not user_quit:
        for _ in range(300):
            if engine.finished:
                break
            time.sleep(0.1)
    engine.stop()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    saved = save_live_csv(engine)
    if saved:
        path, rows = saved
        print(f"Đã lưu {len(rows)} biển vào {path}")
        for r in rows:
            print(f"  {r[1]:<14} {r[2]:>5}  ({r[3]} lần đọc giống nhau)")
    else:
        print("Chưa đọc được biển số nào.")


def main():
    ap = argparse.ArgumentParser(description="Nhận diện biển số xe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("anh", help="nhận diện biển số trong ảnh hoặc thư mục ảnh")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_anh)

    p = sub.add_parser("video", help="xử lý video đầy đủ: phát hiện xe, ByteTrack, đọc biển")
    p.add_argument("--source", default=DEFAULT_SOURCE)
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--no-ocr", action="store_true")
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("live", help="thời gian thực: webcam, OBS, camera, video")
    p.add_argument("--source", default=DEFAULT_SOURCE, help="số webcam, file video hoặc URL camera")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--roi", default="", help="vùng nhận diện x0,y0,x1,y1 từ 0 đến 1")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save", action="store_true")
    p.set_defaults(func=cmd_live)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
