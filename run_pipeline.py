import argparse
import time

import cv2

from config import DEFAULT_SOURCE, OUTPUT_DIR
from core.pipeline import Pipeline
from core.source import FrameSource


def main():
    ap = argparse.ArgumentParser(description="Chạy hệ thống bằng dòng lệnh")
    ap.add_argument("--source", default=DEFAULT_SOURCE,
                    help="file video, số webcam, URL camera, hoặc tên trong cameras.json")
    ap.add_argument("--save-video", action="store_true", help="lưu video kết quả")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ video")
    ap.add_argument("--no-ocr", action="store_true", help="chỉ phát hiện xe")
    args = ap.parse_args()

    src = FrameSource(args.source)
    if not src.is_opened():
        print(f"Không mở được nguồn: {args.source}")
        return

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


if __name__ == "__main__":
    main()