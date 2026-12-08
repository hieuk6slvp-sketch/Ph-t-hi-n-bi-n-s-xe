import argparse
import csv
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from config import OUTPUT_DIR
from core.utils import display_plate, within_one_edit

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".jfif", ".bmp"}
CROP_DIR = OUTPUT_DIR / "phat_hien" / "crops"


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def load_labels(path):
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    for row in rows[1:]:
        if len(row) >= 2 and row[0].strip() and norm(row[1]):
            labels.setdefault(row[0].strip(), []).append(norm(row[1]))
    return labels


def score_plate(truth, preds):
    preds = [p for p in preds if p]
    if not preds:
        return "khong_doc_duoc", ""
    if truth in preds:
        return "dung_hoan_toan", truth
    for p in preds:
        if within_one_edit(truth, p):
            return "sai_mot_ky_tu", p
    return "sai_nhieu", preds[0]


def cmd_nhan(args):
    import pandas as pd

    from core.pipeline import Pipeline

    folder = Path(args.folder)
    labels = load_labels(Path(args.labels))
    if not labels:
        sys.exit("Không đọc được nhãn nào từ labels.csv")
    pipe = Pipeline()
    if not pipe.plate_ready:
        sys.exit("Chưa có models/plate_vn.pt")

    results = []
    for name, truths in labels.items():
        img_path = folder / name
        img = imread(img_path) if img_path.exists() else None
        if img is None:
            print("Bỏ qua (không đọc được ảnh):", name)
            continue
        _, rows = pipe.process_image(img)
        remaining = [norm(r["Biển số"]) for r in rows]
        for truth in truths:
            group, best = score_plate(truth, remaining)
            if best in remaining:
                remaining.remove(best)
            results.append({"Ảnh": name, "Biển thật": truth, "Biển đọc": best, "Kết quả": group})
            print(f"{name}: thật={truth} đọc={best or '-'} -> {group}")

    df = pd.DataFrame(results)
    if df.empty:
        sys.exit("Không có kết quả nào.")
    out = OUTPUT_DIR / "danhgia_ocr.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    n = len(df)
    print(f"\n=== Tổng {n} biển ===")
    for key, label in [("dung_hoan_toan", "Đúng hoàn toàn"), ("sai_mot_ky_tu", "Sai một ký tự"),
                       ("sai_nhieu", "Sai nhiều ký tự"), ("khong_doc_duoc", "Không đọc được")]:
        c = int((df["Kết quả"] == key).sum())
        print(f"{label:18s}: {c:3d}  ({c / n:.1%})")
    print("Đã lưu:", out)


def cmd_so_sanh(args):
    from core.ocr import PlateReader

    src = Path(args.path)
    if src.is_dir():
        paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    elif src.is_file():
        paths = [src]
    else:
        paths = []
    if not paths:
        sys.exit(f"Không tìm thấy ảnh trong {src}\nCách dùng: py danh_gia.py so-sanh <thư_mục_hoặc_ảnh_biển_số>")

    easy = PlateReader("easy")
    rapid = PlateReader("rapid")
    rows = []
    print(f"{'ANH':34} {'EASYOCR':18} {'RAPIDOCR':18} {'conf_R':>6}")
    for p in paths:
        img = imread(p)
        if img is None:
            continue
        t0 = time.time()
        e_text, e_conf = easy.read(img)
        t1 = time.time()
        r_text, r_conf = rapid.read(img)
        t2 = time.time()
        e_show = display_plate(e_text) if e_text else ""
        r_show = display_plate(r_text) if r_text else ""
        print(f"{p.name[:34]:34} {e_show:18} {r_show:18} {r_conf:6.2f}")
        rows.append([p.name, e_show, round(e_conf, 3), round(t1 - t0, 2),
                     r_show, round(r_conf, 3), round(t2 - t1, 2)])
    out = OUTPUT_DIR / "so_sanh_ocr.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["anh", "easyocr", "easy_conf", "easy_giay", "rapidocr", "rapid_conf", "rapid_giay"])
        w.writerows(rows)
    if rows:
        print(f"\nTB thời gian: EasyOCR {np.mean([r[3] for r in rows]):.2f}s | "
              f"RapidOCR {np.mean([r[6] for r in rows]):.2f}s")
    print("Đã lưu", out)


def main():
    ap = argparse.ArgumentParser(description="Bước 10: kiểm thử và đánh giá")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("nhan", help="chấm tỉ lệ đọc đúng trên thư mục ảnh có nhãn")
    p.add_argument("folder", help="thư mục ảnh")
    p.add_argument("labels", help="file labels.csv (cột anh,bien_so)")
    p.set_defaults(func=cmd_nhan)

    p = sub.add_parser("so-sanh", help="so sánh EasyOCR và RapidOCR trên ảnh biển đã cắt")
    p.add_argument("path", nargs="?", default=str(CROP_DIR))
    p.set_defaults(func=cmd_so_sanh)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
