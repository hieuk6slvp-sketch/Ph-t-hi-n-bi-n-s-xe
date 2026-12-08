import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from config import OUTPUT_DIR
from core.utils import crop, display_plate

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".jfif", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DETECT_DIR = OUTPUT_DIR / "phat_hien"
CROP_DIR = DETECT_DIR / "crops"
PROCESS_DIR = OUTPUT_DIR / "xu_ly"
STEPS_DIR = OUTPUT_DIR / "steps"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if ok:
        buf.tofile(str(path))
    return ok


def list_images(path):
    src = Path(path)
    if not src.exists():
        sys.exit(f"Không thấy: {src}")
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
        if not files:
            sys.exit("Thư mục không có ảnh")
        return files
    return [src]


def detect_sorted(detector, frame):
    found = detector.detect_all(frame)
    found.sort(key=lambda d: (d[0][1], d[0][0]))
    return found


def draw_boxes(frame, found):
    out = frame.copy()
    for k, ((x1, y1, x2, y2), conf) in enumerate(found, 1):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{k}: {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        top = max(0, y1 - th - 8)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + 8), (0, 255, 0), -1)
        cv2.putText(out, label, (x1 + 3, top + th + 2), FONT, 0.6, (0, 0, 0), 2)
    return out


def detect_image(detector, path):
    img = read_image(path)
    if img is None:
        print(f"{path.name}: không đọc được ảnh")
        return
    found = detect_sorted(detector, img)
    write_image(DETECT_DIR / f"{path.stem}_khung.png", draw_boxes(img, found))
    for k, (box, _) in enumerate(found, 1):
        plate, _ = crop(img, box, pad=0.08)
        if plate.size:
            write_image(CROP_DIR / f"{path.stem}_{k}.png", plate)
    info = ", ".join(f"{k}: {c:.2f} ({b[2] - b[0]}x{b[3] - b[1]}px)" for k, (b, c) in enumerate(found, 1))
    print(f"{path.name}: {len(found)} biển" + (f" -> {info}" if found else ""))


def detect_video(detector, path, every):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"{path.name}: không mở được video")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    DETECT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DETECT_DIR / f"{path.stem}_khung.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n_frame = n_det = n_with = 0
    found = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n_frame % every == 0:
            found = detector.detect_all(frame)
            n_det += len(found)
            n_with += 1 if found else 0
        writer.write(draw_boxes(frame, found))
        n_frame += 1
        if n_frame % 50 == 0:
            print(f"  đã xử lý {n_frame}/{total} khung hình")
    cap.release()
    writer.release()
    print(f"{path.name}: {n_frame} khung hình, {n_with} khung có biển, tổng {n_det} lượt phát hiện")
    print(f"Video kết quả: {out_path}")


def cmd_phat_hien(args):
    from core.plate import PlateDetector

    detector = PlateDetector()
    if not detector.available:
        sys.exit("Chưa có models/plate_vn.pt")
    src = Path(args.path)
    if not src.exists():
        sys.exit(f"Không thấy: {src}")
    if src.is_file() and src.suffix.lower() in VID_EXT:
        detect_video(detector, src, max(1, args.every))
    else:
        for p in list_images(src):
            detect_image(detector, p)
    print(f"Kết quả lưu ở: {DETECT_DIR}")


def enlarge(plate, target_h=160, lo=2.0, hi=6.0):
    h = max(plate.shape[0], 1)
    scale = min(hi, max(lo, target_h / h))
    return cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def make_variants(plate):
    if plate is None or plate.size == 0:
        return {}
    goc = enlarge(plate)
    xam = cv2.cvtColor(goc, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(xam)
    muot = cv2.GaussianBlur(clahe, (0, 0), 1.2)
    sac_net = cv2.addWeighted(clahe, 1.6, muot, -0.6, 0)
    _, otsu = cv2.threshold(sac_net, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    block = min(51, max(11, (min(sac_net.shape[:2]) // 2) * 2 + 1))
    thich_nghi = cv2.adaptiveThreshold(sac_net, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, block, 7)
    return {"goc": goc, "xam": xam, "clahe": clahe, "muot": muot,
            "sac_net": sac_net, "otsu": otsu, "thich_nghi": thich_nghi}


def tile_sheet(variants, height=140, per_row=4):
    tiles = []
    for name, img in variants.items():
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        w = max(1, int(img.shape[1] * height / max(img.shape[0], 1)))
        tile = cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA)
        tile = cv2.copyMakeBorder(tile, 26, 4, 4, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        cv2.putText(tile, name, (6, 18), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return None
    rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
    width = max(r.shape[1] for r in rows)
    padded = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
              if r.shape[1] < width else r for r in rows]
    return np.vstack(padded)


def cmd_xu_ly(args):
    files = list_images(args.path)
    for p in files:
        img = read_image(p)
        if img is None:
            print(f"{p.name}: không đọc được ảnh")
            continue
        variants = make_variants(img)
        folder = PROCESS_DIR / p.stem
        for k, (name, im) in enumerate(variants.items(), 1):
            write_image(folder / f"{k:02d}_{name}.png", im)
        sheet = tile_sheet(variants)
        if sheet is not None:
            write_image(folder / "tong_hop.png", sheet)
        print(f"{p.name}: đã lưu {len(variants)} bước xử lý vào {folder}")


def cmd_doc_chu(args):
    from core.ocr import PlateReader

    files = list_images(args.path)
    reader = PlateReader()
    if not reader._load():
        sys.exit(f"Không nạp được OCR: {reader.error}")
    print(f"OCR đang dùng: {reader.engine}")
    for p in files:
        img = read_image(p)
        if img is None:
            print(f"{p.name}: không đọc được ảnh")
            continue
        text, conf = reader.read(img)
        shown = display_plate(text) if text else "(không đọc được)"
        print(f"{p.name:<30} {shown:<16} {conf:.2f}")


def order_points(pts):
    pts = np.array(pts, dtype="float32").reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def align(img, quad):
    tl, tr, br, bl = order_points(quad)
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if w < 10 or h < 10:
        return None
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype="float32"), dst)
    return cv2.warpPerspective(img, m, (w, h))


def classical_steps(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(smooth, 30, 200)
    cnts, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    all_img = img.copy()
    cv2.drawContours(all_img, cnts, -1, (0, 255, 0), 1)
    top = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    top_img = img.copy()
    cv2.drawContours(top_img, top, -1, (0, 255, 0), 2)

    quad = None
    for c in top:
        approx = cv2.approxPolyDP(c, 0.018 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            if h > 0 and 1.0 <= w / h <= 6.0 and w * h >= 0.002 * img.shape[0] * img.shape[1]:
                quad = approx
                break

    found_img = img.copy()
    plate, aligned = None, None
    if quad is not None:
        cv2.drawContours(found_img, [quad], -1, (0, 255, 0), 3)
        x, y, w, h = cv2.boundingRect(quad)
        plate = img[y:y + h, x:x + w].copy()
        aligned = align(img, quad)

    steps = {"gray image": gray, "smoothened image": smooth, "edged image": edges,
             "contours": all_img, "top 5 contours": top_img, "plate found": found_img}
    return steps, plate, aligned


def yolo_plate(img, detector):
    found = detector.detect_all(img)
    if not found:
        return None, img.copy()
    box, _ = found[0]
    plate, _ = crop(img, box, pad=0.08)
    shown = img.copy()
    x1, y1, x2, y2 = box
    cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 3)
    return plate, shown


def fit_width(img, width=420):
    if img.shape[1] <= width:
        return img
    return cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))


def cmd_demo(args):
    from core.ocr import PlateReader
    from core.plate import PlateDetector

    path = Path(args.image)
    img = read_image(path)
    if img is None:
        sys.exit(f"Không đọc được ảnh: {path}")

    steps, plate_c, aligned = classical_steps(img)
    if plate_c is not None:
        steps["plate (cropped)"] = plate_c
    if aligned is not None:
        steps["plate (aligned)"] = aligned

    detector = PlateDetector()
    plate_y = None
    if detector.available:
        plate_y, shown = yolo_plate(img, detector)
        steps["YOLO plate detection"] = shown
        if plate_y is not None:
            steps["plate (YOLO crop)"] = plate_y

    out_dir = STEPS_DIR / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, im in steps.items():
        write_image(out_dir / (name.replace(" ", "_").replace("(", "").replace(")", "") + ".png"), im)
    print("Đã lưu các bước vào:", out_dir)

    source = plate_y if plate_y is not None else (aligned if aligned is not None else plate_c)
    if source is None:
        print("Không tìm được biển số ở cả hai cách.")
    else:
        reader = PlateReader()
        text, conf = reader.read(source)
        if text:
            print(f"Biển số đọc được: {display_plate(text)} (độ tin cậy {conf:.2f})")
        elif reader.error:
            print("Không nạp được OCR:", reader.error)
        else:
            print("Đã tìm thấy biển nhưng OCR không đọc được.")

    if args.no_show:
        return
    try:
        x, y, col = 10, 10, 0
        for name, im in steps.items():
            cv2.imshow(name, fit_width(im))
            cv2.moveWindow(name, x, y)
            x += 440
            col += 1
            if col == 3:
                x, y, col = 10, y + 330, 0
        print("Nhấn phím bất kỳ trên một cửa sổ ảnh để thoát.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error as exc:
        print("Không mở được cửa sổ ảnh:", exc)
        print("Ảnh từng bước vẫn được lưu trong:", out_dir)


def main():
    ap = argparse.ArgumentParser(description="Chạy riêng từng bước của hệ thống")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("phat-hien", help="bước 3-4: đưa ảnh/video vào, phát hiện và cắt biển")
    p.add_argument("path", help="ảnh, video hoặc thư mục ảnh")
    p.add_argument("--every", type=int, default=2, help="video: dò mỗi N khung hình")
    p.set_defaults(func=cmd_phat_hien)

    p = sub.add_parser("xu-ly", help="bước 6: xử lý ảnh biển (xám, CLAHE, sắc nét, nhị phân)")
    p.add_argument("path", nargs="?", default=str(CROP_DIR), help="ảnh biển đã cắt hoặc thư mục")
    p.set_defaults(func=cmd_xu_ly)

    p = sub.add_parser("doc-chu", help="bước 7: đọc ký tự trên ảnh biển đã cắt")
    p.add_argument("path", nargs="?", default=str(CROP_DIR), help="ảnh biển đã cắt hoặc thư mục")
    p.set_defaults(func=cmd_doc_chu)

    p = sub.add_parser("demo", help="minh họa toàn bộ các bước xử lý trên một ảnh")
    p.add_argument("image")
    p.add_argument("--no-show", action="store_true")
    p.set_defaults(func=cmd_demo)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
