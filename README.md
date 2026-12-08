# AI - Nhận dạng biển số xe / giám sát giao thông

Hệ thống đọc biển số xe từ ảnh, video, webcam hoặc màn hình chiếu qua OBS: YOLO26 phát hiện xe, ByteTrack giữ ID từng xe, model YOLO riêng phát hiện biển số, OpenCV xử lý ảnh biển, RapidOCR đọc ký tự (EasyOCR dự phòng) và hàm chuẩn hóa dựng lại định dạng biển Việt Nam. Giao diện web bằng Streamlit.

## Quy trình 10 bước và file tương ứng

| Bước | Nội dung | File |
|---|---|---|
| 1 | Chuẩn bị dữ liệu (Roboflow, chia train / valid / test) | huan_luyen_bien_so.ipynb (Colab) |
| 2 | Huấn luyện YOLO26 phát hiện biển số, lưu best.pt | huan_luyen_bien_so.ipynb (Colab) |
| 3 | Đưa ảnh hoặc video vào hệ thống | core/source.py, chay.py, buoc_tung_buoc.py phat-hien |
| 4 | Phát hiện biển số bằng YOLO26 | core/plate.py, buoc_tung_buoc.py phat-hien |
| 5 | Theo dõi xe bằng ByteTrack | core/vehicle.py, chay.py video |
| 6 | Cắt và xử lý ảnh biển bằng OpenCV | core/ocr.py, buoc_tung_buoc.py xu-ly, demo |
| 7 | Nhận dạng ký tự bằng OCR | core/ocr.py, buoc_tung_buoc.py doc-chu |
| 8 | Hậu xử lý, chuẩn hóa, bỏ phiếu | core/utils.py, core/pipeline.py |
| 9 | Liên kết biển với ID xe và hiển thị | core/pipeline.py, core/live.py, app.py |
| 10 | Kiểm thử và đánh giá | danh_gia.py |

## Cấu trúc thư mục

```
BTL/
  app.py                giao diện web Streamlit
  chay.py               chạy hệ thống: anh | video | live
  buoc_tung_buoc.py     chạy riêng từng bước: phat-hien | xu-ly | doc-chu | demo
  danh_gia.py           đánh giá: nhan | so-sanh
  config.py             toàn bộ thiết lập
  cameras.json          danh sách camera
  requirements.txt
  core/
    source.py           mở nguồn video, giải mã, tự tạo bản nhẹ cho video 4K
    vehicle.py          phát hiện xe và ByteTrack
    plate.py            phát hiện biển số
    ocr.py              xử lý ảnh biển và đọc ký tự
    pipeline.py         ghép xe, biển, bỏ phiếu (ảnh và video đầy đủ)
    live.py             động cơ thời gian thực cho web, webcam, OBS
    utils.py            chuẩn hóa biển số
  models/plate_vn.pt    model biển số tự huấn luyện
  videos/               video đầu vào
  outputs/              kết quả
```

## Cài đặt

```
py -m pip install -r requirements.txt
```
Lần chạy đầu cần mạng để tải `yolo26n.pt` và model OCR. Nếu có cả `opencv-python` lẫn `opencv-python-headless` thì gỡ bản headless:
```
py -m pip uninstall opencv-python-headless -y
py -m pip install --force-reinstall opencv-python
```

## Cách chạy

Giao diện web:
```
py -m streamlit run app.py
```

Ảnh:
```
py chay.py anh "đường\dẫn\ảnh.jpg"
```
Kết quả: ảnh có khung ở `outputs/images`, bảng ở `outputs/ketqua_anh.csv`.

Thời gian thực (webcam, OBS, camera, video có sẵn):
```
py chay.py live --source 0
py chay.py live --source videos\video1.mp4
py chay.py live --source 1 --imgsz 1280 --roi 0,0.3,1,1
```
Bấm `q` hoặc `Esc` để thoát, `s` để chụp ảnh. Kết quả lưu ở `outputs/ketqua_webcam.csv`.

Video đầy đủ có ByteTrack theo xe:
```
py chay.py video --source videos\video1.mp4 --no-show
```

Từng bước riêng:
```
py buoc_tung_buoc.py phat-hien "ảnh.jpg"
py buoc_tung_buoc.py xu-ly
py buoc_tung_buoc.py doc-chu
py buoc_tung_buoc.py demo "ảnh.jpg"
```

Đánh giá: tạo `labels.csv` (cột `anh,bien_so`) rồi
```
py danh_gia.py nhan thư_mục_ảnh labels.csv
py danh_gia.py so-sanh
```

## Kết quả huấn luyện model biển số

- Dữ liệu: Roboflow, 3132 ảnh train, 1233 ảnh valid, 169 ảnh test, một lớp `plate`.
- Model: YOLO26n, ảnh 960 px, batch 8, dừng sớm ở epoch 91 (tốt nhất epoch 71).
- Trên tập valid: Precision 0.987, Recall 0.977, mAP50 0.994, mAP50-95 0.894.

## Định dạng biển

Hàm `normalize_vn_plate` dựng lại biển từ chuỗi ký tự thô, `display_plate` đặt dấu theo cấu trúc:
- Xe máy: `59-P2 891.19`, `66-L6 6789`.
- Ô tô: `30A-123.45`, `51F-1234`.
- Dấu `.` chỉ có khi phần số có 5 chữ số.

## Thiết lập chính trong config.py

| Tên | Ý nghĩa |
|---|---|
| PLATE_CONF | ngưỡng tin cậy khi phát hiện biển |
| PLATE_IMGSZ | cỡ ảnh khi dò biển trong ảnh |
| MIN_PLATE_SIZE | biển nhỏ hơn mức này bị bỏ qua |
| MIN_VOTES | số lần đọc giống nhau tối thiểu để chốt biển |
| LOST_AFTER_FRAMES | số khung hình không thấy xe thì coi là đã rời |
| OCR_ENGINE (biến môi trường) | `rapid` (mặc định) hoặc `easy` |

## Hạn chế

- Biển nhỏ và mờ dễ bị đọc nhầm các ký tự giống nhau như 7 và 1, 4 và L, N và B, M và A. Khung biển vẫn đúng, lỗi nằm ở bước đọc chữ.
- OCR không được huấn luyện riêng cho biển Việt Nam. Hướng cải thiện: huấn luyện thêm model đọc ký tự riêng, bổ sung khung hình từ video thực tế vào dữ liệu.
- Video 4K giải mã chậm nên lần đầu hệ thống tự tạo bản nhẹ trong `outputs/cache`.
