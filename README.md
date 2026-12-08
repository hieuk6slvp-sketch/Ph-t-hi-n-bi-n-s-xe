<div align="center">

# 🚗 Nhận dạng biển số xe & giám sát giao thông

**Phát hiện xe, theo dõi, đọc biển số Việt Nam từ ảnh, video, webcam và màn hình chiếu qua OBS**

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![RapidOCR](https://img.shields.io/badge/OCR-RapidOCR-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## ✨ Tính năng

- 🎯 **Phát hiện biển số** bằng model YOLO26n tự huấn luyện (mAP50 đạt 0.994 trên tập valid)
- 🚙 **Theo dõi xe** bằng ByteTrack, gắn mỗi biển với một xe
- 🔤 **Đọc ký tự** bằng RapidOCR (EasyOCR dự phòng), chuẩn hóa đúng định dạng biển Việt Nam
- ⚡ **Thời gian thực** cho webcam, OBS, camera giao thông và video có sẵn
- 🖥️ **Giao diện web** Streamlit: xem trực tiếp, bảng biển số, thống kê, tải CSV
- 🧠 **Tự tối ưu**: video 4K tự tạo bản nhẹ, biển trùng tự gộp, camera tự chọn chế độ nhanh nhất

## 🧭 Luồng xử lý

```mermaid
flowchart LR
    A[Ảnh / Video / Webcam / OBS] --> B[Phát hiện xe<br/>YOLO26 + ByteTrack]
    A --> C[Phát hiện biển số<br/>YOLO26n tự huấn luyện]
    C --> D[Cắt và xử lý ảnh<br/>OpenCV]
    D --> E[Đọc ký tự<br/>RapidOCR]
    E --> F[Chuẩn hóa và bỏ phiếu]
    B --> G[Liên kết biển với xe]
    F --> G
    G --> H[Hiển thị / CSV / Thống kê]
```

## 📋 Quy trình 10 bước

| Bước | Nội dung | File |
|:---:|---|---|
| 1 | Chuẩn bị dữ liệu (Roboflow, chia train / valid / test) | `huan_luyen_bien_so.ipynb` (Colab) |
| 2 | Huấn luyện YOLO26 phát hiện biển số, lưu `best.pt` | `huan_luyen_bien_so.ipynb` (Colab) |
| 3 | Đưa ảnh hoặc video vào hệ thống | `core/source.py`, `chay.py`, `buoc_tung_buoc.py phat-hien` |
| 4 | Phát hiện biển số bằng YOLO26 | `core/plate.py`, `buoc_tung_buoc.py phat-hien` |
| 5 | Theo dõi xe bằng ByteTrack | `core/vehicle.py`, `chay.py video` |
| 6 | Cắt và xử lý ảnh biển bằng OpenCV | `core/ocr.py`, `buoc_tung_buoc.py xu-ly`, `demo` |
| 7 | Nhận dạng ký tự bằng OCR | `core/ocr.py`, `buoc_tung_buoc.py doc-chu` |
| 8 | Hậu xử lý, chuẩn hóa, bỏ phiếu | `core/utils.py`, `core/pipeline.py`, `core/live.py` |
| 9 | Liên kết biển với xe và hiển thị | `core/pipeline.py`, `core/live.py`, `app.py` |
| 10 | Kiểm thử và đánh giá | `danh_gia.py` |

## 📁 Cấu trúc thư mục

```
BTL/
├── app.py                giao diện web Streamlit
├── chay.py               chạy hệ thống: anh | video | live
├── buoc_tung_buoc.py     chạy riêng từng bước: phat-hien | xu-ly | doc-chu | demo
├── danh_gia.py           đánh giá: nhan | so-sanh
├── config.py             thiết lập chung
├── cameras.json          danh sách camera
├── requirements.txt
├── core/
│   ├── source.py         mở nguồn video, giải mã, tạo bản nhẹ cho video 4K
│   ├── vehicle.py        phát hiện xe và ByteTrack
│   ├── plate.py          phát hiện biển số
│   ├── ocr.py            xử lý ảnh biển và đọc ký tự
│   ├── pipeline.py       ghép xe, biển, bỏ phiếu (ảnh và video đầy đủ)
│   ├── live.py           động cơ thời gian thực cho web, webcam, OBS
│   └── utils.py          chuẩn hóa biển số
├── models/plate_vn.pt    model biển số tự huấn luyện
├── videos/               video đầu vào (tự bỏ vào, không đưa lên git)
└── outputs/              kết quả (tự sinh, không đưa lên git)
```

## 🚀 Cài đặt

```bash
git clone https://github.com/hieuk6slvp-sketch/Ph-t-hi-n-bi-n-s-xe.git BTL
cd BTL
py -m pip install -r requirements.txt
```

> 📌 Thư mục `videos/` không có trong git, hãy tự tạo và bỏ video cần chạy vào.
> `yolo26n.pt` và model OCR tự tải ở lần chạy đầu nên cần có mạng.

<details>
<summary>🔧 Cửa sổ video không mở được?</summary>

Nếu máy có cả `opencv-python` lẫn `opencv-python-headless` thì gỡ bản headless:

```bash
py -m pip uninstall opencv-python-headless -y
py -m pip install --force-reinstall opencv-python
```

</details>

## ▶️ Cách chạy

### 🌐 Giao diện web

```bash
py -m streamlit run app.py
```

Ba trang: **Trang chủ** (video trực tiếp và kết quả), **Dữ liệu biển số** (bảng và tải CSV), **Thống kê**.
Nguồn dữ liệu gồm video có sẵn, tải video lên, ảnh, webcam và camera giao thông. Chọn nguồn, bấm **Bắt đầu** một lần rồi để yên.

### 🖼️ Ảnh

```bash
py chay.py anh "đường\dẫn\ảnh.jpg"
```

Kết quả: ảnh có khung ở `outputs/images`, bảng ở `outputs/ketqua_anh.csv`.

### ⚡ Thời gian thực (webcam, OBS, camera, video)

```bash
py chay.py live --source 0
py chay.py live --source videos\ten_video.mp4
py chay.py live --source 2 --imgsz 1280 --roi 0,0.3,1,1
```

Bấm `q` hoặc `Esc` để thoát, `s` để chụp ảnh. Kết quả lưu ở `outputs/ketqua_webcam.csv`.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--source` | số webcam, file video hoặc link camera |
| `--imgsz` | cỡ ảnh khi dò biển: 640 nhanh, 960 cân bằng, 1280 cho biển nhỏ hoặc xa |
| `--roi` | chỉ nhận diện trong vùng `x0,y0,x1,y1` từ 0 đến 1, ví dụ `0,0.3,1,1` |
| `--save` | lưu video kết quả |
| `--no-show` | không mở cửa sổ |

### 🎞️ Video đầy đủ có ByteTrack theo xe

```bash
py chay.py video --source videos\ten_video.mp4 --no-show
```

### 🪜 Từng bước riêng

```bash
py buoc_tung_buoc.py phat-hien "ảnh.jpg"
py buoc_tung_buoc.py xu-ly
py buoc_tung_buoc.py doc-chu
py buoc_tung_buoc.py demo "ảnh.jpg"
```

### 📊 Đánh giá

Tạo `labels.csv` (cột `anh,bien_so`) rồi chạy:

```bash
py danh_gia.py nhan thư_mục_ảnh labels.csv
py danh_gia.py so-sanh
```

## 🎥 Nhận diện qua OBS

1. OBS → Settings → Video: Base và Output Resolution **1280x720**, FPS **30**.
2. Thêm nguồn **Window Capture** chỉ của cửa sổ chứa xe và biển số.
3. Bấm **Start Virtual Camera**.
4. Chạy `py chay.py live --source 2`.

> ⚠️ Không thu chính cửa sổ chạy app, hình sẽ lặp lồng nhau.
> Nếu video trong Chrome ra hình đen: tắt tăng tốc phần cứng của Chrome, hoặc đổi Capture Method sang *Windows 10 (1903 and up)*.
> Nếu không có hình: thử `--source 1` hoặc `--source 3`, số của OBS Virtual Camera đổi theo số webcam đang cắm.

## 🏎️ Hiệu năng

Cửa sổ hiện `Camera X fps | Nhan dien Y fps`: **X** là tốc độ hình, **Y** là số lần dò biển mỗi giây.

| Cơ chế | Tác dụng |
|---|---|
| Dò biển tối đa 6 lần mỗi giây | chừa CPU cho OBS và luồng đọc camera |
| Giới hạn luồng của YOLO và OCR | không chiếm hết CPU, fps không tụt dần |
| Tự thử MJPG khi webcam dưới 25 fps | chỉ giữ khi nhanh hơn rõ rệt |
| Bản nhẹ 1280 px cho video 4K | tạo một lần trong `outputs/cache`, các lần sau dùng lại |
| Gộp biển trùng trong 12 giây | một xe chỉ ra một dòng |

> 💡 Giao diện web nặng hơn dòng lệnh vì phải mã hóa hình gửi sang trình duyệt. Khi demo với OBS nên dùng `chay.py live`.

## 📈 Kết quả huấn luyện model biển số

| Chỉ số | Giá trị |
|---|:---:|
| Dữ liệu | Roboflow: 3132 train, 1233 valid, 169 test, một lớp `plate` |
| Model | YOLO26n, ảnh 960 px, batch 8, dừng sớm ở epoch 91 (tốt nhất epoch 71) |
| Precision | **0.987** |
| Recall | **0.977** |
| mAP50 | **0.994** |
| mAP50-95 | **0.894** |

## 🔠 Định dạng biển

`normalize_vn_plate` dựng lại biển từ chuỗi ký tự thô, `display_plate` đặt dấu theo cấu trúc:

| Loại | Ví dụ |
|---|---|
| Xe máy | `59-P2 891.19`, `66-L6 6789` |
| Ô tô | `30A-123.45`, `51F-1234` |

Dấu `.` chỉ có khi phần số có 5 chữ số.

## ⚙️ Thiết lập chính

| Tên | File | Ý nghĩa |
|---|---|---|
| `PLATE_CONF` | `config.py` | ngưỡng tin cậy khi phát hiện biển |
| `PLATE_IMGSZ` | `config.py` | cỡ ảnh khi dò biển trong ảnh |
| `MIN_PLATE_SIZE` | `config.py` | biển nhỏ hơn mức này bị bỏ qua |
| `MIN_VOTES` | `config.py` | số lần đọc giống nhau để chốt biển (video đầy đủ) |
| `LOST_AFTER_FRAMES` | `config.py` | số khung hình không thấy xe thì coi là đã rời |
| `DETECT_MAX_FPS` | `core/live.py` | số lần dò biển tối đa mỗi giây ở chế độ thời gian thực |
| `CONFIRM_VOTES` | `core/live.py` | số lần đọc giống nhau để chốt biển ở chế độ thời gian thực |
| `MERGE_GAP` | `core/live.py` | số giây để gộp các biển trùng nhau |
| `OCR_ENGINE` | biến môi trường | `rapid` (mặc định) hoặc `easy` |

## ⚠️ Hạn chế

- Biển nhỏ và mờ dễ bị đọc nhầm các ký tự giống nhau như 7 và 1, 4 và L, N và B, M và A. Khung biển vẫn đúng, lỗi nằm ở bước đọc chữ.
- OCR không được huấn luyện riêng cho biển Việt Nam. Hướng cải thiện: huấn luyện thêm model đọc ký tự riêng, bổ sung khung hình từ video thực tế vào dữ liệu.
- Chế độ thời gian thực theo dõi theo khung biển, ByteTrack theo xe chỉ có ở `chay.py video` và ảnh.
- Video 4K giải mã chậm nên lần đầu phải chờ tạo bản nhẹ.
