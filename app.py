import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import CAMERAS, VIDEOS_DIR
from core.pipeline import Pipeline
from core.source import FrameSource

st.set_page_config(page_title="Giám sát giao thông", page_icon="🚦", layout="wide")
st.title("🚦 HỆ THỐNG GIÁM SÁT GIAO THÔNG")
st.caption("YOLO26 + ByteTrack + EasyOCR • video hoặc camera giao thông")

VN_CLASS = {"car": "Ô tô", "motorcycle": "Xe máy", "bus": "Xe buýt", "truck": "Xe tải"}


@st.cache_resource(show_spinner="Đang tải model...")
def get_pipeline():
    return Pipeline()


for key, default in (("running", False), ("history", []), ("start_time", None)):
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- Khu vực chọn nguồn và nút điều khiển ----------
source_value = None
with st.container(border=True):
    mode = st.radio("Nguồn dữ liệu",
                    ["Video có sẵn", "Tải video lên", "Webcam", "Camera giao thông"],
                    horizontal=True)
    c_pick, c_start, c_stop = st.columns([5, 2, 1])
    with c_pick:
        if mode == "Video có sẵn":
            files = sorted(p.name for p in VIDEOS_DIR.glob("*.mp4"))
            if files:
                source_value = str(VIDEOS_DIR / st.selectbox("Chọn video", files))
            else:
                st.warning("Thư mục videos đang trống.")
        elif mode == "Tải video lên":
            up = st.file_uploader("Chọn video", type=["mp4", "avi", "mov", "mkv"])
            if up:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
                tmp.write(up.getbuffer())
                tmp.close()
                source_value = tmp.name
        elif mode == "Webcam":
            source_value = str(st.number_input("Số webcam", min_value=0, value=0, step=1))
        else:
            names = list(CAMERAS.keys())
            if names:
                pick = st.selectbox("Camera trong cameras.json", names + ["(nhập URL khác)"])
                source_value = pick if pick != "(nhập URL khác)" else st.text_input("URL camera")
            else:
                source_value = st.text_input("URL camera (rtsp://, http://, .m3u8)")
    start = c_start.button("▶ BẮT ĐẦU NHẬN DIỆN", type="primary")
    stop = c_stop.button("⏹ Dừng")

if stop:
    st.session_state.running = False
if start:
    if source_value:
        st.session_state.running = True
    else:
        st.error("Chưa chọn nguồn.")

pipe = get_pipeline()
if not pipe.plate_ready:
    st.warning("Chưa có model biển số (models/plate_vn.pt). Hệ thống đang chỉ phát hiện "
               "và đếm xe; thêm model biển số để nhận diện biển.")

# ---------- Bố cục: video bên trái, thống kê bên phải ----------
left, right = st.columns([3, 2])
with left:
    video_slot = st.empty()
with right:
    with st.container(border=True):
        st.subheader("THỐNG KÊ")
        s_total = st.empty()
        s_plate = st.empty()
        s_read = st.empty()
        s_fps = st.empty()

st.subheader("BIỂN SỐ PHÁT HIỆN")
table_slot = st.empty()
download_slot = st.empty()

st.subheader("BIỂU ĐỒ")
ch1, ch2 = st.columns(2)
ch3, ch4 = st.columns(2)
with ch1:
    st.markdown("**Số xe theo loại**")
    chart_class = st.empty()
with ch2:
    st.markdown("**Số xe tích lũy theo thời gian**")
    chart_time = st.empty()
with ch3:
    st.markdown("**Trạng thái nhận diện biển số**")
    chart_status = st.empty()
with ch4:
    st.markdown("**Phân bố độ tin cậy (biển đã đọc)**")
    chart_conf = st.empty()


def build_table():
    df = pipe.table()
    if df.empty:
        return df
    t0 = st.session_state.start_time or datetime.now()
    out = pd.DataFrame({
        "ID xe": df["ID xe"],
        "Thời gian": [(t0 + timedelta(seconds=float(s))).strftime("%H:%M:%S")
                      for s in df["Thấy lần đầu (s)"]],
        "Biển số": df["Biển số"],
        "Loại xe": df["Loại xe"].map(lambda c: VN_CLASS.get(c, c)),
        "Độ tin cậy": [f"{v:.0%}" if p else "" for v, p in zip(df["Độ tin cậy"], df["Biển số"])],
        "Trạng thái": df["Trạng thái"],
    })
    return out.sort_values("ID xe").reset_index(drop=True)


def refresh(fps=None, charts=True):
    s = pipe.summary()
    s_total.metric("🚗 Xe", s["total"])
    s_plate.metric("🔲 Biển số", s["with_plate"])
    s_read.metric("✓ Đã đọc", s["recognized"])
    if fps is not None:
        s_fps.metric("⚡ FPS", f"{fps:.1f}")

    table = build_table()
    if table.empty:
        table_slot.info("Chưa có xe nào được phát hiện.")
        return table
    table_slot.dataframe(table, hide_index=True)
    if not charts:
        return table

    chart_class.bar_chart(pd.Series({VN_CLASS.get(k, k): v for k, v in s["by_class"].items()},
                                    name="Số xe"))

    hist = st.session_state.history
    if len(hist) >= 2:
        chart_time.line_chart(pd.DataFrame(hist).set_index("Giây"))
    else:
        chart_time.caption("Chưa đủ dữ liệu theo thời gian.")

    status = table["Trạng thái"].str.replace(r"\s*\(.*\)", "", regex=True)
    chart_status.bar_chart(status.value_counts().rename("Số xe"))

    conf = pipe.table()
    conf = conf[conf["Biển số"] != ""]["Độ tin cậy"].astype(float)
    if len(conf):
        counts, edges = np.histogram(conf, bins=np.linspace(0, 1, 11))
        labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(len(counts))]
        chart_conf.bar_chart(pd.Series(counts, index=labels, name="Số biển"))
    else:
        chart_conf.caption("Chưa có biển nào được đọc.")
    return table


# ---------- Vòng xử lý ----------
if st.session_state.running and source_value:
    src = FrameSource(source_value)
    if not src.is_opened():
        st.error(f"Không mở được nguồn: {source_value}")
        st.session_state.running = False
    else:
        pipe.reset()
        st.session_state.history = []
        st.session_state.start_time = datetime.now()
        t_begin = last = time.time()
        n = 0
        while st.session_state.running:
            frame = src.read()
            if frame is None:
                break
            frame = pipe.process(frame)
            n += 1
            now = time.time()
            fps = 1 / max(now - last, 1e-6)
            last = now

            h, w = frame.shape[:2]
            if w > 900:
                frame = cv2.resize(frame, (900, int(h * 900 / w)))
            video_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

            if n % 10 == 0:
                s = pipe.summary()
                st.session_state.history.append({"Giây": round(now - t_begin, 1),
                                                 "Số xe": s["total"],
                                                 "Biển đã chốt": s["recognized"]})
            if n % 5 == 0:
                refresh(fps, charts=(n % 30 == 0))
        src.release()
        pipe.finish()
        st.session_state.running = False
        table = refresh()
        if not table.empty:
            download_slot.download_button(
                "Tải CSV", table.to_csv(index=False).encode("utf-8-sig"),
                "ketqua.csv", "text/csv")
        st.success("Đã xử lý xong.")
else:
    video_slot.info("Chọn nguồn ở phía trên rồi nhấn **BẮT ĐẦU NHẬN DIỆN**.")
    pipe.finish()
    table = refresh()
    if not table.empty:
        download_slot.download_button(
            "Tải CSV", table.to_csv(index=False).encode("utf-8-sig"),
            "ketqua.csv", "text/csv")