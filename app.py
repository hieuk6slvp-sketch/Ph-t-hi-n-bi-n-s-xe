import base64
import math
import tempfile
import time
from datetime import datetime
from html import escape
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import CAMERAS, OUTPUT_DIR, VIDEOS_DIR
from core.live import LiveEngine, parse_roi, render
from core.pipeline import Pipeline
from core.source import ensure_proxy, resolve_source
from core.utils import crop

st.set_page_config(page_title="AI - Nhận dạng biển số xe", page_icon="🚦",
                   layout="wide", initial_sidebar_state="expanded")

VN_CLASS = {"car": "Ô tô", "motorcycle": "Xe máy", "bus": "Xe buýt", "truck": "Xe tải", "vehicle": "Xe"}
FAILED = {"Không đọc được", "Biển quá nhỏ hoặc mờ", "Độ tin cậy thấp"}
SNAP_DIR = OUTPUT_DIR / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)
NAV = ["🏠  Trang chủ", "🗄  Dữ liệu biển số", "📊  Thống kê"]
RES = {"SD (640 px)": 640, "HD (960 px)": 960, "Full (1280 px)": 1280}
DETAIL = {"Nhanh (640)": 640, "Cân bằng (960)": 960, "Biển nhỏ/xa (1280)": 1280}

class WebPipeline(Pipeline):
    def _collect_crop(self, frame, v, st_):
        if not hasattr(st_, "wall_time"):
            st_.wall_time = datetime.now()
        super()._collect_crop(frame, v, st_)
        if st_.crops and st_.crops[0]["quality"] > getattr(st_, "best_q", -1.0):
            vehicle_img, _ = crop(frame, v["box"], pad=0.05)
            if vehicle_img.size:
                st_.best_q = st_.crops[0]["quality"]
                st_.plate_img = st_.crops[0]["img"].copy()
                st_.vehicle_img = vehicle_img.copy()

    def _decide(self, st_):
        super()._decide(st_)
        if st_.row["Trạng thái"] == "Đã chốt" and not hasattr(st_, "done_time"):
            st_.done_time = datetime.now()

    def _draw(self, frame, v, st_):
        x1, y1, x2, y2 = v["box"]
        done = st_.row["Trạng thái"] == "Đã chốt"
        color = (94, 197, 34) if done else (36, 165, 245)
        label = st_.row["Biển số"] or f'{v["class"]} #{v["id"]}'
        scale = max(0.55, frame.shape[1] / 1700)
        thick = max(2, round(frame.shape[1] / 640))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        top = max(0, y1 - th - base - 8)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 12, top + th + base + 8), color, -1)
        cv2.putText(frame, label, (x1 + 6, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 2, cv2.LINE_AA)
        if st_.plate_rel:
            px1, py1, px2, py2 = st_.plate_rel
            cv2.rectangle(frame, (x1 + px1, y1 + py1), (x1 + px2, y1 + py2),
                          color, max(1, thick - 1))


@st.cache_resource(show_spinner="Đang tải model...")
def get_pipeline():
    return WebPipeline()


def items_of(pipe):
    if isinstance(pipe, LiveEngine):
        return pipe.items()
    items = []
    for vid, s in list(pipe.state.items()):
        row = s.row
        status = row["Trạng thái"]
        if status == "Đã chốt":
            kind = "ok"
        elif status in FAILED:
            kind = "fail"
        elif getattr(s, "finalized", False):
            kind = "noplate"
        else:
            kind = "pending"
        first = getattr(s, "wall_time", None)
        t = getattr(s, "done_time", None) or first
        items.append({
            "id": vid, "cls": row["Loại xe"], "plate": row["Biển số"],
            "conf": float(row["Độ tin cậy"] or 0.0), "status": status, "kind": kind,
            "time": t.strftime("%H:%M:%S") if t else "",
            "ts": t.timestamp() if t else 0.0,
            "first": first.timestamp() if first else (t.timestamp() if t else 0.0),
            "ver": int(s.best_q * 1000) if hasattr(s, "plate_img") else None,
        })
    return items


def stats_of(items):
    ok = [i for i in items if i["kind"] == "ok"]
    unread = [i for i in items if i["kind"] == "fail"]
    noplate = [i for i in items if i["kind"] == "noplate"]
    pending = [i for i in items if i["kind"] == "pending"]
    by_class = {}
    for i in items:
        d = by_class.setdefault(i["cls"], {"ok": 0, "bad": 0, "pending": 0})
        d["ok" if i["kind"] == "ok" else "pending" if i["kind"] == "pending" else "bad"] += 1
    return {"total": len(items), "ok": len(ok),
            "unread": len(unread), "noplate": len(noplate),
            "fail": len(unread) + len(noplate),
            "pending": len(pending),
            "avg": sum(i["conf"] for i in ok) / len(ok) if ok else 0.0,
            "by_class": by_class}


def recent_ok(items, n=12):
    return sorted((i for i in items if i["kind"] == "ok"), key=lambda i: i["ts"], reverse=True)[:n]


def b64_of(img, quality=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def item_img(pipe, it, kind):
    s = pipe.state.get(it["id"])
    img = getattr(s, "plate_img" if kind == "plate" else "vehicle_img", None) if s else None
    if img is None or img.size == 0:
        return ""
    cache = pipe.__dict__.setdefault("_b64_cache", {})
    key = (it["id"], kind, it["ver"])
    if key not in cache:
        if kind == "plate" and img.shape[0] < 90:
            k = 90 / img.shape[0]
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        elif kind == "vehicle" and img.shape[1] > 360:
            k = 360 / img.shape[1]
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cache[key] = b64_of(img)
    return cache[key]


def pct(v):
    return f"{v * 100:.1f}%"


ICONS = {
    "car": '<path d="M5 17H3v-4l2-6h14l2 6v4h-2"/><path d="M3 13h18"/><circle cx="7.5" cy="17" r="1.6"/><circle cx="16.5" cy="17" r="1.6"/>',
    "camera": '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
    "monitor": '<rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "warn": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "trend": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "play": '<polygon points="6 3 20 12 6 21 6 3" fill="currentColor"/>',
    "pause": '<rect x="6" y="4" width="4" height="16" fill="currentColor"/><rect x="14" y="4" width="4" height="16" fill="currentColor"/>',
    "db": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "chart": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
}


def ico(name, size=20):
    return (f'<svg class="ico" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICONS[name]}</svg>')


class Raw(str):
    pass


def cell(v):
    return v if isinstance(v, Raw) else escape(str(v))


def table_html(headers, rows, empty="Chưa có dữ liệu", cls=""):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    if not rows:
        body = f'<tr><td colspan="{len(headers)}" class="empty">{escape(empty)}</td></tr>'
    else:
        body = "".join("<tr>" + "".join(f"<td>{cell(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="tbl {cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def img_tag(src):
    return f'<img src="{src}" alt="">'


def plate_chip(text):
    return Raw(f'<span class="plate">{escape(text)}</span>')


def flat(html):
    return "\n".join(l.strip() for l in html.splitlines() if l.strip())


def put(slot, html):
    slot.markdown(flat(html), unsafe_allow_html=True)
CSS = """
:root{--bg:#07142b;--bar:#081a3a;--card:#0e2247;--line:#1d3769;--text:#eaf0fd;--muted:#8fa5ca;
--blue:#2f6df6;--green:#22c55e;--amber:#f5a524;--red:#ef4444}
html,body,.stApp{background:var(--bg)!important;color:var(--text);color-scheme:dark}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stDecoration"],[data-testid="stToolbarActions"],[data-testid="stMainMenu"],[data-testid="stAppDeployButton"]{display:none!important}
[data-testid="stExpandSidebarButton"]{color:#dbe6fb!important;display:flex!important}
.block-container{padding:0 24px 32px!important;max-width:100%!important}
.stApp p,.stApp span,.stApp label,.stApp li,.stApp div{color:inherit}
h1,h2,h3,h4{color:var(--text)!important}
.ico{flex:none}

.topbar{display:flex;align-items:center;justify-content:space-between;height:68px;padding:0 24px;
margin:0 -24px 18px;background:var(--bar);border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:14px;color:#4f8bff}
.brand h1{font-size:20px;font-weight:700;margin:0;padding:0;color:var(--text)!important;line-height:1.2}
.brand p{font-size:12px;color:var(--muted);margin:0}


.chart-wrap{display:flex;align-items:center;gap:28px;flex-wrap:wrap;margin-top:10px}
.donut{width:170px;height:170px;flex:none}
.donut text{fill:var(--text);text-anchor:middle}
.legend{display:flex;flex-direction:column;gap:9px;font-size:13px;color:var(--text)}
.legend span{display:flex;align-items:center;gap:8px}
.legend i{width:11px;height:11px;border-radius:3px;display:inline-block}
.legend b{margin-left:auto;padding-left:16px}
.legend.row{flex-direction:row;gap:18px;flex-wrap:wrap;margin-top:8px}
.cols{display:flex;align-items:flex-end;justify-content:space-around;gap:14px;height:190px;margin-top:12px;
border-bottom:1px solid var(--line);padding:0 6px}
.col{flex:1;max-width:90px;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;gap:4px}
.col .stack{width:100%;display:flex;flex-direction:column-reverse;border-radius:6px 6px 0 0;overflow:hidden}
.col .stack i{display:block;width:100%}
.col em{font-style:normal;font-size:12px;font-weight:700}
.labels{display:flex;justify-content:space-around;gap:14px;font-size:12px;color:var(--muted);margin-top:6px}
.labels span{flex:1;max-width:90px;text-align:center}
.line svg{width:100%;height:auto;display:block;margin-top:8px}
.line text{fill:var(--muted);font-size:11px}
.sumrow{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:14px}
@media(max-width:900px){.sumrow{grid-template-columns:repeat(2,1fr)}}

[data-testid="stSidebar"]{background:#0a1a38!important;border-right:1px solid var(--line)}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{height:2rem}
[data-testid="stSidebar"] [role="radiogroup"]{gap:6px;flex-direction:column;align-items:stretch}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:12px 14px;border-radius:8px;width:100%;cursor:pointer}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.06)}
[data-testid="stSidebar"] [role="radiogroup"] label div:has(> div:empty){display:none}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-of-type:not(:has(p)){display:none}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:var(--blue)}
[data-testid="stSidebar"] [role="radiogroup"] label p{color:#dbe6fb!important;font-size:14px}

[data-testid="stVerticalBlockBorderWrapper"],[class*="st-key-card_"]{background:var(--card)!important;border:1px solid var(--line)!important;border-radius:12px!important;padding-bottom:18px!important}
.card-head{display:flex;align-items:center;gap:10px;margin-bottom:10px}
.card-head h3{font-size:15px;font-weight:600;margin:0;padding:0}
.card-head .right{margin-left:auto;font-size:12px;color:var(--muted)}
.page-title{display:flex;align-items:center;gap:14px;margin:4px 0 16px}
.page-title h2{font-size:22px;margin:0;padding:0}
.page-title p{color:var(--muted);font-size:13px;margin:2px 0 0}
.banner{margin-bottom:12px;padding:10px 14px;border-radius:8px;background:rgba(245,165,36,.15);border:1px solid rgba(245,165,36,.5);color:#ffd48a}

[data-testid="stImage"] img{width:100%!important;height:auto!important;border-radius:8px}
.feed-empty{aspect-ratio:16/9;display:flex;flex-direction:column;gap:10px;align-items:center;justify-content:center;
background:#050d1d;border-radius:8px;color:var(--muted);text-align:center;padding:16px}
.vbar{display:flex;align-items:center;gap:12px;margin-top:10px;font-size:12px;color:var(--text)}
.vbar .progress{flex:1;height:4px;border-radius:2px;background:rgba(255,255,255,.2);overflow:hidden}
.vbar .progress i{display:block;height:100%;background:var(--blue)}

.latest-img{height:120px;border-radius:8px;background:#08162f;border:1px solid var(--line);display:flex;align-items:center;justify-content:center;overflow:hidden;color:var(--muted);font-size:13px;margin:10px 0 12px}
.latest-img img{width:100%;height:100%;object-fit:contain}
.latest-plate{padding:12px;border-radius:8px;background:rgba(34,197,94,.12);border:1px solid rgba(34,197,94,.45);margin-bottom:12px}
.latest-plate strong{display:block;font-size:22px;letter-spacing:.5px;margin-bottom:8px}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:3px 10px;border-radius:6px;background:rgba(34,197,94,.25);color:#8cf0b3}
.badge .dot{background:var(--green)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:8px 12px;font-size:13px}
.kv span:nth-child(odd){color:var(--muted)}.kv span:nth-child(even){text-align:right}

.strip{display:flex;gap:12px;overflow-x:auto;padding-bottom:4px}
.shot{flex:0 0 168px;border-radius:8px;background:#0a1a38;border:1px solid var(--line);overflow:hidden}
.shot img{width:100%;height:100px;object-fit:cover;display:block}
.shot .meta{padding:8px 10px;font-size:12px;color:var(--muted)}
.shot .meta b{display:flex;align-items:center;gap:6px;font-size:13px;color:var(--text);margin-bottom:2px}
.shot .meta .dot{background:var(--green)}
.placeholder{color:var(--muted);font-size:13px;padding:10px 2px}

.tiles{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}
.tile{display:flex;align-items:center;gap:10px;padding:12px 10px;border-radius:10px;border:1px solid rgba(255,255,255,.08);color:#fff;min-width:0}
.tile small{display:block;font-size:11px;color:#cdd9f2;margin-bottom:2px;line-height:1.25}
.tile b{font-size:24px;color:#fff;line-height:1.1}
.tile-ico{width:38px;height:38px;border-radius:50%;display:flex;align-items:center;justify-content:center;flex:none}
.tile.blue{background:#123a86}.tile.blue .tile-ico{background:#2f6df6}
.tile.green{background:#0f4f38}.tile.green .tile-ico{background:#1fa95a}
.tile.amber{background:#553c10}.tile.amber .tile-ico{background:#e59a12}
.tile.purple{background:#2a286a}.tile.purple .tile-ico{background:#6d5ae6}
.hint{margin:10px 0 0;font-size:12px;color:var(--muted);min-height:16px}

.tbl{width:100%;border-collapse:collapse;font-size:13px}
.tbl th{text-align:left;font-weight:500;color:var(--muted);padding:8px 6px;border-bottom:1px solid var(--line);font-size:12px}
.tbl td{padding:9px 6px;border-bottom:1px solid rgba(29,55,105,.6);vertical-align:middle;color:var(--text);white-space:nowrap}
.tbl th{white-space:nowrap}
.tbl tr:last-child td{border-bottom:0}
.tbl .empty{text-align:center;color:var(--muted);padding:18px}
.plate{display:inline-block;padding:2px 8px;border-radius:5px;background:#dfe6f1;color:#0b1a33!important;border:2px solid #7d8aa3;font:700 12.5px Consolas,"Courier New",monospace;letter-spacing:.4px;white-space:nowrap}
.ok-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--green);margin-right:8px}
.conf{color:#7be39f!important}
.mini{height:30px;border-radius:4px;display:block}
.tag{padding:2px 8px;border-radius:10px;font-size:12px;white-space:nowrap}
.tag.ok{background:rgba(34,197,94,.2);color:#8cf0b3}.tag.fail{background:rgba(245,165,36,.2);color:#ffd48a}
.tag.pending{background:rgba(143,165,202,.2);color:var(--muted)}

.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:6px}
.thumbs figure{margin:0;position:relative;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:#0a1a38}
.thumbs img{width:100%;aspect-ratio:4/3;object-fit:cover;display:block}
.thumbs figcaption{position:absolute;left:0;right:0;bottom:0;padding:2px 4px;font-size:10px;color:#fff;background:rgba(0,0,0,.6);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

.bars{display:flex;flex-direction:column;gap:12px;margin-top:12px}
.bar-row{display:grid;grid-template-columns:130px 1fr 40px;align-items:center;gap:10px;font-size:13px}
.bar-row .track{height:12px;border-radius:6px;background:#0a1a38;overflow:hidden}
.bar-row .track i{display:block;height:100%;background:var(--blue);border-radius:6px}
.bar-row b{text-align:right}

.stButton>button,.stDownloadButton>button{width:100%;height:40px;border-radius:8px;border:1px solid var(--line);background:#16305f;color:var(--text)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#5b9bff;color:#fff}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:var(--blue);border-color:var(--blue);color:#fff}
.stButton>button p,.stDownloadButton>button p{color:inherit!important}
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label p{color:var(--muted)!important;font-size:12px}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],.stTextInput input,.stNumberInput input{background:#0a1a38!important;border-color:var(--line)!important;color:var(--text)!important}
[data-baseweb="select"] *{color:var(--text)!important}
[data-baseweb="popover"] ul,[data-baseweb="menu"]{background:#0e2247!important}
[data-baseweb="popover"] li{color:var(--text)!important}
[data-testid="stFileUploaderDropzone"]{background:#0a1a38!important;border:1px dashed var(--line)!important}
[data-testid="stFileUploaderDropzone"] *{color:var(--muted)!important}
[data-testid="stFileUploaderDropzone"] button{background:#16305f!important;color:var(--text)!important;border-color:var(--line)!important}
[data-testid="stFileUploaderDropzone"] button *{color:var(--text)!important}
.stTabs [data-baseweb="tab-list"]{gap:20px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"] p{color:var(--muted)}
.stTabs [aria-selected="true"] p{color:#5b9bff!important}
.stTabs [data-baseweb="tab-highlight"]{background:#5b9bff!important}
[data-testid="stRadio"] [role="radiogroup"] p{color:var(--text)}
[data-testid="stMain"] [data-testid="stRadio"] label p{font-size:13px}
div[data-testid="stAlert"]{background:rgba(143,165,202,.15)!important}
div[data-testid="stAlert"] *{color:var(--text)!important}
.stButton>button{white-space:nowrap}
[data-testid="stToast"]{background:#16305f!important}
[data-testid="stToast"] *{color:var(--text)!important}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


_card_n = 0


def card():
    global _card_n
    _card_n += 1
    try:
        return st.container(border=True, key=f"card_{_card_n}")
    except TypeError:
        return st.container(border=True)


def top_html():
    return f"""
    <div class="topbar">
      <div class="brand">{ico("car", 40)}<div><h1>AI - Nhận dạng biển số xe</h1><p>Traffic Intelligence</p></div></div>
    </div>"""


def title_html(icon, title, sub):
    return (f'<div class="page-title">{ico(icon, 30)}<div><h2>{escape(title)}</h2>'
            f'<p>{escape(sub)}</p></div></div>')


def head_html(icon, title, right=""):
    return (f'<div class="card-head">{ico(icon)}<h3>{escape(title)}</h3>'
            f'<span class="right">{escape(right)}</span></div>')


def empty_feed_html(msg):
    return f'<div class="feed-empty">{ico("monitor", 30)}<span>{escape(msg)}</span></div>'


def bar_html(playing, pos, total, fps_src, live, res_label):
    if live:
        time_text, width = f"TRỰC TIẾP · {pos} khung", 100
    else:
        mm = lambda s: f"{int(s) // 60:02d}:{int(s) % 60:02d}"
        time_text = f"{mm(pos / fps_src)} / {mm(total / fps_src)}"
        width = min(100, pos / total * 100) if total else 0
    return (f'<div class="vbar">{ico("pause" if playing else "play", 18)}<span>{time_text}</span>'
            f'<div class="progress"><i style="width:{width:.1f}%"></i></div>'
            f'<b>{escape(res_label.split()[0])}</b></div>')


def tiles_html(k):
    pend = f'{k["pending"]} phương tiện đang chờ xử lý' if k["pending"] else ""
    return f"""
    <div class="card-head"><h3>Thống kê nhanh</h3></div>
    <div class="tiles">
      <div class="tile blue"><span class="tile-ico">{ico("car")}</span><div><small>Tổng phương tiện</small><b>{k["total"]}</b></div></div>
      <div class="tile green"><span class="tile-ico">{ico("check")}</span><div><small>Nhận dạng thành công</small><b>{k["ok"]}</b></div></div>
      <div class="tile amber"><span class="tile-ico">{ico("warn")}</span><div><small>Không nhận dạng</small><b>{k["fail"]}</b></div></div>
      <div class="tile purple"><span class="tile-ico">{ico("trend")}</span><div><small>Độ tin cậy TB</small><b>{pct(k["avg"]) if k["ok"] else "—"}</b></div></div>
    </div>
    <p class="hint">{pend}</p>"""


def latest_html(pipe, it):
    if it is None:
        body = '<div class="latest-img"><span>Chưa có kết quả</span></div>'
        plate, badge, cls, tm, conf = "—", "", "—", "—", "—"
    else:
        src = item_img(pipe, it, "plate")
        inner = img_tag(src) if src else "<span>Không có ảnh</span>"
        body = f'<div class="latest-img">{inner}</div>'
        plate = escape(it["plate"])
        badge = '<span class="badge"><i class="dot"></i>Đã nhận dạng</span>'
        cls, tm, conf = escape(VN_CLASS.get(it["cls"], it["cls"])), it["time"], pct(it["conf"])
    return f"""
    <div class="card-head"><h3>Kết quả nhận dạng gần nhất</h3></div>
    {body}
    <div class="latest-plate"><strong>{plate}</strong>{badge}</div>
    <div class="kv"><span>Loại xe</span><span>{cls}</span><span>Thời gian</span><span>{tm}</span>
    <span>Độ tin cậy</span><span>{conf}</span></div>"""


def recent_html(recent):
    rows = [[Raw(f'<span class="ok-dot"></span>{plate_chip(i["plate"])}'),
             VN_CLASS.get(i["cls"], i["cls"]), i["time"], Raw(f'<span class="conf">{pct(i["conf"])}</span>')]
            for i in recent[:6]]
    return ('<div class="card-head"><h3>Danh sách biển số gần đây</h3></div>'
            + table_html(["Biển số", "Loại xe", "Thời gian", "Độ tin cậy"], rows, "Chưa có biển số nào"))


def strip_html(pipe, recent):
    shots = ""
    for i in recent[:5]:
        src = item_img(pipe, i, "vehicle")
        shots += (f'<div class="shot">{img_tag(src) if src else ""}<div class="meta">'
                  f'<b><i class="dot"></i>{escape(i["plate"])}</b>'
                  f'{escape(VN_CLASS.get(i["cls"], i["cls"]))} · {i["time"]}</div></div>')
    return ('<div class="card-head"><h3>Hình ảnh đã nhận dạng</h3></div>'
            + (f'<div class="strip">{shots}</div>' if shots
               else '<p class="placeholder">Các xe đã nhận dạng sẽ xuất hiện ở đây.</p>'))


def bars_html(entries):
    mx = max([v for _, v in entries] + [0])
    rows = "".join(
        f'<div class="bar-row"><span>{escape(l)}</span><div class="track"><i style="width:{(v / mx * 100) if mx else 0:.0f}%"></i></div><b>{v}</b></div>'
        for l, v in entries)
    return f'<div class="bars">{rows}</div>' if entries else '<p class="placeholder">Chưa có dữ liệu</p>'


def thumbs_html(entries, empty):
    if not entries:
        return f'<p class="placeholder">{escape(empty)}</p>'
    figs = "".join(f'<figure><img src="{src}"><figcaption>{escape(cap)}</figcaption></figure>'
                   for src, cap in entries)
    return f'<div class="thumbs">{figs}</div>'


def snapshot_entries():
    out = []
    for p in sorted(SNAP_DIR.glob("snap_*.jpg"), reverse=True)[:6]:
        img = cv2.imread(str(p))
        if img is not None:
            out.append((b64_of(cv2.resize(img, (240, int(img.shape[0] * 240 / img.shape[1]))), 80), p.stem[5:]))
    return out


COL_OK, COL_BAD, COL_NO, COL_PEND = "#22c55e", "#f08a24", "#8b9bc4", "#3987e5"


def nice_step(mx, n=4):
    raw = max(mx, 1) / n
    p = 10 ** int(math.floor(math.log10(raw)))
    for m in (1, 2, 5, 10):
        if raw <= m * p:
            return max(1, int(m * p))
    return max(1, int(10 * p))


def fmt_t(t):
    t = int(round(t))
    return f"{t}s" if t < 60 else f"{t // 60}:{t % 60:02d}"


def donut_html(parts):
    total = sum(v for _, v, _ in parts)
    if not total:
        return '<p class="placeholder">Chưa có dữ liệu</p>'
    circles, off = "", 25.0
    for _, v, col in parts:
        if v:
            L = v / total * 100
            circles += (f'<circle cx="21" cy="21" r="15.9155" fill="none" stroke="{col}" stroke-width="5.5" '
                        f'stroke-dasharray="{L:.2f} {100 - L:.2f}" stroke-dashoffset="{off:.2f}"/>')
            off -= L
    legend = "".join(f'<span><i style="background:{c}"></i>{escape(l)}<b>{v}</b></span>' for l, v, c in parts)
    return (f'<div class="chart-wrap"><svg class="donut" viewBox="0 0 42 42">'
            f'<circle cx="21" cy="21" r="15.9155" fill="none" stroke="#0a1a38" stroke-width="5.5"/>{circles}'
            f'<text x="21" y="21.6" font-size="7" font-weight="700">{total}</text>'
            f'<text x="21" y="27" font-size="2.8" style="fill:var(--muted)">phương tiện</text></svg>'
            f'<div class="legend">{legend}</div></div>')


def stacked_html(by_class):
    if not by_class:
        return '<p class="placeholder">Chưa có dữ liệu</p>'
    mx = max(sum(d.values()) for d in by_class.values()) or 1
    cols, labels = "", ""
    for c, d in by_class.items():
        tot = sum(d.values())
        h = tot / mx * 82
        names = {"ok": "Đã nhận dạng", "bad": "Không nhận dạng", "pending": "Đang xử lý"}
        seg = "".join(f'<i title="{names[k]}: {d[k]}" style="height:{(d[k] / tot * 100) if tot else 0:.1f}%;'
                      f'background:{col};border-bottom:2px solid #0a1a38"></i>'
                      for k, col in (("ok", COL_OK), ("bad", COL_BAD), ("pending", COL_PEND)) if d[k])
        cols += (f'<div class="col" title="{escape(VN_CLASS.get(c, c))}: {tot} xe"><em>{tot}</em>'
                 f'<div class="stack" style="height:{h:.1f}%">{seg}</div></div>')
        labels += f'<span>{escape(VN_CLASS.get(c, c))}</span>'
    legend = ('<div class="legend row"><span><i style="background:%s"></i>Đã nhận dạng</span>'
              '<span><i style="background:%s"></i>Không nhận dạng</span>'
              '<span><i style="background:%s"></i>Đang xử lý</span></div>') % (COL_OK, COL_BAD, COL_PEND)
    return f'<div class="cols">{cols}</div><div class="labels">{labels}</div>{legend}'


def hist_html(items):
    confs = [i["conf"] for i in items if i["kind"] == "ok"]
    if not confs:
        return '<p class="placeholder">Chưa có biển nào được nhận dạng</p>'
    lo = min(int(min(confs) * 10), 7)
    nb = 10 - lo
    bins = [0] * nb
    for c in confs:
        bins[min(int(c * 10), 9) - lo if int(c * 10) >= lo else 0] += 1
    mx = max(bins) or 1
    cols = "".join(
        f'<div class="col" title="{(lo + b) * 10}-{(lo + b) * 10 + 10}%: {n} biển"><em>{n if n else ""}</em>'
        f'<div class="stack" style="height:{n / mx * 82:.1f}%">'
        f'<i style="height:100%;background:{COL_PEND}"></i></div></div>' for b, n in enumerate(bins))
    labels = "".join(f'<span>{(lo + b) * 10}-{(lo + b) * 10 + 10}%</span>' for b in range(nb))
    return (f'<div class="cols" style="gap:6px">{cols}</div>'
            f'<div class="labels" style="gap:6px;font-size:10px">{labels}</div>')


def csv_of(items):
    df = pd.DataFrame([{
        "ID xe": i["id"], "Loại xe": VN_CLASS.get(i["cls"], i["cls"]), "Biển số": i["plate"],
        "Độ tin cậy": f'{i["conf"]:.2f}' if i["plate"] else "", "Trạng thái": i["status"],
        "Thời gian": i["time"]} for i in sorted(items, key=lambda i: i["id"])])
    return df.to_csv(index=False).encode("utf-8-sig")


for key, default in (("running", False), ("last_frame", None)):
    if key not in st.session_state:
        st.session_state[key] = default

page = st.sidebar.radio("Điều hướng", NAV, label_visibility="collapsed", key="nav")
put(st.empty(), top_html())

try:
    pipe = get_pipeline()
except Exception as exc:
    st.error(f"Không khởi tạo được hệ thống: {exc}")
    st.stop()


def current_src():
    eng_ = st.session_state.get("engine")
    return eng_ if eng_ is not None else pipe


if page != NAV[0]:
    st.session_state.running = False
    _eng = st.session_state.get("engine")
    if _eng is not None and not _eng.stop_event.is_set():
        _eng.stop()

if page == NAV[1]:
    src_ = current_src()
    if src_ is pipe:
        pipe.finish()
    items = items_of(src_)
    put(st.empty(), title_html("db", "Dữ liệu biển số", "Toàn bộ phương tiện đã phát hiện trong phiên làm việc hiện tại"))
    with card():
        c1, c2, c3 = st.columns([2, 1.4, 1])
        q = c1.text_input("Tìm theo biển số", placeholder="Ví dụ: 59-P2").strip().upper()
        f = c2.selectbox("Trạng thái", ["Tất cả", "Đã nhận dạng", "Không nhận dạng", "Đang xử lý"])
        c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        c3.download_button("⬇ Tải CSV", csv_of(items), "ketqua.csv", "text/csv")
        want = {"Tất cả": None, "Đã nhận dạng": ("ok",), "Không nhận dạng": ("fail", "noplate"), "Đang xử lý": ("pending",)}[f]
        shown = [i for i in sorted(items, key=lambda i: -i["id"])
                 if (want is None or i["kind"] in want) and (not q or q in i["plate"].upper())]
        tags = {"ok": ("ok", "Đã nhận dạng"), "fail": ("fail", "Không đọc được"), "noplate": ("fail", "Không thấy biển"), "pending": ("pending", "Đang xử lý")}
        rows = []
        for i in shown[:300]:
            src = item_img(src_, i, "plate")
            c, label = tags[i["kind"]]
            rows.append([f'#{i["id"]}', Raw(f'<img class="mini" src="{src}">' if src else ""),
                         plate_chip(i["plate"]) if i["plate"] else "—",
                         VN_CLASS.get(i["cls"], i["cls"]), i["time"],
                         pct(i["conf"]) if i["plate"] else "—",
                         Raw(f'<span class="tag {c}" title="{escape(i["status"])}">{label}</span>')])
        put(st.empty(), table_html(["ID xe", "Ảnh biển", "Biển số", "Loại xe", "Thời gian", "Độ tin cậy", "Trạng thái"],
                                   rows, "Không có dữ liệu"))
    st.stop()

if page == NAV[2]:
    src_ = current_src()
    if src_ is pipe:
        pipe.finish()
    items = items_of(src_)
    k = stats_of(items)
    put(st.empty(), title_html("chart", "Thống kê", "Số liệu của phiên làm việc hiện tại"))
    rate = k["ok"] / k["total"] * 100 if k["total"] else 0
    put(st.empty(), f'''<div class="sumrow">
      <div class="tile blue"><span class="tile-ico">{ico("car")}</span><div><small>Tổng phương tiện</small><b>{k["total"]}</b></div></div>
      <div class="tile green"><span class="tile-ico">{ico("check")}</span><div><small>Tỉ lệ nhận dạng</small><b>{rate:.0f}%</b></div></div>
      <div class="tile amber"><span class="tile-ico">{ico("warn")}</span><div><small>Không nhận dạng</small><b>{k["fail"]}</b></div></div>
      <div class="tile purple"><span class="tile-ico">{ico("trend")}</span><div><small>Độ tin cậy TB</small><b>{pct(k["avg"]) if k["ok"] else "—"}</b></div></div>
    </div>''')
    c1, c2 = st.columns(2)
    with c1, card():
        put(st.empty(), '<div class="card-head"><h3>Tỉ lệ nhận dạng</h3></div>' + donut_html([
            ("Đã nhận dạng", k["ok"], COL_OK), ("Không đọc được biển", k["unread"], COL_BAD),
            ("Không thấy biển", k["noplate"], COL_NO), ("Đang xử lý", k["pending"], COL_PEND)]))
    with c2, card():
        put(st.empty(), '<div class="card-head"><h3>Phân bố độ tin cậy OCR</h3></div>' + hist_html(items))
    st.stop()

put(st.empty(), title_html("monitor", "Phát hiện biển số xe",
                           "Xem trực tiếp video và nhận dạng biển số bằng AI (YOLO26 + OCR)"))
if not pipe.plate_ready:
    put(st.empty(), '<div class="banner">Chưa có model biển số (models/plate_vn.pt): hệ thống chỉ '
                    'phát hiện và đếm xe. Thêm model để nhận dạng biển.</div>')

left, right = st.columns([2.65, 1.35], gap="medium")

with left:
    with card():
        put(st.empty(), head_html("camera", "Video trực tiếp"))
        video_slot = st.empty()
        bar_slot = st.empty()

    with card():
        mode = st.radio("Nguồn dữ liệu",
                        ["Video có sẵn", "Tải video lên", "Ảnh", "Webcam", "Camera giao thông"],
                        horizontal=True)
        b1, b2, b3, b4, b5 = st.columns([1.15, 1, 1.35, 2.3, 1.5], gap="small")
        start = b1.button("▶ Bắt đầu", type="primary")
        stop = b2.button("⏹ Dừng")
        snap = b3.button("📷 Chụp ảnh")
        source_value, image_files = None, []
        with b4:
            if mode == "Video có sẵn":
                files = sorted(p.name for p in VIDEOS_DIR.glob("*.mp4"))
                if files:
                    source_value = str(VIDEOS_DIR / st.selectbox("Chọn nguồn video", files))
                else:
                    st.warning("Thư mục videos đang trống.")
            elif mode == "Tải video lên":
                up = st.file_uploader("Chọn video", type=["mp4", "avi", "mov", "mkv"])
                if up:
                    up_key = (up.name, up.size)
                    if st.session_state.get("up_key") != up_key:
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
                        tmp.write(up.getbuffer())
                        tmp.close()
                        st.session_state.up_key = up_key
                        st.session_state.up_path = tmp.name
                    source_value = st.session_state.up_path
            elif mode == "Ảnh":
                image_files = st.file_uploader(
                    "Chọn một hoặc nhiều ảnh", accept_multiple_files=True,
                    type=["jpg", "jpeg", "jpe", "jfif", "png", "bmp", "dib", "webp", "tif", "tiff"])
            elif mode == "Webcam":
                source_value = str(st.number_input("Số webcam", min_value=0, value=0, step=1))
                st.caption("Webcam máy thường là 0. OBS Virtual Camera thường là 1 hoặc 2.")
            else:
                names = list(CAMERAS.keys())
                if names:
                    pick = st.selectbox("Camera trong cameras.json", names + ["(nhập URL khác)"])
                    source_value = pick if pick != "(nhập URL khác)" else st.text_input("URL camera")
                else:
                    source_value = st.text_input("URL camera (rtsp://, http://, .m3u8)")
        res_label = b5.selectbox("Độ phân giải hiển thị", list(RES), index=1)
        with st.expander("Tùy chọn nâng cao: video xa, biển nhỏ, webcam hoặc OBS"):
            a1, a2, a3 = st.columns([1.2, 1.4, 1.4], gap="small")
            imgsz = DETAIL[a1.selectbox("Độ chi tiết nhận diện", list(DETAIL), index=1)]
            xr = a2.slider("Vùng nhận diện - ngang (%)", 0, 100, (0, 100))
            yr = a3.slider("Vùng nhận diện - dọc (%)", 0, 100, (0, 100))
            st.caption("Thu nhỏ vùng nhận diện vào chỗ xe đi qua thì biển số lớn hơn và dễ đọc hơn. "
                       "Độ chi tiết cao nhìn thấy biển nhỏ và xa hơn nhưng chậm hơn.")
        roi = parse_roi((xr[0] / 100, yr[0] / 100, xr[1] / 100, yr[1] / 100))

    with card():
        strip_slot = st.empty()

with right:
    with card():
        latest_slot = st.empty()
    with card():
        tiles_slot = st.empty()
    with card():
        recent_slot = st.empty()
    with card():
        snap_slot = st.empty()

if snap:
    st.session_state.running = False
    frame = st.session_state.last_frame
    if frame is None:
        st.toast("Chưa có khung hình để chụp. Hãy chạy video trước.")
    else:
        name = f"snap_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(SNAP_DIR / name), frame)
        st.toast(f"Đã lưu ảnh chụp: outputs/snapshots/{name}")
put(snap_slot, thumbs_html(snapshot_entries(), 'Chưa có ảnh chụp. Nhấn "Chụp ảnh" sau khi chạy video.'))

_last = {}


def render_dashboard():
    src_ = current_src()
    items = items_of(src_)
    recent = recent_ok(items)
    k = stats_of(items)
    blocks = {
        "tiles": (tiles_slot, tiles_html(k)),
        "latest": (latest_slot, latest_html(src_, recent[0] if recent else None)),
        "recent": (recent_slot, recent_html(recent)),
        "strip": (strip_slot, strip_html(src_, recent)),
    }
    for name, (slot, html) in blocks.items():
        if _last.get(name) != html:
            _last[name] = html
            put(slot, html)


if mode == "Ảnh":
    st.session_state.running = False
    _eng = st.session_state.get("engine")
    if _eng is not None and not _eng.stop_event.is_set():
        _eng.stop()
    put(video_slot, empty_feed_html("Chế độ ảnh: kết quả hiển thị bên dưới"))
    put(latest_slot, latest_html(pipe, None))
    put(tiles_slot, tiles_html(stats_of([])))
    put(recent_slot, recent_html([]))
    put(strip_slot, strip_html(pipe, []))
    if start:
        if not image_files:
            st.error("Chưa chọn ảnh.")
        elif not pipe.plate_ready:
            st.error("Cần có models/plate_vn.pt để nhận dạng ảnh.")
        else:
            results = []
            with st.spinner("Đang nhận dạng, lần đầu có thể mất vài phút do tải model OCR..."):
                for f in image_files:
                    img = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        st.error(f"Không đọc được ảnh: {f.name}")
                        continue
                    try:
                        annotated, rows = pipe.process_image(img)
                    except Exception as exc:
                        st.error(f"Lỗi khi xử lý {f.name}: {exc}")
                        continue
                    results.append((f.name, annotated, rows))
            if pipe.reader is not None and pipe.reader.error:
                st.error(f"Không nạp được OCR: {pipe.reader.error}")
            st.session_state.image_results = results

    all_rows = []
    for name, annotated, rows in st.session_state.get("image_results", []):
        with card():
            st.markdown(f"#### {name}")
            c_img, c_tab = st.columns([3, 2])
            c_img.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            if rows:
                put(c_tab.empty(), table_html(
                    ["STT", "Biển số", "Độ tin cậy", "Trạng thái"],
                    [[r["STT"], plate_chip(r["Biển số"]) if r["Biển số"] else "?", r["Độ tin cậy"], r["Trạng thái"]]
                     for r in rows]))
                all_rows += [{"Ảnh": name, **r} for r in rows]
            else:
                c_tab.info("Không phát hiện được biển số trong ảnh này.")
    if all_rows:
        st.download_button("⬇ Tải CSV", pd.DataFrame(all_rows).to_csv(index=False).encode("utf-8-sig"),
                           "ketqua_anh.csv", "text/csv")
    elif not st.session_state.get("image_results"):
        st.info("Chọn ảnh ở phía trên rồi nhấn **Bắt đầu**.")
    st.stop()

eng = st.session_state.get("engine")
if stop:
    st.session_state.running = False
if start:
    if source_value:
        st.session_state.running = True
        if eng is not None:
            eng.stop()
            eng = None
            st.session_state.engine = None
    else:
        st.error("Chưa chọn nguồn.")

if not st.session_state.running and eng is not None and not eng.stop_event.is_set():
    eng.stop()

if st.session_state.running and source_value:
    if not pipe.plate_ready:
        st.error("Cần có models/plate_vn.pt để nhận dạng biển số.")
        st.session_state.running = False
        eng = None
    else:
        key = (source_value, imgsz, roi)
        if eng is None or eng.stop_event.is_set() or st.session_state.get("engine_key") != key:
            if eng is not None:
                eng.stop()
            play_src = source_value
            if not resolve_source(source_value)[1]:
                holder = {}

                def on_progress(done, total_):
                    if "bar" not in holder:
                        holder["bar"] = st.progress(0.0, text="Video rất lớn: đang tối ưu lần đầu, các lần sau mở ngay.")
                    frac = min(done / total_, 1.0) if total_ else 0.0
                    holder["bar"].progress(frac, text=f"Đang tối ưu video lớn lần đầu: {frac:.0%}")

                play_src = ensure_proxy(source_value, on_progress)
                if "bar" in holder:
                    holder["bar"].empty()
            eng = LiveEngine(pipe.plates.model, pipe.reader, play_src, imgsz=imgsz, roi=roi)
            if eng.start():
                st.session_state.engine = eng
                st.session_state.engine_key = key
                _last.clear()
            else:
                st.error(eng.error)
                st.session_state.running = False
                st.session_state.engine = None
                eng = None

if st.session_state.running and eng is not None:
    canvas_w = RES[res_label]
    canvas_h = int(canvas_w * 9 / 16)
    last_fid, t_ui, err = -1, 0.0, None
    try:
        while st.session_state.running:
            frame, fid, snap_, cap_fps, det_fps = eng.snapshot()
            if frame is None or fid == last_fid:
                if eng.ended.is_set() and eng.finished:
                    break
                time.sleep(0.01)
                continue
            last_fid = fid
            shown = render(frame, snap_, cap_fps, det_fps, canvas_w, canvas_h, eng.roi)
            st.session_state.last_frame = shown
            video_slot.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), channels="RGB", output_format="JPEG")
            now_t = time.time()
            if now_t - t_ui >= 0.7:
                t_ui = now_t
                put(bar_slot, bar_html(True, eng.pos, eng.total, eng.fps, eng.is_live, res_label))
                render_dashboard()
    except Exception as exc:
        err = exc
    pos, total, fps_src, live = eng.pos, eng.total, eng.fps, eng.is_live
    eng.stop()
    st.session_state.running = False
    put(bar_slot, bar_html(False, pos, total, fps_src, live, res_label))
    render_dashboard()
    if err:
        st.error(f"Video bị ngắt do lỗi: {err}")
    else:
        st.success("Đã xử lý xong. Xem chi tiết và tải CSV ở trang Dữ liệu biển số.")
else:
    last = st.session_state.last_frame
    if last is not None:
        video_slot.image(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), channels="RGB", output_format="JPEG")
    else:
        put(video_slot, empty_feed_html("Chọn nguồn video rồi nhấn Bắt đầu"))
    src_ = current_src()
    if src_ is pipe:
        pipe.finish()
    render_dashboard()
