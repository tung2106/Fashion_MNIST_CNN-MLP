"""Mở từ thư mục gốc bằng python -m streamlit run demo/giao_dien.py."""

import base64
import io
import random
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from demo.so_sanh_mo_hinh import CHECKPOINTS
from demo.suy_luan import Gallery, explain, predict
from models.du_doan import load_model

st.set_page_config(page_title="Fashion-MNIST · Nhóm 5", layout="wide")
st.html(Path(__file__).with_name("giao_dien.css"))
state = st.session_state


@st.cache_resource(show_spinner="Đang nạp ba mô hình trên CPU…")
def load_resources(samples_only):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return Gallery(samples_only), {
        name: load_model(p) for name, p in CHECKPOINTS.items()
    }


def picture(image):
    """Nhúng ảnh nhỏ ở độ phân giải gốc để thấy rõ từng pixel khi phóng to."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def percent(score, digits=2):
    return f"{score:.{digits}%}".replace(".", ",")


def reset(idx=None):
    if idx is not None:
        state.sample = idx
    state.predictions = None
    state.analysis = None
    state.revealed = False
    state.view = "So sánh"


def random_image():
    ids = range(10000) if gallery.full else list(gallery.samples)
    pos = (ids.index(state.sample) + random.randrange(1, len(ids))) % len(ids)
    reset(ids[pos])


def show_comparison():
    rows = []
    for prediction in state.predictions:
        best = prediction["ids"][0]
        score = percent(prediction["scores"][0], 4)
        verdict = "—"
        if state.revealed:
            verdict = (
                '<b class="good">Đúng</b>'
                if best == truth
                else '<b class="bad">Sai</b>'
            )
        rows.append(
            f"<tr><td><b>{prediction['name']}</b></td><td>{classes[best]}</td>"
            f"<td>{score}</td><td>{verdict}</td></tr>"
        )
    st.html(f"""<table class="comparison"><thead><tr>
        <th>Mô hình</th><th>Dự đoán</th><th>Softmax</th><th>Đối chiếu</th>
        </tr></thead><tbody>{"".join(rows)}</tbody></table>""")
    st.markdown("**Ba lớp có điểm cao nhất của CNNPlus**")
    plus = next(p for p in state.predictions if p["name"] == "CNNPlus")
    bars = []
    for idx, score in zip(plus["ids"], plus["scores"]):
        text = percent(score, 4) if score >= 0.000001 else "&lt;0,0001%"
        bars.append(
            f'<div class="score"><span>{classes[idx]}</span>'
            f'<div><i style="width:{score * 100}%"></i></div><span>{text}</span></div>'
        )
    st.html("".join(bars))
    st.caption(
        "Điểm softmax cao vẫn có thể đi kèm dự đoán sai. Mở nhãn thật để đối chiếu."
    )


def show_maps(data):
    st.markdown("**CNNPlus phản ứng ở đâu trên ảnh?**")
    for title, maps in zip(["Tầng đầu · 28 × 28", "Tầng sâu · 14 × 14"], data["maps"]):
        tiles = [picture(Image.fromarray(np.array(m, dtype=np.uint8))) for m in maps]
        row = "".join(
            f'<img alt="Kênh {i}" src="{src}">' for i, src in enumerate(tiles)
        )
        st.html(f'{title} · Kênh 0–3<div class="maps">{row}</div>')
    st.caption(
        "Mỗi kênh có thang sáng riêng. Điểm sáng cho biết kích hoạt mạnh trong kênh đó."
    )


def strongest():
    scores = state.analysis["scores"]
    row, col = divmod(scores.index(min(scores)), 7)
    state.row, state.col = row + 1, col + 1


def show_mask(data):
    """Luôn đo cùng một lớp, kể cả khi nhãn đứng đầu đã thay đổi."""
    st.markdown("**Điểm dự đoán thay đổi thế nào khi che một vùng 4 × 4?**")
    row, col, button = st.columns([1, 1, 1.5], vertical_alignment="bottom")
    row.number_input("Hàng", 1, 7, key="row")
    col.number_input("Cột", 1, 7, key="col")
    button.button("Giảm nhiều nhất", on_click=strongest, width="stretch")
    k = (state.row - 1) * 7 + state.col - 1
    target, score = data["target"], data["score"]
    drops = score - np.array(data["scores"])
    cells = []
    for i, drop in enumerate(drops):
        shade = 0.09 + 0.91 * max(0, drop) / max(1e-8, drops.max())
        active = "selected" if i == k else ""
        cells.append(
            f'<i class="{active}" style="background:rgba(0,95,186,{shade})"></i>'
        )
    changes = sum(label != target for label in data["labels"])
    delta = f"{-100 * drops[k]:+.2f}".replace(".", ",")
    st.html(f"""<div class="experiment">
        <div class="matrix">{"".join(cells)}</div>
        <div>Điểm của {classes[target]}
        <strong>{percent(score)} → {percent(data["scores"][k])}</strong>
        {delta} điểm phần trăm
        <strong>Sau che · {classes[data["labels"][k]]}</strong>
        {changes}/49 vị trí làm đổi dự đoán</div></div>""")
    st.caption(
        "Ô xanh đậm ứng với mức giảm lớn hơn. Mỗi lần chỉ che một ô. Vùng đen có thể tạo biên mới."
    )


try:
    gallery, models = load_resources(st.query_params.get("mau") == "1")
except (FileNotFoundError, ValueError) as error:
    st.error(f"Không thể mở dữ liệu hoặc trọng số. {error}")
    st.stop()

classes = models["CNNPlus"][1]["classes"]
ids = [183, 565, 2914]
if "sample" not in state or (not gallery.full and state.sample not in gallery.samples):
    reset(183)

mode = "10.000 ảnh test" if gallery.full else f"{len(gallery.samples)} ảnh mẫu"
st.html(f"""<div class="masthead"><b>Fashion-MNIST</b>Trí tuệ nhân tạo &nbsp; / &nbsp; Nhóm 5</div>
    <div class="intro"><h1>Phân loại ảnh thời trang</h1><span>{mode} · CPU ngoại tuyến</span></div>""")

left, right = st.columns([2, 3], gap="large")
with left:
    select, shuffle = st.columns([1.25, 1], vertical_alignment="bottom")
    if gallery.full:
        select.number_input("ID ảnh test", 0, 9999, key="sample", on_change=reset)
    else:
        select.selectbox(
            "ID ảnh mẫu", list(gallery.samples), key="sample", on_change=reset
        )
    shuffle.button("Ngẫu nhiên", width="stretch", on_click=random_image)
    image, truth = gallery.get(state.sample)
    stage = st.empty()
    for col, idx in zip(st.columns(3), ids):
        col.button(f"Ảnh #{idx}", on_click=reset, args=(idx,), width="stretch")
    run, reveal = st.columns(2)
    if run.button("Dự đoán", type="primary", width="stretch"):
        reset()
        state.predictions = predict(image, models)
    if reveal.button(
        "Ẩn nhãn thật" if state.revealed else "Hiện nhãn thật",
        disabled=not state.predictions,
        width="stretch",
    ):
        state.revealed = not state.revealed
        st.rerun()

with right, st.container(border=True):
    view = st.segmented_control(
        "Chế độ xem",
        ["So sánh", "Đặc trưng", "Che vùng"],
        key="view",
        disabled=not state.predictions,
        label_visibility="collapsed",
        width="stretch",
    )
    if not state.predictions:
        st.subheader("Bạn đoán đây là loại trang phục nào?")
        st.write(
            "Chọn ảnh rồi bấm **Dự đoán**. Ba mô hình cùng đọc một ảnh trước khi bạn mở nhãn thật."
        )
        st.markdown("**Độ chính xác trên 10.000 ảnh test**")
        st.html(
            '<div class="baseline">MLP <b>88,55%</b></div>'
            '<div class="baseline">CNN cơ bản <b>92,11%</b></div>'
            '<div class="baseline">CNNPlus <b>93,70%</b></div>'
        )
        st.caption(
            "Số liệu toàn tập của ba mô hình đã lưu. Điểm từng lớp sẽ hiện sau khi dự đoán."
        )
    elif view in ("Đặc trưng", "Che vùng"):
        if state.analysis is None:
            state.analysis = explain(image, models["CNNPlus"])
        if view == "Đặc trưng":
            show_maps(state.analysis)
        else:
            if "row" not in state or "col" not in state:
                strongest()
            show_mask(state.analysis)
    else:
        st.subheader(
            f"Nhãn thật là {classes[truth]}"
            if state.revealed
            else f"Dự đoán cho ảnh #{state.sample}"
        )
        show_comparison()

mask = ""
caption = "Ảnh gốc"
if view == "Che vùng" and state.predictions:
    mask = f'<div class="patch" style="top:{(state.row - 1) * 100 / 7}%;left:{(state.col - 1) * 100 / 7}%"></div>'
    caption = f"Hàng {state.row}, cột {state.col}"
answer = "Nhãn thật · " + classes[truth] if state.revealed else "Đang ẩn nhãn"
stage.html(f"""<div class="stage">
    <div><b>Ảnh #{state.sample}</b><span>28 × 28 px</span></div>
    <div class="photo"><img alt="Ảnh đầu vào" src="{picture(image)}">{mask}</div>
    <div><span>{caption}</span><b>{answer}</b></div></div>""")
