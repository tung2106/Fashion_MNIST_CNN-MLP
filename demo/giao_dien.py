"""Giao diện trình bày ba mô hình với trọng số đã lưu, chỉ suy luận CPU."""

import base64
import io
import random
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image

from demo.so_sanh_mo_hinh import CHECKPOINTS
from demo.suy_luan import Gallery, explain, predict
from evaluation.che_vung import GRID, SIDE
from models.du_doan import load_model

st.set_page_config(page_title="Fashion-MNIST · Nhóm 5", layout="wide")
st.html(Path(__file__).with_name("giao_dien.css"))
state = st.session_state
LABELS = (
    "Áo phông",
    "Quần dài",
    "Áo chui đầu",
    "Váy liền",
    "Áo khoác",
    "Dép xăng đan",
    "Áo sơ mi",
    "Giày thể thao",
    "Túi xách",
    "Bốt thấp cổ",
)
VIEWS = ("So sánh", "Đặc trưng", "Che vùng")


@st.cache_resource(show_spinner="Đang nạp ba mô hình trên CPU…")
def load_resources(samples_only):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        gallery = Gallery(samples_only)
    except (OSError, ValueError):
        # Tệp kiểm thử hỏng vẫn có thể được sửa ở lần mở tiếp theo.
        gallery = Gallery(samples_only=True)
    return gallery, {name: load_model(p) for name, p in CHECKPOINTS.items()}


def photo(image, alt):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


def percent(score):
    # Tránh làm tròn 99,9954% thành 100% khi xem ảnh 2914.
    digits = 4 if 0 < score < 0.0001 or 0.9999 < score < 1 else 2
    if 0 < score < 0.0000005:
        return "&lt;0,0001%"
    if 0.9999995 < score < 1:
        return "&gt;99,9999%"
    return f"{score:.{digits}%}".replace(".", ",")


def reset(idx=None):
    if idx is not None:
        state.sample = idx
    state.predictions = None
    state.analysis = None
    state.revealed = False
    state.view = VIEWS[0]
    for key in ("row", "col", "channel"):
        state.pop(key, None)


def random_image():
    ids = range(10000) if gallery.full else list(gallery.samples)
    pos = (ids.index(state.sample) + random.randrange(1, len(ids))) % len(ids)
    reset(ids[pos])


def reveal():
    state.revealed = not state.revealed


def controls():
    """Lấy ảnh mới sau khi xử lý nút chọn, trước khi tính dự đoán."""
    with st.container(key="controls"):
        source, actions = st.columns([1.45, 1], vertical_alignment="bottom")
        with source, st.container(key="picks"):
            picker, shuffle, *samples = st.columns(
                [1.2, 1.2, 1, 1, 1], gap="xxsmall", wrap=False
            )
            if gallery.full:
                picker.number_input(
                    "ID ảnh kiểm thử",
                    0,
                    9999,
                    key="sample",
                    on_change=reset,
                    label_visibility="collapsed",
                    step=1,
                )
            else:
                picker.selectbox(
                    "ID ảnh mẫu",
                    list(gallery.samples),
                    key="sample",
                    on_change=reset,
                    label_visibility="collapsed",
                )
            shuffle.button("Ngẫu nhiên", width="stretch", on_click=random_image)
            for col, idx in zip(samples, (183, 565, 2914)):
                col.button(
                    f"Ảnh #{idx}",
                    on_click=reset,
                    args=(idx,),
                    width="stretch",
                    key=f"pick{idx}",
                )
        image, truth = gallery.get(state.sample)
        with actions:
            run, toggle = st.columns(2, wrap=False)
            if run.button(
                "Dự đoán", type="primary", width="stretch", icon=":material/play_arrow:"
            ):
                reset()
                state.predictions = predict(image, models)
            toggle.button(
                "Ẩn nhãn thật" if state.revealed else "Hiện nhãn thật",
                icon=":material/visibility_off:"
                if state.revealed
                else ":material/visibility:",
                disabled=not state.predictions,
                on_click=reveal,
                width="stretch",
            )
    return image, truth


def comparison(image, truth):
    """Đặt ba dự đoán cùng hàng. Trước khi chạy, chỉ hiển thị điểm toàn tập."""
    predictions = state.predictions
    answer = (
        f"Nhãn thật <b>{LABELS[truth]}</b>" if state.revealed else "Nhãn thật đang ẩn"
    )
    items = []
    if not predictions:
        title = "Bạn đoán đây là trang phục hay phụ kiện gì?"
        subtitle = "Bấm <b>Dự đoán</b> để thử cả ba mô hình trên cùng một ảnh."
        for name, accuracy in zip(CHECKPOINTS, ("88,55%", "92,11%", "93,70%")):
            items.append(f"<section><b>{name}</b><strong>{accuracy}</strong></section>")
        details = '<p class="prompt">Độ chính xác trên 10.000 ảnh kiểm thử</p>'
        foot = "Các tỷ lệ trên đo kết quả toàn tập. Điểm cho riêng ảnh này sẽ hiện sau khi dự đoán."
    else:
        title = f"Ba dự đoán cho ảnh #{state.sample}"
        subtitle = ""
        for pred in predictions:
            idx = pred["ids"][0]
            verdict = ""
            if state.revealed:
                verdict = (
                    '<b class="correct">✓ Đúng</b>'
                    if idx == truth
                    else '<b class="wrong">✕ Sai</b>'
                )
            items.append(f"""<section><b>{pred["name"]}</b>{verdict}
                    <strong>{LABELS[idx]}</strong>Softmax {percent(pred["scores"][0])}</section>""")
        plus = next(p for p in predictions if p["name"] == "CNNPlus")
        bars = "".join(
            f'<div class="score"><span>{LABELS[idx]}</span>'
            f'<div><i style="width:{score * 100}%"></i></div><b>{percent(score)}</b></div>'
            for idx, score in zip(plus["ids"], plus["scores"])
        )
        details = ""
        subtitle = (
            f'<div class="rank"><b>Ba lớp có điểm cao nhất của CNNPlus</b>{bars}</div>'
        )
        foot = "Điểm softmax cao vẫn có thể đi kèm dự đoán sai."
        if not state.revealed:
            foot += " Bấm Hiện nhãn thật để đối chiếu."
    st.html(f"""<div class="compare">
      <div class="stage"><div>Ảnh #{state.sample}<span>28 × 28 px</span></div>
      {photo(image, "Ảnh đầu vào")}<div>{answer}</div></div>
      <div class="answers"><h2>{title}</h2>{details}
      <div class="models">{"".join(items)}</div>{subtitle}
      <div class="note">{foot}</div></div></div>""")


def show_maps(image, data):
    left, right = st.columns([1.45, 1], vertical_alignment="center")
    left.html("<h2>CNNPlus phản ứng ở đâu?</h2>")
    channel = right.segmented_control(
        "Kênh hiển thị",
        range(4),
        default=0,
        required=True,
        format_func=lambda x: f"Kênh {x}",
        key="channel",
        label_visibility="collapsed",
        width="stretch",
    )
    tiles = []
    for layer, size, maps in zip((1, 4), (28, 14), data["maps"]):
        # Các giá trị trong mỗi kênh đã được co giãn độc lập về 0–255.
        rgb = colormaps["viridis"](
            np.asarray(maps[channel], dtype=np.uint8), bytes=True
        )
        colored = Image.fromarray(rgb[:, :, :3])
        tiles.append(f"""<section><h3>Tích chập {layer}</h3>
            {photo(colored, f"Kích hoạt sau ReLU lớp {layer}, kênh {channel}")}
            <b>{size} × {size}</b> · Kênh {channel}</section>""")
    st.html(f"""<div class="triptych features">
      <section><h3>Ảnh gốc</h3>{photo(image, "Ảnh gốc")}<b>28 × 28</b> · Ảnh xám</section>
      {"".join(tiles)}</div>
      <div class="reading"><div class="scale">Yếu<i></i>Mạnh</div>
      <span>Một điểm ở lớp 1 nhận tín hiệu từ vùng 3 × 3 pixel. Ở lớp 4, vùng này rộng tới 14 × 14 pixel.</span></div>
      <div class="note">Màu vàng chỉ kích hoạt mạnh trong từng bản đồ. Hai kênh cùng số ở hai lớp dùng bộ lọc khác nhau.</div>""")


def strongest():
    scores = state.analysis["scores"]
    row, col = divmod(scores.index(min(scores)), GRID)
    state.row, state.col = row + 1, col + 1


def heatmap(drops, selected):
    scale = max(1e-8, drops.max())
    cells = []
    for i, value in enumerate(drops):
        shade = 0.09 + 0.91 * max(0, value) / scale
        active = "selected" if i == selected else ""
        row, col = divmod(i, GRID)
        tip = f"Hàng {row + 1}, cột {col + 1} · {-100 * value:+.2f} điểm phần trăm".replace(
            ".", ","
        )
        cells.append(
            f'<i class="{active}" title="{tip}" style="background:rgba(0,75,158,{shade})"></i>'
        )
    return (
        f'<div class="matrix" aria-label="Mức giảm theo vị trí">{"".join(cells)}</div>'
    )


def show_mask(image, data):
    """Đo cùng một lớp trước và sau khi che, kể cả khi lớp đứng đầu đổi."""
    if "row" not in state or "col" not in state:
        strongest()
    title, tools = st.columns([1, 1.25], vertical_alignment="bottom")
    title.html("<h2>CNNPlus khi che một ô 4 × 4</h2>")
    with tools, st.container(key="position"):
        row, col, button = st.columns(
            [1, 1, 1.4], vertical_alignment="bottom", wrap=False
        )
        row.number_input("Hàng", 1, GRID, key="row")
        col.number_input("Cột", 1, GRID, key="col")
        button.button("Giảm nhiều nhất", on_click=strongest, width="stretch")

    r, c = state.row - 1, state.col - 1
    k = r * GRID + c
    after = image.copy()
    after.paste(0, (c * SIDE, r * SIDE, (c + 1) * SIDE, (r + 1) * SIDE))
    before, target = data["score"], data["target"]
    drops = before - np.array(data["scores"])
    changes = sum(label != target for label in data["labels"])
    delta = -100 * drops[k]
    change = f"{delta:+.2f}".replace(".", ",") if abs(delta) >= 0.005 else "≈ 0"
    mark = f'<i class="patch" style="top:{r * 100 / GRID}%;left:{c * 100 / GRID}%"></i>'
    st.html(f"""<div class="triptych mask">
      <section><h3>Ảnh gốc</h3>{photo(image, "Ảnh gốc")}
      Dự đoán <b>{LABELS[target]}</b></section>
      <section><h3>Sau khi che</h3><div class="masked">{photo(after, "Ảnh đã che")}{mark}</div>
      Dự đoán <b>{LABELS[data["labels"][k]]}</b></section>
      <section><h3>Hàng {r + 1}, cột {c + 1}</h3>{heatmap(drops, k)}
      <b>{changes}/49</b> vị trí làm đổi lớp</section></div>
      <div class="reading effect">Điểm lớp {LABELS[target].lower()}
      <strong>{percent(before)} → {percent(data["scores"][k])}</strong>
      <b>{change} điểm phần trăm</b></div>
      <div class="note">Xanh càng đậm, điểm càng giảm. Viền vàng chỉ ô đang che. Ô đen có thể tạo thêm đường biên.</div>""")


samples_only = st.query_params.get("mau") == "1"
try:
    gallery, models = load_resources(samples_only)
except (FileNotFoundError, ValueError) as error:
    st.error(f"Không thể mở dữ liệu hoặc trọng số. {error}")
    st.stop()

if not gallery.full and not samples_only:
    st.warning(
        "Đang dùng 8 ảnh mẫu. Kết nối Internet và mở lại 2_Chay_demo.cmd "
        "để tải đủ 10.000 ảnh kiểm thử."
    )

if "sample" not in state or (not gallery.full and state.sample not in gallery.samples):
    reset(183)

mode = "10.000 ảnh kiểm thử" if gallery.full else f"{len(gallery.samples)} ảnh mẫu"
st.html(f"""<div class="masthead">
  <div><b>Fashion-MNIST</b><h1>Phân loại ảnh thời trang</h1></div>
  <div>Trí tuệ nhân tạo · Nhóm 5<span>{mode} · CPU</span></div></div>""")

image, truth = controls()
with st.container(key="workspace"):
    view = VIEWS[0]
    if state.predictions:
        nav, context = st.columns([1.2, 1], vertical_alignment="center")
        view = nav.segmented_control(
            "Chế độ xem",
            VIEWS,
            key="view",
            required=True,
            label_visibility="collapsed",
            width="stretch",
        )
        answer = (
            f"Nhãn thật <b>{LABELS[truth]}</b>"
            if state.revealed
            else "Nhãn thật đang ẩn"
        )
        context.html(
            f'<div class="context">Ảnh #{state.sample} <span>·</span> {answer}</div>'
        )
    if view == VIEWS[0]:
        comparison(image, truth)
    else:
        if state.analysis is None:
            state.analysis = explain(image, models["CNNPlus"])
        if view == "Đặc trưng":
            show_maps(image, state.analysis)
        else:
            show_mask(image, state.analysis)
