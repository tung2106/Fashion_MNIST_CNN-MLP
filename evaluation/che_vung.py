"""Đo độ nhạy của CNNPlus khi che từng ô 4×4, giữ nguyên trọng số."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.du_doan import load_model
from utils.duong_dan import DATA_DIR, DEFAULT_CHECKPOINT, ROOT, SELECTED_RUN_ID

RAW = DATA_DIR / "FashionMNIST" / "raw"
IMAGES = RAW / "t10k-images-idx3-ubyte"
LABELS = RAW / "t10k-labels-idx1-ubyte"
GRID = 7
SIDE = 4


def test_arrays():
    """Đọc đúng cặp tệp IDX mà nhóm đã dùng trên Colab."""
    for path, digest in [
        (IMAGES, "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b"),
        (LABELS, "0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Sai mã kiểm tra của {path.name}. Hãy dùng đúng tập test."
            )
    images = np.memmap(
        IMAGES, dtype="uint8", mode="r", offset=16, shape=(10000, 28, 28)
    )
    labels = np.memmap(LABELS, dtype="uint8", mode="r", offset=8, shape=(10000,))
    return images, labels


@torch.inference_mode()
def occlusion(model, x, black):
    """Mỗi ảnh có 49 bản che độc lập. Luôn đo điểm của lớp dự đoán ban đầu."""
    grid = torch.eye(GRID * GRID, dtype=torch.bool).view(-1, 1, GRID, GRID)
    masks = grid.repeat_interleave(SIDE, 2).repeat_interleave(SIDE, 3)
    masked = x[:, None].masked_fill(masks, black)
    base, target = model(x).softmax(1).max(1)
    scores = model(masked.flatten(0, 1)).softmax(1).view(len(x), GRID * GRID, -1)
    fixed = scores.gather(2, target[:, None, None].expand(-1, GRID * GRID, 1))
    labels = scores.argmax(2)
    return target, base, fixed.squeeze(2), labels


def analyze():
    """Thống kê riêng 1.000 ảnh Shirt và các ảnh minh họa, không chọn lại mô hình."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    images, labels = test_arrays()
    model, info, transform = load_model(DEFAULT_CHECKPOINT)
    black = -info["mean"] / info["std"]
    ids = np.flatnonzero(labels == 6)
    examples = [183, 565, 2914]
    report = {
        "run": SELECTED_RUN_ID,
        "sha256": hashlib.sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest(),
        "patch": SIDE,
        "fill_pixel": 0,
        "classes": info["classes"],
        "examples": {},
    }
    counts = []
    for batch in np.array_split(np.append(ids, 2914), 126):
        x = torch.stack([transform(images[i].copy()) for i in batch])
        targets, base, masked, predictions = occlusion(model, x, black)
        for j, idx in enumerate(batch):
            changes = int((predictions[j] != targets[j]).sum())
            if labels[idx] == 6:
                counts.append((int(targets[j]), changes))
            if idx in examples:
                k = int(masked[j].argmin())
                report["examples"][str(idx)] = {
                    "truth": int(labels[idx]),
                    "predicted": int(targets[j]),
                    "initial": float(base[j]),
                    "flips": changes,
                    "row_col_1based": [k // GRID + 1, k % GRID + 1],
                    "after": float(masked[j, k]),
                    "new_label": int(predictions[j, k]),
                    "drop_pp": ((base[j] - masked[j]) * 100).view(GRID, GRID).tolist(),
                }
    pred, flips = np.array(counts).T
    for name, selected in [
        ("all_shirt", pred >= 0),
        ("correct", pred == 6),
        ("as_tshirt", pred == 0),
        ("other_errors", (pred != 6) & (pred != 0)),
    ]:
        values = flips[selected]
        report[name] = {
            "images": len(values),
            "any_flip": int((values > 0).sum()),
            "flips": int(values.sum()),
            "median_flips": float(np.median(values)),
        }
    return report


if __name__ == "__main__":
    result = analyze()
    output = ROOT / "reports" / "results" / "che_vung" / "shirt.json"
    Path(output.parent).mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(output)
