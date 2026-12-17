"""Phân tích mô tả cho Bảng 5.5. Chạy từ thư mục dự án bằng python -m."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.du_doan import load_model

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
RUN = ROOT / "experiments/runs/selection_20261104_144952_e58647"
RAW = ROOT / "data/raw/FashionMNIST/raw"
MODELS = {"MLP": ("mlp", "mlp"), "CNN": ("cnn", "cnn"), "CNNPlus": ("cnn_plus", "cnn_plus_aug")}
LABELS = {6: "Shirt", 0: "T-shirt/top", 4: "Coat", 2: "Pullover"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_data():
    manifest = json.loads((ROOT / "reports/results/20261104/data_manifest.json").read_text())
    imgs = RAW / "train-images-idx3-ubyte"
    labs = RAW / "train-labels-idx1-ubyte"
    for path in (imgs, labs, RAW / "t10k-images-idx3-ubyte", RAW / "t10k-labels-idx1-ubyte"):
        assert sha(path) == manifest[path.name]
    split = np.load(RUN / "cnn_plus_aug/splits.npz")
    ids = split["validation"]
    assert len(ids) == 6000 and len(np.unique(ids)) == 6000
    assert not np.intersect1d(ids, split["train"]).size
    y = np.fromfile(labs, dtype=np.uint8, offset=8)[ids]
    assert np.all(np.bincount(y) == 600)
    source = np.fromfile(imgs, dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    test = np.fromfile(RAW / "t10k-images-idx3-ubyte", dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    x = source[ids]
    sets = (source[split["train"]], x, test)
    hashes = [{hashlib.sha256(image.tobytes()).digest() for image in part} for part in sets]
    checks = {
        "unique_train_validation_test": [len(s) for s in hashes],
        "train_validation": len(hashes[0] & hashes[1]),
        "train_test": len(hashes[0] & hashes[2]),
        "validation_test": len(hashes[1] & hashes[2]),
    }
    return x.astype(np.float32) / 255, y, ids, checks


def hand_features(x):
    # Mỗi ô 4 × 4 gồm 12 cặp điểm kề theo chiều ngang và 12 cặp theo chiều dọc.
    cells = x.reshape(-1, 7, 4, 7, 4).transpose(0, 1, 3, 2, 4)
    dx = np.abs(np.diff(cells, axis=-1)).mean(axis=(-1, -2))
    dy = np.abs(np.diff(cells, axis=-2)).mean(axis=(-1, -2))
    return {
        "pixels": x.reshape(len(x), 784),
        "cell_mean": cells.mean(axis=(-1, -2)).reshape(len(x), 49),
        "cell_contrast": np.stack([dx, dy], axis=-1).reshape(len(x), 98),
    }


@torch.inference_mode()
def hidden(name, images, ids):
    filename, trial = MODELS[name]
    assert np.array_equal(ids, np.load(RUN / trial / "splits.npz")["validation"])
    path = ROOT / f"models/checkpoints/{filename}.pt"
    model, state, _ = load_model(path)
    assert not model.training and state["model_name"] == name
    x = (torch.from_numpy(images[:, None]) - state["mean"]) / state["std"]
    outputs = []
    for batch in x.split(128):
        if name == "MLP":
            z = model.layers[:-1](batch)
            logits = model.layers[-1](z)
        else:
            z = model.classifier[:-1](model.features(batch))
            logits = model.classifier[-1](z)
        assert z.shape[1] == 128
        torch.testing.assert_close(logits, model(batch))
        outputs.append(z.numpy())
    return np.concatenate(outputs), sha(path)


def measure(features, y, other):
    # Chuẩn hóa từng vectơ về độ dài 1 để tích vô hướng bằng độ tương đồng cosin.
    matrix = features[(y == 6) | (y == other)].astype(np.float64)
    labels = y[(y == 6) | (y == other)]
    length = np.linalg.norm(matrix, axis=1, keepdims=True)
    assert np.all(length > 0)
    matrix /= length
    sim = matrix @ matrix.T
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(sim, 0)
    own = (sim * same).sum(axis=1) / 599
    outside = (sim * ~same).sum(axis=1) / 600
    margin = own - outside
    return {
        "n": len(labels),
        "n_positive": int((margin > 0).sum()),
        "n_shirt_positive": int((margin[labels == 6] > 0).sum()),
        "n_other_positive": int((margin[labels == other] > 0).sum()),
        "n_equal": int((margin == 0).sum()),
        "rate": float((margin > 0).mean()),
        "avg_within": float(own.mean()),
        "avg_between": float(outside.mean()),
    }


def confidence_groups(rows):
    prob = np.asarray([[float(r[f"prob_{j}"]) for j in range(10)] for r in rows])
    y = np.asarray([int(r["true_label"]) for r in rows])
    pred = np.asarray([int(r["predicted_label"]) for r in rows])
    assert np.array_equal(prob.argmax(axis=1), pred)
    scores = prob.max(axis=1)
    correct = pred == y
    groups = []
    for lo, hi in [(0, 0.8), (0.8, 0.95), (0.95, 0.99), (0.99, 1)]:
        mask = (scores >= lo) & ((scores < hi) if hi < 1 else (scores <= hi))
        groups.append(dict(
            lower=lo, upper=hi, n=int(mask.sum()), errors=int((mask & ~correct).sum()),
            mean_score=float(scores[mask].mean()), accuracy=float(correct[mask].mean()),
        ))
    assert sum(g["n"] for g in groups) == 10000
    with (OUT / "diem_softmax.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)


def paired_predictions(hashes):
    data = {}
    for model, (_, trial) in MODELS.items():
        path = RUN / trial / "metrics" / f"{model}_predictions.csv"
        with path.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 10000
        assert all(r["split"] == "test" and r["checkpoint_hash"] == hashes[model] for r in rows)
        if model == "CNNPlus":
            confidence_groups(rows)
        pairs = {int(r["sample_id"]): (int(r["true_label"]), int(r["predicted_label"])) for r in rows}
        assert set(pairs) == set(range(10000))
        y, pred = np.asarray([pairs[i] for i in range(10000)]).T
        assert np.array_equal(y, np.fromfile(RAW / "t10k-labels-idx1-ubyte", dtype=np.uint8, offset=8))
        if data:
            assert np.array_equal(y, labels)
        else:
            labels = y
        data[model] = y == pred
    results = []
    for base in ("MLP", "CNN"):
        for subset, keep in (("all", labels >= 0), ("Shirt", labels == 6)):
            left, right = data[base][keep], data["CNNPlus"][keep]
            results.append(dict(
                base=base, subset=subset, n=len(left),
                both_correct=int((left & right).sum()),
                only_plus=int((~left & right).sum()),
                only_base=int((left & ~right).sum()),
                both_wrong=int((~left & ~right).sum()),
                net=int(right.sum()) - int(left.sum()),
            ))
    with (OUT / "doi_chieu.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def main():
    torch.set_num_threads(2)
    x, y, ids, checks = read_data()
    take = np.isin(y, list(LABELS))
    x, y = x[take], y[take]
    vectors = hand_features(x)
    hashes = {}
    for name in MODELS:
        vectors[name], hashes[name] = hidden(name, x, ids)
    activations = json.loads((ROOT / "reports/results/20261104/feature_metadata.json").read_text())
    assert activations["checkpoint_sha256"] == hashes["CNNPlus"]
    paired_predictions(hashes)
    summary = [
        {"representation": k, "dimension": a.shape[1], "paired_with_shirt": LABELS[j],
         **measure(a, y, j)}
        for k, a in vectors.items() for j in (0, 4, 2)
    ]
    with (OUT / "dac_trung.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    metadata = {
        "identical_image_sha256": checks,
        "run": RUN.name, "checkpoint_sha256": hashes, "split": "validation",
        "split_sha256": sha(RUN / "cnn_plus_aug/splits.npz"),
        "seed": 42, "unique_images": len(y), "pairs_share_shirt_images": True,
        "torch": torch.__version__, "numpy": np.__version__,
    }
    (OUT / "nguon.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(row["representation"], row["paired_with_shirt"], row["n_positive"], f'{100*row["rate"]:.2f}%')


if __name__ == "__main__":
    main()
