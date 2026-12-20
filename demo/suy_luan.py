"""Nạp ảnh test, so sánh ba mô hình và đọc kích hoạt của CNNPlus."""

import json

import torch
from PIL import Image

from data.tai_du_lieu_demo import IMAGES, LABELS
from demo.so_sanh_mo_hinh import EXAMPLES
from evaluation.che_vung import occlusion, test_arrays
from models.du_doan import predict_image


class Gallery:
    def __init__(self, samples_only=False):
        samples = json.loads((EXAMPLES / "labels.json").read_text(encoding="utf-8"))
        self.samples = {row["sample_id"]: row["true_label"] for row in samples}
        self.full = not samples_only and IMAGES.is_file() and LABELS.is_file()
        if self.full:
            self.images, self.labels = test_arrays()

    def get(self, idx):
        if self.full and 0 <= idx < len(self.images):
            return Image.fromarray(self.images[idx]), int(self.labels[idx])
        if idx in self.samples:
            with Image.open(EXAMPLES / f"sample_{idx}.png") as image:
                return image.copy(), self.samples[idx]
        raise KeyError(idx)


@torch.inference_mode()
def explain(image, checkpoint):
    model, info, transform = checkpoint
    x = transform(image).unsqueeze(0)
    maps = []
    features = x
    for index, layer in enumerate(model.features):
        features = layer(features)
        if index in (2, 12):
            channels = features[0, :4]
            maxima = channels.amax((1, 2), keepdim=True).clamp_min(1e-12)
            maps.append((channels * 255 / maxima).byte().tolist())
    target, base, fixed, labels = occlusion(model, x, -info["mean"] / info["std"])
    return {
        "maps": maps,
        "target": int(target[0]),
        "score": float(base[0]),
        "scores": fixed[0].tolist(),
        "labels": labels[0].tolist(),
    }


def predict(image, models):
    predictions = []
    for name, (model, _, transform) in models.items():
        scores = predict_image(model, image, transform)
        values, indices = scores.topk(3)
        predictions.append(
            {"name": name, "ids": indices.tolist(), "scores": values.tolist()}
        )
    return predictions
