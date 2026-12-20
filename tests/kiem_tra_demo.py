"""Đối chiếu demo và phép che với ảnh gốc. Chỉ suy luận trên CPU."""

import json

import numpy as np
import torch

from demo.so_sanh_mo_hinh import CHECKPOINTS
from demo.suy_luan import Gallery, explain, predict
from models.du_doan import load_model
from utils.duong_dan import DEFAULT_CHECKPOINT, ROOT
from utils.ho_tro_thuc_nghiem import file_hash


@torch.inference_mode()
def main(*, samples_only=False):
    torch.set_num_threads(3)
    gallery = Gallery(samples_only=samples_only)
    mini = Gallery(samples_only=True)
    models = {key: load_model(path) for key, path in CHECKPOINTS.items()}
    report = json.loads((ROOT / "reports/results/che_vung/shirt.json").read_text())
    assert report["sha256"] == file_hash(DEFAULT_CHECKPOINT)
    model, info, transform = models["CNNPlus"]
    for idx in mini.samples:
        image, truth = mini.get(idx)
        if gallery.full:
            source, label = gallery.get(idx)
            assert truth == label and source.tobytes() == image.tobytes()
        assert len(predict(image, models)) == 3
    for idx, result in report["examples"].items():
        image, label = mini.get(int(idx))
        data = explain(image, models["CNNPlus"])
        assert label == result["truth"] and data["target"] == result["predicted"]
        assert [np.shape(m) for m in data["maps"]] == [(4, 28, 28), (4, 14, 14)]
        # Cắt trực tiếp bằng PIL trước khi chuẩn hóa để kiểm tra cả 49 vị trí.
        patches = []
        for y in range(0, 28, 4):
            for x in range(0, 28, 4):
                changed = image.copy()
                changed.paste(0, (x, y, x + 4, y + 4))
                patches.append(transform(changed))
        scores = model(torch.stack(patches)).softmax(1)
        assert scores.argmax(1).tolist() == data["labels"]
        fixed = scores[:, data["target"]].numpy()
        np.testing.assert_allclose(fixed, data["scores"], atol=2e-5)
        np.testing.assert_allclose(
            (data["score"] - fixed).reshape(7, 7) * 100, result["drop_pp"], atol=0.002
        )
        assert sum(k != data["target"] for k in data["labels"]) == result["flips"]
    if gallery.full:
        ids = np.flatnonzero(gallery.labels == 6)
        inputs = torch.stack([transform(gallery.get(i)[0]) for i in ids])
        pred = model(inputs).argmax(1)
        flips = torch.zeros_like(pred)
        for row in range(0, 28, 4):
            for col in range(0, 28, 4):
                masked = inputs.clone()
                masked[:, :, row : row + 4, col : col + 4] = -info["mean"] / info["std"]
                out = torch.cat([model(chunk) for chunk in masked.split(128)])
                flips += out.argmax(1) != pred
        for key, group in [
            ("all_shirt", pred >= 0),
            ("correct", pred == 6),
            ("as_tshirt", pred == 0),
            ("other_errors", (pred != 6) & (pred != 0)),
        ]:
            n = flips[group].numpy()
            assert report[key] == dict(
                images=len(n),
                any_flip=int((n > 0).sum()),
                flips=int(n.sum()),
                median_flips=float(np.median(n)),
            )
        print(f"{len(ids)} Shirt / {int(flips.sum())} thay đổi nhãn · PASS")
    print("Kiểm tra ảnh mẫu và 49 vị trí trên mỗi ảnh minh họa · PASS")


if __name__ == "__main__":
    main()
