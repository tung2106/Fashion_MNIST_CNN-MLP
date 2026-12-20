"""Tải riêng tập kiểm thử Fashion-MNIST, dùng lại dữ liệu đã xác minh."""

import gzip
import hashlib
import zlib
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from utils.duong_dan import DATA_DIR

RAW = DATA_DIR / "FashionMNIST" / "raw"
IMAGES = RAW / "t10k-images-idx3-ubyte"
LABELS = RAW / "t10k-labels-idx1-ubyte"
SHA256 = {
    IMAGES: "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b",
    LABELS: "0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34",
}
SOURCES = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
)


def valid_file(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download(name, digest):
    for source in SOURCES:
        print(f"Đang tải {name}.gz từ {source}", flush=True)
        try:
            with urlopen(f"{source}{name}.gz", timeout=15) as response:
                with gzip.GzipFile(fileobj=response) as stream:
                    # Tệp lớn nhất có 16 byte tiêu đề và 10.000 ảnh xám 28 × 28.
                    data = stream.read(16 + 10_000 * 28 * 28 + 1)
            if hashlib.sha256(data).hexdigest() == digest:
                return data
            print("Dữ liệu giải nén không khớp SHA-256.")
        except (OSError, EOFError, HTTPException, zlib.error) as error:
            print(f"Không đọc được tệp từ nguồn này. {error}")
    raise OSError(f"Chưa tải được {name} từ cả hai nguồn.")


def ensure_data():
    for path, digest in SHA256.items():
        if valid_file(path, digest):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        data = download(path.name, digest)
        # Chỉ thay tệp đích sau khi tải, giải nén và đối chiếu thành công.
        with TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / path.name
            temp.write_bytes(data)
            temp.replace(path)
    print("Đã xác minh 10.000 ảnh kiểm thử và nhãn Fashion-MNIST (ID 0–9999).")


if __name__ == "__main__":
    try:
        ensure_data()
    except OSError as error:
        print(f"Chưa có đủ dữ liệu. {error}")
        print("Kiểm tra kết nối và quyền ghi rồi mở lại 2_Chay_demo.cmd.")
        raise SystemExit(1)
