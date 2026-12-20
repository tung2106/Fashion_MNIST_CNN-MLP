"""Kiểm tra tải và sửa dữ liệu trong thư mục tạm, không cần Internet."""

import gzip
import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data import tai_du_lieu_demo as demo


def response(data):
    return io.BytesIO(gzip.compress(data))


class TestDemoData(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.images = Path(folder) / demo.IMAGES.name
        self.labels = Path(folder) / demo.LABELS.name
        expected = {
            self.images: hashlib.sha256(b"images").hexdigest(),
            self.labels: hashlib.sha256(b"labels").hexdigest(),
        }
        self.enterContext(patch.object(demo, "SHA256", expected))
        self.request = self.enterContext(patch.object(demo, "urlopen"))

    def test_first_install_then_offline(self):
        self.request.side_effect = [response(b"images"), response(b"labels")]
        demo.ensure_data()
        self.assertEqual(self.images.read_bytes(), b"images")
        self.assertEqual(self.labels.read_bytes(), b"labels")
        self.request.reset_mock()
        demo.ensure_data()
        self.request.assert_not_called()

    def test_repair_only_bad_file_from_backup(self):
        self.images.write_bytes(b"images")
        self.labels.write_bytes(b"broken")
        self.request.side_effect = [response(b"wrong"), response(b"labels")]
        demo.ensure_data()
        urls = [call.args[0] for call in self.request.call_args_list]
        self.assertEqual(urls, [s + self.labels.name + ".gz" for s in demo.SOURCES])
        self.assertEqual(self.labels.read_bytes(), b"labels")

    def test_interruption_keeps_original_file(self):
        self.images.write_bytes(b"original")
        self.request.side_effect = [TimeoutError(), io.BytesIO(b"not gzip")]
        with self.assertRaises(OSError):
            demo.ensure_data()
        self.assertEqual(self.images.read_bytes(), b"original")
        self.assertFalse(self.labels.exists())
