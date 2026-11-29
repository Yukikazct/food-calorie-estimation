from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zlib import crc32

from PIL import Image

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_dfood_energy_public import verified_photo


class PublicFoodSourceTests(unittest.TestCase):
    def test_official_png_member_can_have_jpeg_bytes(self):
        stream = BytesIO()
        Image.new("RGB", (16, 16), (120, 80, 40)).save(stream, format="JPEG")
        payload = stream.getvalue()
        entry = SimpleNamespace(file_size=len(payload), CRC=crc32(payload))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "000548.png"
            path.write_bytes(payload)
            digest, pixel_digest, fingerprint = verified_photo(path, entry, b"", 0, offline=True)
        self.assertEqual(digest, sha256(payload).hexdigest())
        self.assertEqual(len(pixel_digest), 64)
        self.assertIsInstance(fingerprint, int)
