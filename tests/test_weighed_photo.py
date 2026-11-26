"""Artificial scale and image fixtures for the local weighed-photo contract."""

import base64
from copy import deepcopy
import io
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from foodcal.annotations import image_identity
from foodcal.web import FoodApp, create_server
from foodcal.weighed_photo import validate_weighed_photo


ENTRIES = {"dfood_000": {"name_zh": "米饭"}}


def reading(before, after):
    return {"before_grams": before, "after_grams": after}


def fixture():
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (100, 80), "red").save(buffer, "JPEG", exif=exif)
    image = buffer.getvalue()
    return image, {
        "schema_version": 1, "kind": "foodcal_weighed_photo", "attested": True,
        "image": image_identity(image, "fixture.jpg"),
        "source": {"dataset": "test fixture", "reference": "synthetic JPEG", "group_id": "test-meal",
                   "permission": "fixture only", "domain": "other", "split": "unassigned"},
        "portions": [{"id": "item-1", "class_name": "dfood_000", "name": "ignored client name", "grams": 180.35,
                      "regions": [{"id": "region-1", "polygon": [[.1, .1], [.6, .1], [.6, .6], [.1, .6]],
                                   "occlusion": "partial", "bbox": [0, 0, 1, 1]}],
                      "measurement": {"method": "plate_scale_add",
                                      "readings": [reading(101.23, 181.55), reading(190.44, 290.47)]}}],
    }


class WeighedPhotoTests(unittest.TestCase):
    def test_canonical_name_bbox_and_exif_dimensions_with_exact_accumulation(self):
        raw, document = fixture()
        validated = validate_weighed_photo(document, ENTRIES, raw)
        self.assertEqual((validated["image"]["width"], validated["image"]["height"]), (80, 100))
        self.assertEqual(validated["source"]["participant_id"], "")
        portion = validated["portions"][0]
        self.assertEqual((portion["name"], portion["grams"]), ("米饭", 180.35))
        self.assertEqual(portion["measurement"]["readings"], document["portions"][0]["measurement"]["readings"])
        self.assertEqual(portion["regions"][0]["bbox"], [.1, .1, .6, .6])
        self.assertEqual(document["portions"][0]["regions"][0]["bbox"], [0, 0, 1, 1])
        self.assertNotIn("label_status", validated)

    def test_scale_remove_and_container_gross_minus_tare(self):
        for method, readings in (("plate_scale_remove", [reading(600, 419.65)]),
                                 ("scale_container", [reading(320.15, 500.5)])):
            with self.subTest(method=method):
                raw, document = fixture()
                document["portions"][0]["measurement"] = {"method": method, "readings": readings}
                self.assertEqual(validate_weighed_photo(document, ENTRIES, raw)["portions"][0]["grams"], 180.35)

    def test_invalid_readings_and_mismatched_declared_net_weight(self):
        for invalid_reading in (reading(0, 180.351), reading(-1, 179.35), reading(181, .65), reading(500, 500),
                                reading(float("nan"), 180.35), reading(10, float("inf")), reading(False, 180.35),
                                reading(0, 5000.01)):
            with self.subTest(reading=invalid_reading):
                raw, document = fixture()
                document["portions"][0]["measurement"]["readings"] = [invalid_reading]
                with self.assertRaises(ValueError):
                    validate_weighed_photo(document, ENTRIES, raw)
        raw, document = fixture()
        document["portions"][0]["grams"] = 180.34
        with self.assertRaisesRegex(ValueError, "复算结果不一致"):
            validate_weighed_photo(document, ENTRIES, raw)

    def test_record_requires_attestation_source_class_and_unique_regions(self):
        raw, valid = fixture()
        for parent, field, value in ((None, "attested", 1), ("source", "permission", " "),
                                     ("source", "split", "holdout"), ("image", "width", 100)):
            with self.subTest(field=field):
                invalid = deepcopy(valid)
                record = invalid[parent] if parent is not None else invalid
                record[field] = value
                with self.assertRaises(ValueError):
                    validate_weighed_photo(invalid, ENTRIES, raw)
        portion = deepcopy(valid["portions"][0])
        valid["portions"].append({**portion, "id": "item-2"})
        with self.assertRaisesRegex(ValueError, "同一可见区域"):
            validate_weighed_photo(valid, ENTRIES, raw)
        valid["portions"].pop()
        valid["portions"][0]["class_name"] = "open_food_unknown"
        with self.assertRaisesRegex(ValueError, "菜品条目"):
            validate_weighed_photo(valid, ENTRIES, raw)

    def test_local_route_checks_token_and_image_sha(self):
        raw, document = fixture()
        payload = {"image": base64.b64encode(raw).decode(), "record": document}
        app = FoodApp(checkpoint="models/nonexistent-weighed-photo-test.pt")
        with create_server(app, 0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(url + "/api/info", timeout=5) as response:
                    token = json.load(response)["token"]

                def request(data, session=token):
                    return Request(url + "/api/weighed-photo/validate", data=json.dumps(data).encode(),
                                   headers={"X-Food-Token": session})

                with urlopen(request(payload), timeout=5) as response:
                    result = json.load(response)["record"]
                self.assertEqual(result["image"], document["image"])
                self.assertEqual(result["portions"][0]["name"], "米饭")

                changed = deepcopy(payload)
                changed["record"]["image"]["sha256"] = "0" * 64
                for req, status in ((request(payload, ""), 403), (request(changed), 400),
                                    (request({**payload, "image": "invalid-base64"}), 400)):
                    with self.subTest(status=status), self.assertRaises(HTTPError) as caught:
                        urlopen(req, timeout=5)
                    self.assertEqual(caught.exception.code, status)
            finally:
                server.shutdown()
                thread.join(timeout=2)
