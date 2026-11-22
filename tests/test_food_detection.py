"""Automatic detection API contract checks with deliberately fake detections.

These tests verify geometry, result association and user confirmation boundaries;
they do not measure detection or classification accuracy.
"""

import base64
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, PropertyMock, patch
import urllib.error
import urllib.request

from PIL import Image
import torch

from foodcal.detection import FoodDetector, select_regions
from foodcal.model import image_transform
from foodcal.regions import validate_regions
from foodcal.web import FoodApp, create_server


def encoded_image(size=(100, 80), orientation=None):
    buffer = io.BytesIO()
    image = Image.new("RGB", size, "red")
    if orientation is None:
        image.save(buffer, format="PNG")
    else:
        exif = Image.Exif()
        exif[274] = orientation
        image.save(buffer, format="JPEG", exif=exif)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def detection(identifier, class_name="waffles", left=.1, right=.7):
    return {"id": identifier, "polygon": [[left, .1], [right, .1], [right, .9], [left, .9]],
            "bbox": [left, .1, right, .9], "detected_class": class_name, "detection_score": .8}


class ProtocolDetector:
    metadata = {"model": "fake-protocol-detector", "scope": "unit_test_only"}

    def __init__(self, regions=(), available=True):
        self.regions = list(regions)
        self.available = available
        self.calls = []

    def detect(self, image):
        self.calls.append((image.size, image.mode))
        return self.regions


class ProtocolClassifier(torch.nn.Module):
    def forward(self, batch):
        output = torch.zeros((len(batch), 10))
        output[:, 0] = 5  # Always pizza, to test classifier/detector disagreement.
        return output


def protocol_app(detector, classifier_ready=True):
    app = FoodApp(checkpoint="models/nonexistent-detection-test.pt", device="cpu", detector=detector)
    if classifier_ready:
        app.model = ProtocolClassifier()
        app.metadata = {"input_size": 224}
        app.transform = image_transform(224)
    return app


class DetectionBoxSelectionTests(unittest.TestCase):
    def test_overlapping_different_foods_survive_but_duplicate_boxes_do_not(self):
        candidates = [
            {"bbox": [.1, .1, .9, .9], "detection_score": .8, "detected_class": "waffles"},
            {"bbox": [.12, .12, .88, .88], "detection_score": .7, "detected_class": "waffles"},
            {"bbox": [.3, .2, .7, .65], "detection_score": .9, "detected_class": "ice_cream"},
        ]
        regions = select_regions(candidates, (200, 200))
        self.assertEqual([region["detected_class"] for region in regions], ["waffles", "ice_cream"])
        self.assertEqual([region["id"] for region in regions], ["auto1", "auto2"])
        self.assertEqual(len(validate_regions(regions, (200, 200))), 2)

    def test_distinct_instances_of_same_food_are_retained(self):
        candidates = [{"bbox": [left, .1, left + .2, .4], "detection_score": .8,
                       "detected_class": "hamburger"} for left in (.1, .6)]
        self.assertEqual(len(select_regions(candidates, (200, 200))), 2)

    def test_clipping_rejection_and_region_limit_match_api_geometry(self):
        candidates = [{"bbox": [-.1, -.1, .4, .4], "detection_score": .8, "detected_class": "pizza"},
                      {"bbox": [.2, .2, .2001, .2001], "detection_score": .9, "detected_class": "waffles"},
                      {"bbox": [.5, .5, .8, .8], "detection_score": float("nan"), "detected_class": "waffles"},
                      {"bbox": [.5, .5, .8, .8], "detection_score": .1, "detected_class": "waffles"},
                      {"bbox": [.5, .5, .8, .8], "detection_score": .9, "detected_class": "unsupported"}]
        result = select_regions(candidates, (200, 200))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["bbox"], [0, 0, .4, .4])
        self.assertEqual(len(validate_regions(result, (200, 200))), 1)
        grid = [{"bbox": [x / 4, y / 4, (x + .8) / 4, (y + .8) / 4],
                 "detection_score": .8, "detected_class": "sushi"}
                for y in range(4) for x in range(4)]
        self.assertEqual(len(select_regions(grid, (400, 400))), 12)

    def test_truncation_counts_all_deduplicated_candidates_before_limit(self):
        grid = [{"bbox": [x / 4, y / 4, (x + .8) / 4, (y + .8) / 4],
                 "detection_score": .8, "detected_class": "sushi"}
                for y in range(4) for x in range(4)]
        result = select_regions(grid + grid[:2], (400, 400), return_summary=True)
        self.assertEqual(result["selection"], {"candidate_count": 16, "returned_count": 12, "truncated": True})
        self.assertEqual(len(result["regions"]), 12)
        for candidates in ([], grid[:12], grid[:5] + grid[:5]):
            result = select_regions(candidates, (400, 400), return_summary=True)
            self.assertFalse(result["selection"]["truncated"])
            self.assertEqual(result["selection"]["candidate_count"], len(result["regions"]))


class DetectorLifecycleTests(unittest.TestCase):
    def test_default_detector_device_remains_cpu_without_eager_model_loading(self):
        with patch("foodcal.model.resolve_device", return_value=torch.device("cpu")) as resolve, \
                patch.object(FoodDetector, "_load") as load:
            app = FoodApp(checkpoint="models/nonexistent-detection-test.pt", device="mps")
            info = app.info()
        resolve.assert_called_once_with("cpu")
        load.assert_not_called()
        self.assertIsNone(app.detector.model)
        self.assertEqual(str(app.detector.device), "cpu")
        self.assertEqual(info["instance"]["requested_device"], "mps")
        self.assertEqual(info["instance"]["requested_detector_device"], "cpu")
        self.assertEqual(info["instance"]["effective_detector_device"], "cpu")

    def test_explicit_and_auto_detector_devices_preserve_requested_and_effective_identity(self):
        for requested, effective in (("cpu", "cpu"), ("mps", "mps"), ("auto", "mps"), ("auto", "cpu")):
            with self.subTest(requested=requested, effective=effective), \
                    patch("foodcal.model.resolve_device", return_value=torch.device(effective)) as resolve, \
                    patch.object(FoodDetector, "_load") as load:
                app = FoodApp(checkpoint="models/nonexistent-detection-test.pt", device="cpu", detector_device=requested)
                info = app.info()
                resolve.assert_called_once_with(requested)
                load.assert_not_called()
                self.assertEqual(str(app.detector.device), effective)
                self.assertEqual(info["instance"]["requested_detector_device"], requested)
                self.assertEqual(info["instance"]["effective_detector_device"], effective)
                self.assertEqual(info["instance"]["requested_device"], "cpu")
                self.assertIsNone(info["instance"]["effective_device"])

    def test_unavailable_requested_detector_device_is_not_silently_replaced(self):
        with patch("foodcal.model.resolve_device", side_effect=ValueError("MPS is not available")), \
                patch("foodcal.detection.FoodDetector") as factory:
            with self.assertRaisesRegex(ValueError, "MPS is not available"):
                FoodApp(checkpoint="models/nonexistent-detection-test.pt", detector_device="mps")
            factory.assert_not_called()

    def test_injected_detector_keeps_its_device_without_resolving_or_loading_another(self):
        for effective in (None, "cpu", torch.device("mps")):
            with self.subTest(effective=effective), patch("foodcal.model.resolve_device") as resolve, \
                    patch("foodcal.detection.FoodDetector") as factory:
                detector = ProtocolDetector()
                if effective is not None:
                    detector.device = effective
                app = FoodApp(checkpoint="models/nonexistent-detection-test.pt", detector=detector, detector_device="auto")
                info = app.info()
                self.assertIs(app.detector, detector)
                self.assertEqual(info["instance"]["requested_detector_device"], "auto")
                self.assertEqual(info["instance"]["effective_detector_device"], str(effective) if effective is not None else None)
                self.assertEqual(detector.calls, [])
                resolve.assert_not_called()
                factory.assert_not_called()

    def test_missing_assets_are_not_reported_as_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = FoodDetector(directory)
            self.assertFalse(detector.available)
            self.assertEqual(detector.state, "not_installed")
            # File presence is explicitly distinct from a successful load.
            for name in ("model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json", "provenance.json"):
                (Path(directory) / name).touch()
            self.assertTrue(detector.available)
            self.assertEqual(detector.state, "unloaded")

    def test_failed_load_is_atomic_visible_and_explicitly_retryable(self):
        detector = FoodDetector()
        model = MagicMock()
        model.to.return_value = model
        model.eval.return_value = model
        processor = MagicMock()
        with patch.object(FoodDetector, "available", new_callable=PropertyMock, return_value=True), \
                patch("transformers.AutoProcessor.from_pretrained", return_value=processor), \
                patch("transformers.AutoModelForZeroShotObjectDetection.from_pretrained", side_effect=[RuntimeError("fixture load failure"), model]) as loader, \
                patch.object(detector, "_infer_candidates", return_value=[]):
            app = protocol_app(detector)
            self.assertEqual(app.info()["detector_state"], "unloaded")
            with self.assertRaisesRegex(RuntimeError, "加载失败"):
                detector.detect(Image.new("RGB", (10, 10)))
            self.assertIsNone(detector.model)
            self.assertIsNone(detector.processor)
            failed = app.info()
            self.assertFalse(failed["detector_ready"])
            self.assertTrue(failed["detector_retryable"])
            self.assertEqual(failed["detector_state"], "failed")
            self.assertTrue(failed["detector_error"])
            self.assertEqual(detector.detect(Image.new("RGB", (10, 10))), [])
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(app.info()["detector_state"], "ready")
            self.assertTrue(app.info()["detector_ready"])
            self.assertFalse(app.info()["detector_retryable"])
            self.assertIsNone(app.info()["detector_error"])

    def test_loading_status_does_not_block_info_and_inference_failure_releases_lock(self):
        detector = FoodDetector()
        started, release = threading.Event(), threading.Event()
        errors = []
        model = MagicMock()
        model.to.return_value = model
        model.eval.return_value = model

        def slow_processor(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise RuntimeError("fixture timed out")
            return MagicMock()

        def run_detection():
            try:
                detector.detect(Image.new("RGB", (10, 10)))
            except RuntimeError as exc:
                errors.append(str(exc))

        with patch.object(FoodDetector, "available", new_callable=PropertyMock, return_value=True), \
                patch("transformers.AutoProcessor.from_pretrained", side_effect=slow_processor), \
                patch("transformers.AutoModelForZeroShotObjectDetection.from_pretrained", return_value=model), \
                patch.object(detector, "_infer_candidates", side_effect=[RuntimeError("fixture inference failure"), []]):
            app = protocol_app(detector)
            thread = threading.Thread(target=run_detection)
            thread.start()
            try:
                self.assertTrue(started.wait(5))
                info = app.info()
                self.assertEqual(info["detector_state"], "loading")
                self.assertFalse(info["detector_ready"])
                self.assertFalse(info["detector_retryable"])
            finally:
                release.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertTrue(errors)
            self.assertEqual(detector.state, "failed")
            self.assertIsNone(detector.model)
            self.assertEqual(detector.detect(Image.new("RGB", (10, 10))), [])
            self.assertEqual(detector.state, "ready")


class DetectionContractTests(unittest.TestCase):
    def test_info_requires_both_models_without_running_detection(self):
        for detector_ready, classifier_ready in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(detector=detector_ready, classifier=classifier_ready):
                detector = ProtocolDetector(available=detector_ready)
                info = protocol_app(detector, classifier_ready).info()
                self.assertEqual(info["detector_ready"], detector_ready and classifier_ready)
                self.assertTrue(info["capabilities"]["automatic_food_detection"])
                self.assertTrue(info["detector_message"])
                self.assertEqual(detector.calls, [])

    def test_instances_keep_detection_class_even_when_local_classifier_disagrees(self):
        detector = ProtocolDetector([detection("first"), detection("second", left=.4, right=.9)])
        result = protocol_app(detector).detect({"image": encoded_image()})
        self.assertEqual([region["id"] for region in result["regions"]], ["first", "second"])
        for region in result["regions"]:
            self.assertEqual(region["suggested_class"], "waffles")
            self.assertEqual(region["detected_class"], "waffles")
            self.assertEqual(region["predictions"][0]["class_name"], "pizza")
            self.assertEqual(len(region["predictions"]), 3)
            self.assertTrue(region["needs_review"])
            self.assertEqual(region["review_reason"], "detector_classifier_disagreement")
            self.assertNotIn("confirmed", region)
            self.assertNotIn("grams", region)
        self.assertTrue(result["warnings"])
        self.assertEqual(result["detector"]["model"], "fake-protocol-detector")
        self.assertEqual(result["detector"]["region_type"], "bounding_box")

    def test_matching_predictions_do_not_report_a_disagreement(self):
        detector = ProtocolDetector([detection("first", class_name="pizza")])
        result = protocol_app(detector).detect({"image": encoded_image()})
        self.assertFalse(result["regions"][0]["needs_review"])
        self.assertIsNone(result["regions"][0]["review_reason"])

    def test_selection_summary_and_truncation_warning_reach_api(self):
        detector = ProtocolDetector()
        detector.detect_with_summary = lambda image: {
            "regions": [detection("first")],
            "selection": {"candidate_count": 16, "returned_count": 1, "truncated": True}}
        result = protocol_app(detector).detect({"image": encoded_image()})
        self.assertEqual(result["selection"]["candidate_count"], 16)
        self.assertTrue(any("仅显示" in warning and "16" in warning for warning in result["warnings"]))
        detector.detect_with_summary = lambda image: {
            "regions": [], "selection": {"candidate_count": 1, "returned_count": 1, "truncated": False}}
        with self.assertRaisesRegex(RuntimeError, "候选数量"):
            protocol_app(detector).detect({"image": encoded_image()})

    def test_empty_detections_never_create_whole_image_fallback(self):
        app = protocol_app(ProtocolDetector())
        with patch.object(app, "_classify_images") as classify:
            result = app.detect({"image": encoded_image()})
        classify.assert_not_called()
        self.assertEqual(result["regions"], [])
        self.assertIn("未检出", result["note"])

    def test_exif_orientation_is_corrected_before_detection_and_crop(self):
        detector = ProtocolDetector([detection("first")])
        protocol_app(detector).detect({"image": encoded_image((80, 40), orientation=6)})
        self.assertEqual(detector.calls, [((40, 80), "RGB")])

    def test_missing_models_never_generate_predictions(self):
        for detector_ready, classifier_ready in ((False, True), (True, False)):
            detector = ProtocolDetector([detection("first")], available=detector_ready)
            with self.subTest(detector=detector_ready), self.assertRaises(RuntimeError):
                protocol_app(detector, classifier_ready).detect({"image": encoded_image()})
            self.assertEqual(detector.calls, [])

    def test_invalid_detector_output_is_not_sent_to_classifier(self):
        original = detection("first")
        cases = [[{**original, "detected_class": "not_in_ten_classes"}],
                 [{**original, "detection_score": float("nan")}],
                 [{**original, "detection_score": True}],
                 [{**original, "polygon": [[0, 0], [1, 1]]}],
                 [original, original], [original] * 13]
        for regions in cases:
            app = protocol_app(ProtocolDetector(regions))
            with self.subTest(regions=regions), patch.object(app, "_classify_images") as classify:
                with self.assertRaisesRegex(RuntimeError, "无效区域"):
                    app.detect({"image": encoded_image()})
                classify.assert_not_called()

    def test_detection_reuses_upload_size_limit(self):
        detector = ProtocolDetector([detection("first")])
        with self.assertRaisesRegex(ValueError, "8MB"):
            protocol_app(detector).detect({"image": base64.b64encode(b"x" * 8_000_001).decode("ascii")})
        self.assertEqual(detector.calls, [])

    def test_http_detection_requires_token_and_handles_unavailable_model(self):
        detector = ProtocolDetector([detection("first")])
        server = create_server(protocol_app(detector), 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/api/info") as response:
                info = json.load(response)

            def request(payload, token=info["token"]):
                return urllib.request.Request(url + "/api/detect", data=json.dumps(payload).encode(),
                                              headers={"X-Food-Token": token})

            with urllib.request.urlopen(request({"image": encoded_image()})) as response:
                self.assertEqual(json.load(response)["regions"][0]["suggested_class"], "waffles")
            for req, status in ((request({"image": encoded_image()}, "wrong"), 403),
                                (request({"image": "not-base64"}), 400)):
                with self.subTest(status=status), self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(req)
                self.assertEqual(error.exception.code, status)
            detector.available = False
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request({"image": encoded_image()}))
            self.assertEqual(error.exception.code, 503)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
