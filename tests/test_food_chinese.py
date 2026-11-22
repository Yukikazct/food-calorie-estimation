"""Chinese model contracts on artificial fixtures, never accuracy evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch, PropertyMock

from PIL import Image
import torch

from foodcal.chinese import ChineseFoodClassifier, LABELS, MODEL_ID, REVISION, validate_config


def configuration(integer_keys=False):
    return {"model_type": "resnet", "architectures": ["ResNetForImageClassification"],
            "id2label": {(index if integer_keys else str(index)): label
                         for index, (label, _) in enumerate(LABELS)}}


class Batch(dict):
    def to(self, device):
        return self


class Processor:
    def __init__(self):
        self.images = None

    def __call__(self, *, images, return_tensors):
        self.images = images
        return Batch(pixel_values=torch.zeros((len(images), 3, 16, 16)))


class Classifier(torch.nn.Module):
    def __init__(self, bad_shape=False):
        super().__init__()
        self.config = SimpleNamespace(to_dict=lambda: configuration(integer_keys=True))
        self.bad_shape = bad_shape

    def forward(self, pixel_values):
        logits = torch.zeros((len(pixel_values), 3 if self.bad_shape else 114))
        if not self.bad_shape:
            logits[:, 6] = 8
            logits[:, 7] = 7
            logits[:, 50] = 6
        return SimpleNamespace(logits=logits)


class ChineseFoodTests(unittest.TestCase):
    def test_stable_indices_keep_duplicate_english_labels_and_no_nutrition_claim(self):
        classifier = ChineseFoodClassifier()
        classes = classifier.classes
        self.assertEqual(len(classes), 114)
        self.assertEqual(len({row["id"] for row in classes}), 114)
        self.assertEqual(classes[6]["name_en"], classes[7]["name_en"])
        self.assertNotEqual(classes[6]["id"], classes[7]["id"])
        self.assertEqual(classes[50]["name"], "西红柿炒鸡蛋")
        self.assertTrue(all(row["nutrition_ready"] is False for row in classes))
        classes[0]["name"] = "mutated"
        self.assertEqual(classifier.classes[0]["name"], "麻婆豆腐")
        self.assertFalse(classifier.metadata["project_training"])
        self.assertEqual(classifier.metadata["weights_source"], "external_supervised_classifier")
        self.assertFalse(classifier.metadata["upstream_reported_metrics"]["independently_verified"])

    def test_configuration_rejects_changed_order_missing_or_extra_classes(self):
        validate_config(configuration())
        validate_config(configuration(integer_keys=True))
        for mutate in (lambda config: config["id2label"].update({"0": "wrong"}),
                       lambda config: config["id2label"].pop("113"),
                       lambda config: config.update(model_type="other")):
            config = configuration()
            mutate(config)
            with self.assertRaisesRegex(ValueError, "输出索引"):
                validate_config(config)

    def test_missing_model_never_generates_candidates_and_empty_batch_does_not_load(self):
        with tempfile.TemporaryDirectory() as directory:
            classifier = ChineseFoodClassifier(directory)
            self.assertFalse(classifier.available)
            self.assertEqual(classifier.state, "not_installed")
            self.assertEqual(classifier.predict([]), [])
            with self.assertRaises(RuntimeError):
                classifier.predict([Image.new("RGB", (16, 16))])
            self.assertIsNone(classifier.model)
            self.assertIsNotNone(classifier.load_error)

    def test_lazy_loading_local_only_safetensors_and_rgb_candidates(self):
        classifier, processor, model = ChineseFoodClassifier(), Processor(), Classifier()
        self.assertIsNone(classifier.model)
        with patch.object(ChineseFoodClassifier, "_verify_assets") as verify, \
                patch("transformers.AutoImageProcessor.from_pretrained", return_value=processor) as load_processor, \
                patch("transformers.AutoModelForImageClassification.from_pretrained", return_value=model) as load_model:
            rows = classifier.predict([Image.new("L", (32, 24)), Image.new("RGBA", (24, 32))])
            self.assertEqual([row["class_name"] for row in rows[0]], ["chinese_006", "chinese_007", "chinese_050"])
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(0 <= row["probability"] <= 1 for row in rows[0]))
            self.assertTrue(all(image.mode == "RGB" for image in processor.images))
            classifier.predict([Image.new("RGB", (16, 16))])
        verify.assert_called_once()
        load_processor.assert_called_once_with(classifier.model_dir, local_files_only=True, use_fast=False)
        load_model.assert_called_once_with(classifier.model_dir, local_files_only=True, use_safetensors=True)
        self.assertEqual(classifier._state, "ready")
        self.assertIsNone(classifier.load_error)

    def test_failed_load_is_atomic_and_next_explicit_call_retries(self):
        classifier, processor = ChineseFoodClassifier(), Processor()
        with patch.object(ChineseFoodClassifier, "_verify_assets"), \
                patch.object(ChineseFoodClassifier, "available", new_callable=PropertyMock, return_value=True), \
                patch("transformers.AutoImageProcessor.from_pretrained", return_value=processor), \
                patch("transformers.AutoModelForImageClassification.from_pretrained",
                      side_effect=[RuntimeError("artificial load failure"), Classifier()]) as loader:
            with self.assertRaises(RuntimeError):
                classifier.predict([Image.new("RGB", (16, 16))])
            self.assertEqual(classifier.state, "failed")
            self.assertIsNone(classifier.model)
            self.assertIsNone(classifier.processor)
            self.assertIsNotNone(classifier.load_error)
            self.assertEqual(len(classifier.predict([Image.new("RGB", (16, 16))])), 1)
            self.assertEqual(classifier.state, "ready")
            self.assertIsNone(classifier.load_error)
            self.assertEqual(loader.call_count, 2)

    def test_invalid_output_is_not_exposed_and_model_can_be_reloaded(self):
        classifier = ChineseFoodClassifier()
        with patch.object(ChineseFoodClassifier, "_verify_assets"), \
                patch("transformers.AutoImageProcessor.from_pretrained", return_value=Processor()), \
                patch("transformers.AutoModelForImageClassification.from_pretrained",
                      side_effect=[Classifier(bad_shape=True), Classifier()]):
            with self.assertRaisesRegex(RuntimeError, "未完成"):
                classifier.predict([Image.new("RGB", (16, 16))])
            self.assertIsNone(classifier.model)
            self.assertEqual(len(classifier.predict([Image.new("RGB", (16, 16))])[0]), 3)

    def test_invalid_inputs_fail_before_loading(self):
        classifier = ChineseFoodClassifier()
        with patch.object(classifier, "_load") as load:
            for images in (None, (Image.new("RGB", (16, 16)),), ["not an image"],
                           [Image.new("RGB", (16, 16))] * 13):
                with self.assertRaises(ValueError):
                    classifier.predict(images)
        load.assert_not_called()

    def test_pinned_assets_and_provenance_are_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            content = json.dumps(configuration()).encode()
            (folder / "config.json").write_bytes(content)
            (folder / "model.safetensors").write_bytes(b"not real weights")
            provenance = {"model_id": MODEL_ID, "revision": REVISION}
            (folder / "provenance.json").write_text(json.dumps(provenance))
            files = {name: ((folder / name).stat().st_size, hashlib.sha256((folder / name).read_bytes()).hexdigest())
                     for name in ("config.json", "model.safetensors")}
            classifier = ChineseFoodClassifier(folder)
            with patch("foodcal.chinese.FILES", files):
                classifier._verify_assets()
                provenance["revision"] = "changed"
                (folder / "provenance.json").write_text(json.dumps(provenance))
                with self.assertRaisesRegex(ValueError, "版本"):
                    classifier._verify_assets()
                (folder / "model.safetensors").write_bytes(b"tampered weights")
                with self.assertRaisesRegex(ValueError, "校验失败"):
                    classifier._verify_assets()


class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "scripts/download_chinese_food_model.py"
        spec = importlib.util.spec_from_file_location("download_chinese_food_model_test", source)
        cls.downloader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.downloader)

    def test_invalid_existing_asset_is_preserved_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "config.json"
            target.write_bytes(b"bad existing asset")
            with patch.object(self.downloader.requests, "get") as get:
                with self.assertRaisesRegex(ValueError, "preserved"):
                    self.downloader.download_assets(directory)
            get.assert_not_called()
            self.assertEqual(target.read_bytes(), b"bad existing asset")

    def test_unapproved_endpoint_is_rejected_without_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "absent"
            with self.assertRaises(ValueError):
                self.downloader.download_assets(target, "https://unapproved.invalid")
            self.assertFalse(target.exists())

    def fixture_files(self):
        contents = {"config.json": json.dumps(configuration()).encode(), "model.safetensors": b"weights"}
        files = {name: (len(raw), hashlib.sha256(raw).hexdigest()) for name, raw in contents.items()}
        return contents, files

    def response(self, raw, status=200, content_range=None):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status_code = status
        response.headers = {"Content-Range": content_range} if content_range else {}
        response.iter_content.return_value = [raw]
        return response

    def test_valid_resume_publishes_only_verified_files_and_provenance(self):
        contents, files = self.fixture_files()
        session = MagicMock()
        session.get.side_effect = [self.response(contents["config.json"]),
                                   self.response(b"ights", 206, "bytes 2-6/7")]
        with tempfile.TemporaryDirectory() as directory, patch.object(self.downloader, "FILES", files):
            folder = Path(directory)
            (folder / "model.safetensors.part").write_bytes(b"we")
            result = self.downloader.download_assets(folder, session=session)
            self.assertEqual((folder / "model.safetensors").read_bytes(), b"weights")
            self.assertFalse((folder / "model.safetensors.part").exists())
            self.assertTrue((folder / "provenance.json").is_file())
            self.assertEqual(result["revision"], REVISION)
            self.assertEqual(session.get.call_args_list[1].kwargs["headers"], {"Range": "bytes=2-"})
            self.assertEqual(result["files"][1]["sha256"], hashlib.sha256(b"weights").hexdigest())

    def test_corrupt_payload_stays_partial_without_ready_provenance(self):
        contents, files = self.fixture_files()
        session = MagicMock()
        session.get.side_effect = [self.response(contents["config.json"]), self.response(b"WEIGHTS")]
        with tempfile.TemporaryDirectory() as directory, patch.object(self.downloader, "FILES", files):
            folder = Path(directory)
            with self.assertRaisesRegex(ValueError, "failed pinned verification"):
                self.downloader.download_assets(folder, session=session)
            self.assertEqual((folder / "model.safetensors.part").read_bytes(), b"WEIGHTS")
            self.assertFalse((folder / "model.safetensors").exists())
            self.assertFalse((folder / "provenance.json").exists())

    def test_invalid_resume_range_preserves_existing_partial(self):
        contents, files = self.fixture_files()
        session = MagicMock()
        session.get.side_effect = [self.response(contents["config.json"]),
                                   self.response(b"ights", 206, "bytes 3-7/8")]
        with tempfile.TemporaryDirectory() as directory, patch.object(self.downloader, "FILES", files):
            folder = Path(directory)
            (folder / "model.safetensors.part").write_bytes(b"we")
            with self.assertRaisesRegex(ValueError, "invalid resume range"):
                self.downloader.download_assets(folder, session=session)
            self.assertEqual((folder / "model.safetensors.part").read_bytes(), b"we")
            self.assertFalse((folder / "model.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
