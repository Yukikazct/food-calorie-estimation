"""CLI data-governance contracts on temporary artificial fixtures, no inference."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_food_annotations import fixture

ROOT = Path(__file__).resolve().parents[1]


class AnnotationCommandTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="annotation-command-test-", dir=ROOT / "data/processed")
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)
        self.runs = tempfile.TemporaryDirectory(prefix="annotation-command-test-", dir=ROOT / "runs")
        self.addCleanup(self.runs.cleanup)
        (self.root / "images").mkdir(); (self.root / "annotations").mkdir()
        raw, self.doc = fixture()
        (self.root / "images/fixture.png").write_bytes(raw)
        self.annotation = self.root / "annotations/fixture.json"
        self.annotation.write_text(json.dumps(self.doc))
        self.original = self.root / "original_manifest.csv"
        with self.original.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sha256", "split"])
            writer.writeheader(); writer.writerow({"sha256": self.doc["image"]["sha256"], "split": "val"})
        config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
        config["data"]["manifest"] = str(self.original)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(config))

    def run_script(self, script, *args):
        return subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / script), *map(str, args)],
                              cwd=ROOT, encoding="utf-8", capture_output=True, timeout=20)

    def prepare(self):
        return self.run_script("prepare_food_annotations.py", "--annotations", self.root / "annotations",
                               "--images", self.root / "images", "--output", self.root / "prepared", "--config", self.config)

    def evaluate(self):
        return self.run_script("evaluate_food_detection.py", "--manifest", self.root / "prepared/manifest.json",
                               "--output", Path(self.runs.name) / "evaluation", "--config", self.config, "--device", "cpu")

    def test_draft_is_rejected_without_creating_evaluation_dataset(self):
        doc = deepcopy(self.doc); doc["review"]["complete"] = False
        self.annotation.write_text(json.dumps(doc))
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0); self.assertIn("草稿", result.stderr)
        self.assertFalse((self.root / "prepared").exists())

    def test_original_split_cannot_be_reassigned(self):
        doc = deepcopy(self.doc); doc["source"]["split"] = "train"
        self.annotation.write_text(json.dumps(doc))
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0); self.assertIn("原始派生划分", result.stderr)

    def test_changed_original_manifest_fails_before_model_loading(self):
        result = self.prepare(); self.assertEqual(result.returncode, 0, result.stderr)
        self.original.write_text(self.original.read_text() + "\n")
        result = self.evaluate()
        self.assertNotEqual(result.returncode, 0); self.assertIn("missing or changed", result.stderr)
        self.assertFalse((Path(self.runs.name) / "evaluation").exists())

    def test_changed_review_record_fails_before_model_loading(self):
        result = self.prepare(); self.assertEqual(result.returncode, 0, result.stderr)
        self.annotation.write_text(self.annotation.read_text() + "\n")
        result = self.evaluate()
        self.assertNotEqual(result.returncode, 0); self.assertIn("changed after manifest", result.stderr)
        self.assertFalse((Path(self.runs.name) / "evaluation").exists())


if __name__ == "__main__":
    unittest.main()
