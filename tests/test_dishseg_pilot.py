import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.evaluate_dishseg_pilot import match_boxes, score
from scripts.prepare_dishseg_pilot import OTHER, annotations_for_image, assign_groups, read_tar_range, training_labels, yolo_box


class DishSegDataTests(unittest.TestCase):
    def test_range_skips_partial_header_unknown_names_links_and_truncated_members(self):
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as writer:
            for name in ("images/train.jpg", "images/test.jpg", "somewhere/train.jpg", "images/truncated.jpg"):
                info = tarfile.TarInfo(name)
                info.size = 10
                writer.addfile(info, io.BytesIO(b"annotation"))
            info = tarfile.TarInfo("images/linked.jpg")
            info.type = tarfile.SYMTYPE
            info.linkname = "images/train.jpg"
            writer.addfile(info)
        content = archive.getvalue()
        with tempfile.TemporaryDirectory() as temp:
            chunk = Path(temp) / "range.tar"
            chunk.write_bytes(bytes(512) + content[:3584 + 6])
            self.assertEqual(list(read_tar_range(chunk, {"train.jpg", "truncated.jpg"})), [("train.jpg", b"annotation")])
            chunk.write_bytes(content)
            self.assertEqual(list(read_tar_range(chunk, {"linked.jpg"})), [])

    def test_boxes_keep_source_name_and_yolo_center_transform(self):
        source = [{"category_id": 0, "bbox": [50, 25, 100, 50], "iscrowd": 0, "ignore": 0}]
        actual = annotations_for_image(source, {0: "Staple-Rice"}, (200, 100))
        self.assertEqual(actual, [{"bbox": [.25, .25, .75, .75], "source_label": "Staple-Rice"}])
        self.assertEqual(yolo_box(actual[0]["bbox"]), (.5, .5, .5, .5))
        self.assertEqual(annotations_for_image([{**source[0], "ignore": 1}], {0: "Staple-Rice"}, (200, 100)), [])
        self.assertEqual(annotations_for_image([{**source[0], "bbox": [50, 25, 300, 50]}], {0: "Staple-Rice"}, (200, 100)), [])

    def test_group_holdout_is_stable_and_uses_whole_prefixes(self):
        rows = [{"group": f"group{index}"} for index in range(8) for _ in range(5)]
        chosen = assign_groups(rows)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(chosen, assign_groups(list(reversed(rows))))
        self.assertEqual(sum(row["group"] in chosen for row in rows), 10)
        with self.assertRaises(ValueError):
            assign_groups(rows[:5])

    def test_label_selection_ignores_validation_and_groups_singletons(self):
        objects = ([{"source_label": "Staple-Rice"}] * 7
                   + [{"source_label": "Soup-Other"}] * 8)
        rows = [{"group": group, "split": "train", "objects": objects} for group in ("first", "second")]
        rows.append({"group": "first", "split": "train", "objects": [{"source_label": "train_only_group"}] * 50})
        rows.extend({"group": group, "split": "val", "objects": [{"source_label": "val_only"}] * 90}
                    for group in ("third", "fourth"))
        self.assertEqual(training_labels(rows), ["Staple-Rice", OTHER])


class DishSegMetricTests(unittest.TestCase):
    def test_duplicate_counts_once_and_class_agreement_is_optional(self):
        targets = [{"bbox": [.2, .2, .8, .8], "class_id": 0}]
        predictions = [{**targets[0], "score": .8}, {**targets[0], "score": .9, "class_id": 1}]
        self.assertEqual(match_boxes(predictions, targets), {0: 1})
        self.assertEqual(match_boxes(predictions, targets, by_class=True), {0: 0})

    def test_named_metrics_do_not_treat_catchall_as_recognized_dish(self):
        targets = [{"bbox": [.2, .2, .7, .8], "class_id": 0}, {"bbox": [.5, .2, .9, .8], "class_id": 2}]
        predictions = [{**target, "score": .95, "class_id": 2} for target in targets]
        report = score([{"objects": targets, "predictions": predictions}], ["rice", "corn", OTHER], True)
        self.assertEqual(report["localization"]["recall"], 1.)
        self.assertEqual(report["overlap_targets"], 2)
        self.assertEqual(report["overlap_box_recall"], 1.)
        self.assertEqual(report["named_only"]["recall"], 0.)
        self.assertIsNone(report["per_label"]["corn"]["recall"])
