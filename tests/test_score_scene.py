"""Small raster fixtures verify scoring mechanics, not real research performance."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

import numpy as np
import rasterio
from rasterio.transform import from_origin
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.evaluation.score_scene import main, score_scene


class ScoreSceneTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.transform = from_origin(72, 35, 0.01, 0.01)
        self.prob = self.write("prob.tif", [[[.9, .7], [.2, .1]], [[.1, .3], [.8, .9]]])
        self.labels = self.write("labels.tif", [[1, 0], [1, 0]])

    def write(self, name, data, *, nodata=-9999, transform=None, crs="EPSG:4326", mask=None):
        data = np.asarray(data, dtype="float32")
        if data.ndim == 2:
            data = data[None]
        path = self.root / name
        with rasterio.open(path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
                           count=data.shape[0], dtype="float32", crs=crs,
                           transform=transform if transform is not None else self.transform,
                           nodata=nodata) as dst:
            dst.write(data)
            if mask is not None:
                dst.write_mask(np.asarray(mask, dtype="uint8"))
        return path

    def test_metrics_match_known_values_and_single_task(self):
        result = score_scene(self.prob, flood_label_path=self.labels)
        self.assertEqual(set(result["tasks"]), {"flood"})
        metrics = result["tasks"]["flood"]
        self.assertEqual([metrics[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 1, 1])
        self.assertAlmostEqual(metrics["iou"], 1 / 3)
        self.assertAlmostEqual(metrics["f1"], .5)
        self.assertEqual(metrics["valid_pixels"], 4)
        truth = np.array([1, 0, 1, 0])
        prob = np.array([.9, .7, .2, .1], dtype="float32")
        self.assertAlmostEqual(metrics["pr_auc"], average_precision_score(truth, prob))
        self.assertAlmostEqual(metrics["roc_auc"], roc_auc_score(truth, prob))
        self.assertAlmostEqual(metrics["brier_score"], brier_score_loss(truth, prob))

    def test_both_heads_keep_separate_masks(self):
        prob = self.write("masked-prob.tif", [[[-9999, .7], [.2, .1]], [[.1, .3], [.8, .9]]])
        result = score_scene(prob, flood_label_path=self.labels, landslide_label_path=self.labels)
        self.assertEqual(result["tasks"]["flood"]["valid_pixels"], 3)
        self.assertEqual(result["tasks"]["landslide"]["valid_pixels"], 4)
        self.assertEqual(result["tasks"]["landslide"]["prediction_band"], 2)

    def test_masks_nodata_nonfinite_and_out_of_range(self):
        prob = self.write("invalid.tif", [[[.8, float("nan"), 1.2, -9999, .1, .1, .2]], [[.2] * 7]])
        labels = self.write("partial.tif", [[1, 0, 0, 0, -9999, float("inf"), 0]])
        metrics = score_scene(prob, flood_label_path=labels)["tasks"]["flood"]
        self.assertEqual(metrics["valid_pixels"], 2)
        self.assertEqual(metrics["excluded_pixels"], 5)
        self.assertEqual(metrics["positive_pixels"], 1)

    def test_dataset_mask_applies(self):
        labels = self.write("mask.tif", [[1, 0], [1, 0]], mask=[[255, 0], [255, 255]])
        self.assertEqual(score_scene(self.prob, flood_label_path=labels)["tasks"]["flood"]["valid_pixels"], 3)

    def test_grid_mismatches_rejected(self):
        for name, kwargs in (
            ("crs", {"crs": "EPSG:3857"}),
            ("missing-crs", {"crs": None}),
            ("transform", {"transform": from_origin(72.005, 35, .01, .01)}),
            ("size", {}),
        ):
            with self.subTest(name=name):
                labels = self.write(name + ".tif", [[0]] if name == "size" else [[1, 0], [1, 0]], **kwargs)
                with self.assertRaisesRegex(ValueError, "grid|CRS"):
                    score_scene(self.prob, flood_label_path=labels)

    def test_nonbinary_labels_are_rejected(self):
        for value in (2, 255, .5, -1):
            with self.subTest(value=value):
                labels = self.write("nonbinary.tif", [[1, value], [0, 0]])
                with self.assertRaisesRegex(ValueError, "binary"):
                    score_scene(self.prob, flood_label_path=labels)

    def test_missing_task_wrong_band_counts_empty_intersection_and_threshold(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            score_scene(self.prob)
        with self.assertRaisesRegex(ValueError, "2 bands"):
            score_scene(self.labels, flood_label_path=self.labels)
        with self.assertRaisesRegex(ValueError, "one band"):
            score_scene(self.prob, flood_label_path=self.prob)
        labels = self.write("empty.tif", [[-9999, -9999], [-9999, -9999]])
        with self.assertRaisesRegex(ValueError, "no valid"):
            score_scene(self.prob, flood_label_path=labels)
        for threshold in (-.1, 1.1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                score_scene(self.prob, flood_label_path=self.labels, threshold=threshold)

    def test_single_class_metrics_are_explicit_and_strict_json(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for value in (0, 1):
                labels = self.write("single.tif", [[value] * 2] * 2)
                result = score_scene(self.prob, landslide_label_path=labels)
                metric = result["tasks"]["landslide"]
                self.assertTrue(metric["single_class_labels"])
                self.assertIsNone(metric["roc_auc"])
                self.assertEqual(metric["pr_auc"], float(value))
                json.dumps(result, allow_nan=False)
        self.assertFalse(caught)

    def test_cli_writes_json_and_reports_invalid_inputs(self):
        output = self.root / "report" / "scores.json"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["--prediction", str(self.prob), "--flood-label", str(self.labels),
                                   "--output", str(output), "--threshold", "0.7"]), 0)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result, json.loads(stdout.getvalue()))
        self.assertEqual(result["threshold"], .7)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main(["--prediction", str(self.prob)])
        self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
