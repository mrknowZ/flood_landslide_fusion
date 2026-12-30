import unittest

import numpy as np
from sklearn.metrics import average_precision_score

from src.training.swat_blocks import weighted_ap
from src.training.swat_paper import metrics, rankings


class PaperTests(unittest.TestCase):
    def test_top_fraction(self):
        row = metrics(np.array([0, 1, 1, 0]), np.array([.8, .9, .1, .2]), .5)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 1, 1))
        self.assertEqual(row["f1"], .5)
        self.assertAlmostEqual(row["iou"], 1/3)

    def test_undefined_and_missing(self):
        for y, x in [([0, 0], [1, 2]), ([1, 0], [np.nan, 1]), ([1, 255], [0, 1])]:
            with self.assertRaises(ValueError):
                metrics(np.array(y), np.array(x), .02)

    def test_weighted_ties_and_empty_blocks(self):
        y = np.array([1, 0, 1, 0, 1])
        scores = np.array([.2, .8, .9, .2, .8])
        w = np.array([2, 2, 0, 1, 3])
        self.assertAlmostEqual(weighted_ap(y, scores)(w), average_precision_score(y, scores, sample_weight=w))
        self.assertTrue(np.isnan(weighted_ap(y, scores)(1-y)))

    def test_ranks_ignore_outside(self):
        mask = np.array([True, False, True])
        fields = {f"{a}_{b}": np.array([1., np.nan, 3.]) for a in ("cnn", "boost")
                  for b in ("both", "context")}
        np.testing.assert_array_equal(rankings(fields, mask)["blend_both"], [.5, 1.])
