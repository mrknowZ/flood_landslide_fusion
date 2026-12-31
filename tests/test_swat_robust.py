import unittest

import numpy as np

from src.training.swat_ablation import CHANNELS
from src.training.swat_robust import LOCAL, robust_features


class SwatRobustTests(unittest.TestCase):
    def test_local_inputs_keep_only_fixed_slope_change_relief_and_texture(self):
        names = CHANNELS["context"]
        context = np.arange(len(names), dtype="float32")[None, None]
        expected = (
            "slope", "delta_vv", "delta_vh", "local_relief_510m",
            "local_relief_1470m", "local_relief_2910m",
            "vv_median3", "vv_mean13", "vv_std13",
            "vh_median3", "vh_mean13", "vh_std13",
        )

        self.assertEqual(LOCAL, expected)
        np.testing.assert_array_equal(robust_features(context)["local"][0, 0],
                                      [names.index(name) for name in expected])

    def test_centering_removes_a_uniform_backscatter_offset(self):
        names = CHANNELS["context"]
        original = np.arange(len(names), dtype="float32")[None, None]
        shifted = original.copy()
        for band, offset in (("vv", 7), ("vh", -3)):
            for suffix in ("db", "median3", "mean13"):
                shifted[..., names.index(f"{band}_{suffix}")] += offset

        baseline, changed = robust_features(original), robust_features(shifted)
        np.testing.assert_array_equal(baseline["centered"], changed["centered"])
        self.assertFalse(np.array_equal(baseline["local"], changed["local"]))


if __name__ == "__main__":
    unittest.main()
