import unittest

import numpy as np

from src.training.swat_ablation import CHANNELS, normalize, variants


class SwatAblationTests(unittest.TestCase):
    def test_variants_contain_only_the_requested_feature_groups(self):
        shape = (2, 3)
        raw = np.zeros((*shape, 16), dtype="float32")
        local = np.ones((*shape, 9), dtype="float32")
        water = np.full((*shape, 8), 2, dtype="float32")
        context = np.concatenate((raw, local), axis=-1)

        actual = variants(raw, context, water)

        self.assertEqual({name: x.shape[-1] for name, x in actual.items()},
                         {name: len(channels) for name, channels in CHANNELS.items()})
        np.testing.assert_array_equal(actual["raw"], raw)
        np.testing.assert_array_equal(actual["context"], context)
        np.testing.assert_array_equal(actual["water"][..., :16], raw)
        np.testing.assert_array_equal(actual["water"][..., 16:], water)
        np.testing.assert_array_equal(actual["both"][..., :25], context)
        np.testing.assert_array_equal(actual["both"][..., 25:], water)

    def test_normalization_uses_only_training_pixels(self):
        features = np.array([[[1, 7], [3, 7], [100, np.nan]]], dtype="float32")
        train = np.array([[True, True, False]])

        scaled = normalize(features, train).numpy()

        np.testing.assert_array_equal(scaled, [[[-1, 1, 6]], [[0, 0, 0]]])


if __name__ == "__main__":
    unittest.main()
