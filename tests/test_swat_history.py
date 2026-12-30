import unittest
import numpy as np

from src.training.swat_history import PAD, water_features


class WaterFeaturesTest(unittest.TestCase):
    def test_border_water_and_cutoff(self):
        water = np.zeros((2 * PAD + 1, 2 * PAD + 4), dtype=np.uint8)
        water[PAD, PAD - 1] = 50
        output = water_features(water)
        self.assertEqual(output.shape, (1, 4, 8))
        np.testing.assert_array_equal(output[0, 0, :5], [0, 30, 30, 30, 1500])
        self.assertAlmostEqual(output[0, 0, 5], 50 / 81, places=6)
        self.assertEqual(output[0, 3, 1], 120)

    def test_empty_and_invalid_water(self):
        water = np.zeros((2 * PAD + 1,) * 2)
        np.testing.assert_array_equal(water_features(water)[0, 0, 1:5], [1500] * 4)
        water[0, 0] = 255
        with self.assertRaises(ValueError):
            water_features(water)
