import unittest

import numpy as np

from src.data.swat_optical import classify, classify_water


class OpticalProxyTest(unittest.TestCase):
    def test_event_water_preserves_unknowns(self):
        np.testing.assert_array_equal(classify_water(np.array([0, 3, 4, 5, 6, 9])),
                                      [255, 255, 0, 0, 1, 255])

    def test_transition_requires_observed_pre_land_and_clear_event(self):
        count = np.array([2, 2, 0, 2, 2, 2, 1])
        water = np.array([0, 1, 0, 0, 0, 0, 0])
        event = np.array([6, 6, 6, 9, 3, 5, 4])
        np.testing.assert_array_equal(classify(count, water, event),
                                      [1, 0, 255, 255, 255, 0, 0])


if __name__ == "__main__":
    unittest.main()
