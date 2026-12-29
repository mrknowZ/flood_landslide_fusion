import unittest

import numpy as np
import torch

from src.training.swat_deep import MODELS, PATCH, training_samples
from src.training.swat_proxy import spatial_folds


class SegmentationFoldTests(unittest.TestCase):
    def test_sampled_windows_stay_inside_the_permitted_training_area(self):
        y = np.zeros((60, 480), dtype=np.uint8)
        y[1::3, 1::17] = 1
        y[-4:] = 255
        for _, training_area, _ in spatial_folds(np.ones(y.shape, dtype=bool)):
            train = training_area & (y != 255)
            windows = training_samples(y, train, training_area[0], seed=42)
            np.testing.assert_array_equal(windows, training_samples(y, train, training_area[0], seed=42))
            for row, col in windows.reshape(-1, 2):
                patch = np.s_[row:row + PATCH, col:col + PATCH]
                self.assertEqual(training_area[patch].shape, (PATCH, PATCH))
                self.assertTrue(training_area[patch].all())
                self.assertTrue(train[patch].any())

    def test_models_keep_the_raster_shape(self):
        torch.set_num_threads(2)
        with torch.inference_mode():
            for model in MODELS.values():
                self.assertEqual(model(16).eval()(torch.ones(1, 16, 31, 33)).shape, (1, 1, 31, 33))
