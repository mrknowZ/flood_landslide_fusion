import unittest

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

from src.training.swat_context import CONTEXT_RADIUS, EXTRA_NAMES, MODEL_RADIUS, context_features, context_model
from src.training.swat_deep import GAP
from src.training.swat_proxy import spatial_folds


class ContextTests(unittest.TestCase):
    def test_support_never_crosses_into_held_out_strip(self):
        for _, train, test in spatial_folds(np.ones((1, 480), bool), GAP):
            support = maximum_filter1d(train[0].astype(int), 2 * (CONTEXT_RADIUS + MODEL_RADIUS) + 1)
            self.assertFalse(support[test[0]].any())

    def test_local_relief_is_invariant_to_elevation_offset_and_handles_holes(self):
        x = np.ones((101, 103, 16), dtype="float32")
        x[..., 0] = np.arange(103)[None, :]
        x[40, 40] = np.nan
        features = context_features(x)
        shifted = x.copy()
        shifted[..., 0] += 1000
        np.testing.assert_allclose(features[..., 16:19], context_features(shifted)[..., 16:19])
        self.assertEqual(features.shape[-1], 16 + len(EXTRA_NAMES))
        self.assertTrue(np.isfinite(features[39, 40]).all())
        self.assertTrue((features[np.isfinite(features[..., 16]), 16] >= 0).all())

    def test_model_preserves_shape(self):
        torch.set_num_threads(2)
        with torch.inference_mode():
            self.assertEqual(context_model(25)(torch.ones(1, 25, 31, 33)).shape, (1, 1, 31, 33))
