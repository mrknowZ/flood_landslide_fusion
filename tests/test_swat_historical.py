import unittest
import numpy as np
import rasterio

from src.data.extra_extent import SHAPE
from src.training.swat_change import change_features
from src.training.swat_historical import coarsen
from src.training.swat_terrain_radar import terrain_radar


class HistoricalTests(unittest.TestCase):
    def test_fractional_pixel_weights(self):
        profile = {"transform": rasterio.Affine(30, 0, 248760, 0, -30, 3853200), "crs":"EPSG:32643"}
        image = np.zeros((448,768))
        image[:,12] = 1
        values = coarsen(image,profile)
        self.assertEqual(values.shape, SHAPE)
        np.testing.assert_allclose(values[:,:2], .04, atol=1e-6)
        self.assertEqual(values[:,2:].max(), 0)
        image[0,0] = np.nan
        with self.assertRaises(ValueError):
            coarsen(image,profile)

    def test_change_features(self):
        context = np.zeros((40,40,25), dtype="float32")
        context[...,9:11] = [2,-1]
        actual = change_features(context)
        self.assertEqual(actual["relief_only"].shape[-1],4)
        self.assertEqual(actual["change"].shape[-1],18)
        np.testing.assert_allclose(actual["change"][0,0,-6:], [2,-1]*3)
        expected = terrain_radar(context)
        context[...,11:16] = 500
        for k,x in terrain_radar(context).items():
            np.testing.assert_array_equal(x,expected[k])
