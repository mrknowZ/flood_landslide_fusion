import unittest
from pathlib import Path
import tempfile

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.training.swat_proxy import CHANNEL_NAMES, read_pair, spatial_folds


class SpatialStudyTests(unittest.TestCase):
    def test_each_valid_pixel_scored_once_with_gap(self):
        mask = np.ones((3, 768), dtype=bool)
        mask[0, :35] = False
        counts = np.zeros_like(mask, dtype=int)
        for _, train, test in spatial_folds(mask):
            counts += test
            a = np.unique(np.where(train)[1])
            b = np.unique(np.where(test)[1])
            self.assertGreater(np.abs(a[:, None] - b).min(), 50)
            self.assertFalse((train & ~mask).any())
        np.testing.assert_array_equal(counts, mask)

    def test_nodata_not_background_and_wrong_grid_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            stack, mask = Path(tmp) / "x.tif", Path(tmp) / "y.tif"
            grid = dict(driver="GTiff", width=3, height=1, crs="EPSG:32643",
                        transform=from_origin(251700, 3858540, 30, 30))
            with rasterio.open(stack, "w", count=16, dtype="float32", nodata=np.nan, **grid) as ds:
                ds.descriptions = tuple(CHANNEL_NAMES)
                ds.write(np.ones((16, 1, 3), dtype=np.float32))
            with rasterio.open(mask, "w", count=1, dtype="uint8", nodata=255, **grid) as ds:
                ds.write(np.array([[0, 1, 255]], dtype=np.uint8), 1)
            np.testing.assert_array_equal(read_pair(stack, mask)[2], [[True, True, False]])
            with rasterio.open(mask, "r+") as ds:
                ds.transform = from_origin(251730, 3858540, 30, 30)
            with self.assertRaises(ValueError):
                read_pair(stack, mask)
