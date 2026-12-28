from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.data.build_pilot import RAW_BANDS, build_stack
from src.data.preprocess_align import CHANNEL_NAMES


class PilotStackTests(unittest.TestCase):
    def test_stack_formulas_alignment_and_nodata(self) -> None:
        rows, cols = np.indices((12, 16), dtype=np.float32)
        raw = np.stack((
            700 + 3 * cols + 4 * rows,
            np.full_like(rows, -10), np.full_like(rows, -18),
            np.full_like(rows, -14), np.full_like(rows, -21),
            np.full_like(rows, 12), np.full_like(rows, 39), np.full_like(rows, 64),
            np.full_like(rows, 0.24), np.full_like(rows, 0.37),
        ))
        nodata = -9999
        raw[0, 3, 3] = nodata
        raw[1, 8, 7] = nodata
        raw[5, 8, 8] = 0
        raw[8, 8, 9] = np.inf
        transform = from_origin(280_020, 3_880_020, 30, 30)

        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "raw.tif"
            output = Path(tmpdir) / "pilot.tif"
            with rasterio.open(
                source, "w", driver="GTiff", count=len(RAW_BANDS), height=12, width=16,
                crs="EPSG:32643", transform=transform, dtype="float32", nodata=nodata,
            ) as dst:
                dst.write(raw)

            report = build_stack(source, output)
            self.assertEqual(report, json.loads((Path(tmpdir) / "pilot_quality.json").read_text()))
            with rasterio.open(output) as src:
                self.assertEqual(src.crs.to_epsg(), 32643)
                self.assertEqual(src.transform, transform)
                self.assertEqual(src.descriptions, CHANNEL_NAMES)
                self.assertEqual(src.units[11], "mm")
                self.assertTrue(np.isnan(src.nodata))
                stack = src.read(masked=True)

        np.testing.assert_allclose(stack[6:, 0, 0], [-14, -21, 7, -4, -3, 12, 39, 64, 0.24, 0.37])
        np.testing.assert_allclose(stack[1:4, 0, 0], [np.degrees(np.arctan(5 / 30)), -0.6, 0.8])
        self.assertTrue(stack.mask[:6, 3, 3].all())
        self.assertTrue(stack.mask[1:5, 2, 3].all())
        self.assertFalse(stack.mask[6, 8, 7])
        self.assertTrue(stack.mask[9, 8, 7])
        self.assertFalse(stack.mask[11, 8, 8])
        self.assertEqual(stack[11, 8, 8], 0)
        self.assertTrue(stack.mask[14, 8, 9])
        self.assertEqual(report["complete_pixels"], int((~stack.mask.any(axis=0)).sum()))
        self.assertEqual(report["bands"][0]["nodata_pixels"], 1)
        self.assertEqual(report["bands"][9]["valid_pixels"], 12 * 16 - 1)

    def test_wrong_band_count_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "raw.tif"
            with rasterio.open(
                source, "w", driver="GTiff", count=9, height=2, width=2,
                crs="EPSG:32643", transform=from_origin(280_020, 3_880_020, 30, 30),
                dtype="float32",
            ):
                pass
            with self.assertRaisesRegex(ValueError, "Expected 10 aligned bands"):
                build_stack(source, Path(tmpdir) / "pilot.tif")


if __name__ == "__main__":
    unittest.main()
