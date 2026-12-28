"""Exploratory comparison of radar backscatter with same-day optical water classes."""
import argparse
import json
from pathlib import Path

import ee
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from sklearn.metrics import average_precision_score

from .fetch_pilot import GRID


def compare(folder):
    source = json.loads((folder / "sources.json").read_text())
    if source["event_utc"][:10] != "2022-08-31" or source["grid"] != GRID:
        raise ValueError("This comparison is specific to the August 31 Mingora pilot")
    asset = "COPERNICUS/S2_SR_HARMONIZED/20220831T055651_20220831T060824_T43SBU"
    image = ee.Image(asset).select("SCL").unmask(0, False).toByte()
    blob = ee.data.computePixels({"expression": image, "fileFormat": "GEO_TIFF", "grid": GRID})
    with MemoryFile(blob) as mem, mem.open() as scl, rasterio.open(folder / "raw.tif") as src:
        if (src.crs, src.transform, src.shape) != (scl.crs, scl.transform, scl.shape):
            raise ValueError("Radar and optical grids differ")
        classes = scl.read(1)
        vv = src.read(4, masked=True).filled(np.nan)
        valid = np.isfinite(vv) & np.isin(classes, [4, 5, 6])
        water = classes[valid] == 6
        if not water.any() or water.all():
            raise ValueError("No two-class optical comparison possible")
        with rasterio.open(folder / "optical_scl.tif", "w", driver="GTiff", count=1,
                           width=src.width, height=src.height, transform=src.transform,
                           crs=src.crs, dtype="uint8", nodata=0) as dst:
            dst.write(classes, 1)
            dst.set_band_description(1, "Sentinel-2 scene classification, not flood labels")
    result = dict(optical_asset=asset, radar=source["event"], valid_pixels=int(valid.sum()),
                  optical_water_pixels=int(water.sum()), optical_water_fraction=float(water.mean()),
                  average_precision_negative_vv=float(average_precision_score(water, -vv[valid])),
                  scope="Radar darkness vs Sentinel-2 SCL 6 vs 4/5. Includes permanent water. No flood accuracy.")
    (folder / "optical_comparison.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", required=True)
    p.add_argument("--folder", type=Path, default=Path("exports/pilot"))
    args = p.parse_args()
    ee.Initialize(project=args.project)
    compare(args.folder)
