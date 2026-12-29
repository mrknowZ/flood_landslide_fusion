"""Fetch terrain for the five historical Kalam Road inspection points."""
import argparse
from pathlib import Path

import ee
import rasterio

PATH = Path("exports/landslides/road_dem.tif")
GRID = {"crsCode": "EPSG:4326", "dimensions": {"width": 600, "height": 960},
        "affineTransform": {"scaleX": 1 / 3000, "scaleY": -1 / 3600,
                            "translateX": 72.475, "translateY": 35.555}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", required=True)
    ee.Initialize(project=p.parse_args().project)
    data = ee.data.computePixels({"expression": ee.Image("NASA/NASADEM_HGT/001").select("elevation"),
                                  "fileFormat": "GEO_TIFF", "grid": GRID})
    PATH.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.io.MemoryFile(data) as mem, mem.open() as src:
        if src.crs.to_epsg() != 4326 or src.shape != (960, 600) or src.read(1).min() <= 0:
            raise ValueError("Unexpected DEM coverage")
    PATH.write_bytes(data)
