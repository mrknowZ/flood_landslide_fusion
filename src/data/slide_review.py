"""Collect optical review windows around locality reports. No automatic labels."""
import argparse
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path

import ee
import rasterio

from src.data.swat_grid import GRIDS

OUT = Path("exports/slide_review")
CATALOG = "COPERNICUS/S2_SR_HARMONIZED"
REPORTS = {
    "PDMA_20250627": ("khwazakhela", "2025-06-27", "2025-06-27"),
    "NDMA_20250722": ("khwazakhela", "2025-07-21", "2025-07-22"),
    "PDMA_20250806": ("bahrain", "2025-08-06", "2025-08-06"),
}


def land(image):
    scl = image.select("SCL")
    return image.select(["B4", "B3", "B2", "B8"]).updateMask(scl.eq(4).Or(scl.eq(5)))


def collect(site, start, end, path, step):
    grid = deepcopy(GRIDS[site])
    size = 13440 // step
    grid["dimensions"].update(width=size, height=size)
    a = grid["affineTransform"]
    a.update(scaleX=step, scaleY=-step)
    x, y = a["translateX"], a["translateY"]
    bounds = ee.Geometry.Rectangle([x, y-13440, x+13440, y], grid["crsCode"], False)
    images = ee.ImageCollection(CATALOG).filterBounds(bounds).filterDate(str(start), str(end))
    ids = images.aggregate_array("system:index").getInfo()
    if not ids:
        raise ValueError("No scenes for " + str(path))
    masked = images.map(land)
    composite = masked.median().addBands(masked.select("B4").count().rename("count"))
    path.write_bytes(ee.data.computePixels(dict(expression=composite.unmask(0, False).toUint16(),
                                               fileFormat="GEO_TIFF", grid=grid)))
    with rasterio.open(path, "r+") as ds:
        if (ds.count != 5 or ds.shape != (size, size) or ds.crs.to_epsg() != 32643
                or ds.transform != rasterio.Affine(step, 0, x, 0, -step, y)):
            raise ValueError("Review grid mismatch")
        ds.descriptions = ("B4", "B3", "B2", "B8", "count")
        valid = ds.read(5) > 0
    print(path, valid.mean(), flush=True)
    return dict(start=str(start), end_exclusive=str(end), scenes=ids, coverage=float(valid.mean())), valid


def main(project, step):
    ee.Initialize(project=project)
    folder = OUT / str(step)
    folder.mkdir(exist_ok=True, parents=True)

    def pair(key):
        site, start, end = REPORTS[key]
        first = date.fromisoformat(start)
        after = date.fromisoformat(end) + timedelta(days=1)
        before_info, left = collect(site, first-timedelta(days=20), first, folder / (key+"_before.tif"), step)
        after_info, right = collect(site, after, after+timedelta(days=20), folder / (key+"_after.tif"), step)
        return dict(grid=site, spacing_m=step, before=before_info, after=after_info,
                    paired_coverage=float((left & right).mean()))

    with ThreadPoolExecutor(max_workers=3) as pool:
        result = dict(zip(REPORTS, pool.map(pair, REPORTS)))
    (folder / "manifest.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--step", type=int, choices=[10, 30], default=30)
    args = parser.parse_args()
    main(args.project, args.step)
