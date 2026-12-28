"""Conservative Sentinel-2 water-change proxy for 20 August 2025; not flood truth."""
import argparse
import hashlib
import json
from pathlib import Path

import ee
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine

from .swat_grid import GRIDS

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
PRE = ("2025-07-20", "2025-08-14")
EVENT = ("2025-08-20", "2025-08-21")


def classify(pre_count, pre_water_count, event_scl):
    """255 is unknown; 1 requires clear pre land and event SCL water."""
    valid = (pre_count > 0) & np.isin(event_scl, [4, 5, 6])
    result = np.full(pre_count.shape, 255, dtype="uint8")
    result[valid] = ((pre_water_count[valid] == 0) & (event_scl[valid] == 6))
    return result


def classify_water(event_scl):
    """Event-only clear open water, independent of baseline coverage."""
    return np.where(np.isin(event_scl, [4, 5, 6]), event_scl == 6, 255).astype("uint8")


def masked_scl(image):
    scl = image.select("SCL")
    # Exclude all uncertain classes and a 60 m neighbourhood of their edges.
    clear = scl.remap([4, 5, 6], [1, 1, 1], 0).unmask(0).focalMin(60, "circle", "meters")
    return scl.updateMask(clear).copyProperties(image, ["system:time_start"])


def fetch(out):
    out.mkdir(parents=True, exist_ok=True)
    for site, grid in GRIDS.items():
        a = grid["affineTransform"]
        w, h = grid["dimensions"]["width"], grid["dimensions"]["height"]
        region = ee.Geometry.Rectangle([a["translateX"], a["translateY"] - h * 30,
                                        a["translateX"] + w * 30, a["translateY"]],
                                       grid["crsCode"], False)
        collection = ee.ImageCollection(COLLECTION).filterBounds(region)
        pre = collection.filterDate(*PRE).sort("system:time_start")
        event = collection.filterDate(*EVENT).sort("system:time_start")
        metadata = ee.Dictionary({"pre_ids": pre.aggregate_array("system:index"),
                                  "event_ids": event.aggregate_array("system:index")}).getInfo()
        if not metadata["pre_ids"] or not metadata["event_ids"]:
            raise ValueError(f"Missing pre/event optical scenes for {site}")
        before = pre.map(masked_scl)
        count = before.count().rename("pre_clear_count").unmask(0, False)
        water = before.map(lambda im: im.eq(6)).sum().rename("pre_water_count").unmask(0, False)
        after = event.map(masked_scl).mosaic().rename("event_scl").unmask(0, False)
        blob = ee.data.computePixels({"expression": ee.Image.cat(count, water, after).toInt16(),
                                      "fileFormat": "GEO_TIFF", "grid": grid})
        with MemoryFile(blob) as mem, mem.open() as src:
            expected = Affine(30, 0, a["translateX"], 0, -30, a["translateY"])
            if (src.shape, src.transform, src.crs.to_epsg()) != ((h, w), expected, 32643):
                raise ValueError(f"Unexpected optical grid for {site}")
            bands = src.read()
            proxy = classify(*bands)
            event_water = classify_water(bands[2])
            profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
        tmp = out / f"{site}.partial.tif"
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(proxy, 1)
            dst.set_band_description(1, "Possible new water proxy; 0=no observed transition, 1=possible new water, 255=unknown")
        final = out / f"{site}.tif"
        tmp.replace(final)
        water_path = out / f"{site}_water.tif"
        water_tmp = out / f"{site}_water.partial.tif"
        with rasterio.open(water_tmp, "w", **profile) as dst:
            dst.write(event_water, 1)
            dst.set_band_description(1, "20 August clear open-water proxy; 0=SCL4/5, 1=SCL6, 255=unknown")
        water_tmp.replace(water_path)
        metadata.update(collection=COLLECTION, pre_window_end_exclusive=PRE,
                        event_window_end_exclusive=EVENT, grid=grid,
                        method="SCL 4/5/6 only; 60 m clear-mask erosion; any pre SCL6 excludes new-water status; event clear mosaic",
                        classes={"0": "observed no new-water transition", "1": "possible new water", "255": "unknown"},
                        counts={str(k): int((proxy == k).sum()) for k in (0, 1, 255)},
                        event_water={"file": water_path.name,
                                     "counts": {str(k): int((event_water == k).sum()) for k in (0, 1, 255)},
                                     "sha256": hashlib.sha256(water_path.read_bytes()).hexdigest()},
                        sha256=hashlib.sha256(final.read_bytes()).hexdigest(),
                        limitation="Independent-sensor proxy, not ground truth or verified flood extent. Baseline gaps, SCL errors, turbid water, terrain shadows and later recession remain.")
        (out / f"{site}.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        print(site, metadata["counts"], "event_water", metadata["event_water"]["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", type=Path, default=Path("exports/swat2025/optical"))
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    fetch(args.out)
