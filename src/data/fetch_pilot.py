"""Download a matched 12-day Sentinel-1 pair and antecedent weather for Swat."""
import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import ee
import rasterio

from .swat_grid import GRIDS

GRID = GRIDS["mingora"]
NAMES = ["elevation", "pre_vv", "pre_vh", "event_vv", "event_vh",
         "rain1", "rain3", "rain7", "surface", "root"]


def fetch(day, out, grid=GRID):
    x = grid["affineTransform"]["translateX"]
    y = grid["affineTransform"]["translateY"]
    width, height = grid["dimensions"]["width"], grid["dimensions"]["height"]
    region = ee.Geometry.Rectangle([x, y - 30 * height, x + 30 * width, y], "EPSG:32643", False)
    radar = ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region)
    radar = radar.filter(ee.Filter.eq("instrumentMode", "IW"))
    for band in ("VV", "VH"):
        radar = radar.filter(ee.Filter.listContains("transmitterReceiverPolarisation", band))

    def scene(collection, d):
        hits = collection.filterDate(d.isoformat(), (d + timedelta(days=1)).isoformat())
        if hits.size().getInfo() != 1:
            raise ValueError(f"Expected exactly one matching scene for {d}")
        return hits.first()

    event = scene(radar, day)
    for key in ("relativeOrbitNumber_start", "orbitProperties_pass", "platform_number"):
        radar = radar.filter(ee.Filter.eq(key, event.get(key)))
    pre = scene(radar, day - timedelta(days=12))
    t = event.date()
    # Only complete half-hour intervals. SMAP time is the three-hour midpoint.
    end = ee.Date(t.millis().divide(1800000).floor().multiply(1800000))
    rain = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")
    moisture = (ee.ImageCollection("NASA/SMAP/SPL4SMGP/008")
                .filterDate(t.advance(-8, "hour"), t.advance(-90, "minute"))
                .sort("system:time_start", False).first())
    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    meta = dict(grid=grid, bands=NAMES, dem="NASA/NASADEM_HGT/001",
                imerg="NASA/GPM_L3/IMERG_V07", smap_collection="NASA/SMAP/SPL4SMGP/008", pre=pre.id(), event=event.id(),
                orbit=event.get("relativeOrbitNumber_start"), direction=event.get("orbitProperties_pass"),
                event_utc=t.format(), rain_end_exclusive_utc=end.format(),
                smap=moisture.id(), smap_midpoint_utc=moisture.date().format())
    layers = [dem, pre.select("VV", "VH"), event.select("VV", "VH")]
    for days in (1, 3, 7):
        group = rain.filterDate(end.advance(-days, "day"), end)
        meta[f"rain_{days}d_count"] = group.size()
        total = group.sum().multiply(0.5).updateMask(group.count().eq(48 * days))
        layers.append(total.setDefaultProjection(group.first().projection()))
    layers.append(moisture.select("sm_surface", "sm_rootzone"))
    info = ee.Dictionary(meta).getInfo()
    if any(info[f"rain_{d}d_count"] != 48 * d for d in (1, 3, 7)):
        raise ValueError("Incomplete IMERG series")
    print(info, flush=True)
    image = ee.Image.cat(*layers).rename(NAMES).toFloat().unmask(-9999, False)
    blob = ee.data.computePixels({"expression": image, "fileFormat": "GEO_TIFF", "grid": grid})
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "raw.partial.tif"
    tmp.write_bytes(blob)
    with rasterio.open(tmp, "r+") as ds:
        if (ds.count, ds.width, ds.height, ds.crs.to_epsg()) != (10, width, height, 32643):
            raise ValueError("Unexpected Earth Engine grid")
        if tuple(ds.transform)[:6] != (30, 0, x, 0, -30, y):
            raise ValueError("Unexpected origin or pixel size")
        ds.nodata = -9999
        ds.descriptions = tuple(NAMES)
        info["valid_pixels"] = [int(b.count()) for b in ds.read(masked=True)]
    info["sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(out / "raw.tif")
    (out / "sources.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(info["valid_pixels"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--date", type=date.fromisoformat, default="2022-08-31")
    parser.add_argument("--out", type=Path, default=Path("exports/pilot"))
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    fetch(args.date, args.out)
