"""Read-only Earth Engine inventory for the configured pilot region."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import ee
import yaml


def inventory(bounds, start, end):
    region = ee.Geometry.Rectangle(bounds, geodesic=False)

    def scenes(asset):
        return ee.ImageCollection(asset).filterBounds(region).filterDate(start, end)

    sar = scenes("COPERNICUS/S1_GRD").filter(ee.Filter.eq("instrumentMode", "IW"))
    for band in ("VV", "VH"):
        sar = sar.filter(ee.Filter.listContains("transmitterReceiverPolarisation", band))
    return ee.Dictionary({
        "sentinel_1_ids": sar.sort("system:time_start").aggregate_array("system:index"),
        "imerg_count": scenes("NASA/GPM_L3/IMERG_V07").size(),
        "smap_count": scenes("NASA/SMAP/SPL4SMGP/008").size(),
        "dem_bands": ee.Image("NASA/NASADEM_HGT/001").bandNames(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, help="Earth Engine Cloud project ID")
    parser.add_argument("--authenticate", action="store_true")
    parser.add_argument("--start", type=date.fromisoformat, default="2022-07-01")
    parser.add_argument("--end", type=date.fromisoformat, default="2022-09-30",
                        help="Inclusive date in UTC")
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("End date must be on or after start")
    config = Path(__file__).resolve().parents[2] / "configs/config.yaml"
    bounds = yaml.safe_load(config.read_text(encoding="utf8"))["spatial"]["pilot_bbox"]
    if args.authenticate:
        ee.Authenticate()
    ee.Initialize(project=args.project)
    end = (args.end + timedelta(days=1)).isoformat()
    result = inventory(bounds, args.start.isoformat(), end).getInfo()
    print(json.dumps(dict(bounds=bounds, start=str(args.start), end=str(args.end),
                          **result), indent=2))


if __name__ == "__main__":
    main()
