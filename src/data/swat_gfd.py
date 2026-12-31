"""Download event maxima from the Global Flood Database and audit project coverage."""
import argparse
from pathlib import Path
import csv
import json
from rasterio.warp import transform

import ee
import numpy as np
import rasterio

from src.data.swat_grid import GRIDS, UNOSAT_GRID

ASSET = "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1"
ROOT = Path("exports/gfd")
WINDOWS = {"full": UNOSAT_GRID, **GRIDS}
GRID = dict(crsCode="EPSG:32643", dimensions=dict(width=145, height=275),
            affineTransform=dict(scaleX=250, scaleY=-250, translateX=248750, translateY=3905500))


def download():
    ROOT.mkdir(exist_ok=True, parents=True)
    box = ee.Geometry.Rectangle([248750, 3836750, 285000, 3905500], "EPSG:32643", False)
    collection = ee.ImageCollection(ASSET).filterBounds(box).sort("system:index")
    ids = collection.aggregate_array("system:index").getInfo()
    print(len(ids), flush=True)
    for start in range(0, len(ids), 8):
        batch = ids[start:start+8]
        path = ROOT / f"batch_{start}.tif"
        layers = [ee.Image(ASSET+"/"+name).select(["flooded","jrc_perm_water","clear_views"])
                  .toUint16().unmask(65535, False) for name in batch]
        payload = ee.data.computePixels(dict(expression=ee.Image.cat(*layers), fileFormat="GEO_TIFF", grid=GRID))
        path.write_bytes(payload)
        with rasterio.open(path, "r+") as ds:
            assert ds.count == 3*len(batch)
            ds.descriptions = tuple(f"{i}:{b}" for i in batch for b in ("flood","permanent","clear"))
        print(path, flush=True)
    return ids


def masks(x, y):
    for name, grid in WINDOWS.items():
        a, dims = grid["affineTransform"], grid["dimensions"]
        dx, dy = x-a["translateX"], a["translateY"]-y
        yield name, (dx>=0)&(dx<30*dims["width"])&(dy>=0)&(dy<30*dims["height"])


def audit(ids):
    rows = []
    features = []
    for start in range(0, len(ids), 8):
        path = ROOT / f"batch_{start}.tif"
        with rasterio.open(path) as ds:
            if ds.crs.to_epsg()!=32643 or ds.transform != rasterio.Affine(250,0,248750,0,-250,3905500):
                raise ValueError("Unexpected GFD grid")
            r,c = np.indices(ds.shape)
            areas = list(masks(* (ds.transform * (c+.5,r+.5))))
            for k, key in enumerate(ids[start:start+8]):
                if ds.descriptions[3*k] != key+":flood":
                    raise ValueError("Event order changed")
                flood, perm, clear = ds.read([3*k+j for j in (1,2,3)])
                good = (flood<=1)&(perm<=1)&(clear>0)&(clear<65535)
                selected = good & (flood==1) & (perm==0) & np.logical_or.reduce([m for _, m in areas])
                iy, ix = np.nonzero(selected)
                if len(ix):
                    x, y = ds.transform * (ix+.5, iy+.5)
                    lon, lat = transform(ds.crs, "EPSG:4326", x, y)
                    for i, (row, col) in enumerate(zip(iy, ix)):
                        features.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[lon[i],lat[i]]),
                            properties=dict(event=key, clear_views=int(clear[row,col]), sampling_m=250,
                                            grids=[name for name,m in areas if m[row,col]])))
                for name, area in areas:
                    valid = good & area
                    wet = valid & (flood==1)&(perm==0)
                    rows.append(dict(event=key, grid=name, cells=int(area.sum()), observed=int(valid.sum()),
                                     nonpermanent_water=int(wet.sum()), at_least_3_clear=int((wet&(clear>=3)).sum())))
    with Path("references/gfd_swat.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path("references/gfd_cells.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=features), indent=2))
    print(len(features))
    print([(r["event"],r["nonpermanent_water"]) for r in rows if r["grid"]=="full" and r["nonpermanent_water"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project",required=True)
    ee.Initialize(project=parser.parse_args().project)
    audit(download())
