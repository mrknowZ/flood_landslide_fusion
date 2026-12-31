"""UNOSAT VIIRS reference masks at 375 m and matching orbit-173 radar stacks."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.features import rasterize
from shapely.geometry import box

ROOT = Path("exports/extra_extent")
PAIRS = Path("exports/viirs_pairs")
DATES = {3649: ("FL20230729PAK", "20230726_20230730", "2023-07-26"),
         3906: ("FL20240804PAK", "20240721_20240803", "2024-08-01")}
AFFINE = rasterio.Affine(375, 0, 248760, 0, -375, 3853200)
SHAPE = (35, 61)


def mask(product, *, sample_transform=None):
    code, interval, radar = DATES[product]
    url = f"https://unosat.org/static/unosat_filesystem/{product}/{code}_SHP.zip"
    path = ROOT / f"{product}.zip"
    if not path.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("Damaged UNOSAT archive")
    bounds = box(*rasterio.transform.array_bounds(*SHAPE, AFFINE))
    region = gpd.GeoSeries([bounds], crs=32643).to_crs(4326).total_bounds + np.array([-.05, -.05, .05, .05])

    def burn(kind):
        layer = f"{code}_SHP/VIIRS_{interval}_{kind}_PAK.shp"
        src = f"/vsizip/{path.resolve().as_posix()}/{layer}"
        df = gpd.read_file(src, bbox=tuple(region))
        if df.crs.to_epsg()!=4326:
            raise ValueError("Unexpected CRS")
        df.geometry = df.geometry.clip_by_rect(*region)
        polys = df.to_crs(32643).geometry.make_valid().intersection(bounds)
        polys = polys[~polys.is_empty]
        if polys.empty:
            return np.zeros(SHAPE, dtype=bool)
        return rasterize(polys, out_shape=SHAPE, transform=AFFINE if sample_transform is None else sample_transform).astype(bool)

    area = burn("AnalysisExtent")
    cloud = burn("CloudObstruction")
    flood = burn("FloodExtent" if product==3649 else "MaximumFloodExtent")
    valid = area & ~cloud
    labels = np.where(valid, flood, 255).astype("uint8")
    if sample_transform is not None:
        return labels
    with rasterio.open(ROOT / f"{product}_375m.tif", "w", driver="GTiff", width=61, height=35,
                       count=1, crs="EPSG:32643", transform=AFFINE, dtype="uint8", nodata=255) as ds:
        ds.write(labels, 1)
    return dict(url=url, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), interval=interval,
                radar=radar, covered=int(valid.sum()), positive=int(labels[valid].sum()),
                cloud=int((area&cloud).sum()), outside=int((~area).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", help="Also fetch the two radar pairs")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    audit = {k:mask(k) for k in DATES}
    print(audit, flush=True)
    Path("references/viirs_windows.json").write_text(json.dumps(audit,indent=2))
    if args.project:
        import ee
        from src.data.swat2025 import prepare
        ee.Initialize(project=args.project)
        for _, _, day in DATES.values():
            prepare((day, "full"), PAIRS)
