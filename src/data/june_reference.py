"""Rasterize the July 1 UNOSAT flood assessment on the project's Swat grids."""
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

from .swat_grid import GRIDS, UNOSAT_GRID

ROOT = Path("exports/june")
ARCHIVE = ROOT / "FL20250630PAK_gdb.zip"
LAYERS = {"analysis": "S2_20250701_AnalysisExtent_Swat",
          "flood": "S2_20250701_FloodExtent_Swat"}


def run():
    dataset = "/vsizip/" + ARCHIVE.resolve().as_posix()
    shapes = {}
    for key, name in LAYERS.items():
        geom = gpd.read_file(dataset, layer=name).to_crs("EPSG:32643").geometry
        assert geom.notna().all() and not geom.empty
        shapes[key] = geom.make_valid().union_all()
    analysis = shapes["analysis"]
    flood = shapes["flood"].intersection(analysis)
    audit = {"product": "https://unosat.org/products/4143",
             "url": "https://unosat.org/static/unosat_filesystem/4143/" + ARCHIVE.name,
             "sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
             "layers": LAYERS, "sensor": "Sentinel-2", "observed": "2025-07-01T05:56:00Z",
             "reference_water_date": "2025-06-01", "published": "2025-07-03",
             "analysis_km2": analysis.area / 1e6, "flood_km2": flood.area / 1e6,
             "flood_outside_analysis_km2": shapes["flood"].difference(analysis).area / 1e6,
             "classes": {"0": "no mapped flood within coverage", "1": "mapped flood",
                         "255": "outside coverage"}, "windows": {}}
    for name, grid in {**GRIDS, "full": UNOSAT_GRID}.items():
        width, height = grid["dimensions"]["width"], grid["dimensions"]["height"]
        affine = grid["affineTransform"]
        transform = from_origin(affine["translateX"], affine["translateY"], 30, 30)
        bounds = box(*rasterio.transform.array_bounds(height, width, transform))
        covered = analysis.intersection(bounds)
        mapped = flood.intersection(bounds)
        counts = {"analysis_km2": covered.area / 1e6, "flood_km2": mapped.area / 1e6}
        audit["windows"][name] = counts
        if covered.is_empty:
            continue
        geoms = [(covered, 0)]
        if not mapped.is_empty:
            geoms.append((mapped, 1))
        mask = rasterize(geoms, (height, width), transform=transform, fill=255, dtype="uint8")
        counts["pixels"] = {str(i): int(np.sum(mask == i)) for i in (0, 1, 255)}
        assert sum(counts["pixels"].values()) == height * width
        with rasterio.open(ROOT / f"{name}.tif", "w", driver="GTiff", width=width,
                           height=height, count=1, dtype="uint8", nodata=255,
                           crs=grid["crsCode"], transform=transform, compress="deflate") as dst:
            dst.write(mask, 1)
            dst.update_tags(product=audit["product"], observed=audit["observed"])
    (ROOT / "sources.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
