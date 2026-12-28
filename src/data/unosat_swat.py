"""Rasterize UNOSAT product 4177 on the shared 30 m Swat grids."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

from .swat_grid import GRIDS, UNOSAT_GRID

PRODUCT = "https://unosat.org/products/4177"
DOWNLOAD = "https://unosat.org/static/unosat_filesystem/4177/"
GDB = "FL20250818PAK_gdb.zip"
PDF = "UNOSAT_A3_Natural_Landscape_FL20250818PAK_SwatDistrict_20August2025.pdf"
LAYERS = {
    "flood": "S2_20250820_FloodExtent_Swat",
    "analysis": "S2_20250820_AnalysisExtent_Swat",
    "exposed_building": "S2_20250820_ExposedBuilding_Swat",
}
OBSERVED = "2025-08-20T08:35:00Z"
NODATA = 255


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, signature in ((GDB, b"PK\x03\x04"), (PDF, b"%PDF-")):
        path = out / name
        url = DOWNLOAD + name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(url, timeout=120) as response:
                data = response.read()
        if not data.startswith(signature):
            raise ValueError(f"Unexpected file format for {path}")
        if not path.exists():
            pending = path.with_suffix(".part")
            pending.write_bytes(data)
            pending.replace(path)
        sources[name] = {"url": url, "sha256": hashlib.sha256(data).hexdigest()}

    dataset = f"/vsizip/{(out / GDB).resolve().as_posix()}/FL20250818PAK.gdb"
    crs = UNOSAT_GRID["crsCode"]
    geometries = {
        kind: gpd.read_file(dataset, layer=layer).to_crs(crs).geometry
        for kind, layer in LAYERS.items()
    }
    for kind, geometry in geometries.items():
        expected_type = ["Point"] if kind == "exposed_building" else ["Polygon", "MultiPolygon"]
        if geometry.empty or not geometry.geom_type.isin(expected_type).all():
            raise ValueError(f"Unexpected geometry type in {LAYERS[kind]}")
        if geometry.is_empty.any() or not geometry.is_valid.all():
            raise ValueError(f"Invalid geometry in {LAYERS[kind]}")
    flood = geometries["flood"].union_all()
    analysis = geometries["analysis"].union_all()
    buildings = geometries["exposed_building"]
    if not analysis.covers(flood) or not buildings.covered_by(analysis).all():
        raise ValueError("Flood/building geometries exceed the published reference areas")

    audit = {
        "product": PRODUCT,
        "source_files": sources,
        "observed_utc_as_reported_by_unosat": OBSERVED,
        "published": "2025-08-22",
        "source_layers": LAYERS,
        "field_validated": False,
        "crs": crs,
        "pixel_rule": "pixel center",
        "classes": {"0": "within analysis footprint, no mapped flood", "1": "mapped flood", "255": "outside analysis footprint"},
        "windows": {},
    }
    for name, grid in {**GRIDS, "full": UNOSAT_GRID}.items():
        width, height = grid["dimensions"]["width"], grid["dimensions"]["height"]
        affine = grid["affineTransform"]
        x, y = affine["translateX"], affine["translateY"]
        dx, dy = affine["scaleX"], -affine["scaleY"]
        transform = from_origin(x, y, dx, dy)
        window = box(x, y - height * dy, x + width * dx, y)
        coverage = analysis.intersection(window)
        detected = flood.intersection(window)
        stats = {
            "analysis_km2": coverage.area / 1e6,
            "flood_km2": detected.area / 1e6,
            "exposed_building_points": int(buildings.intersects(window).sum()),
        }
        audit["windows"][name] = stats
        if not coverage.area:
            continue
        labels = rasterize(
            [(analysis, 0), (flood, 1)],
            out_shape=(height, width),
            transform=transform,
            fill=NODATA,
            dtype="uint8",
        )
        counts = np.bincount(labels.ravel(), minlength=NODATA + 1)
        if not counts[0] or not counts[1] or counts.sum() != width * height:
            raise ValueError(f"Unexpected reference classes in {name}")
        stats["pixel_counts"] = {str(value): int(counts[value]) for value in (0, 1, NODATA)}
        name_tif = f"{name}.tif"
        pending = out / f"{name}.part.tif"
        with rasterio.open(
            pending, "w", driver="GTiff", count=1, width=width, height=height,
            dtype="uint8", crs=crs, transform=transform, nodata=NODATA, compress="deflate",
        ) as dst:
            dst.write(labels, 1)
            dst.set_band_description(1, "UNOSAT mapped flood")
            dst.update_tags(product=PRODUCT, observation_utc=OBSERVED, field_validated="false")
        pending.replace(out / name_tif)
        stats["raster"] = name_tif

    path = out / "sources.json"
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("exports/swat2025/unosat"))
    args = parser.parse_args()
    print(json.dumps(run(args.out)["windows"], indent=2))
