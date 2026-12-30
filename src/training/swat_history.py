"""Compare historical surface water alone and added to the Swat flood stack."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt, uniform_filter

from src.data.swat_grid import UNOSAT_GRID
from src.training.swat_proxy import evaluate

OUT = Path("exports/swat_history")
PAD = 50
ASSET = "JRC/GSW1_4/GlobalSurfaceWater"


def download(project):
    import ee
    ee.Initialize(project=project)
    grid = deepcopy(UNOSAT_GRID)
    for key in ("width", "height"):
        grid["dimensions"][key] += 2 * PAD
    affine = grid["affineTransform"]
    affine["translateX"] -= PAD * 30
    affine["translateY"] += PAD * 30
    image = ee.Image(ASSET).select("occurrence").unmask(0, False).toByte()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "occurrence.tif").write_bytes(ee.data.computePixels(
        dict(expression=image, fileFormat="GEO_TIFF", grid=grid)))


def water_features(water):
    if not np.isfinite(water).all() or water.min() < 0 or water.max() > 100:
        raise ValueError("Invalid JRC water occurrence")
    channels = [water]
    for threshold in (1, 10, 50, 90):
        wet = water >= threshold
        distance = distance_transform_edt(~wet) if wet.any() else np.full(wet.shape, PAD)
        channels.append(np.minimum(distance, PAD) * 30)
    for size in (9, 33, 99):
        channels.append(uniform_filter(water.astype("float32"), size=size))
    return np.stack(channels, axis=-1)[PAD:-PAD, PAD:-PAD].astype("float32")


def inputs(x, profile):
    with rasterio.open(OUT / "occurrence.tif") as ds:
        if (ds.crs != profile["crs"] or ds.shape != tuple(d + 2 * PAD for d in x.shape[:2])
                or ds.transform * rasterio.Affine.translation(PAD, PAD) != profile["transform"]):
            raise ValueError("JRC grid mismatch")
        history = water_features(ds.read(1))
    return {"history": history, "fusion": np.concatenate([x, history], axis=-1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", help="Download JRC first using this Earth Engine project")
    args = parser.parse_args()
    if args.project:
        download(args.project)
    evaluate(OUT, "history_results.json", inputs)
