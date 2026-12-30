"""Compile a portable Swat research explorer from local rasters and results."""
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from sklearn.metrics import average_precision_score

from src.data.swat_grid import GRIDS
from src.data.swat_events import ROOT as EVENTS, PASSES
from src.training.swat_proxy import ROOT, DAY, spatial_folds

DEEP = Path("exports/swat_deep")
MODELS = {"context": "Context CNN", "fusion": "Forest + water", "history": "Water only",
          "unet": "Compact U-Net", "dilated_cnn": "Dilated CNN", "full": "Random forest"}
DATES = {DAY: "UNOSAT flood assessment", "2025-08-15": "Flash-flood reports",
         "2025-06-28": "One day after the 27 June river surge",
         "2024-04-15": "Rain and slope disruption · no confirmed flood extent",
         "2023-04-21": "Three days after the reported Bahrain flood",
         "2022-08-31": "Five days after the 26 August reports"}


def encode(rgb):
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def relief(dem):
    south, east = np.gradient(dem.astype(float), 30)
    light = (1 + east + south) / np.sqrt(3 * (1 + east**2 + south**2))
    return np.array([7, 22, 31]) + (light[..., None] + 1) * np.array([34, 43, 43])


def overlay(base, layer, color=(42, 240, 220)):
    valid = np.isfinite(layer)
    weight = np.where(valid, layer, 0)[..., None]
    rgb = base * (1 - weight) + np.array(color) * weight
    rgb[~valid] *= 0.36
    return encode(rgb)


def models():
    with rasterio.open(ROOT / "unosat/full.tif") as ds:
        reference = ds.read(1, masked=True).astype(float).filled(np.nan)
        grid = ds.crs, ds.transform, ds.shape
    with rasterio.open(ROOT / DAY / "full/stack.tif") as ds:
        base = relief(ds.read(1))
    valid = np.isfinite(reference)
    results = {}
    for key, name in MODELS.items():
        if key in ("fusion", "history"):
            folder, metrics = Path("exports/swat_history"), "history_results"
        elif key == "context":
            folder, metrics = Path("exports/swat_context"), "context_results"
        else:
            folder, metrics = (ROOT, "proxy_results") if key == "full" else (DEEP, "deep_results")
        report = json.loads((folder / f"{metrics}.json").read_text())
        with rasterio.open(folder / f"blocked_{key}.tif") as ds:
            score = ds.read(1, masked=True).filled(np.nan)
            if grid != (ds.crs, ds.transform, ds.shape) or not np.array_equal(valid, np.isfinite(score)):
                raise ValueError(f"{key} does not cover the reference grid")
        if report["date"] != DAY or report["gap_m"] != 1500:
            raise ValueError("Incompatible comparisons")
        parts = {}
        for fold, _, test in spatial_folds(valid):
            ap = average_precision_score(reference[test], score[test])
            if abs(ap - report["folds"][fold]["average_precision"][key]) > 1e-5:
                raise ValueError(f"AP mismatch for {key} in {fold}")
            parts[fold] = float(ap)
        results[key] = dict(name=name, folds=parts, mean=float(np.mean(list(parts.values()))),
                            image=overlay(base, score, (255, 168, 67)))
    stats = json.loads((ROOT / "unosat/sources.json").read_text())["windows"]["full"]
    if int(np.nansum(reference)) != stats["pixel_counts"]["1"]:
        raise ValueError("UNOSAT pixel count mismatch")
    return dict(reference=overlay(base, reference), models=results, stats=stats)


def event_windows():
    dates = {}
    for day, note in DATES.items():
        root = EVENTS if day in PASSES else ROOT
        sites = {}
        for site in GRIDS:
            folder = root / day / site
            with rasterio.open(folder / "stack.tif") as ds:
                data = ds.read(masked=True).filled(np.nan)
            rain = data[11]
            stops = np.array([[238, 244, 214], [99, 206, 190], [19, 123, 156], [20, 50, 95]])
            rgb = np.stack([np.interp(rain, [0, 30, 60, 100], c) for c in stops.T], axis=-1)
            rgb[~np.isfinite(rain)] = 20
            sites[site] = dict(image=encode(rgb), low=float(np.nanmin(rain)), high=float(np.nanmax(rain)),
                               coverage=float(np.isfinite(data).all(axis=0).mean()))
        dates[day] = dict(note=note, sites=sites)
    return dates


def review_images():
    folder = Path("exports/slide_review/30")
    manifest = json.loads((folder / "manifest.json").read_text())
    with Path("references/swat_observations.csv").open(encoding="utf-8-sig", newline="") as handle:
        observations = {r["id"]: r for r in csv.DictReader(handle) if r["event_type"] == "landslide"}
    reviews = []
    for key, entry in manifest.items():
        record = observations[key]
        item = dict(location=record["location"], source=record["source"], grid=entry["grid"])
        paired = True
        for side in ("before", "after"):
            with rasterio.open(folder / f"{key}_{side}.tif") as ds:
                grid = GRIDS[entry["grid"]]["affineTransform"]
                if (ds.shape != (448, 448) or ds.crs.to_epsg() != 32643 or ds.transform !=
                        rasterio.Affine(30, 0, grid["translateX"], 0, -30, grid["translateY"])):
                    raise ValueError("Unexpected image grid")
                rgb = ds.read([1, 2, 3]).transpose(1, 2, 0) * (255 / 3000)
                visible = ds.read(5) > 0
                paired = paired & visible
                rgb[~visible] = [15, 44, 53]
                item[side] = encode(rgb)
                item[side + "_start"] = entry[side]["start"]
        if not np.isclose(paired.mean(), entry["paired_coverage"]):
            raise ValueError("Review coverage mismatch")
        item["coverage"] = float(paired.mean())
        reviews.append(item)
    return reviews


if __name__ == "__main__":
    data = models()
    data["reviews"] = review_images()
    data["events"] = event_windows()
    with Path("references/swat_landslides.csv").open(encoding="utf-8-sig", newline="") as handle:
        data["sites"] = list(csv.DictReader(handle))
    with rasterio.open("exports/landslides/road_dem.tif") as ds:
        data["terrain"] = encode(relief(ds.read(1)))
        for site in data["sites"]:
            row, col = ds.index(float(site["longitude"]), float(site["latitude"]))
            if not (0 <= col < ds.width and 0 <= row < ds.height):
                raise ValueError("Inspection point outside map")
            site.update(x=100 * (col + 0.5) / ds.width, y=100 * (row + 0.5) / ds.height)
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    output = Path("docs/index.html")
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace("__STUDY__", json.dumps(data, allow_nan=False).replace("<", r"\u003c")), encoding="utf8")
    print(output, output.stat().st_size)
