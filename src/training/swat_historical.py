"""Historical evaluation on coarse VIIRS maps, with training confined to 2025."""
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from threadpoolctl import threadpool_limits
import torch

from src.data.extra_extent import AFFINE, DATES, PAIRS, ROOT, SHAPE
from src.training.swat_paper import metrics, save
from src.training.swat_transfer import DAY, JULY, scene, train_apply, variants, context_features, inputs
from src.training.swat_proxy import CHANNEL_NAMES

OUT = Path("exports/viirs_scores")
MODELS = ("raw", "context", "both")


def coarsen(score, profile):
    if not np.isfinite(score).all():
        raise ValueError("Missing fine input")
    dest = np.full(SHAPE, np.nan, dtype="float64")
    reproject(score.astype("float64"), dest, src_transform=profile["transform"], src_crs=profile["crs"],
              dst_transform=AFFINE, dst_crs="EPSG:32643", dst_nodata=np.nan, resampling=Resampling.average)
    return dest


def target_images(profile):
    targets, manifest = {}, {}
    for product, (_, _, day) in DATES.items():
        folder = PAIRS / day / "full"
        info = json.loads((folder / "sources.json").read_text())
        if info["orbit"] != 173 or info["event_utc"][:10] != day:
            raise ValueError("Check target pass")
        with rasterio.open(folder / "stack.tif") as ds:
            if (ds.transform != profile["transform"] or ds.crs != profile["crs"] or
                    ds.descriptions != tuple(CHANNEL_NAMES) or ds.shape != (448, 768)):
                raise ValueError("Check fine grid")
            x = ds.read(masked=True).filled(np.nan).transpose(1,2,0)
            if not np.isfinite(x).all():
                raise ValueError("Incomplete target")
        water = inputs(x, profile)["history"]
        targets[product] = (variants(x, context_features(x), water), {})
        manifest[product] = info
    Path("references/viirs_pairs.json").write_text(json.dumps(manifest, indent=2))
    return targets


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    fields = {p:{} for p in DATES}
    for day in (DAY, JULY):
        source, y, mask, profile = scene(day)
        targets = target_images(profile)
        for key in MODELS:
            train_apply(source, y, mask, targets, key)
        for product, (x, scores) in targets.items():
            for model, score in scores.items():
                if model.endswith(MODELS):
                    fields[product][day,model] = coarsen(score, profile)
            fields[product]["static","occurrence"] = coarsen(x["water"][...,16], profile)
            fields[product]["radar","vv_drop"] = coarsen(-x["raw"][...,9], profile)
    rows = []
    for product, estimates in fields.items():
        for model in [m for d,m in estimates if d == DAY]:
            estimates["average",model] = (estimates[DAY,model]+estimates[JULY,model])/2
        with rasterio.open(ROOT / f"{product}_375m.tif") as ds:
            if ds.shape != SHAPE or ds.transform != AFFINE or ds.crs.to_epsg()!=32643:
                raise ValueError("Check VIIRS grid")
            labels = ds.read(1)
        valid = labels != 255
        for (day,model),score in estimates.items():
            for b in (.02,.05):
                rows.append(dict(product=product,training=day,model=model,budget=b,
                                 **metrics(labels[valid],score[valid],b)))
            np.save(OUT / f"{product}_{day}_{model}.npy", score)
    save(rows,"paper/historical.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
