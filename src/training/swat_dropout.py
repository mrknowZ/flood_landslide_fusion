"""Train the Swat context CNN with weather and terrain group dropout."""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from src.data.extra_extent import AFFINE, DATES, PAIRS, ROOT as VIIRS_ROOT, SHAPE
from src.training.swat_ablation import CHANNELS
from src.training.swat_context import context_features, context_model, fit, training_samples
from src.training.swat_historical import coarsen
from src.training.swat_paper import SEEDS, metrics, save
from src.training.swat_proxy import CHANNEL_NAMES, DAY, ROOT, read_pair
from src.training.swat_transfer import JULY

OUT = Path("exports/dropout")
MODEL = "cnn_group_dropout"
CONTEXT_CHANNELS = CHANNELS["context"]
GROUPS = (
    tuple(CONTEXT_CHANNELS.index(name) for name in ("elevation", "aspect_sin", "aspect_cos", "twi", "hand")),
    tuple(CONTEXT_CHANNELS.index(name) for name in (
        "gpm_1d_api", "gpm_3d_api", "gpm_7d_api", "smap_surface_sm", "smap_rootzone_sm")),
)
BUDGETS = (.02, .05)


class GroupDropout(nn.Module):
    probability = .25

    def forward(self, x):
        if not self.training:
            return x
        drop = torch.rand((x.shape[0], len(GROUPS)), device=x.device) < self.probability
        mask = torch.zeros(x.shape[:2], device=x.device, dtype=torch.bool)
        for index, channels in enumerate(GROUPS):
            mask[:, channels] = drop[:, index, None]
        return x.masked_fill(mask[..., None, None], 0)


def train_predict(x, y, valid, targets, day):
    observed = x[valid].astype("float64")
    mean, std = observed.mean(axis=0).astype("float32"), observed.std(axis=0).astype("float32")
    std[std < 1e-8] = 1

    def scale(raw):
        scaled = np.clip((raw - mean) / std, -6, 6)
        return torch.from_numpy(np.nan_to_num(scaled).transpose(2, 0, 1).copy())

    features = scale(x)
    labels = torch.from_numpy(np.where(valid, y, 255))
    positive = int(y[valid].sum())
    weight = torch.tensor(float(np.sqrt((valid.sum() - positive) / positive)))
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(GroupDropout(), context_model(x.shape[-1]))
        windows = training_samples(y, valid, np.ones(valid.shape[1], dtype=bool), seed)
        fit(model, features, labels, windows, weight, f"{day}/{seed}")
        nets.append(model.eval())
    for key, x in targets.items():
        with torch.inference_mode():
            xb = scale(x)[None]
            scores = {seed: net(xb)[0, 0].sigmoid().numpy() for seed, net in zip(SEEDS, nets)}
        scores["ensemble"] = np.mean(list(scores.values()), axis=0)
        yield key, scores


def historical_features(profile):
    for product, (_, _, day) in DATES.items():
        folder = PAIRS / day / "full"
        sources = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
        if sources["orbit"] != 173 or sources["event_utc"][:10] != day:
            raise ValueError(f"Unexpected historical radar pass for {product}")
        with rasterio.open(folder / "stack.tif") as ds:
            if (ds.transform != profile["transform"] or ds.crs != profile["crs"]
                    or ds.descriptions != CHANNEL_NAMES or ds.shape != (448, 768)):
                raise ValueError(f"Unexpected historical stack grid or channels for {product}")
            raw = ds.read(masked=True).filled(np.nan).transpose(1, 2, 0)
        if not np.isfinite(raw).all():
            raise ValueError(f"Incomplete historical stack for {product}")
        yield product, context_features(raw)


def result_rows(mode, training, target, model, seed, labels, scores):
    for budget in BUDGETS:
        yield dict(mode=mode, training=training, target=target, model=model, seed=seed,
                   budget=budget, **metrics(labels, scores, budget))


def control_rows():
    for mode, training, target in (
        ("transfer", "train_radar", "test_radar"),
        ("historical", "training", "product"),
    ):
        with Path(f"paper/{mode}.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if (row["model"] == "cnn_context" and float(row["budget"]) in BUDGETS
                        and (mode == "historical" or row[target] in (DAY, JULY))):
                    yield dict(mode=mode, training=row.pop(training), target=row.pop(target),
                               seed="ensemble", **row)


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True, parents=True)
    scenes = {}
    for day, folder, reference in (
        (DAY, ROOT, ROOT / "unosat/full.tif"),
        (JULY, Path("exports/paper_passes"), Path("exports/june/full.tif")),
    ):
        raw, y, valid, profile = read_pair(folder / day / "full/stack.tif", reference)
        if not np.isfinite(raw).all() or np.unique(y[valid]).size != 2:
            raise ValueError(f"Incomplete development inputs for {day}")
        scenes[day] = context_features(raw), y, valid, profile
    historical = dict(historical_features(scenes[DAY][3]))
    coarse = {}
    rows = list(control_rows())
    for day, other in ((DAY, JULY), (JULY, DAY)):
        x, y, valid, profile = scenes[day]
        evaluation, truth, tested, target_profile = scenes[other]
        if any(profile[key] != target_profile[key] for key in ("transform", "crs")):
            raise ValueError("Development scenes use different grids")
        for target, runs in train_predict(x, y, valid, {other: evaluation, **historical}, day):
            if target != other:
                coarse[target, day] = coarsen(runs["ensemble"], profile)
                continue
            for seed, scores in runs.items():
                prefix = f"{day}_{other}_{MODEL}_{seed}"
                with rasterio.open(OUT / f"{prefix}.tif", "w",
                                   **dict(target_profile, count=1, nodata=np.nan)) as ds:
                    ds.write(np.where(tested, scores, np.nan), 1)
                    ds.set_band_description(1, "Held-out flood ranking score (uncalibrated)")
                rows.extend(result_rows("transfer", day, other, MODEL, seed, truth[tested], scores[tested]))
                print(f"{prefix} AP={rows[-1]['ap']:.5f}", flush=True)
    for product in historical:
        coarse[product, "average"] = (coarse[product, DAY] + coarse[product, JULY]) / 2
        with rasterio.open(VIIRS_ROOT / f"{product}_375m.tif") as ds:
            if ds.shape != SHAPE or ds.transform != AFFINE or ds.crs.to_epsg() != 32643:
                raise ValueError(f"Unexpected reference grid for {product}")
            labels = ds.read(1)
        valid = labels != 255
        for day in (DAY, JULY, "average"):
            scores = coarse[product, day]
            np.save(OUT / f"{product}_{day}_{MODEL}.npy", scores)
            rows.extend(result_rows("historical", day, product, MODEL, "ensemble",
                                    labels[valid], scores[valid]))
    save(rows, "paper/dropout.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
