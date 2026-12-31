"""Test fixed terrain and radar inputs on the two Swat development dates."""
import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from threadpoolctl import threadpool_limits

from src.training.swat_ablation import CHANNELS, normalize
from src.training.swat_context import CONTEXT_RADIUS, MODEL_RADIUS, context_model, fit, training_samples
from src.training.swat_deep import GAP
from src.training.swat_paper import SEEDS, metrics, save
from src.training.swat_proxy import DAY, spatial_folds
from src.training.swat_transfer import JULY, scene

OUT = Path("exports/robust")
BUDGET = 0.02
LOCAL = ("slope", "delta_vv", "delta_vh") + CHANNELS["context"][-9:]


def robust_features(context):
    bands = {name: context[..., index] for index, name in enumerate(CHANNELS["context"])}
    local = np.stack([bands[name] for name in LOCAL], axis=-1)
    centered = local.copy()
    for radar in ("vv", "vh"):
        mean = bands[f"{radar}_mean13"]
        centered[..., LOCAL.index(f"{radar}_median3")] = bands[f"{radar}_median3"] - mean
        centered[..., LOCAL.index(f"{radar}_mean13")] = bands[f"{radar}_db"] - mean
    return {"local": local, "centered": centered}


def baseline_rows():
    models = ("cnn_context", "cnn_both")
    aliases = {f"{model}_{seed}": (model, str(seed)) for model in models for seed in SEEDS}
    aliases.update({model: (model, "ensemble") for model in models})
    rows = []
    for mode, file in (("transfer", "transfer"), ("spatial", "spatial")):
        with Path(f"paper/{file}.csv").open(newline="", encoding="utf-8") as src:
            for row in csv.DictReader(src):
                if float(row["budget"]) != BUDGET or row["model"] not in aliases:
                    continue
                source, target = row.pop("train_radar", DAY), row.pop("test_radar", DAY)
                if source not in (DAY, JULY) or target not in (DAY, JULY):
                    continue
                model, seed = aliases[row.pop("model")]
                fold = row.pop("fold", "full")
                rows.append(dict(mode=mode, train_radar=source, test_radar=target, fold=fold,
                                 model=model, seed=seed, **row))
    return rows


def experiment_rows(name, source, target, source_scene, target_scene):
    train_features, y, train_valid, _ = source_scene
    test_features, truth, test_valid, profile = target_scene
    spatial = source == target
    if spatial:
        splits = spatial_folds(np.ones_like(train_valid), gap=GAP)
    else:
        splits = [("full", np.ones_like(train_valid), np.ones_like(test_valid))]
    mode = "spatial" if spatial else "transfer"
    profile = dict(profile, count=1, nodata=np.nan, dtype="float32")
    for index, (fold, train_area, test_area) in enumerate(splits):
        train, test = train_valid & train_area, test_valid & test_area
        features = train_features[name]
        scaled = normalize(features, train)
        if spatial:
            cols = np.flatnonzero(test_area[0])
            strip = slice(cols[0], cols[-1] + 1)
            evaluation = scaled[:, :, strip]
        else:
            # Source-day statistics only, applying the same transform as the transfer control.
            observed = features[train].astype("float64")
            mean, std = observed.mean(axis=0).astype("float32"), observed.std(axis=0).astype("float32")
            std[std < 1e-8] = 1
            target_values = np.clip((test_features[name] - mean) / std, -6, 6)
            evaluation = torch.from_numpy(np.nan_to_num(target_values).transpose(2, 0, 1).copy())
            strip = slice(None)
        labels = torch.from_numpy(np.where(train, y, 255))
        positive = int(y[train].sum())
        weight = torch.tensor(float(np.sqrt((train.sum() - positive) / positive)))
        runs = []
        prefix = f"{source}_{target}_{fold}_{name}"
        for base_seed in (*SEEDS, "ensemble"):
            if base_seed == "ensemble":
                scores = np.mean(runs, axis=0)
            else:
                seed = base_seed + index
                torch.manual_seed(seed)
                model = context_model(features.shape[-1])
                fit(model, scaled, labels, training_samples(y, train, train_area[0], seed),
                    weight, f"{prefix}/{base_seed}")
                model.eval()
                with torch.inference_mode():
                    scores = model(evaluation[None])[0, 0].sigmoid().numpy()[test[:, strip]]
                runs.append(scores)
            image = np.full(truth.shape, np.nan, dtype="float32")
            image[test] = scores
            with rasterio.open(OUT / f"{prefix}_{base_seed}.tif", "w", **profile) as dst:
                dst.write(image, 1)
                dst.set_band_description(1, "Held-out flood ranking score (uncalibrated)")
            row = dict(mode=mode, train_radar=source, test_radar=target, fold=fold,
                       model=name, seed=base_seed, budget=BUDGET, **metrics(truth[test], scores, BUDGET))
            print(f"{prefix}/{base_seed} AP={row['ap']:.5f} recall={row['recall']:.5f}", flush=True)
            yield row


def main():
    assert CONTEXT_RADIUS + MODEL_RADIUS <= GAP
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scenes = {}
    for day in (DAY, JULY):
        features, y, valid, profile = scene(day)
        scenes[day] = robust_features(features["context"]), y, valid, profile
    rows = baseline_rows()
    for name in ("local", "centered"):
        for source, target in ((DAY, JULY), (JULY, DAY), (DAY, DAY)):
            for row in experiment_rows(name, source, target, scenes[source], scenes[target]):
                rows.append(row)
                tmp = Path("paper/robust.csv.tmp")
                save(rows, tmp)
                tmp.replace("paper/robust.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
