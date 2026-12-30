"""Compare feature groups with the same spatially blocked Swat context CNN."""
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from sklearn.metrics import average_precision_score

from src.training.swat_context import EXTRA_NAMES, context_features, context_model, fit
from src.training.swat_deep import BATCH, EPOCHS, GAP, PATCH, SEED, STEPS, training_samples
from src.training.swat_history import inputs as history_inputs
from src.training.swat_proxy import CHANNEL_NAMES, DAY, ROOT, read_pair, spatial_folds

OUT = Path("exports/ablation")
REPORT = Path("references/ablation.json")
SEEDS = (SEED, SEED + 100, SEED + 200)
WATER_NAMES = ("occurrence", "distance_1pct", "distance_10pct", "distance_50pct",
               "distance_90pct", "occurrence_mean9", "occurrence_mean33", "occurrence_mean99")
CHANNELS = {
    "raw": tuple(CHANNEL_NAMES),
    "context": tuple(CHANNEL_NAMES) + EXTRA_NAMES,
    "water": tuple(CHANNEL_NAMES) + WATER_NAMES,
    "both": tuple(CHANNEL_NAMES) + EXTRA_NAMES + WATER_NAMES,
}


def variants(raw, context, history):
    return {"raw": raw, "context": context,
            "water": np.concatenate((raw, history), axis=-1),
            "both": np.concatenate((context, history), axis=-1)}


def normalize(features, train):
    observed = features[train].astype("float64")
    mean, std = observed.mean(axis=0), observed.std(axis=0)
    std[std < 1e-8] = 1
    scaled = np.clip((features - mean.astype("float32")) / std.astype("float32"), -6, 6)
    return torch.from_numpy(np.where(np.isfinite(scaled), scaled, 0).transpose(2, 0, 1).copy())


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    folder = ROOT / DAY / "full"
    if json.loads((folder / "sources.json").read_text())["event_utc"][:10] != DAY:
        raise ValueError("Radar date differs from UNOSAT date")
    raw, y, valid, profile = read_pair(folder / "stack.tif", ROOT / "unosat/full.tif")
    feature_sets = variants(raw, context_features(raw), history_inputs(raw, profile)["history"])
    folds = list(spatial_folds(np.ones_like(valid), gap=GAP))
    report = dict(date=DAY, reference="UNOSAT 4177 satellite interpretation", seeds=SEEDS,
                  gap_m=GAP * 30, patch=PATCH, epochs=EPOCHS, batch=BATCH, steps_per_epoch=STEPS,
                  channels=CHANNELS, folds={}, runs={name: {} for name in CHANNELS})
    for fold, train_area, test_area in folds:
        train, test = valid & train_area, valid & test_area
        if any(np.unique(y[area]).size != 2 for area in (train, test)):
            raise ValueError(f"Missing a reference class in {fold}")
        positive = int(y[train].sum())
        report["folds"][fold] = dict(training=int(train.sum()), tested=int(test.sum()),
                                    positive=int(y[test].sum()), prevalence=float(y[test].mean()),
                                    positive_weight=float(np.sqrt((train.sum() - positive) / positive)))

    OUT.mkdir(parents=True, exist_ok=True)
    profile.update(count=1, nodata=np.nan)
    for base_seed in SEEDS:
        for name, features in feature_sets.items():
            if features.shape[2] != len(CHANNELS[name]):
                raise ValueError(f"Unexpected channel count in {name}")
            scores = np.full(y.shape, np.nan, dtype="float32")
            ap = {}
            for index, (fold, train_area, test_area) in enumerate(folds):
                train, test = valid & train_area, valid & test_area
                scaled = normalize(features, train)
                target = torch.from_numpy(np.where(train, y, 255))
                seed = base_seed + index
                torch.manual_seed(seed)
                model = context_model(features.shape[2])
                weight = torch.tensor(report["folds"][fold]["positive_weight"])
                fit(model, scaled, target, training_samples(y, train, train_area[0], seed),
                    weight, f"{name}/{base_seed}/{fold}")
                columns = np.flatnonzero(test_area[0])
                strip = slice(columns[0], columns[-1] + 1)
                model.eval()
                with torch.inference_mode():
                    pred = model(scaled[None, :, :, strip])[0, 0].sigmoid().numpy()
                scores[test] = pred[test[:, strip]]
                ap[fold] = float(average_precision_score(y[test], scores[test]))
            if not np.array_equal(np.isfinite(scores), valid):
                raise ValueError("Incomplete spatial evaluation")
            path = OUT / f"{name}_{base_seed}.tif"
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(scores, 1)
                dst.set_band_description(1, "Held-out flood ranking score (uncalibrated)")
            report["runs"][name][str(base_seed)] = dict(average_precision=ap, mean_ap=float(np.mean(list(ap.values()))),
                                                        raster=path.as_posix())
            temp_report = REPORT.with_suffix(".tmp")
            temp_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp_report.replace(REPORT)
            print(f"{name}/{base_seed} AP {ap}", flush=True)


if __name__ == "__main__":
    main()
