"""Fixed context CNN: local valley relief, radar texture and buffered spatial folds."""
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from scipy.ndimage import median_filter, minimum_filter, uniform_filter
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from src.training.swat_deep import BATCH, EPOCHS, GAP, PATCH, SEED, STEPS, training_samples
from src.training.swat_proxy import CHANNEL_NAMES, DAY, ROOT, read_pair, spatial_folds

OUT = Path("exports/swat_context")
CONTEXT_RADIUS = 48
MODEL_RADIUS = 2
EXTRA_NAMES = tuple(f"local_relief_{size * 30}m" for size in (17, 49, 97)) + tuple(
    f"{band}_{feature}" for band in ("vv", "vh") for feature in ("median3", "mean13", "std13"))


def context_features(x):
    """Label-free local features; invalid DEM/radar values cannot poison neighbors."""
    features = [x]
    dem = x[..., 0]
    for size in (17, 49, 97):
        bottom = minimum_filter(np.where(np.isfinite(dem), dem, np.inf), size=size, mode="nearest")
        relief = np.maximum(dem - bottom, 0)
        features.append(np.log1p(relief)[..., None])
    for index in (6, 7):
        radar = x[..., index]
        observed = np.isfinite(radar)
        filled = np.where(observed, radar, 0)
        count = uniform_filter(observed.astype("float32"), size=13, mode="nearest")
        mean = uniform_filter(filled, size=13, mode="nearest") / np.maximum(count, 1e-6)
        variance = uniform_filter(filled ** 2, size=13, mode="nearest") / np.maximum(count, 1e-6) - mean ** 2
        # shortcut: finite-neighbor mean fills radar holes before the 3x3 median.
        denoised = median_filter(np.where(observed, radar, mean), size=3, mode="nearest")
        features.extend(value[..., None] for value in (denoised, mean, np.sqrt(np.maximum(variance, 0))))
    return np.concatenate(features, axis=2).astype("float32")


def context_model(channels):
    # Two spatial layers keep feature support within the existing 1.5 km gap.
    return nn.Sequential(nn.Conv2d(channels, 24, 1), nn.ReLU(),
                         nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(16, 12, 3, padding=1), nn.ReLU(), nn.Conv2d(12, 1, 1))


def fit(model, features, target, samples, positive_weight, name):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch, windows in enumerate(samples, 1):
        loss_sum = 0
        for batch in windows:
            xb = torch.stack([features[:, r:r + PATCH, c:c + PATCH] for r, c in batch])
            yb = torch.stack([target[r:r + PATCH, c:c + PATCH] for r, c in batch])
            observed = yb != 255
            logits = model(xb).squeeze(1)[observed]
            labels = yb[observed].float()
            bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=positive_weight)
            probabilities = logits.sigmoid()
            dice = 1 - (2 * (probabilities * labels).sum() + 1) / (probabilities.sum() + labels.sum() + 1)
            loss = bce + dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        print(f"{name} epoch {epoch}/{EPOCHS} loss={loss_sum / STEPS:.4f}", flush=True)


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert CONTEXT_RADIUS + MODEL_RADIUS <= GAP
    folder = ROOT / DAY / "full"
    sources = json.loads((folder / "sources.json").read_text())
    if sources["event_utc"][:10] != DAY:
        raise ValueError("Radar date differs from UNOSAT date")
    raw, y, valid, profile = read_pair(folder / "stack.tif", ROOT / "unosat/full.tif")
    x = context_features(raw)
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(date=DAY, reference="UNOSAT 4177 satellite agreement only, no field validation",
                  valid=int(valid.sum()), positive=int(y[valid].sum()), gap_m=GAP * 30, seed=SEED,
                  patch=PATCH, epochs=EPOCHS, batch=BATCH, steps_per_epoch=STEPS,
                  channels=list(CHANNEL_NAMES) + list(EXTRA_NAMES), context_radius_pixels=CONTEXT_RADIUS,
                  model_radius_pixels=MODEL_RADIUS, loss="sqrt train class ratio weighted BCE + soft Dice",
                  fixed_design=True, folds={})
    scores = np.full(y.shape, np.nan, dtype="float32")
    for index, (fold, train_area, test_area) in enumerate(spatial_folds(np.ones_like(valid), gap=GAP)):
        train, test = valid & train_area, valid & test_area
        if any(np.unique(y[area]).size != 2 for area in (train, test)):
            raise ValueError(f"Missing a reference class in {fold}")
        mean, std = x[train].astype("float64").mean(axis=0), x[train].astype("float64").std(axis=0)
        std[std < 1e-8] = 1
        scaled = np.clip((x - mean.astype("float32")) / std.astype("float32"), -6, 6)
        features = torch.from_numpy(np.where(np.isfinite(scaled), scaled, 0).transpose(2, 0, 1).copy())
        targets = torch.from_numpy(np.where(train, y, 255))
        seed = SEED + index
        torch.manual_seed(seed)
        model = context_model(x.shape[2])
        positive_weight = float(np.sqrt((train.sum() - y[train].sum()) / y[train].sum()))
        fit(model, features, targets, training_samples(y, train, train_area[0], seed),
            torch.tensor(positive_weight), fold)
        columns = np.flatnonzero(test_area[0])
        strip = slice(columns[0], columns[-1] + 1)
        model.eval()
        with torch.inference_mode():
            pred = model(features[None, :, :, strip])[0, 0].sigmoid().numpy()
        scores[test] = pred[test[:, strip]]
        row = dict(training=int(train.sum()), tested=int(test.sum()), positive=int(y[test].sum()),
                   prevalence=float(y[test].mean()), positive_weight=positive_weight,
                   average_precision={"context": float(average_precision_score(y[test], scores[test]))})
        result["folds"][fold] = row
        torch.save(dict(model="context", fold=fold, state_dict=model.state_dict(), seed=seed,
                        channels=result["channels"], mean=mean.tolist(), std=std.tolist(),
                        clip=6, missing_value=0), OUT / f"context_{fold}.pt")
        print(f"{fold} {row}", flush=True)
    if not np.array_equal(np.isfinite(scores), valid):
        raise ValueError("Incomplete spatial evaluation")
    result["mean_ap"] = {"context": float(np.mean([r["average_precision"]["context"] for r in result["folds"].values()]))}
    profile.update(count=1, nodata=np.nan)
    with rasterio.open(OUT / "blocked_context.tif", "w", **profile) as dst:
        dst.write(scores, 1)
        dst.set_band_description(1, "Held-out flood ranking score (uncalibrated)")
    (OUT / "context_results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["mean_ap"], flush=True)


if __name__ == "__main__":
    main()
