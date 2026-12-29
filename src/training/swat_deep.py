"""CPU flood segmentation benchmark with held-out west, central and east strips."""
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from src.training.swat_proxy import CHANNEL_NAMES, DAY, ROOT, read_pair, spatial_folds

OUT = Path("exports/swat_deep")
SEED = 42
GAP = 50
PATCH = 48
EPOCHS = 8
BATCH = 8
STEPS = 24


def conv(in_channels, out_channels, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class CompactUNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(conv(channels, 8), conv(8, 8))
        self.middle = conv(8, 16)
        self.bottom = nn.Sequential(conv(16, 24), conv(24, 24))
        self.decoder = conv(24 + 16, 16)
        self.output = nn.Sequential(conv(16 + 8, 8), nn.Conv2d(8, 1, 1))

    def forward(self, x):
        start = self.encoder(x)
        skip = self.middle(F.max_pool2d(start, 2))
        bottom = self.bottom(F.max_pool2d(skip, 2))
        decoded = self.decoder(torch.cat((F.interpolate(bottom, size=skip.shape[-2:]), skip), dim=1))
        return self.output(torch.cat((F.interpolate(decoded, size=start.shape[-2:]), start), dim=1))


def dilated_cnn(channels):
    return nn.Sequential(conv(channels, 12), conv(12, 16, 2), conv(16, 16, 4),
                         conv(16, 12, 2), nn.Conv2d(12, 1, 1))


MODELS = {"unet": CompactUNet, "dilated_cnn": dilated_cnn}


def patch_origins(cols, training_columns, patch=PATCH):
    """Keep the complete training patch inside one permitted column interval."""
    width = training_columns.size
    edges = np.flatnonzero(np.diff(np.r_[False, training_columns, False]))
    starts, ends = np.zeros(width, dtype=int), np.zeros(width, dtype=int)
    for left, right in edges.reshape(-1, 2):
        starts[left:right], ends[left:right] = left, right
    return np.clip(cols - patch // 2, starts[cols], ends[cols] - patch)


def training_samples(y, train, training_columns, seed):
    rng = np.random.default_rng(seed)
    positives = np.argwhere(train & (y == 1))
    negatives = np.argwhere(train & (y == 0))
    shape = (EPOCHS, STEPS, BATCH // 2)
    centers = np.concatenate((positives[rng.integers(len(positives), size=shape)],
                              negatives[rng.integers(len(negatives), size=shape)]), axis=2)
    rows, cols = np.moveaxis(centers, -1, 0)
    tops = np.clip(rows - PATCH // 2, 0, y.shape[0] - PATCH)
    lefts = patch_origins(cols, training_columns)
    return np.stack((tops, lefts), axis=-1)


def fit(model, x, target, samples, name):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    weight = torch.tensor(8.0)
    for epoch, windows in enumerate(samples, 1):
        total_loss = 0.0
        for batch in windows:
            features = torch.stack([x[:, r:r + PATCH, c:c + PATCH] for r, c in batch])
            y = torch.stack([target[r:r + PATCH, c:c + PATCH] for r, c in batch])
            observed = y != 255
            logits = model(features).squeeze(1)[observed]
            loss = F.binary_cross_entropy_with_logits(logits, y[observed].float(), pos_weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"{name} epoch {epoch}/{EPOCHS} loss={total_loss / STEPS:.4f}", flush=True)


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    folder = ROOT / DAY / "full"
    sources = json.loads((folder / "sources.json").read_text())
    if sources["event_utc"][:10] != DAY:
        raise ValueError("Radar date differs from UNOSAT date")
    x, y, valid, profile = read_pair(folder / "stack.tif", ROOT / "unosat/full.tif")
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(date=DAY, reference="UNOSAT 4177 satellite agreement only, no field validation",
                  valid=int(valid.sum()), positive=int(y[valid].sum()), gap_m=GAP * 30, seed=SEED,
                  patch=PATCH, epochs=EPOCHS, batch=BATCH, steps_per_epoch=STEPS, folds={})
    scores = {model: np.full(y.shape, np.nan, dtype="float32") for model in MODELS}
    for index, (fold, train_area, test_area) in enumerate(spatial_folds(np.ones_like(valid), gap=GAP)):
        train, test = valid & train_area, valid & test_area
        if any(np.unique(y[area]).size != 2 for area in (train, test)):
            raise ValueError(f"Missing a reference class in {fold}")
        train_values = x[train].astype(np.float64)
        mean, std = train_values.mean(axis=0), train_values.std(axis=0)
        std[std < 1e-8] = 1.0
        scaled = np.clip((x - mean.astype("float32")) / std.astype("float32"), -6.0, 6.0)
        features = torch.from_numpy(np.where(np.isfinite(scaled), scaled, 0).transpose(2, 0, 1).copy())
        targets = torch.from_numpy(np.where(train, y, 255))
        seed = SEED + index
        samples = training_samples(y, train, train_area[0], seed)
        columns = np.flatnonzero(test_area[0])
        strip = slice(columns[0], columns[-1] + 1)
        row = dict(training=int(train.sum()), tested=int(test.sum()), positive=int(y[test].sum()),
                   prevalence=float(y[test].mean()), average_precision={})
        for name, factory in MODELS.items():
            torch.manual_seed(seed)
            model = factory(x.shape[2])
            fit(model, features, targets, samples, f"{fold}/{name}")
            model.eval()
            with torch.inference_mode():
                pred = model(features[None, :, :, strip])[0, 0].sigmoid().numpy()
            scores[name][test] = pred[test[:, strip]]
            row["average_precision"][name] = float(average_precision_score(y[test], scores[name][test]))
            torch.save(dict(model=name, fold=fold, state_dict=model.state_dict(), seed=seed,
                            channels=list(CHANNEL_NAMES), mean=mean.tolist(), std=std.tolist(),
                            clip=6.0, missing_value=0.0), OUT / f"{name}_{fold}.pt")
        result["folds"][fold] = row
        print(f"{fold} {row}", flush=True)
    profile.update(count=1, nodata=np.nan)
    result["mean_ap"] = {}
    for name, data in scores.items():
        if not np.array_equal(np.isfinite(data), valid):
            raise ValueError("Incomplete spatial evaluation")
        result["mean_ap"][name] = float(np.mean(
            [row["average_precision"][name] for row in result["folds"].values()]))
        with rasterio.open(OUT / f"blocked_{name}.tif", "w", **profile) as dst:
            dst.write(data, 1)
            dst.set_band_description(1, "Held-out flood ranking score (uncalibrated)")
    (OUT / "deep_results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["mean_ap"], flush=True)


if __name__ == "__main__":
    main()
