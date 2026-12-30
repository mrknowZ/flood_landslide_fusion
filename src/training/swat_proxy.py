"""Spatially blocked comparison against UNOSAT satellite interpretation on one date."""
import json
from pathlib import Path

import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from src.data.preprocess_align import CHANNEL_NAMES

ROOT = Path("exports/swat2025")
DAY = "2025-08-20"
MODES = {"terrain": 6, "terrain_radar": 11, "full": 16}


def read_pair(stack_path, reference_path):
    with rasterio.open(stack_path) as stack, rasterio.open(reference_path) as mask:
        if (stack.crs, stack.shape, stack.transform) != (mask.crs, mask.shape, mask.transform):
            raise ValueError("Reference grid mismatch")
        if (stack.descriptions != tuple(CHANNEL_NAMES) or mask.count != 1 or mask.nodata != 255
                or stack.crs.to_epsg() != 32643 or stack.res != (30, 30)):
            raise ValueError("Unexpected band or grid schema")
        x = stack.read(masked=True).filled(np.nan).transpose(1, 2, 0)
        y = mask.read(1, masked=True).filled(255)
        if not np.isin(y, [0, 1, 255]).all():
            raise ValueError("Unrecognized reference classes")
        valid = np.isfinite(x).all(axis=2) & (y != 255)
        return x, y, valid, stack.profile


def spatial_folds(valid, gap=50):
    """Three contiguous west-to-east strips. Omit 1.5 km training margins."""
    cols = np.arange(valid.shape[1])
    for label, block in zip(("west", "central", "east"), np.array_split(cols, 3)):
        test = valid & ((cols >= block[0]) & (cols <= block[-1]))
        train = valid & ((cols < block[0] - gap) | (cols > block[-1] + gap))
        yield label, train, test


def evaluate(output, report, features):
    folder = ROOT / DAY / "full"
    source = json.loads((folder / "sources.json").read_text())
    if source["event_utc"][:10] != DAY:
        raise ValueError("Radar date differs from UNOSAT date")
    x, y, valid, profile = read_pair(folder / "stack.tif", ROOT / "unosat/full.tif")
    inputs = features(x, profile)
    result = dict(date=DAY, reference="UNOSAT 4177 satellite agreement only, no field validation",
                  valid=int(valid.sum()), positive=int(y[valid].sum()), gap_m=1500, folds={})
    scores = {m: np.full(y.shape, np.nan, dtype="float32") for m in inputs}
    for name, train, test in spatial_folds(valid):
        if any(np.unique(y[m]).size != 2 for m in (train, test)):
            raise ValueError(f"Missing a reference class in {name}")
        row = dict(training=int(train.sum()), tested=int(test.sum()), positive=int(y[test].sum()),
                   prevalence=float(y[test].mean()), average_precision={})
        for mode, data in inputs.items():
            model = RandomForestClassifier(n_estimators=40, max_depth=12, min_samples_leaf=5,
                                           class_weight="balanced", random_state=42, n_jobs=1)
            model.fit(data[train], y[train])
            pred = model.predict_proba(data[test])[:, 1]
            scores[mode][test] = pred
            row["average_precision"][mode] = float(average_precision_score(y[test], pred))
        result["folds"][name] = row
        print(name, row, flush=True)
    result["mean_ap"] = {}
    profile.update(count=1, nodata=np.nan)
    for mode, data in scores.items():
        if not np.array_equal(np.isfinite(data), valid):
            raise ValueError("Incomplete spatial evaluation")
        result["mean_ap"][mode] = float(np.mean(
            [r["average_precision"][mode] for r in result["folds"].values()]))
        with rasterio.open(output / f"blocked_{mode}.tif", "w", **profile) as dst:
            dst.write(data, 1)
            dst.set_band_description(1, "Held-out ranking score, not a calibrated risk probability")
    (output / report).write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["mean_ap"])


def main():
    evaluate(ROOT, "proxy_results.json",
             lambda x, profile: {mode: x[:, :, :n] for mode, n in MODES.items()})


if __name__ == "__main__":
    main()
