"""Cross-date stress test with fixed settings, no target labels in model fitting."""
from pathlib import Path

import numpy as np
import rasterio
import torch
from threadpoolctl import threadpool_limits

from src.training.swat_ablation import variants
from src.training.swat_boost import boosted
from src.training.swat_context import context_features, context_model, fit, training_samples
from src.training.swat_history import inputs
from src.training.swat_paper import SEEDS, VARIANTS, metrics, rankings, save
from src.training.swat_proxy import DAY, ROOT, read_pair

JULY = "2025-07-03"
JUNE = "2025-06-29"
OUT = Path("exports/transfer")


def scene(day):
    folder = ROOT if day == DAY else Path("exports/paper_passes")
    reference = ROOT / "unosat/full.tif" if day == DAY else Path("exports/june/full.tif")
    x, y, valid, profile = read_pair(folder / day / "full/stack.tif", reference)
    if (day != JUNE and not np.isfinite(x).all()) or np.unique(y[valid]).size != 2:
        raise ValueError(f"Inspect stack and reference for {day}")
    return variants(x, context_features(x), inputs(x, profile)["history"]), y, valid, profile


def train_apply(source, y, mask, targets, key):
    data = source[key]
    tree = boosted().fit(data[mask], y[mask])
    observed = data[mask].astype("float64")
    mean, std = observed.mean(axis=0).astype("float32"), observed.std(axis=0).astype("float32")
    std[std < 1e-8] = 1

    def normalize(x):
        scaled = np.clip((x-mean)/std, -6, 6)
        return torch.from_numpy(np.nan_to_num(scaled).transpose(2, 0, 1).copy())

    features = normalize(data)
    labels = torch.from_numpy(np.where(mask, y, 255))
    weight = torch.tensor(float(np.sqrt((mask.sum()-y[mask].sum())/y[mask].sum())))
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = context_model(data.shape[-1])
        windows = training_samples(y, mask, np.ones(mask.shape[1], dtype=bool), seed)
        fit(model, features, labels, windows, weight, f"{key}/{seed}")
        nets.append(model.eval())
    for name, (target, fields) in targets.items():
        x = target[key]
        fields["boost_"+key] = tree.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(mask.shape)
        runs = []
        with torch.inference_mode():
            xb = normalize(x)[None]
            for seed, model in zip(SEEDS, nets):
                score = model(xb)[0, 0].sigmoid().numpy()
                fields[f"cnn_{key}_{seed}"] = score
                runs.append(score)
        fields["cnn_"+key] = np.mean(runs, axis=0)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scenes = {d: scene(d) for d in (DAY, JULY, JUNE)}
    rows = []
    for day, dates in [(DAY, (JULY, JUNE)), (JULY, (DAY,))]:
        source, y, mask, profile = scenes[day]
        targets = {d: (scenes[d][0], {}) for d in dates}
        for key in VARIANTS:
            train_apply(source, y, mask, targets, key)
        for d, (target, fields) in targets.items():
            _, truth, valid, _ = scenes[d]
            fields["dark_vv"] = -target["raw"][..., 6]
            fields["vv_drop"] = -target["raw"][..., 9]
            fields["source_flood"] = (y == 1).astype(float)
            if d == JULY:
                common = valid & scenes[JUNE][2]
                for key, values in rankings(fields, common).items():
                    rows.append(dict(train_radar=day, test_radar=d+"_common", model=key, budget=.02,
                                     **metrics(truth[common], values, .02)))
            for key, values in rankings(fields, valid).items():
                for fraction in (.01, .02, .05):
                    rows.append(dict(train_radar=day, test_radar=d, model=key, budget=fraction,
                                     **metrics(truth[valid], values, fraction)))
                if key in ("cnn_both", "cnn_context", "boost_both", "blend_both"):
                    image = np.full(y.shape, np.nan, dtype="float32")
                    image[valid] = values
                    profile.update(count=1, nodata=np.nan)
                    with rasterio.open(OUT / f"{day}_{d}_{key}.tif", "w", **profile) as dst:
                        dst.write(image, 1)
            save(rows, "paper/transfer.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
