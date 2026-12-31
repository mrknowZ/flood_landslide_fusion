"""Diagnose scale effects using the same 2025 scores at two supports."""
import numpy as np
import rasterio

from src.training.swat_historical import coarsen, DAY, JULY, scene, save, metrics


def main():
    rows = []
    for train, day in [(DAY,JULY), (JULY,DAY)]:
        data, truth, valid, profile = scene(day)
        coverage = coarsen(valid, profile)
        complete = coverage > .99999
        fraction = coarsen(truth==1, profile)
        scores = {"occurrence":data["water"][...,16]}
        for model in ("cnn_context","cnn_both"):
            with rasterio.open(f"exports/transfer/{train}_{day}_{model}.tif") as ds:
                x = ds.read(1)
                assert np.array_equal(np.isfinite(x),valid)
                scores[model] = x
        for key, field in scores.items():
            rows.append(dict(target=day, model=key, resolution=30, rule="original",
                             **metrics(truth[valid],field[valid],.02)))
            aggregated = coarsen(np.where(valid,field,0),profile)
            for threshold in (.10,.25,.50):
                label = fraction[complete] >= threshold
                if label.any():
                    rows.append(dict(target=day, model=key, resolution=375, rule=threshold,
                                     **metrics(label.astype(int),aggregated[complete],.02)))
    save(rows,"paper/scale.csv")


if __name__ == "__main__":
    main()
