"""Post-hoc equal-rank fusion on development dates only."""
import numpy as np
import rasterio
from scipy.stats import rankdata

from src.training.swat_paper import metrics, save, SEEDS
from src.training.swat_transfer import DAY, JULY


def read(path):
    with rasterio.open(path) as ds:
        return ds.read(1)


def main():
    rows = []
    for train, test in [(DAY, JULY), (JULY, DAY), (DAY, DAY)]:
        truth = read("exports/june/full.tif" if test == JULY else "exports/swat2025/unosat/full.tif")
        if train == test:
            base = np.mean([read(f"exports/ablation/context_{s}.tif") for s in SEEDS], axis=0)
            folds = ("west", "central", "east")
        else:
            base = read(f"exports/transfer/{train}_{test}_cnn_context.tif")
            folds = ("full",)
        for fold in folds:
            centered = read(f"exports/robust/{train}_{test}_{fold}_centered_ensemble.tif")
            mask = np.isfinite(centered)
            if not (np.isfinite(base[mask]).all() and (truth[mask]!=255).all()):
                raise ValueError("Inconsistent footprints")
            score = (rankdata(centered[mask])+rankdata(base[mask]))/(2*mask.sum())
            rows.append(dict(train=train, test=test, fold=fold, **metrics(truth[mask],score,.02)))
    save(rows, "paper/rank_fusion.csv")


if __name__ == "__main__":
    main()
